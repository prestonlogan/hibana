// Exact top-k positions of each row of causal FP16 scores, written as page ids in position order.
// Two passes over a row: a 2,048-bin histogram finds the bin holding the k-th score, then a second pass marks everything
// above it in a bitmap and refines that bin to the exact score. Ties at the k-th score go to the earliest positions, so
// the result is the same on every run.
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int THREADS = 256, BINS = 2048, LOW = 32;

__device__ __forceinline__ uint32_t sort_key(uint32_t h) { return (h & 0x8000u) ? (~h & 0xFFFFu) : (h | 0x8000u); }
constexpr uint32_t NEG_INF_KEY = 0x03FFu;  // key of -inf, the causal mask

__global__ void __launch_bounds__(THREADS) topk_kernel(
    const uint16_t* __restrict__ scores, const int32_t* __restrict__ pos, const int32_t* __restrict__ pages,
    int32_t* __restrict__ out, int64_t stride, int k_len, int topk, int words) {
  extern __shared__ __align__(16) uint32_t smem[];
  uint32_t* const hist = smem;            // [BINS]
  uint32_t* const low = hist + BINS;      // [LOW]
  uint32_t* const shared = low + LOW;     // [8]: bin, count above it, exact low bits, ties to keep
  uint32_t* const above = shared + 8;     // [words] chosen positions
  uint32_t* const edge = above + words;   // [words] positions in the k-th score's bin
  const int row = blockIdx.x, tid = threadIdx.x;
  const uint16_t* const s = scores + row * stride;
  const int n = min(k_len, pos[row] + 1), used = (n + 31) / 32;
  for (int i = tid; i < BINS + LOW + 8; i += THREADS) smem[i] = 0;
  for (int i = tid; i < used; i += THREADS) { above[i] = 0; edge[i] = 0; }
  __syncthreads();
  auto scan = [&](auto visit) {  // every score of the row, 8 at a time
    for (int i = tid * 8; i < n; i += THREADS * 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(s + i);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      uint32_t hi = 0, eq = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (i + j < n) visit(sort_key((w[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu), 1u << j, hi, eq);
      if (hi) atomicOr(&above[i >> 5], hi << (i & 31));
      if (eq) atomicOr(&edge[i >> 5], eq << (i & 31));
    }
  };
  scan([&](uint32_t key, uint32_t, uint32_t&, uint32_t&) { if (key > NEG_INF_KEY) atomicAdd(&hist[key >> 5], 1u); });
  __syncthreads();
  if (tid == 0) {
    uint32_t sum = 0;
    int b = BINS - 1;
    for (; b > 0 && sum + hist[b] < static_cast<uint32_t>(topk); --b) sum += hist[b];
    shared[0] = b; shared[1] = sum;
  }
  __syncthreads();
  const uint32_t bin = shared[0];
  scan([&](uint32_t key, uint32_t bit, uint32_t& hi, uint32_t& eq) {
    if (key <= NEG_INF_KEY) return;
    const uint32_t b = key >> 5;
    if (b > bin) hi |= bit;
    else if (b == bin) { eq |= bit; atomicAdd(&low[key & 31], 1u); }
  });
  __syncthreads();
  if (tid == 0) {
    uint32_t need = topk - shared[1];
    int l = LOW - 1;
    for (; l > 0 && low[l] < need; --l) need -= low[l];
    shared[2] = (bin << 5) | l; shared[3] = need;
  }
  __syncthreads();
  // Inside the k-th score's bin: keep larger scores, and leave only exact ties in `edge`.
  const uint32_t cut = shared[2];
  for (int i = tid; i < used; i += THREADS) {
    uint32_t m = edge[i], hi = 0, eq = 0;
    while (m) {
      const int j = __ffs(m) - 1; m &= m - 1;
      const uint32_t key = sort_key(s[i * 32 + j]);
      if (key > cut) hi |= 1u << j; else if (key == cut) eq |= 1u << j;
    }
    above[i] |= hi; edge[i] = eq;
  }
  __syncthreads();
  // Running counts over the bitmaps, one warp, 32 words at a time.
  if (tid < 32) {
    uint32_t ties = 0, written = 0;
    const uint32_t need = shared[3];
    for (int i = tid; i < ((used + 31) & ~31); i += 32) {
      uint32_t eq = i < used ? edge[i] : 0u, c = __popc(eq);
      const uint32_t mine = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const uint32_t p = __shfl_up_sync(0xffffffffu, c, o); if (tid >= o) c += p; }
      const uint32_t before = ties + c - mine;
      ties += __shfl_sync(0xffffffffu, c, 31);
      uint32_t bits = i < used ? above[i] : 0u;
      for (uint32_t t = before; eq && t < need; ++t) { bits |= eq & (0u - eq); eq &= eq - 1; }
      uint32_t at = __popc(bits);
      const uint32_t own = at;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const uint32_t p = __shfl_up_sync(0xffffffffu, at, o); if (tid >= o) at += p; }
      uint32_t w = written + at - own;
      written += __shfl_sync(0xffffffffu, at, 31);
      for (; bits; bits &= bits - 1) out[static_cast<int64_t>(row) * topk + w++] = pages[i * 32 + __ffs(bits) - 1];
    }
    for (uint32_t i = written + tid; i < static_cast<uint32_t>(topk); i += 32) out[static_cast<int64_t>(row) * topk + i] = -1;
  }
}

constexpr int64_t MAX_WORDS = 10240;  // 327,680 positions, limited by shared memory

// scores [R, K] FP16 with K a multiple of 8, pos [R] int32 last visible position, pages [K] int32 -> out [R, topk] int32
void dsa_topk(torch::Tensor scores, torch::Tensor pos, torch::Tensor pages, torch::Tensor out) {
  const int64_t R = scores.size(0), K = pages.size(0), words = (K + 31) / 32;
  TORCH_CHECK(scores.scalar_type() == at::kHalf && pos.scalar_type() == at::kInt && pages.scalar_type() == at::kInt && out.scalar_type() == at::kInt, "dsa_topk dtypes");
  TORCH_CHECK(scores.stride(1) == 1 && scores.stride(0) % 8 == 0 && scores.stride(0) >= K && out.is_contiguous() && words <= MAX_WORDS, "dsa_topk layout");
  auto stream = at::cuda::getCurrentCUDAStream();
  const size_t bytes = (BINS + LOW + 8 + 2 * words) * 4;
  C10_CUDA_CHECK(cudaFuncSetAttribute(topk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (BINS + LOW + 8 + 2 * MAX_WORDS) * 4));
  topk_kernel<<<R, THREADS, bytes, stream>>>(reinterpret_cast<const uint16_t*>(scores.data_ptr()), pos.data_ptr<int32_t>(), pages.data_ptr<int32_t>(),
                                             out.data_ptr<int32_t>(), scores.stride(0), K, out.size(1), words);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("dsa_topk", &dsa_topk); m.attr("MAX_POSITIONS") = MAX_WORDS * 32; }
