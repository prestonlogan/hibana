// Fused exact BF16 top-R shortlist + target-head FP32 rescore kernel for ShortlistHead.
// Replaces logits.topk(r) + weight[cand].float() + e8m0_to_f32(scale[cand]) + bmm
// with 2 graph-safe CUDA launches and zero [M, R, K] FP32 materialization.
// Supports MXFP8, per-tensor FP8, and BF16 target lm_head weights and optional draft-vocab row_map.

#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

// Order-preserving uint16 key for IEEE BF16 (-inf -> 0x007F, +inf -> 0xFF80; -0.0 -> +0.0; all NaNs -> 0xFFFF).
__device__ __forceinline__ uint16_t bf16_to_ord(uint16_t bits) {
  if ((bits & 0x7FFFu) > 0x7F80u) return 0xFFFFu;
  if (bits == 0x8000u) bits = 0x0000u;
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

// Order-preserving uint32 key for IEEE FP32 (-inf -> 0x007FFFFF, +inf -> 0xFF800000, NaN -> 0xFFFFFFFF).
__device__ __forceinline__ uint32_t f32_to_ord(float v) {
  if (isnan(v)) return 0xFFFFFFFFu;
  uint32_t u = __float_as_uint(v);
  if (u == 0x80000000u) u = 0u;  // canonicalize -0.0 to +0.0
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Pack (ord16, ~idx) so higher value wins and smaller index breaks ties deterministically.
__device__ __forceinline__ uint64_t pack_cand(uint16_t ord, uint32_t idx) {
  return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - idx);
}

template <int N>
__device__ __forceinline__ void bitonic_sort_desc(uint64_t* arr, int tid, int nthreads) {
  for (int k = 2; k <= N; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < N; i += nthreads) {
        const int ixj = i ^ j;
        if (ixj > i) {
          const bool asc = ((i & k) != 0);
          const uint64_t a = arr[i], b = arr[ixj];
          if (asc ? (a > b) : (a < b)) {
            arr[i] = b;
            arr[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
}

// Stage 1: Exact streaming top-R (R in {8, 16, 32}) per (row, split) over BF16 logits [M, V].
// Grid: (splits, M), Block: 256 threads.
// Uses a mathematically rigorous lower-bound seed (R-th largest of 256 thread-local maxes over
// up to 4096 elements) + overflow retry loop so zero candidates can ever be dropped even under
// adversarial all-equal ties.
template <int R>
__global__ void __launch_bounds__(256) topk_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits, int64_t l_s0, int V,
    uint64_t* __restrict__ partial, int splits) {
  static_assert(R <= 32);
  constexpr int kBuf = 256;
  __shared__ uint64_t smem_buf[kBuf];
  __shared__ uint32_t s_cnt;
  __shared__ uint64_t s_thresh_pk;

  const int sp = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int chunk = ((V + splits - 1) / splits + 7) & ~7;
  const int c0 = sp * chunk;
  const int c1 = min(V, c0 + chunk);
  const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(logits + static_cast<int64_t>(row) * l_s0);

  if (c0 >= c1) {
    if (tid < R) partial[(static_cast<int64_t>(row) * splits + sp) * R + tid] = 0ull;
    return;
  }

  auto compact = [&]() {
    const uint32_t cnt = min(s_cnt, static_cast<uint32_t>(kBuf));
    for (int i = tid + cnt; i < kBuf; i += 256) smem_buf[i] = 0ull;
    __syncthreads();
    bitonic_sort_desc<kBuf>(smem_buf, tid, 256);
    if (tid == 0) {
      s_thresh_pk = smem_buf[R - 1];
      s_cnt = R;
    }
    __syncthreads();
  };

  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_u16) & 15u) == 0u) && ((c0 & 7) == 0);
  const int vec_end = c1 & ~7;

  // Rigorous lower-bound seed: 256 distinct thread-maxes -> R-th largest <= true R-th largest.
  uint64_t seed_max = 0ull;
  if (aligned16 && c0 < vec_end) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = c0 + step * 2048 + tid * 8;
      if (idx < vec_end) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(row_u16 + idx);
        const uint16_t* b = reinterpret_cast<const uint16_t*>(&v4);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint64_t pk = pack_cand(bf16_to_ord(b[k]), static_cast<uint32_t>(idx + k));
          if (pk > seed_max) seed_max = pk;
        }
      }
    }
  } else {
    const int idx = c0 + tid;
    if (idx < c1) seed_max = pack_cand(bf16_to_ord(row_u16[idx]), static_cast<uint32_t>(idx));
  }
  smem_buf[tid] = seed_max;
  __syncthreads();
  bitonic_sort_desc<kBuf>(smem_buf, tid, 256);
  if (tid == 0) {
    const uint64_t rth = smem_buf[R - 1];
    s_thresh_pk = (rth > 0ull) ? (rth - 1ull) : 0ull;
    s_cnt = 0u;
  }
  __syncthreads();

  if (aligned16) {
    for (int base = c0; base < vec_end; base += 256 * 8) {
      const int idx = base + tid * 8;
      const uint64_t thr_pk = s_thresh_pk;
      const uint32_t thr_ord = static_cast<uint32_t>(thr_pk >> 32);
      uint16_t ords[8];
      uint8_t hit_mask = 0u;
      if (idx < vec_end) {
        const uint4 v4 = __ldcs(reinterpret_cast<const uint4*>(row_u16 + idx));
        const uint16_t* b = reinterpret_cast<const uint16_t*>(&v4);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint16_t o = bf16_to_ord(b[k]);
          ords[k] = o;
          if (o >= thr_ord && pack_cand(o, static_cast<uint32_t>(idx + k)) > thr_pk) {
            hit_mask |= static_cast<uint8_t>(1u << k);
          }
        }
      }
      if (__syncthreads_or(hit_mask != 0u)) {
        uint8_t rem = hit_mask;
        while (__syncthreads_or(rem != 0u)) {
          if (rem != 0u) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              if (rem & (1u << k)) {
                const uint64_t pk = pack_cand(ords[k], static_cast<uint32_t>(idx + k));
                if (pk <= s_thresh_pk) {
                  rem &= ~static_cast<uint8_t>(1u << k);
                } else {
                  const uint32_t slot = atomicAdd(&s_cnt, 1u);
                  if (slot < static_cast<uint32_t>(kBuf)) {
                    smem_buf[slot] = pk;
                    rem &= ~static_cast<uint8_t>(1u << k);
                  }
                }
              }
            }
          }
          __syncthreads();
          if (s_cnt >= 160u) compact();
        }
      }
    }
    // Tail < 8 elements (safe even if s_cnt near kBuf).
    {
      const int idx = vec_end + tid;
      uint64_t pk = 0ull;
      bool hit = false;
      if (idx < c1) {
        pk = pack_cand(bf16_to_ord(row_u16[idx]), static_cast<uint32_t>(idx));
        hit = (pk > s_thresh_pk);
      }
      if (__syncthreads_or(hit)) {
        while (__syncthreads_or(hit)) {
          if (hit) {
            if (pk <= s_thresh_pk) hit = false;
            else {
              const uint32_t slot = atomicAdd(&s_cnt, 1u);
              if (slot < static_cast<uint32_t>(kBuf)) { smem_buf[slot] = pk; hit = false; }
            }
          }
          __syncthreads();
          if (s_cnt >= 160u) compact();
        }
      }
    }
  } else {
    for (int base = c0; base < c1; base += 256) {
      const int idx = base + tid;
      uint64_t pk = 0ull;
      bool hit = false;
      if (idx < c1) {
        pk = pack_cand(bf16_to_ord(__ldcs(row_u16 + idx)), static_cast<uint32_t>(idx));
        hit = (pk > s_thresh_pk);
      }
      if (__syncthreads_or(hit)) {
        while (__syncthreads_or(hit)) {
          if (hit) {
            if (pk <= s_thresh_pk) hit = false;
            else {
              const uint32_t slot = atomicAdd(&s_cnt, 1u);
              if (slot < static_cast<uint32_t>(kBuf)) { smem_buf[slot] = pk; hit = false; }
            }
          }
          __syncthreads();
          if (s_cnt >= 160u) compact();
        }
      }
    }
  }
  __syncthreads();
  compact();

  if (tid < R) {
    partial[(static_cast<int64_t>(row) * splits + sp) * R + tid] = smem_buf[tid];
  }
}

// WKind: 0 = BF16 weight, 1 = FP8 E4M3 unscaled weight, 2 = MXFP8 (E4M3 + per-32 UE8M0 uint8 scale)
template <int R, int WKind>
__global__ void __launch_bounds__(256) topk_rescore_stage2_kernel(
    const uint64_t* __restrict__ partial, int splits,
    const __nv_bfloat16* __restrict__ x, int64_t x_s0, int K,
    const void* __restrict__ weight, int64_t w_s0,
    const uint8_t* __restrict__ w_scale, int64_t ws_s0,
    const int64_t* __restrict__ row_map,
    int64_t* __restrict__ cand_out, float* __restrict__ exact_out) {
  __shared__ uint64_t smem_merge[512];
  __shared__ int64_t cand_s[R];
  __shared__ float exact_s[R];
  extern __shared__ __align__(16) float x_smem[];  // K floats

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int total = splits * R;  // guaranteed <= 512 by host launcher
  const uint64_t* p_row = partial + static_cast<int64_t>(row) * total;
  for (int i = tid; i < 512; i += 256) {
    smem_merge[i] = (i < total) ? p_row[i] : 0ull;
  }

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * x_s0;
  for (int c = tid * 8; c < K; c += 256 * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x_row + c);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
    for (int k = 0; k < 8; ++k) x_smem[c + k] = __bfloat162float(xb[k]);
  }
  __syncthreads();

  bitonic_sort_desc<512>(smem_merge, tid, 256);

  if (tid < R) {
    const uint32_t local_id = 0xFFFFFFFFu - static_cast<uint32_t>(smem_merge[tid] & 0xFFFFFFFFull);
    const int64_t gid = row_map ? row_map[local_id] : static_cast<int64_t>(local_id);
    cand_s[tid] = gid;
  }
  __syncthreads();

  for (int j = warp; j < R; j += 8) {
    const int64_t gid = cand_s[j];
    float acc = 0.0f;
    if constexpr (WKind == 2) {
      // MXFP8: 32 lanes x 4 bytes = 128 contiguous bytes = 4 groups of 32 per step.
      const uint8_t* w_row = static_cast<const uint8_t*>(weight) + gid * w_s0;
      const uint8_t* s_row = w_scale + gid * ws_s0;
      const int n_groups = K >> 5;
      for (int g0 = 0; g0 < n_groups; g0 += 4) {
        const int g_idx = g0 + (lane >> 3);
        const int col = g_idx * 32 + (lane & 7) * 4;
        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(w_row + col);
        const uint8_t e8m0 = s_row[g_idx];
        const float sc = (e8m0 == 0u) ? 0.0f : __int_as_float(static_cast<int>(e8m0) << 23);
        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3);
        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float4 xv = *reinterpret_cast<const float4*>(x_smem + col);
        acc = fmaf(f0.x * sc, xv.x, acc);
        acc = fmaf(f0.y * sc, xv.y, acc);
        acc = fmaf(f1.x * sc, xv.z, acc);
        acc = fmaf(f1.y * sc, xv.w, acc);
      }
    } else if constexpr (WKind == 1) {
      // FP8 E4M3 unscaled (per-tensor scale applied by caller, matching ShortlistHead._shortlist contract).
      const uint8_t* w_row = static_cast<const uint8_t*>(weight) + gid * w_s0;
      for (int col = lane * 4; col < K; col += 32 * 4) {
        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(w_row + col);
        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3);
        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float4 xv = *reinterpret_cast<const float4*>(x_smem + col);
        acc = fmaf(f0.x, xv.x, acc);
        acc = fmaf(f0.y, xv.y, acc);
        acc = fmaf(f1.x, xv.z, acc);
        acc = fmaf(f1.y, xv.w, acc);
      }
    } else {
      // BF16 weight.
      const __nv_bfloat16* w_row = static_cast<const __nv_bfloat16*>(weight) + gid * w_s0;
      for (int col = lane * 8; col < K; col += 32 * 8) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + col);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        const float4 x0 = *reinterpret_cast<const float4*>(x_smem + col);
        const float4 x1 = *reinterpret_cast<const float4*>(x_smem + col + 4);
        acc = fmaf(__bfloat162float(wb[0]), x0.x, acc);
        acc = fmaf(__bfloat162float(wb[1]), x0.y, acc);
        acc = fmaf(__bfloat162float(wb[2]), x0.z, acc);
        acc = fmaf(__bfloat162float(wb[3]), x0.w, acc);
        acc = fmaf(__bfloat162float(wb[4]), x1.x, acc);
        acc = fmaf(__bfloat162float(wb[5]), x1.y, acc);
        acc = fmaf(__bfloat162float(wb[6]), x1.z, acc);
        acc = fmaf(__bfloat162float(wb[7]), x1.w, acc);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) exact_s[j] = acc;
  }
  __syncthreads();

  // Sort the R rescored candidates descending by exact score (tie-break smaller shortlist rank j).
  if (tid < R) {
    smem_merge[tid] = (static_cast<uint64_t>(f32_to_ord(exact_s[tid])) << 32) |
                      static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(tid));
  }
  __syncthreads();
  bitonic_sort_desc<R>(smem_merge, tid, 256);
  if (tid < R) {
    const uint32_t j = 0xFFFFFFFFu - static_cast<uint32_t>(smem_merge[tid] & 0xFFFFFFFFull);
    cand_out[static_cast<int64_t>(row) * R + tid] = cand_s[j];
    exact_out[static_cast<int64_t>(row) * R + tid] = exact_s[j];
  }
}

template <int R, int WKind>
void launch_rescore(
    torch::Tensor logits, torch::Tensor x, torch::Tensor weight,
    c10::optional<torch::Tensor> w_scale, c10::optional<torch::Tensor> row_map,
    torch::Tensor cand, torch::Tensor exact) {
  const int M = static_cast<int>(logits.size(0));
  const int V = static_cast<int>(logits.size(1));
  const int K = static_cast<int>(x.size(1));
  const int max_splits = 512 / R;
  int splits = (M <= 2) ? 32 : 16;
  if (splits > max_splits) splits = max_splits;
  if (V < splits * R) splits = std::max(1, V / R);
  auto partial = torch::empty({M, splits, R}, logits.options().dtype(torch::kInt64));
  auto stream = c10::cuda::getCurrentCUDAStream();
  topk_bf16_stage1_kernel<R><<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(M)), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()), logits.stride(0), V,
      reinterpret_cast<uint64_t*>(partial.data_ptr()), splits);
  const size_t x_smem_bytes = static_cast<size_t>(K) * sizeof(float);
  auto k2 = topk_rescore_stage2_kernel<R, WKind>;
  static int configured_smem[16] = {};
  const int dev_idx = logits.device().index();
  const bool cacheable_dev = (dev_idx >= 0 && dev_idx < 16);
  if (!cacheable_dev || static_cast<int>(x_smem_bytes) > configured_smem[dev_idx]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k2, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(x_smem_bytes)));
    if (cacheable_dev) configured_smem[dev_idx] = static_cast<int>(x_smem_bytes);
  }
  const uint8_t* ws_ptr = w_scale.has_value() ? w_scale->data_ptr<uint8_t>() : nullptr;
  const int64_t ws_s0 = w_scale.has_value() ? w_scale->stride(0) : 0;
  const int64_t* rm_ptr = row_map.has_value() ? row_map->data_ptr<int64_t>() : nullptr;
  k2<<<static_cast<unsigned>(M), 256, x_smem_bytes, stream>>>(
      reinterpret_cast<const uint64_t*>(partial.data_ptr()), splits,
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), K,
      weight.data_ptr(), weight.stride(0), ws_ptr, ws_s0, rm_ptr,
      cand.data_ptr<int64_t>(), exact.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<torch::Tensor> shortlist_rescore(
    torch::Tensor logits,
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> w_scale,
    c10::optional<torch::Tensor> row_map,
    int64_t r) {
  const c10::cuda::CUDAGuard guard(logits.device());
  TORCH_CHECK(logits.is_cuda() && x.is_cuda() && weight.is_cuda(), "shortlist_rescore: CUDA tensors required");
  TORCH_CHECK(logits.dim() == 2 && x.dim() == 2 && weight.dim() == 2, "shortlist_rescore: 2D tensors required");
  TORCH_CHECK(logits.dtype() == torch::kBFloat16 && x.dtype() == torch::kBFloat16,
              "shortlist_rescore: logits and x must be bfloat16");
  TORCH_CHECK(logits.stride(1) == 1 && x.stride(1) == 1 && weight.stride(1) == 1,
              "shortlist_rescore: last dim must be contiguous");
  const int64_t M = logits.size(0), V = logits.size(1), K = x.size(1);
  TORCH_CHECK(x.size(0) == M && weight.size(1) == K && K % 128 == 0 && K <= 16384,
              "shortlist_rescore: shape mismatch or unsupported K");
  TORCH_CHECK(r == 8 || r == 16 || r == 32, "shortlist_rescore: r must be 8, 16, or 32");
  TORCH_CHECK(V >= r, "shortlist_rescore: vocab must be >= r");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u && (x.stride(0) & 7) == 0,
              "shortlist_rescore: x must be 16B aligned");
  if (row_map.has_value()) {
    TORCH_CHECK(row_map->is_cuda() && row_map->dtype() == torch::kInt64 && row_map->is_contiguous() && row_map->numel() >= V,
                "shortlist_rescore: invalid row_map");
  } else {
    TORCH_CHECK(weight.size(0) >= V, "shortlist_rescore: weight rows must be >= vocab when row_map is omitted");
  }

  auto cand = torch::empty({M, r}, logits.options().dtype(torch::kInt64));
  auto exact = torch::empty({M, r}, logits.options().dtype(torch::kFloat32));
  if (M == 0) return {cand, exact};

  int wkind = -1;
  if (weight.dtype() == torch::kBFloat16) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15u) == 0u && (weight.stride(0) & 7) == 0,
                "shortlist_rescore: bf16 weight must be 16B aligned");
    wkind = 0;
  } else if (weight.dtype() == torch::kFloat8_e4m3fn) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(weight.data_ptr()) & 3u) == 0u && (weight.stride(0) & 3) == 0,
                "shortlist_rescore: fp8 weight must be 4B aligned");
    if (w_scale.has_value()) {
      TORCH_CHECK(w_scale->is_cuda() && w_scale->dtype() == torch::kUInt8 && w_scale->dim() == 2 &&
                  w_scale->stride(1) == 1 && w_scale->size(0) == weight.size(0) && w_scale->size(1) == K / 32,
                  "shortlist_rescore: invalid MXFP8 w_scale");
      wkind = 2;
    } else {
      wkind = 1;
    }
  } else {
    TORCH_CHECK(false, "shortlist_rescore: weight must be bfloat16 or float8_e4m3fn");
  }

#define DISPATCH_SR(RR, WK) \
  if (r == RR && wkind == WK) { launch_rescore<RR, WK>(logits, x, weight, w_scale, row_map, cand, exact); return {cand, exact}; }
  DISPATCH_SR(8, 0)  DISPATCH_SR(8, 1)  DISPATCH_SR(8, 2)
  DISPATCH_SR(16, 0) DISPATCH_SR(16, 1) DISPATCH_SR(16, 2)
  DISPATCH_SR(32, 0) DISPATCH_SR(32, 1) DISPATCH_SR(32, 2)
#undef DISPATCH_SR
  return {cand, exact};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("shortlist_rescore", &shortlist_rescore,
        "Fused exact BF16 top-R shortlist + target-head FP32 rescore (BF16/FP8/MXFP8)");
}
