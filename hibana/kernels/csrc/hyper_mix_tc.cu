// Flash-Next's HyperConnection.mix for 5-16 rows on BF16 tensor cores (mma m16n8k16), the same two stages as
// hyper_mix_cuda.cu: each warp computes 16 output rows as two MMAs that share one A fragment, and 16-byte streaming
// weight loads are double-buffered under the MMAs. Activations stay BF16 (no FP8 activation rounding).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace {

constexpr int kSplitK = 8;

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_u32(const uint16_t raw2) {
  const __nv_fp8x2_e4m3 w2 = *reinterpret_cast<const __nv_fp8x2_e4m3*>(&raw2);
  const float2 f = static_cast<float2>(w2);
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], const uint32_t b0, const uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

__device__ __forceinline__ void unpack_b_step(
    const uint4 wv, const int g, const int t, const int step, uint32_t& b0, uint32_t& b1) {
  const int src = g * 4 + step;
  const uint32_t sx = __shfl_sync(0xffffffff, wv.x, src);
  const uint32_t sy = __shfl_sync(0xffffffff, wv.y, src);
  const uint32_t sz = __shfl_sync(0xffffffff, wv.z, src);
  const uint32_t sw = __shfl_sync(0xffffffff, wv.w, src);
  const uint32_t p0 = (t < 2) ? sx : sy;
  const uint32_t p1 = (t < 2) ? sz : sw;
  const uint16_t wb0 = (t & 1) ? static_cast<uint16_t>(p0 >> 16) : static_cast<uint16_t>(p0 & 0xFFFFu);
  const uint16_t wb1 = (t & 1) ? static_cast<uint16_t>(p1 >> 16) : static_cast<uint16_t>(p1 & 0xFFFFu);
  b0 = fp8x2_to_bf16x2_u32(wb0);
  b1 = fp8x2_to_bf16x2_u32(wb1);
}

// Kernel 1: [M, K] BF16 x [N_down, K]^T FP8 -> [kSplitK, M, N_down] FP32
// 2x N-tiling: each block owns 16 output rows (n0..n0+15), Grid = (N_down / 16 = 20, kSplitK = 8) = 160 blocks, 4 warps per block.
__global__ void __launch_bounds__(128) hyper_down_tc_kernel(
    float* __restrict__ partials,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const int M,
    const int N_down,
    const int K) {
  const int n0 = blockIdx.x * 16;
  const int sk = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int k_per_split = K / kSplitK;  // 1280 for K=10240, kSplitK=8
  const int k_begin = sk * k_per_split + warp * 64;
  const int k_end = (sk + 1) * k_per_split;

  const uint8_t* w_row0 = w + static_cast<size_t>(n0 + g) * K;
  const uint8_t* w_row1 = w + static_cast<size_t>(n0 + 8 + g) * K;
  const bool ok0 = g < M;
  const bool ok1 = (g + 8) < M;
  const __nv_bfloat16* x_r0 = x + static_cast<size_t>(ok0 ? g : 0) * K;
  const __nv_bfloat16* x_r1 = x + static_cast<size_t>(ok1 ? (g + 8) : 0) * K;

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  // Prefetch first weight chunk before the main loop
  uint4 wv0_cur = __ldcs(reinterpret_cast<const uint4*>(w_row0 + k_begin + t * 16));
  uint4 wv1_cur = __ldcs(reinterpret_cast<const uint4*>(w_row1 + k_begin + t * 16));

  for (int k = k_begin; k < k_end; k += 256) {
    uint4 wv0_nxt, wv1_nxt;
    if (k + 256 < k_end) {
      wv0_nxt = __ldcs(reinterpret_cast<const uint4*>(w_row0 + k + 256 + t * 16));
      wv1_nxt = __ldcs(reinterpret_cast<const uint4*>(w_row1 + k + 256 + t * 16));
    }
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int ks = k + step * 16;
      uint32_t a[4];
      a[0] = ok0 ? *reinterpret_cast<const uint32_t*>(x_r0 + ks + 2 * t) : 0u;
      a[1] = ok1 ? *reinterpret_cast<const uint32_t*>(x_r1 + ks + 2 * t) : 0u;
      a[2] = ok0 ? *reinterpret_cast<const uint32_t*>(x_r0 + ks + 8 + 2 * t) : 0u;
      a[3] = ok1 ? *reinterpret_cast<const uint32_t*>(x_r1 + ks + 8 + 2 * t) : 0u;

      uint32_t b0, b1;
      unpack_b_step(wv0_cur, g, t, step, b0, b1);
      mma_bf16(acc0, a, b0, b1);
      unpack_b_step(wv1_cur, g, t, step, b0, b1);
      mma_bf16(acc1, a, b0, b1);
    }
    wv0_cur = wv0_nxt;
    wv1_cur = wv1_nxt;
  }

  __shared__ float smem[4][16][16];  // 4 KB
  smem[warp][g][2 * t] = acc0[0];
  smem[warp][g][2 * t + 1] = acc0[1];
  smem[warp][g + 8][2 * t] = acc0[2];
  smem[warp][g + 8][2 * t + 1] = acc0[3];
  smem[warp][g][8 + 2 * t] = acc1[0];
  smem[warp][g][8 + 2 * t + 1] = acc1[1];
  smem[warp][g + 8][8 + 2 * t] = acc1[2];
  smem[warp][g + 8][8 + 2 * t + 1] = acc1[3];
  __syncthreads();

  for (int idx = threadIdx.x; idx < M * 16; idx += 128) {
    const int r = idx >> 4;
    const int c = idx & 15;
    const float sum = smem[0][r][c] + smem[1][r][c] + smem[2][r][c] + smem[3][r][c];
    partials[(static_cast<size_t>(sk) * M + r) * N_down + n0 + c] = sum;
  }
}

// Kernel 2: 2x N-tiling per block (16 columns c0..c0+15), 4 warps = 4 streams s=0..3, double-buffered uint4 __ldcs.
// Grid: H / 16 = 160 blocks (3.33 waves on 48 SMs), 4 warps (128 threads) per block.
template <int K_RANK>
__global__ void __launch_bounds__(128) hyper_up_gate_mean_tc_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ partials,
    const float* __restrict__ s_down,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ s_up,
    const __nv_bfloat16* __restrict__ normed,
    const int M,
    const int H) {
  __shared__ __align__(16) __nv_bfloat16 sd[16 * K_RANK];  // 10 KB

  const int c0 = blockIdx.x * 16;
  const int s = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint8_t* w_row0 = w_up + static_cast<size_t>(s * H + c0 + g) * K_RANK;
  const uint8_t* w_row1 = w_up + static_cast<size_t>(s * H + c0 + 8 + g) * K_RANK;

  // Prefetch first weight chunk before consuming Kernel 1 partials.
  uint4 wv0_cur = __ldcs(reinterpret_cast<const uint4*>(w_row0 + t * 16));
  uint4 wv1_cur = __ldcs(reinterpret_cast<const uint4*>(w_row1 + t * 16));
  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  const int tid = threadIdx.x;
  const float sd_sc = *s_down;
  const int total_elems = M * K_RANK;
  const size_t split_stride = static_cast<size_t>(M) * K_RANK;
  for (int i = tid; i < total_elems; i += 128) {
    float v = 0.0f;
#pragma unroll
    for (int sk = 0; sk < kSplitK; ++sk) v += partials[sk * split_stride + i];
    v *= sd_sc;
    sd[i] = __float2bfloat16(v / (1.0f + __expf(-v)));
  }
  __syncthreads();

  const bool ok0 = g < M;
  const bool ok1 = (g + 8) < M;
  const __nv_bfloat16* a_r0 = sd + static_cast<size_t>(ok0 ? g : 0) * K_RANK;
  const __nv_bfloat16* a_r1 = sd + static_cast<size_t>(ok1 ? (g + 8) : 0) * K_RANK;

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int k = 0; k < K_RANK; k += 64) {
    uint4 wv0_nxt, wv1_nxt;
    if (k + 64 < K_RANK) {
      wv0_nxt = __ldcs(reinterpret_cast<const uint4*>(w_row0 + k + 64 + t * 16));
      wv1_nxt = __ldcs(reinterpret_cast<const uint4*>(w_row1 + k + 64 + t * 16));
    }
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int ks = k + step * 16;
      uint32_t a[4];
      a[0] = ok0 ? *reinterpret_cast<const uint32_t*>(a_r0 + ks + 2 * t) : 0u;
      a[1] = ok1 ? *reinterpret_cast<const uint32_t*>(a_r1 + ks + 2 * t) : 0u;
      a[2] = ok0 ? *reinterpret_cast<const uint32_t*>(a_r0 + ks + 8 + 2 * t) : 0u;
      a[3] = ok1 ? *reinterpret_cast<const uint32_t*>(a_r1 + ks + 8 + 2 * t) : 0u;

      uint32_t b0, b1;
      unpack_b_step(wv0_cur, g, t, step, b0, b1);
      mma_bf16(acc0, a, b0, b1);
      unpack_b_step(wv1_cur, g, t, step, b0, b1);
      mma_bf16(acc1, a, b0, b1);
    }
    wv0_cur = wv0_nxt;
    wv1_cur = wv1_nxt;
  }

  const float su_sc = *s_up;
  __shared__ float smem[4][16][16];  // 4 KB
  const int col0 = 2 * t;
  const int col1 = 2 * t + 1;
  if (ok0) {
    const size_t base0 = static_cast<size_t>(g) * (4 * H) + static_cast<size_t>(s) * H + c0;
    smem[s][g][col0] = (1.0f / (1.0f + __expf(-(acc0[0] * su_sc)))) * __bfloat162float(normed[base0 + col0]);
    smem[s][g][col1] = (1.0f / (1.0f + __expf(-(acc0[1] * su_sc)))) * __bfloat162float(normed[base0 + col1]);
    smem[s][g][8 + col0] = (1.0f / (1.0f + __expf(-(acc1[0] * su_sc)))) * __bfloat162float(normed[base0 + 8 + col0]);
    smem[s][g][8 + col1] = (1.0f / (1.0f + __expf(-(acc1[1] * su_sc)))) * __bfloat162float(normed[base0 + 8 + col1]);
  }
  if (ok1) {
    const size_t base1 = static_cast<size_t>(g + 8) * (4 * H) + static_cast<size_t>(s) * H + c0;
    smem[s][g + 8][col0] = (1.0f / (1.0f + __expf(-(acc0[2] * su_sc)))) * __bfloat162float(normed[base1 + col0]);
    smem[s][g + 8][col1] = (1.0f / (1.0f + __expf(-(acc0[3] * su_sc)))) * __bfloat162float(normed[base1 + col1]);
    smem[s][g + 8][8 + col0] = (1.0f / (1.0f + __expf(-(acc1[2] * su_sc)))) * __bfloat162float(normed[base1 + 8 + col0]);
    smem[s][g + 8][8 + col1] = (1.0f / (1.0f + __expf(-(acc1[3] * su_sc)))) * __bfloat162float(normed[base1 + 8 + col1]);
  }
  __syncthreads();

  for (int idx = tid; idx < M * 16; idx += 128) {
    const int r = idx >> 4;
    const int c = idx & 15;
    const float avg = 0.25f * (smem[0][r][c] + smem[1][r][c] + smem[2][r][c] + smem[3][r][c]);
    out[static_cast<size_t>(r) * H + c0 + c] = __float2bfloat16(avg);
  }
}

}  // namespace

torch::Tensor hyper_mix_tc(
    torch::Tensor normed,
    torch::Tensor w_down,
    torch::Tensor s_down,
    torch::Tensor w_up,
    torch::Tensor s_up,
    int64_t hidden) {
  const int M = static_cast<int>(normed.size(0));
  const int K = static_cast<int>(normed.size(1));
  const int N_down = static_cast<int>(w_down.size(0));
  const int H = static_cast<int>(hidden);
  TORCH_CHECK(M >= 1 && M <= 16, "hyper_mix_tc supports M in 1..16");
  TORCH_CHECK((N_down == 256 || N_down == 320) && K == 4 * H && (K % (kSplitK * 256) == 0) && (H % 16 == 0), "unexpected hyper_mix_tc shape");

  auto stream = c10::cuda::getCurrentCUDAStream();
  auto partials = torch::empty({kSplitK, M, N_down}, normed.options().dtype(at::kFloat));
  auto out = torch::empty({M, H}, normed.options().dtype(at::kBFloat16));

  dim3 grid_down(N_down / 16, kSplitK);
  hyper_down_tc_kernel<<<grid_down, 128, 0, stream>>>(
      partials.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
      static_cast<const uint8_t*>(w_down.data_ptr()),
      M, N_down, K);

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(H / 16);
  cfg.blockDim = dim3(128);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (N_down == 256) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_tc_kernel<256>,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        partials.data_ptr<float>(),
        s_down.data_ptr<float>(),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        s_up.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
        M, H));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hyper_up_gate_mean_tc_kernel<320>,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        partials.data_ptr<float>(),
        s_down.data_ptr<float>(),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        s_up.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
        M, H));
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hyper_mix_tc", &hyper_mix_tc, "SM121 Tensor-Core v3 (2x N-tile + double-buffered uint4 + stream ordered + m16n8k16)");
}
