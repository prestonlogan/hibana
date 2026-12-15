// Small-M per-tensor-scale FP8 GEMV for SM120/SM121 decode.
//
// Derived from SGLang's csrc/gemm/sm120_fp8_gemv.cuh (Apache-2.0, Copyright
// 2025-2026 SGLang Team), extended from M=1 to M<=4 activation rows so batched
// decode streams the weights once for the whole batch.
//
//   y[m, n] = (sum_k x[m, k] * w[n, k]) * alpha
//
// One warp computes kRows consecutive weight rows. The M activation rows are
// staged in shared memory; weights stream once with evict-first 16-byte loads;
// the reduction is a register + warp-shuffle tree.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>

namespace {

constexpr uint32_t kVec = 16;  // fp8 values per 16-byte load
constexpr uint32_t kMaxM = 4;
constexpr uint32_t kMaxK = 8192;  // kMaxM * kMaxK bytes of static shared memory

__device__ __forceinline__ float dot16(const float4 wv, const float4 xv) {
  const __nv_fp8x2_e4m3* w2 = reinterpret_cast<const __nv_fp8x2_e4m3*>(&wv);
  const __nv_fp8x2_e4m3* x2 = reinterpret_cast<const __nv_fp8x2_e4m3*>(&xv);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 w01 = static_cast<float2>(w2[i]);
    const float2 x01 = static_cast<float2>(x2[i]);
    acc = fmaf(w01.x, x01.x, acc);
    acc = fmaf(w01.y, x01.y, acc);
  }
  return acc;
}

// Per-tensor dynamic E4M3 quantization of BF16 activations with the arithmetic of
// kernels/flashnext_fused.py:quant_fp8_small (and draft_fp8.quant_dynamic): scale = max(amax * (1/448), 1e-12),
// q = clamp(x / scale, +-448) divided with round-to-nearest. Every block quantizes the whole (small) activation
// into its shared memory, so the GEMV needs no quantization launch of its own; the quantized values and the
// accumulation are the unfused pair's, bit for bit.
template <uint32_t kNumWarps>
__device__ __forceinline__ float block_amax(const __nv_bfloat16* __restrict__ x, uint32_t n) {
  __shared__ float red[kNumWarps];
  float m = 0.0f;
  for (uint32_t i = threadIdx.x * 8; i < n; i += kNumWarps * 32 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(x + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (uint32_t off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off));
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
  __syncthreads();
  m = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kNumWarps; ++i) m = fmaxf(m, red[i]);
  return m;
}

__device__ __forceinline__ uint8_t quant_e4m3(float x, float scale) {
  const float q = fminf(fmaxf(__fdiv_rn(x, scale), -448.0f), 448.0f);
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void grid_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

// One small block quantizes one activation row into the reusable scratch. The arithmetic is the stock
// rowwise kernel's exactly: fp32 max of absolute BF16 values, scale = max(peak / 448, 1e-12), then
// round-to-nearest division by that scale.
__global__ void __launch_bounds__(512) quant_rowwise_1blk_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ xq,
    float* __restrict__ xs,
    const uint32_t K,
    const uint32_t xq_stride) {
  grid_launch();
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const __nv_bfloat16* row = x + static_cast<size_t>(m) * K;
  __shared__ float red[16];
  float peak = 0.0f;
  for (uint32_t i = tid * 8; i < K; i += 512 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(row + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      peak = fmaxf(peak, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (uint32_t off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, off));
  if ((tid & 31) == 0) red[tid >> 5] = peak;
  __syncthreads();
  if (tid == 0) {
    peak = red[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) peak = fmaxf(peak, red[i]);
    xs[m] = fmaxf(peak * (1.0f / 448.0f), 1e-12f);
  }
  __syncthreads();
  const float scale = xs[m];
  uint8_t* dst = xq + static_cast<size_t>(m) * xq_stride;
  for (uint32_t i = tid * 8; i < K; i += 512 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(row + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint2 packed;
    uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      pb[2 * j] = quant_e4m3(f.x, scale);
      pb[2 * j + 1] = quant_e4m3(f.y, scale);
    }
    *reinterpret_cast<uint2*>(dst + i) = packed;
  }
}

__device__ __forceinline__ void decode16_fp8(const float4 v, float (&f)[16]) {
  const __nv_fp8x2_storage_t* pairs = reinterpret_cast<const __nv_fp8x2_storage_t*>(&v);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 h = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pairs[i], __NV_E4M3)));
    f[2 * i] = h.x;
    f[2 * i + 1] = h.y;
  }
}

// Rowwise small-M GEMV with split K warps. Weight bytes are prefetched before the dependency wait,
// then the quantized activations are read from the scratch written by quant_rowwise_1blk_kernel.
template <uint32_t M, uint32_t kChunks, uint32_t kPerBlock>
__global__ void __launch_bounds__(1024) fp8_gemv_rowwise_fast_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ xq,
    const float* __restrict__ xs,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scale,
    const uint32_t N,
    const uint32_t K,
    const uint32_t xq_stride) {
  constexpr uint32_t kSplitCap = (kMaxK + kChunks * 512 - 1) / (kChunks * 512);
  grid_launch();
  const uint32_t split = blockDim.x / (32 * kPerBlock);
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t part = warp % split;
  const uint32_t row = blockIdx.x * kPerBlock + warp / split;
  const uint32_t c0 = part * kChunks * 32 * kVec + lane * kVec;
  const uint32_t wr_row = row < N ? row : N - 1;
  const uint8_t* wr = w + static_cast<size_t>(wr_row) * K + c0;
  float4 wv[kChunks];
#pragma unroll
  for (uint32_t i = 0; i < kChunks; ++i) {
    wv[i] = c0 + i * 32 * kVec < K ? __ldcs(reinterpret_cast<const float4*>(wr + i * 512)) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  grid_wait();

  float acc[M];
#pragma unroll
  for (uint32_t m = 0; m < M; ++m) acc[m] = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kChunks; ++i) {
    const uint32_t kk = c0 + i * 32 * kVec;
    if (kk < K) {
      float wf[16];
      decode16_fp8(wv[i], wf);
#pragma unroll
      for (uint32_t m = 0; m < M; ++m) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(xq + static_cast<size_t>(m) * xq_stride + kk));
        const __nv_fp8x2_storage_t* xp = reinterpret_cast<const __nv_fp8x2_storage_t*>(&xv);
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 xf = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(xp[j], __NV_E4M3)));
          dot = fmaf(wf[2 * j], xf.x, dot);
          dot = fmaf(wf[2 * j + 1], xf.y, dot);
        }
        acc[m] += dot;
      }
    }
  }

  __shared__ float partial[kSplitCap * kPerBlock][M];
#pragma unroll
  for (uint32_t m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (uint32_t off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    if (lane == 0) partial[warp][m] = v;
  }
  __syncthreads();
  if (part == 0 && lane < M && row < N) {
    float v = 0.0f;
    for (uint32_t p = 0; p < split; ++p) v += partial[warp + p][lane];
    out[static_cast<size_t>(lane) * N + row] = __float2bfloat16(v * xs[lane] * w_scale[row]);
  }
}

template <uint32_t M, uint32_t kChunks, uint32_t kPerBlock>
void launch_rowwise_fast(torch::Tensor out, torch::Tensor xq, torch::Tensor xs, torch::Tensor w, torch::Tensor w_scale,
                         uint32_t N, uint32_t K, uint32_t xq_stride) {
  const uint32_t split = (K + kChunks * 512 - 1) / (kChunks * 512);
  TORCH_CHECK(split <= (kMaxK + kChunks * 512 - 1) / (kChunks * 512), "split too large");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((N + kPerBlock - 1) / kPerBlock);
  cfg.blockDim = dim3(split * kPerBlock * 32);
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fp8_gemv_rowwise_fast_kernel<M, kChunks, kPerBlock>,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const uint8_t*>(xq.data_ptr()),
      xs.data_ptr<float>(),
      static_cast<const uint8_t*>(w.data_ptr()),
      w_scale.data_ptr<float>(), N, K, xq_stride));
}

template <uint32_t M>
void dispatch_fast_m(torch::Tensor out, torch::Tensor xq, torch::Tensor xs, torch::Tensor w, torch::Tensor w_scale,
                     uint32_t N, uint32_t K, uint32_t chunks, uint32_t per_block) {
  if (chunks == 2) {
    if (per_block == 1) launch_rowwise_fast<M, 2, 1>(out, xq, xs, w, w_scale, N, K, kMaxK);
    else launch_rowwise_fast<M, 2, 2>(out, xq, xs, w, w_scale, N, K, kMaxK);
  } else if (chunks == 3) {
    if (per_block == 1) launch_rowwise_fast<M, 3, 1>(out, xq, xs, w, w_scale, N, K, kMaxK);
    else launch_rowwise_fast<M, 3, 2>(out, xq, xs, w, w_scale, N, K, kMaxK);
  } else if (chunks == 4) {
    if (per_block == 1) launch_rowwise_fast<M, 4, 1>(out, xq, xs, w, w_scale, N, K, kMaxK);
    else launch_rowwise_fast<M, 4, 2>(out, xq, xs, w, w_scale, N, K, kMaxK);
  } else {
    if (per_block == 1) launch_rowwise_fast<M, 8, 1>(out, xq, xs, w, w_scale, N, K, kMaxK);
    else launch_rowwise_fast<M, 8, 2>(out, xq, xs, w, w_scale, N, K, kMaxK);
  }
}

template <uint32_t kRows, uint32_t kNumWarps, uint32_t M, bool kQuant>
__global__ void __launch_bounds__(kNumWarps * 32) fp8_gemv_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ alpha,
    const uint32_t N,
    const uint32_t K,
    float* __restrict__ scale_out) {
  __shared__ __align__(16) uint8_t sx[kMaxM * kMaxK];
  __shared__ float s_alpha;

  const uint32_t tid = threadIdx.x;
  if constexpr (kQuant) {
    // x is BF16 [M, K] and alpha the weight's scale.
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x);
    const float scale = fmaxf(block_amax<kNumWarps>(xb, M * K) * (1.0f / 448.0f), 1e-12f);
    for (uint32_t i = tid * 8; i < M * K; i += kNumWarps * 32 * 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(xb + i);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
      uint2 packed;
      uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        pb[2 * j] = quant_e4m3(f.x, scale);
        pb[2 * j + 1] = quant_e4m3(f.y, scale);
      }
      *reinterpret_cast<uint2*>(sx + i) = packed;
    }
    if (tid == 0) {
      s_alpha = scale * *alpha;
      if (blockIdx.x == 0 && scale_out != nullptr) scale_out[0] = scale;
    }
  } else {
    for (uint32_t i = tid * kVec; i < M * K; i += kNumWarps * 32 * kVec) {
      *reinterpret_cast<float4*>(sx + i) = *reinterpret_cast<const float4*>(x + i);
    }
  }
  __syncthreads();

  const uint32_t warp = tid / 32;
  const uint32_t lane = tid % 32;
  const uint32_t r0 = (blockIdx.x * kNumWarps + warp) * kRows;
  if (r0 >= N) return;

  float acc[kRows][M];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) acc[r][m] = 0.0f;
  }

  for (uint32_t k = lane * kVec; k < K; k += 32 * kVec) {
    float4 xv[M];
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) {
      xv[m] = *reinterpret_cast<const float4*>(sx + m * K + k);
    }
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      if (r0 + r < N) {
        const float4 wv = __ldcs(reinterpret_cast<const float4*>(w + static_cast<size_t>(r0 + r) * K + k));
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) acc[r][m] += dot16(wv, xv[m]);
      }
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) {
#pragma unroll
      for (uint32_t off = 16; off > 0; off >>= 1) {
        acc[r][m] += __shfl_down_sync(0xffffffff, acc[r][m], off);
      }
    }
  }
  if (lane == 0) {
    const float a = kQuant ? s_alpha : *alpha;
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      if (r0 + r < N) {
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) {
          out[static_cast<size_t>(m) * N + r0 + r] = __float2bfloat16(acc[r][m] * a);
        }
      }
    }
  }
}

template <uint32_t kRows, uint32_t kNumWarps, uint32_t M>
__global__ void __launch_bounds__(kNumWarps * 32) fp8_gemv_rowwise_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scale,
    const uint32_t N,
    const uint32_t K) {
  __shared__ __align__(16) uint8_t sx[kMaxM * kMaxK];
  __shared__ float s_xscale[kMaxM];
  __shared__ unsigned s_peak[kMaxM];

  const uint32_t tid = threadIdx.x;
  const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x);
  if (tid < kMaxM) s_peak[tid] = 0u;
  __syncthreads();
  const uint32_t warp0 = tid / 32;
  const uint32_t lane0 = tid % 32;
  const uint32_t qrow = warp0 % M;
  const uint32_t row_warp = warp0 / M;
  const uint32_t row_warps = (kNumWarps - 1 - qrow) / M + 1;
  float peak = 0.0f;
  for (uint32_t i = qrow * K + (row_warp * 32 + lane0) * 8; i < (qrow + 1) * K; i += row_warps * 32 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(xb + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      peak = fmaxf(peak, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (uint32_t off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, off));
  if (lane0 == 0) atomicMax(s_peak + qrow, __float_as_uint(peak));
  __syncthreads();
  if (tid < M) {
    s_xscale[tid] = fmaxf(__uint_as_float(s_peak[tid]) * (1.0f / 448.0f), 1e-12f);
  }
  __syncthreads();
  const float scale = s_xscale[qrow];
  for (uint32_t i = qrow * K + (row_warp * 32 + lane0) * 8; i < (qrow + 1) * K; i += row_warps * 32 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(xb + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint2 packed;
    uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      pb[2 * j] = quant_e4m3(f.x, scale);
      pb[2 * j + 1] = quant_e4m3(f.y, scale);
    }
    *reinterpret_cast<uint2*>(sx + i) = packed;
  }
  __syncthreads();

  const uint32_t warp = tid / 32;
  const uint32_t lane = tid % 32;
  const uint32_t r0 = (blockIdx.x * kNumWarps + warp) * kRows;
  if (r0 >= N) return;

  float acc[kRows][M];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) acc[r][m] = 0.0f;
  }

  for (uint32_t k = lane * kVec; k < K; k += 32 * kVec) {
    float4 xv[M];
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) {
      xv[m] = *reinterpret_cast<const float4*>(sx + m * K + k);
    }
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      if (r0 + r < N) {
        const float4 wv = __ldcs(reinterpret_cast<const float4*>(w + static_cast<size_t>(r0 + r) * K + k));
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) acc[r][m] += dot16(wv, xv[m]);
      }
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) {
#pragma unroll
      for (uint32_t off = 16; off > 0; off >>= 1) {
        acc[r][m] += __shfl_down_sync(0xffffffff, acc[r][m], off);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      if (r0 + r < N) {
        const float ws = w_scale[r0 + r];
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) {
          out[static_cast<size_t>(m) * N + r0 + r] = __float2bfloat16(acc[r][m] * s_xscale[m] * ws);
        }
      }
    }
  }
}

template <uint32_t kRows, uint32_t kNumWarps, uint32_t M>
void launch_rowwise(torch::Tensor out, torch::Tensor x, torch::Tensor w, torch::Tensor w_scale, uint32_t N, uint32_t K) {
  constexpr uint32_t rows_per_block = kRows * kNumWarps;
  const uint32_t blocks = (N + rows_per_block - 1) / rows_per_block;
  fp8_gemv_rowwise_kernel<kRows, kNumWarps, M><<<blocks, kNumWarps * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const uint8_t*>(x.data_ptr()),
      static_cast<const uint8_t*>(w.data_ptr()),
      static_cast<const float*>(w_scale.data_ptr()),
      N, K);
}

template <uint32_t kRows, uint32_t kNumWarps, uint32_t M, bool kQuant>
void launch(torch::Tensor out, torch::Tensor x, torch::Tensor w, torch::Tensor alpha, uint32_t N, uint32_t K, float* scale_out) {
  constexpr uint32_t rows_per_block = kRows * kNumWarps;
  const uint32_t blocks = (N + rows_per_block - 1) / rows_per_block;
  fp8_gemv_kernel<kRows, kNumWarps, M, kQuant><<<blocks, kNumWarps * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const uint8_t*>(x.data_ptr()),
      static_cast<const uint8_t*>(w.data_ptr()),
      static_cast<const float*>(alpha.data_ptr()),
      N, K, scale_out);
}

}  // namespace

torch::Tensor fp8_gemv_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor alpha) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && alpha.is_cuda());
  TORCH_CHECK(x.dtype() == at::kFloat8_e4m3fn && w.dtype() == at::kFloat8_e4m3fn);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && alpha.dtype() == at::kFloat);
  const uint32_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= kMaxM, "M must be 1..4");
  TORCH_CHECK(K % (32 * kVec) == 0 && K <= kMaxK, "K must be a multiple of 512 and <= 8192");
  TORCH_CHECK(w.size(1) == K);
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  const bool wide = N >= 8192;
#define DISPATCH_M(MM)                                                     \
  if (M == MM) {                                                           \
    if (wide) launch<2, 8, MM, false>(out, x, w, alpha, N, K, nullptr);    \
    else launch<1, 8, MM, false>(out, x, w, alpha, N, K, nullptr);         \
  }
  DISPATCH_M(1) DISPATCH_M(2) DISPATCH_M(3) DISPATCH_M(4)
#undef DISPATCH_M
  return out;
}

// x: BF16 [M<=4, K], quantized per tensor inside the kernel; wscale: the weight's [1] FP32 scale. `scale_out`
// ([1] FP32, optional) receives the activation scale.
torch::Tensor fp8_gemv_quant(torch::Tensor x, torch::Tensor w, torch::Tensor wscale, c10::optional<torch::Tensor> scale_out) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && wscale.is_cuda());
  TORCH_CHECK(x.dtype() == at::kBFloat16 && w.dtype() == at::kFloat8_e4m3fn && wscale.dtype() == at::kFloat);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && wscale.numel() == 1);
  const uint32_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= kMaxM, "M must be 1..4");
  TORCH_CHECK(K % (32 * kVec) == 0 && K <= kMaxK, "K must be a multiple of 512 and <= 8192");
  TORCH_CHECK(w.size(1) == K);
  float* sp = nullptr;
  if (scale_out.has_value()) {
    TORCH_CHECK(scale_out->is_cuda() && scale_out->dtype() == at::kFloat && scale_out->numel() >= 1);
    sp = scale_out->data_ptr<float>();
  }
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  const bool wide = N >= 8192;
#define DISPATCH_M(MM)                                                     \
  if (M == MM) {                                                           \
    if (wide) launch<2, 8, MM, true>(out, x, w, wscale, N, K, sp);         \
    else launch<1, 8, MM, true>(out, x, w, wscale, N, K, sp);              \
  }
  DISPATCH_M(1) DISPATCH_M(2) DISPATCH_M(3) DISPATCH_M(4)
#undef DISPATCH_M
  return out;
}

// x: BF16 [M<=4, K], quantized independently per activation row; wscale: one FP32 scale a weight row [N].
torch::Tensor fp8_gemv_quant_rowwise(torch::Tensor x, torch::Tensor w, torch::Tensor wscale) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && wscale.is_cuda());
  TORCH_CHECK(x.dtype() == at::kBFloat16 && w.dtype() == at::kFloat8_e4m3fn && wscale.dtype() == at::kFloat);
  const uint32_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && wscale.numel() == N);
  TORCH_CHECK(M >= 1 && M <= kMaxM, "M must be 1..4");
  TORCH_CHECK(K % (32 * kVec) == 0 && K <= kMaxK, "K must be a multiple of 512 and <= 8192");
  TORCH_CHECK(w.size(1) == K);
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  const bool wide = N >= 8192;
#define DISPATCH_M(MM)                                                     \
  if (M == MM) {                                                           \
    if (wide) launch_rowwise<2, 8, MM>(out, x, w, wscale, N, K);           \
    else launch_rowwise<1, 8, MM>(out, x, w, wscale, N, K);                \
  }
  DISPATCH_M(1) DISPATCH_M(2) DISPATCH_M(3) DISPATCH_M(4)
#undef DISPATCH_M
  return out;
}

// BF16 [M, K] activations are quantized into caller supplied scratch, then the split-K rowwise GEMV reads it.
torch::Tensor fp8_gemv_quant_rowwise_fast(torch::Tensor x, torch::Tensor w, torch::Tensor wscale,
                                          torch::Tensor xq, torch::Tensor xs, int64_t chunks, int64_t per_block) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && wscale.is_cuda() && xq.is_cuda() && xs.is_cuda());
  TORCH_CHECK(x.dtype() == at::kBFloat16 && w.dtype() == at::kFloat8_e4m3fn && wscale.dtype() == at::kFloat);
  TORCH_CHECK(xq.dtype() == at::kByte && xs.dtype() == at::kFloat);
  const uint32_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && xq.is_contiguous() && xs.is_contiguous());
  TORCH_CHECK(wscale.numel() == N);
  TORCH_CHECK(M >= 1 && M <= kMaxM, "M must be 1..4");
  TORCH_CHECK(K % (32 * kVec) == 0 && K <= kMaxK, "K must be a multiple of 512 and <= 8192");
  TORCH_CHECK(w.size(1) == K);
  TORCH_CHECK(xq.numel() >= static_cast<size_t>(kMaxM) * kMaxK && xs.numel() >= kMaxM, "fast GEMV scratch too small");
  TORCH_CHECK(chunks == 2 || chunks == 3 || chunks == 4 || chunks == 8, "chunks must be 2, 3, 4, or 8");
  TORCH_CHECK(per_block == 1 || per_block == 2, "per_block must be 1 or 2");
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  quant_rowwise_1blk_kernel<<<M, 512, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<uint8_t*>(xq.data_ptr()), xs.data_ptr<float>(), K, kMaxK);
#define DISPATCH_FAST(MM) \
  if (M == MM) dispatch_fast_m<MM>(out, xq, xs, w, wscale.reshape(-1).contiguous(), N, K, chunks, per_block);
  DISPATCH_FAST(1) DISPATCH_FAST(2) DISPATCH_FAST(3) DISPATCH_FAST(4)
#undef DISPATCH_FAST
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp8_gemv", &fp8_gemv_cuda, "small-M FP8 GEMV (SM120/121)");
  m.def("fp8_gemv_quant", &fp8_gemv_quant, "small-M FP8 GEMV of BF16 activations quantized per tensor in the kernel",
        pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("wscale"), pybind11::arg("scale_out") = pybind11::none());
  m.def("fp8_gemv_quant_rowwise", &fp8_gemv_quant_rowwise, "small-M rowwise FP8 GEMV of BF16 activations");
  m.def("fp8_gemv_quant_rowwise_fast", &fp8_gemv_quant_rowwise_fast, "fast small-M rowwise FP8 GEMV");
}
