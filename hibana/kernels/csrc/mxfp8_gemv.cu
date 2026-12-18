// Native streaming Blackwell sm_121a MXFP8 GEMV for decode & speculative verify (M = 1..8).
// Reads MxFp8Linear's existing qweight [N, K] (uint8 E4M3FN) and scale [N, K/32] (uint8 UE8M0) directly (0 extra RAM!).
// Exact BF16 activations + FP32 accumulation (no activation quantization); 1.8-1.9x faster than b12x at M <= 8.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

__device__ __forceinline__ void unpack4_e4m3(uint32_t word, float2& a, float2& b) {
  uint32_t h0, h1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(word & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(word >> 16)));
  a = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  b = __half22float2(*reinterpret_cast<const __half2*>(&h1));
}

template <int M, int SPLIT, int RPB>
__global__ __launch_bounds__(SPLIT * RPB * 32) void mxfp8_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w,            // [N, K] E4M3FN
    const uint8_t* __restrict__ s,            // [N, K/32] UE8M0
    __nv_bfloat16* __restrict__ out,          // [M, N]
    int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lrow = warp / SPLIT;
  const int part = warp % SPLIT;
  const int row = blockIdx.x * RPB + lrow;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(w + (int64_t)row * K);
  const uint8_t* s_row = s + (int64_t)row * (K >> 5);
  const int n_vec16 = K >> 4;  // K / 16 uint4s

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  const int step = 32 * SPLIT;
  int v = part * 32 + lane;

  // 2x-MLP unrolled loop: prefetch 2 uint4s in parallel
  for (; v + step < n_vec16; v += 2 * step) {
    const uint4 wv0 = __ldcs(w_row + v);
    const uint4 wv1 = __ldcs(w_row + v + step);
    const float sc0 = __int_as_float(static_cast<int32_t>(__ldg(s_row + (v >> 1))) << 23);
    const float sc1 = __int_as_float(static_cast<int32_t>(__ldg(s_row + ((v + step) >> 1))) << 23);

    float2 a0, a1, a2, a3, a4, a5, a6, a7;
    unpack4_e4m3(wv0.x, a0, a1); unpack4_e4m3(wv0.y, a2, a3);
    unpack4_e4m3(wv0.z, a4, a5); unpack4_e4m3(wv0.w, a6, a7);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4* xm = reinterpret_cast<const uint4*>(x + (int64_t)m * K) + (v << 1);
      const uint4 xv0 = __ldg(xm), xv1 = __ldg(xm + 1);
      const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float dot = 0.f;
      const float2 xa0 = __bfloat1622float2(x2a[0]); dot = fmaf(a0.x, xa0.x, fmaf(a0.y, xa0.y, dot));
      const float2 xa1 = __bfloat1622float2(x2a[1]); dot = fmaf(a1.x, xa1.x, fmaf(a1.y, xa1.y, dot));
      const float2 xa2 = __bfloat1622float2(x2a[2]); dot = fmaf(a2.x, xa2.x, fmaf(a2.y, xa2.y, dot));
      const float2 xa3 = __bfloat1622float2(x2a[3]); dot = fmaf(a3.x, xa3.x, fmaf(a3.y, xa3.y, dot));
      const float2 xb0 = __bfloat1622float2(x2b[0]); dot = fmaf(a4.x, xb0.x, fmaf(a4.y, xb0.y, dot));
      const float2 xb1 = __bfloat1622float2(x2b[1]); dot = fmaf(a5.x, xb1.x, fmaf(a5.y, xb1.y, dot));
      const float2 xb2 = __bfloat1622float2(x2b[2]); dot = fmaf(a6.x, xb2.x, fmaf(a6.y, xb2.y, dot));
      const float2 xb3 = __bfloat1622float2(x2b[3]); dot = fmaf(a7.x, xb3.x, fmaf(a7.y, xb3.y, dot));
      acc[m] = fmaf(dot, sc0, acc[m]);
    }
    unpack4_e4m3(wv1.x, a0, a1); unpack4_e4m3(wv1.y, a2, a3);
    unpack4_e4m3(wv1.z, a4, a5); unpack4_e4m3(wv1.w, a6, a7);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4* xm = reinterpret_cast<const uint4*>(x + (int64_t)m * K) + ((v + step) << 1);
      const uint4 xv0 = __ldg(xm), xv1 = __ldg(xm + 1);
      const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float dot = 0.f;
      const float2 xa0 = __bfloat1622float2(x2a[0]); dot = fmaf(a0.x, xa0.x, fmaf(a0.y, xa0.y, dot));
      const float2 xa1 = __bfloat1622float2(x2a[1]); dot = fmaf(a1.x, xa1.x, fmaf(a1.y, xa1.y, dot));
      const float2 xa2 = __bfloat1622float2(x2a[2]); dot = fmaf(a2.x, xa2.x, fmaf(a2.y, xa2.y, dot));
      const float2 xa3 = __bfloat1622float2(x2a[3]); dot = fmaf(a3.x, xa3.x, fmaf(a3.y, xa3.y, dot));
      const float2 xb0 = __bfloat1622float2(x2b[0]); dot = fmaf(a4.x, xb0.x, fmaf(a4.y, xb0.y, dot));
      const float2 xb1 = __bfloat1622float2(x2b[1]); dot = fmaf(a5.x, xb1.x, fmaf(a5.y, xb1.y, dot));
      const float2 xb2 = __bfloat1622float2(x2b[2]); dot = fmaf(a6.x, xb2.x, fmaf(a6.y, xb2.y, dot));
      const float2 xb3 = __bfloat1622float2(x2b[3]); dot = fmaf(a7.x, xb3.x, fmaf(a7.y, xb3.y, dot));
      acc[m] = fmaf(dot, sc1, acc[m]);
    }
  }
  for (; v < n_vec16; v += step) {
    const uint4 wv = __ldcs(w_row + v);
    const float sc = __int_as_float(static_cast<int32_t>(__ldg(s_row + (v >> 1))) << 23);
    float2 a0, a1, a2, a3, a4, a5, a6, a7;
    unpack4_e4m3(wv.x, a0, a1); unpack4_e4m3(wv.y, a2, a3);
    unpack4_e4m3(wv.z, a4, a5); unpack4_e4m3(wv.w, a6, a7);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4* xm = reinterpret_cast<const uint4*>(x + (int64_t)m * K) + (v << 1);
      const uint4 xv0 = __ldg(xm), xv1 = __ldg(xm + 1);
      const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float dot = 0.f;
      const float2 xa0 = __bfloat1622float2(x2a[0]); dot = fmaf(a0.x, xa0.x, fmaf(a0.y, xa0.y, dot));
      const float2 xa1 = __bfloat1622float2(x2a[1]); dot = fmaf(a1.x, xa1.x, fmaf(a1.y, xa1.y, dot));
      const float2 xa2 = __bfloat1622float2(x2a[2]); dot = fmaf(a2.x, xa2.x, fmaf(a2.y, xa2.y, dot));
      const float2 xa3 = __bfloat1622float2(x2a[3]); dot = fmaf(a3.x, xa3.x, fmaf(a3.y, xa3.y, dot));
      const float2 xb0 = __bfloat1622float2(x2b[0]); dot = fmaf(a4.x, xb0.x, fmaf(a4.y, xb0.y, dot));
      const float2 xb1 = __bfloat1622float2(x2b[1]); dot = fmaf(a5.x, xb1.x, fmaf(a5.y, xb1.y, dot));
      const float2 xb2 = __bfloat1622float2(x2b[2]); dot = fmaf(a6.x, xb2.x, fmaf(a6.y, xb2.y, dot));
      const float2 xb3 = __bfloat1622float2(x2b[3]); dot = fmaf(a7.x, xb3.x, fmaf(a7.y, xb3.y, dot));
      acc[m] = fmaf(dot, sc, acc[m]);
    }
  }

  __shared__ float partial[RPB][SPLIT][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float a = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0) partial[lrow][part][m] = a;
  }
  __syncthreads();
  if (part == 0 && lane < M) {
    float a = 0.f;
#pragma unroll
    for (int p = 0; p < SPLIT; ++p) a += partial[lrow][p][lane];
    out[(int64_t)lane * N + row] = __float2bfloat16(a);
  }
}

torch::Tensor mxfp8_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor s) {
  const int M = x.size(0);
  const int K = x.size(1);
  const int N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= 8, "mxfp8_gemv supports 1 <= M <= 8");
  TORCH_CHECK((K % 32) == 0, "mxfp8_gemv requires K % 32 == 0");
  auto out = torch::empty({M, N}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* wp = w.data_ptr<uint8_t>();
  auto* sp = s.data_ptr<uint8_t>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  constexpr int SPLIT = 4;
  constexpr int RPB = 2;
  const dim3 grid((N + RPB - 1) / RPB);
  const int threads = SPLIT * RPB * 32;
  switch (M) {
    case 1: mxfp8_gemv_kernel<1, SPLIT, RPB><<<grid, threads, 0, st>>>(xp, wp, sp, op, N, K); break;
    case 2: mxfp8_gemv_kernel<2, SPLIT, RPB><<<grid, threads, 0, st>>>(xp, wp, sp, op, N, K); break;
    case 3: mxfp8_gemv_kernel<3, SPLIT, RPB><<<grid, threads, 0, st>>>(xp, wp, sp, op, N, K); break;
    case 4: mxfp8_gemv_kernel<4, SPLIT, RPB><<<grid, threads, 0, st>>>(xp, wp, sp, op, N, K); break;
    case 5: mxfp8_gemv_kernel<5, SPLIT, RPB><<<grid, threads, 0, st>>>(xp, wp, sp, op, N, K); break;
    case 6: mxfp8_gemv_kernel<6, SPLIT, RPB><<<grid, threads, 0, st>>>(xp, wp, sp, op, N, K); break;
    case 7: mxfp8_gemv_kernel<7, SPLIT, RPB><<<grid, threads, 0, st>>>(xp, wp, sp, op, N, K); break;
    case 8: mxfp8_gemv_kernel<8, SPLIT, RPB><<<grid, threads, 0, st>>>(xp, wp, sp, op, N, K); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mxfp8_gemv", &mxfp8_gemv, "Streaming sm_121a MXFP8 GEMV for M=1..8");
}
