// Native streaming Blackwell sm_121a MXFP8 GEMV + fused clamped_relu2 + sparse column-major MXFP8 GEMV (M = 1..8).
// Zero extra RAM: dense path reads qweight [N, K] & scale [N, K/32]; sparse path replaces them in-place with
// column-major w_col [K, N] & s_col [K/32, N] (b12x prefill uses self.packed, never qweight/scale).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

struct Fp8x4 { float2 w0, w1; };

__device__ __forceinline__ Fp8x4 unpack4_e4m3_s(uint32_t w32) {
  uint32_t h0, h1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(w32 & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(w32 >> 16)));
  Fp8x4 u;
  u.w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  u.w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  return u;
}

__device__ __forceinline__ void unpack4_e4m3(uint32_t word, float2& a, float2& b) {
  uint32_t h0, h1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(word & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(word >> 16)));
  a = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  b = __half22float2(*reinterpret_cast<const __half2*>(&h1));
}

// ---- Trial 189: packed-6-bit (MXFP6 E2M3) decode GEMV helpers ----
// Code layout: [sign<<5 | exp<<3 | mant], exp 0..3 (bias 1), value = (1+mant/8)*2^(exp-1),
// subnormal exp==0: mant/8. Per-32-group scale is a biased pow2 exponent byte (127-based).
__device__ __forceinline__ float e2m3_to_float(uint32_t c) {
  const uint32_t sign = c & 32u;
  const uint32_t e = (c >> 3) & 3u;
  const uint32_t m = c & 7u;
  const uint32_t bits = ((e + 126u) << 23) | (m << 20);
  float f = __int_as_float(static_cast<int32_t>(bits));
  f = (e == 0) ? (static_cast<float>(m) * 0.125f) : f;
  return sign ? -f : f;
}

__device__ __forceinline__ uint32_t load24_le(const uint8_t* p) {
  return static_cast<uint32_t>(__ldg(p)) |
         (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
         (static_cast<uint32_t>(__ldg(p + 2)) << 16);
}

__device__ __forceinline__ void unpack16_e2m3(uint32_t w0, uint32_t w1, uint32_t w2, float (&v)[16]) {
  v[0] = e2m3_to_float(w0 & 63u);
  v[1] = e2m3_to_float((w0 >> 6) & 63u);
  v[2] = e2m3_to_float((w0 >> 12) & 63u);
  v[3] = e2m3_to_float((w0 >> 18) & 63u);
  v[4] = e2m3_to_float((w0 >> 24) & 63u);
  v[5] = e2m3_to_float(((w0 >> 30) | (w1 << 2)) & 63u);
  v[6] = e2m3_to_float((w1 >> 4) & 63u);
  v[7] = e2m3_to_float((w1 >> 10) & 63u);
  v[8] = e2m3_to_float((w1 >> 16) & 63u);
  v[9] = e2m3_to_float((w1 >> 22) & 63u);
  v[10] = e2m3_to_float(((w1 >> 28) | (w2 << 4)) & 63u);
  v[11] = e2m3_to_float((w2 >> 2) & 63u);
  v[12] = e2m3_to_float((w2 >> 8) & 63u);
  v[13] = e2m3_to_float((w2 >> 14) & 63u);
  v[14] = e2m3_to_float((w2 >> 20) & 63u);
  v[15] = e2m3_to_float((w2 >> 26) & 63u);
}

__device__ __forceinline__ __nv_bfloat16 apply_clamped_relu2_bf(float v, float clamp_scale, float inv_clamp) {
  const float v_bf = __bfloat162float(__float2bfloat16(v));
  if (v_bf <= 0.f) return __float2bfloat16(0.f);
  const float clamped_f = clamp_scale * tanhf(v_bf * inv_clamp);
  const float r = __bfloat162float(__float2bfloat16(clamped_f));
  return __float2bfloat16(r * r);
}

template <int M, int SPLIT, int RPB, bool RELU2>
__global__ __launch_bounds__(SPLIT * RPB * 32) void mxfp8_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w,            // [N, K] E4M3FN
    const uint8_t* __restrict__ s,            // [N, K/32] UE8M0
    __nv_bfloat16* __restrict__ out,          // [M, N]
    int N, int K, float clamp_scale, float inv_clamp) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lrow = warp / SPLIT;
  const int part = warp % SPLIT;
  const int row = blockIdx.x * RPB + lrow;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(w + (int64_t)row * K);
  const uint8_t* s_row = s + (int64_t)row * (K >> 5);
  const int n_vec16 = K >> 4;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  const int step = 32 * SPLIT;
  int v = part * 32 + lane;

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
    if constexpr (RELU2) {
      out[(int64_t)lane * N + row] = apply_clamped_relu2_bf(a, clamp_scale, inv_clamp);
    } else {
      out[(int64_t)lane * N + row] = __float2bfloat16(a);
    }
  }
}

// Packed-6 dense GEMV: same warp layout as mxfp8_gemv_kernel; each vec16 chunk is 12 packed bytes.
template <int M, int SPLIT, int RPB, bool RELU2>
__global__ __launch_bounds__(SPLIT * RPB * 32) void mxfp6_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w,            // [N, K*3/4] packed E2M3 codes
    const uint8_t* __restrict__ s,            // [N, K/32] biased pow2 exponents
    __nv_bfloat16* __restrict__ out,          // [M, N]
    int N, int K, float clamp_scale, float inv_clamp) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lrow = warp / SPLIT;
  const int part = warp % SPLIT;
  const int row = blockIdx.x * RPB + lrow;
  if (row >= N) return;

  const int row_bytes = (K >> 2) * 3;
  const uint8_t* w_row = w + (int64_t)row * row_bytes;
  const uint8_t* s_row = s + (int64_t)row * (K >> 5);
  const int n_vec16 = K >> 4;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  const int step = 32 * SPLIT;
  int v = part * 32 + lane;

  auto dot16 = [&](const float (&vals)[16], int vv, float sc) {
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w_row + vv * 12);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4* xm = reinterpret_cast<const uint4*>(x + (int64_t)m * K) + (vv << 1);
      const uint4 xv0 = __ldg(xm), xv1 = __ldg(xm + 1);
      const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&xv0);
      const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&xv1);
      float dot = 0.f;
      const float2 xa0 = __bfloat1622float2(x2a[0]); dot = fmaf(vals[0], xa0.x, fmaf(vals[1], xa0.y, dot));
      const float2 xa1 = __bfloat1622float2(x2a[1]); dot = fmaf(vals[2], xa1.x, fmaf(vals[3], xa1.y, dot));
      const float2 xa2 = __bfloat1622float2(x2a[2]); dot = fmaf(vals[4], xa2.x, fmaf(vals[5], xa2.y, dot));
      const float2 xa3 = __bfloat1622float2(x2a[3]); dot = fmaf(vals[6], xa3.x, fmaf(vals[7], xa3.y, dot));
      const float2 xb0 = __bfloat1622float2(x2b[0]); dot = fmaf(vals[8], xb0.x, fmaf(vals[9], xb0.y, dot));
      const float2 xb1 = __bfloat1622float2(x2b[1]); dot = fmaf(vals[10], xb1.x, fmaf(vals[11], xb1.y, dot));
      const float2 xb2 = __bfloat1622float2(x2b[2]); dot = fmaf(vals[12], xb2.x, fmaf(vals[13], xb2.y, dot));
      const float2 xb3 = __bfloat1622float2(x2b[3]); dot = fmaf(vals[14], xb3.x, fmaf(vals[15], xb3.y, dot));
      acc[m] = fmaf(dot, sc, acc[m]);
    }
    (void)wp;
  };

  for (; v + step < n_vec16; v += 2 * step) {
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_row + v * 12);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_row + (v + step) * 12);
    const float sc0 = __int_as_float(static_cast<int32_t>(__ldg(s_row + (v >> 1))) << 23);
    const float sc1 = __int_as_float(static_cast<int32_t>(__ldg(s_row + ((v + step) >> 1))) << 23);
    float vals[16];
    unpack16_e2m3(__ldcs(p0), __ldcs(p0 + 1), __ldcs(p0 + 2), vals);
    dot16(vals, v, sc0);
    unpack16_e2m3(__ldcs(p1), __ldcs(p1 + 1), __ldcs(p1 + 2), vals);
    dot16(vals, v + step, sc1);
  }
  for (; v < n_vec16; v += step) {
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_row + v * 12);
    const float sc0 = __int_as_float(static_cast<int32_t>(__ldg(s_row + (v >> 1))) << 23);
    float vals[16];
    unpack16_e2m3(__ldcs(p0), __ldcs(p0 + 1), __ldcs(p0 + 2), vals);
    dot16(vals, v, sc0);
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
    if constexpr (RELU2) {
      out[(int64_t)lane * N + row] = apply_clamped_relu2_bf(a, clamp_scale, inv_clamp);
    } else {
      out[(int64_t)lane * N + row] = __float2bfloat16(a);
    }
  }
}

// 4x-MLP inline-ballot sparse column-major MXFP8 GEMV (for Shared w2 & Dense w2 after clamped_relu2!)
template <int M, int SPLIT_K>
__global__ __launch_bounds__(32) void mxfp8_sparse_col_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w_col,        // [K, N] E4M3FN
    const uint8_t* __restrict__ s_col,        // [K/32, N] UE8M0
    float* __restrict__ split_buf,            // [SPLIT_K, M, N]
    int K, int N) {
  const int chunk = blockIdx.x;
  const int sk = blockIdx.y;
  const int lane = threadIdx.x;
  const int out_base = chunk * 128 + lane * 4;
  if (out_base >= N) return;

  const int n_grp = K >> 5;
  const int g_per = n_grp / SPLIT_K;
  const int g0 = sk * g_per;
  const int g1 = g0 + g_per;

  const uint8_t* w_base = w_col + out_base;
  const uint8_t* s_base = s_col + out_base;

  float a[M][4];
#pragma unroll
  for (int m = 0; m < M; ++m) a[m][0] = a[m][1] = a[m][2] = a[m][3] = 0.f;

  for (int grp = g0; grp < g1; ++grp) {
    const int kbase = grp << 5;
    __nv_bfloat16 xv_lane[M];
    uint16_t any = 0;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      xv_lane[m] = __ldg(x + (int64_t)m * K + kbase + lane);
      any |= __bfloat16_as_ushort(xv_lane[m]);
    }
    uint32_t mask = __ballot_sync(0xffffffffu, (any & 0x7FFFu) != 0u);
    if (!mask) continue;

    float t[M][4];
#pragma unroll
    for (int m = 0; m < M; ++m) t[m][0] = t[m][1] = t[m][2] = t[m][3] = 0.f;

    auto fma4 = [&](int b, uint32_t w32) {
      const Fp8x4 uw = unpack4_e4m3_s(w32);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float v = __bfloat162float(__shfl_sync(0xffffffffu, xv_lane[m], b));
        t[m][0] = fmaf(v, uw.w0.x, t[m][0]); t[m][1] = fmaf(v, uw.w0.y, t[m][1]);
        t[m][2] = fmaf(v, uw.w1.x, t[m][2]); t[m][3] = fmaf(v, uw.w1.y, t[m][3]);
      }
    };

    while (mask) {
      const int b0 = __ffs(mask) - 1; mask &= mask - 1;
      const uint32_t w0 = __ldcs(reinterpret_cast<const uint32_t*>(w_base + (int64_t)(kbase + b0) * N));
      if (!mask) { fma4(b0, w0); break; }
      const int b1 = __ffs(mask) - 1; mask &= mask - 1;
      const uint32_t w1 = __ldcs(reinterpret_cast<const uint32_t*>(w_base + (int64_t)(kbase + b1) * N));
      if (!mask) { fma4(b0, w0); fma4(b1, w1); break; }
      const int b2 = __ffs(mask) - 1; mask &= mask - 1;
      const uint32_t w2 = __ldcs(reinterpret_cast<const uint32_t*>(w_base + (int64_t)(kbase + b2) * N));
      if (!mask) { fma4(b0, w0); fma4(b1, w1); fma4(b2, w2); break; }
      const int b3 = __ffs(mask) - 1; mask &= mask - 1;
      const uint32_t w3 = __ldcs(reinterpret_cast<const uint32_t*>(w_base + (int64_t)(kbase + b3) * N));
      fma4(b0, w0); fma4(b1, w1); fma4(b2, w2); fma4(b3, w3);
    }
    const uint32_t sb = __ldg(reinterpret_cast<const uint32_t*>(s_base + (int64_t)grp * N));
    const float sf0 = __int_as_float(static_cast<int32_t>(sb & 0xFFu) << 23);
    const float sf1 = __int_as_float(static_cast<int32_t>((sb >> 8) & 0xFFu) << 23);
    const float sf2 = __int_as_float(static_cast<int32_t>((sb >> 16) & 0xFFu) << 23);
    const float sf3 = __int_as_float(static_cast<int32_t>((sb >> 24) & 0xFFu) << 23);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      a[m][0] = fmaf(t[m][0], sf0, a[m][0]);
      a[m][1] = fmaf(t[m][1], sf1, a[m][1]);
      a[m][2] = fmaf(t[m][2], sf2, a[m][2]);
      a[m][3] = fmaf(t[m][3], sf3, a[m][3]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float* dst = split_buf + ((int64_t)sk * M + m) * N + out_base;
    *reinterpret_cast<float4*>(dst) = make_float4(a[m][0], a[m][1], a[m][2], a[m][3]);
  }
}

// Packed-6 sparse-col GEMV: same inline-ballot structure; weights in [K/32, N/4, 128B] blocks
// (per k-group x col-quad: 32 k-values x 4 cols, one aligned uint32 per k, byte offset 4*b).
template <int M, int SPLIT_K>
__global__ __launch_bounds__(32) void mxfp6_sparse_col_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w_p6s,        // [K/32, N/4, 96] packed E2M3 codes
    const uint8_t* __restrict__ s_p6s,        // [K/32, N] biased pow2 exponents
    float* __restrict__ split_buf,            // [SPLIT_K, M, N]
    int K, int N) {
  const int chunk = blockIdx.x;
  const int sk = blockIdx.y;
  const int lane = threadIdx.x;
  const int out_base = chunk * 128 + lane * 4;
  if (out_base >= N) return;

  const int n_grp = K >> 5;
  const int g_per = n_grp / SPLIT_K;
  const int g0 = sk * g_per;
  const int g1 = g0 + g_per;
  const int nq = N >> 2;

  const uint8_t* s_base = s_p6s + out_base;

  float a[M][4];
#pragma unroll
  for (int m = 0; m < M; ++m) a[m][0] = a[m][1] = a[m][2] = a[m][3] = 0.f;

  for (int grp = g0; grp < g1; ++grp) {
    const int kbase = grp << 5;
    __nv_bfloat16 xv_lane[M];
    uint16_t any = 0;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      xv_lane[m] = __ldg(x + (int64_t)m * K + kbase + lane);
      any |= __bfloat16_as_ushort(xv_lane[m]);
    }
    uint32_t mask = __ballot_sync(0xffffffffu, (any & 0x7FFFu) != 0u);
    if (!mask) continue;

    float t[M][4];
#pragma unroll
    for (int m = 0; m < M; ++m) t[m][0] = t[m][1] = t[m][2] = t[m][3] = 0.f;

    const uint8_t* blk = w_p6s + ((int64_t)grp * nq + (chunk * 32 + lane)) * 128;

    auto fma4 = [&](int b, uint32_t w32) {
      const float u0 = e2m3_to_float(w32 & 63u);
      const float u1 = e2m3_to_float((w32 >> 6) & 63u);
      const float u2 = e2m3_to_float((w32 >> 12) & 63u);
      const float u3 = e2m3_to_float((w32 >> 18) & 63u);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float v = __bfloat162float(__shfl_sync(0xffffffffu, xv_lane[m], b));
        t[m][0] = fmaf(v, u0, t[m][0]); t[m][1] = fmaf(v, u1, t[m][1]);
        t[m][2] = fmaf(v, u2, t[m][2]); t[m][3] = fmaf(v, u3, t[m][3]);
      }
    };

    while (mask) {
      const int b0 = __ffs(mask) - 1; mask &= mask - 1;
      const uint32_t w0 = __ldg(reinterpret_cast<const uint32_t*>(blk + b0 * 4));
      if (!mask) { fma4(b0, w0); break; }
      const int b1 = __ffs(mask) - 1; mask &= mask - 1;
      const uint32_t w1 = __ldg(reinterpret_cast<const uint32_t*>(blk + b1 * 4));
      if (!mask) { fma4(b0, w0); fma4(b1, w1); break; }
      const int b2 = __ffs(mask) - 1; mask &= mask - 1;
      const uint32_t w2 = __ldg(reinterpret_cast<const uint32_t*>(blk + b2 * 4));
      if (!mask) { fma4(b0, w0); fma4(b1, w1); fma4(b2, w2); break; }
      const int b3 = __ffs(mask) - 1; mask &= mask - 1;
      const uint32_t w3 = __ldg(reinterpret_cast<const uint32_t*>(blk + b3 * 4));
      fma4(b0, w0); fma4(b1, w1); fma4(b2, w2); fma4(b3, w3);
    }
    const uint32_t sb = __ldg(reinterpret_cast<const uint32_t*>(s_base + (int64_t)grp * N));
    const float sf0 = __int_as_float(static_cast<int32_t>(sb & 0xFFu) << 23);
    const float sf1 = __int_as_float(static_cast<int32_t>((sb >> 8) & 0xFFu) << 23);
    const float sf2 = __int_as_float(static_cast<int32_t>((sb >> 16) & 0xFFu) << 23);
    const float sf3 = __int_as_float(static_cast<int32_t>((sb >> 24) & 0xFFu) << 23);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      a[m][0] = fmaf(t[m][0], sf0, a[m][0]);
      a[m][1] = fmaf(t[m][1], sf1, a[m][1]);
      a[m][2] = fmaf(t[m][2], sf2, a[m][2]);
      a[m][3] = fmaf(t[m][3], sf3, a[m][3]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float* dst = split_buf + ((int64_t)sk * M + m) * N + out_base;
    *reinterpret_cast<float4*>(dst) = make_float4(a[m][0], a[m][1], a[m][2], a[m][3]);
  }
}

template <int SPLIT_K>
__global__ void reduce_col_split_kernel(const float* __restrict__ buf, __nv_bfloat16* __restrict__ out, int M, int N) {
  const int m = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= N) return;
  float sum = 0.f;
#pragma unroll
  for (int sk = 0; sk < SPLIT_K; ++sk) sum += buf[((int64_t)sk * M + m) * N + col];
  out[(int64_t)m * N + col] = __float2bfloat16(sum);
}

template <bool RELU2>
torch::Tensor dispatch_dense(torch::Tensor x, torch::Tensor w, torch::Tensor s, float cs, float ics) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= 8, "mxfp8_gemv supports 1 <= M <= 8");
  TORCH_CHECK((K % 32) == 0, "mxfp8_gemv requires K % 32 == 0");
  auto out = torch::empty({M, N}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* wp = w.data_ptr<uint8_t>();
  auto* sp = s.data_ptr<uint8_t>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  constexpr int RPB = 2;
  const dim3 grid((N + RPB - 1) / RPB);
  const bool use_sp3 = ((K % 1536) == 0) && ((K % 2048) != 0);
#define LAUNCH_D(MM) do { \
  if (use_sp3) mxfp8_gemv_kernel<MM, 3, RPB, RELU2><<<grid, 3 * RPB * 32, 0, st>>>(xp, wp, sp, op, N, K, cs, ics); \
  else mxfp8_gemv_kernel<MM, 4, RPB, RELU2><<<grid, 4 * RPB * 32, 0, st>>>(xp, wp, sp, op, N, K, cs, ics); \
} while (0)
  switch (M) {
    case 1: LAUNCH_D(1); break; case 2: LAUNCH_D(2); break;
    case 3: LAUNCH_D(3); break; case 4: LAUNCH_D(4); break;
    case 5: LAUNCH_D(5); break; case 6: LAUNCH_D(6); break;
    case 7: LAUNCH_D(7); break; case 8: LAUNCH_D(8); break;
  }
#undef LAUNCH_D
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor mxfp8_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor s) {
  return dispatch_dense<false>(x, w, s, 0.f, 0.f);
}

torch::Tensor mxfp8_gemv_relu2(torch::Tensor x, torch::Tensor w, torch::Tensor s, double clamp_scale) {
  return dispatch_dense<true>(x, w, s, static_cast<float>(clamp_scale), static_cast<float>(1.0 / clamp_scale));
}

torch::Tensor mxfp8_sparse_col(torch::Tensor x, torch::Tensor w_col, torch::Tensor s_col) {
  const int M = x.size(0), K = x.size(1), N = w_col.size(1);
  TORCH_CHECK(M >= 1 && M <= 8, "mxfp8_sparse_col supports 1 <= M <= 8");
  TORCH_CHECK((K % 1024) == 0 && (N % 4) == 0, "mxfp8_sparse_col requires K % 1024 == 0 and N % 4 == 0");
  const int sk = (M <= 4) ? 32 : 16;
  auto buf = torch::empty({sk, M, N}, x.options().dtype(torch::kFloat32));
  auto out = torch::empty({M, N}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  dim3 g((N + 127) / 128, sk);
  dim3 gr((N + 255) / 256, M);
#define GO_S(MM, SK) do { \
  mxfp8_sparse_col_kernel<MM, SK><<<g, 32, 0, st>>>(xp, w_col.data_ptr<uint8_t>(), s_col.data_ptr<uint8_t>(), buf.data_ptr<float>(), K, N); \
  reduce_col_split_kernel<SK><<<gr, 256, 0, st>>>(buf.data_ptr<float>(), op, M, N); \
} while (0)
  switch (M) {
    case 1: GO_S(1, 32); break; case 2: GO_S(2, 32); break;
    case 3: GO_S(3, 32); break; case 4: GO_S(4, 32); break;
    case 5: GO_S(5, 16); break; case 6: GO_S(6, 16); break;
    case 7: GO_S(7, 16); break; case 8: GO_S(8, 16); break;
  }
#undef GO_S
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

template <bool RELU2>
torch::Tensor dispatch_dense6(torch::Tensor x, torch::Tensor w, torch::Tensor s, float cs, float ics) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= 12, "mxfp6_gemv supports 1 <= M <= 12");
  TORCH_CHECK((K % 32) == 0 && w.size(1) == (K / 32) * 24, "mxfp6_gemv packed width mismatch");
  auto out = torch::empty({M, N}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* wp = w.data_ptr<uint8_t>();
  auto* sp = s.data_ptr<uint8_t>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  const bool use_sp3 = ((K % 1536) == 0) && ((K % 2048) != 0);
#define LAUNCH6(MM, RPB) do { \
  const dim3 grid((N + RPB - 1) / RPB); \
  if (use_sp3) mxfp6_gemv_kernel<MM, 3, RPB, RELU2><<<grid, 3 * RPB * 32, 0, st>>>(xp, wp, sp, op, N, K, cs, ics); \
  else mxfp6_gemv_kernel<MM, 4, RPB, RELU2><<<grid, 4 * RPB * 32, 0, st>>>(xp, wp, sp, op, N, K, cs, ics); \
} while (0)
  switch (M) {
    case 1: LAUNCH6(1, 2); break; case 2: LAUNCH6(2, 2); break;
    case 3: LAUNCH6(3, 2); break; case 4: LAUNCH6(4, 2); break;
    case 5: LAUNCH6(5, 2); break; case 6: LAUNCH6(6, 2); break;
    case 7: LAUNCH6(7, 2); break; case 8: LAUNCH6(8, 2); break;
    // Keep the same split-K reduction with one output row per block.
    case 9: LAUNCH6(9, 1); break; case 10: LAUNCH6(10, 1); break;
    case 11: LAUNCH6(11, 1); break; case 12: LAUNCH6(12, 1); break;
  }
#undef LAUNCH6
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor mxfp6_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor s) {
  return dispatch_dense6<false>(x, w, s, 0.f, 0.f);
}

torch::Tensor mxfp6_gemv_relu2(torch::Tensor x, torch::Tensor w, torch::Tensor s, double clamp_scale) {
  return dispatch_dense6<true>(x, w, s, static_cast<float>(clamp_scale), static_cast<float>(1.0 / clamp_scale));
}

torch::Tensor mxfp6_sparse_col(torch::Tensor x, torch::Tensor w_p6s, torch::Tensor s_p6s) {
  const int M = x.size(0), K = x.size(1), N = s_p6s.size(1);
  TORCH_CHECK(M >= 1 && M <= 8, "mxfp6_sparse_col supports 1 <= M <= 8");
  TORCH_CHECK((K % 1024) == 0 && (N % 4) == 0, "mxfp6_sparse_col requires K % 1024 == 0 and N % 4 == 0");
  TORCH_CHECK(w_p6s.size(0) == K / 32 && w_p6s.size(1) == N / 4 && w_p6s.size(2) == 128, "mxfp6_sparse_col block shape mismatch");
  const int sk = (M <= 4) ? 32 : 16;
  auto buf = torch::empty({sk, M, N}, x.options().dtype(torch::kFloat32));
  auto out = torch::empty({M, N}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  dim3 g((N + 127) / 128, sk);
  dim3 gr((N + 255) / 256, M);
#define GO6_S(MM, SK) do { \
  mxfp6_sparse_col_kernel<MM, SK><<<g, 32, 0, st>>>(xp, w_p6s.data_ptr<uint8_t>(), s_p6s.data_ptr<uint8_t>(), buf.data_ptr<float>(), K, N); \
  reduce_col_split_kernel<SK><<<gr, 256, 0, st>>>(buf.data_ptr<float>(), op, M, N); \
} while (0)
  switch (M) {
    case 1: GO6_S(1, 32); break; case 2: GO6_S(2, 32); break;
    case 3: GO6_S(3, 32); break; case 4: GO6_S(4, 32); break;
    case 5: GO6_S(5, 16); break; case 6: GO6_S(6, 16); break;
    case 7: GO6_S(7, 16); break; case 8: GO6_S(8, 16); break;
  }
#undef GO6_S
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mxfp8_gemv", &mxfp8_gemv, "Streaming sm_121a MXFP8 GEMV for M=1..8");
  m.def("mxfp8_gemv_relu2", &mxfp8_gemv_relu2, "Fused streaming sm_121a MXFP8 GEMV + clamped_relu2 for M=1..8");
  m.def("mxfp8_sparse_col", &mxfp8_sparse_col, "Inline-ballot sparse column-major sm_121a MXFP8 GEMV for M=1..8");
  m.def("mxfp6_gemv", &mxfp6_gemv, "Packed-6-bit dense GEMV for M=1..12");
  m.def("mxfp6_gemv_relu2", &mxfp6_gemv_relu2, "Packed-6-bit dense GEMV + clamped_relu2 for M=1..12");
  m.def("mxfp6_sparse_col", &mxfp6_sparse_col, "Packed-6-bit sparse column-major GEMV for M=1..8 (Trial 189)");
}
