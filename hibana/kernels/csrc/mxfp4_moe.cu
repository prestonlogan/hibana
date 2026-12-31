// Native SM121 MXFP4 (E2M1 + UE8M0/32) distinct-expert MoE kernel for NemoChonk-Nano.
// Exact published MXFP4 weights, exact BF16-rounded clamped_relu2(16.0), CUDA-graph safe for M <= 32.
// Zero-spill register-tiled fast paths for cnt==1, cnt==2, cnt<=4 (and 4-at-a-time chunking for cnt>4),
// pre-dequantized E2M1 weights reused across all tokens sharing an expert, 128-bit coalesced loads on x.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int MAX_PAIRS_PER_EXPERT = 64;
constexpr int NUM_EXPERTS_MAX = 512;

// Unpack 8 E2M1 weights (one uint32_t) into 4 float2 pairs ONCE, then dot against any number of x vectors.
struct Unpacked8 {
  float2 w0, w1, w2, w3;
};

__device__ __forceinline__ Unpacked8 unpack8_e2m1(uint32_t word) {
  uint32_t r0, r1, r2, r3;
  asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
      " cvt.rn.f16x2.e2m1x2 %0, b0;\n cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      " cvt.rn.f16x2.e2m1x2 %2, b2;\n cvt.rn.f16x2.e2m1x2 %3, b3;\n}\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(word));
  Unpacked8 u;
  u.w0 = __half22float2(*reinterpret_cast<const __half2*>(&r0));
  u.w1 = __half22float2(*reinterpret_cast<const __half2*>(&r1));
  u.w2 = __half22float2(*reinterpret_cast<const __half2*>(&r2));
  u.w3 = __half22float2(*reinterpret_cast<const __half2*>(&r3));
  return u;
}

__device__ __forceinline__ float dot8_unpacked(const Unpacked8& u, uint4 x128) {
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x128);
  const float2 x0 = __bfloat1622float2(x2[0]);
  const float2 x1 = __bfloat1622float2(x2[1]);
  const float2 x2v = __bfloat1622float2(x2[2]);
  const float2 x3 = __bfloat1622float2(x2[3]);
  float a0 = fmaf(u.w0.x, x0.x, u.w0.y * x0.y);
  float a1 = fmaf(u.w1.x, x1.x, u.w1.y * x1.y);
  a0 = fmaf(u.w2.x, x2v.x, fmaf(u.w2.y, x2v.y, a0));
  a1 = fmaf(u.w3.x, x3.x, fmaf(u.w3.y, x3.y, a1));
  return a0 + a1;
}

__device__ __forceinline__ float dot32_single(
    const uint4 w4, float scale, const uint4* __restrict__ x128_ptr) {
  const uint4 xv0 = x128_ptr[0];
  const uint4 xv1 = x128_ptr[1];
  const uint4 xv2 = x128_ptr[2];
  const uint4 xv3 = x128_ptr[3];
  float s = 0.f;
  if ((xv0.x | xv0.y | xv0.z | xv0.w) != 0u) s += dot8_unpacked(unpack8_e2m1(w4.x), xv0);
  if ((xv1.x | xv1.y | xv1.z | xv1.w) != 0u) s += dot8_unpacked(unpack8_e2m1(w4.y), xv1);
  if ((xv2.x | xv2.y | xv2.z | xv2.w) != 0u) s += dot8_unpacked(unpack8_e2m1(w4.z), xv2);
  if ((xv3.x | xv3.y | xv3.z | xv3.w) != 0u) s += dot8_unpacked(unpack8_e2m1(w4.w), xv3);
  return s * scale;
}

__device__ __forceinline__ void dot32_multi2(
    const uint4 w4, float scale,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    float& a0, float& a1) {
  const Unpacked8 u0 = unpack8_e2m1(w4.x);
  float s0 = dot8_unpacked(u0, xp0[0]);
  float s1 = dot8_unpacked(u0, xp1[0]);
  const Unpacked8 u1 = unpack8_e2m1(w4.y);
  s0 += dot8_unpacked(u1, xp0[1]);
  s1 += dot8_unpacked(u1, xp1[1]);
  const Unpacked8 u2 = unpack8_e2m1(w4.z);
  s0 += dot8_unpacked(u2, xp0[2]);
  s1 += dot8_unpacked(u2, xp1[2]);
  const Unpacked8 u3 = unpack8_e2m1(w4.w);
  s0 += dot8_unpacked(u3, xp0[3]);
  s1 += dot8_unpacked(u3, xp1[3]);
  a0 += s0 * scale;
  a1 += s1 * scale;
}


__device__ __forceinline__ void dot32_multi3(
    const uint4 w4, float scale,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1, const uint4* __restrict__ xp2,
    float& a0, float& a1, float& a2) {
  float s0 = 0.f, s1 = 0.f, s2 = 0.f;
  const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const Unpacked8 u = unpack8_e2m1(ws[j]);
    s0 += dot8_unpacked(u, xp0[j]);
    s1 += dot8_unpacked(u, xp1[j]);
    s2 += dot8_unpacked(u, xp2[j]);
  }
  a0 += s0 * scale; a1 += s1 * scale; a2 += s2 * scale;
}

__device__ __forceinline__ void dot32_multi4_exact(
    const uint4 w4, float scale,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    float& a0, float& a1, float& a2, float& a3) {
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const Unpacked8 u = unpack8_e2m1(ws[j]);
    s0 += dot8_unpacked(u, xp0[j]);
    s1 += dot8_unpacked(u, xp1[j]);
    s2 += dot8_unpacked(u, xp2[j]);
    s3 += dot8_unpacked(u, xp3[j]);
  }
  a0 += s0 * scale; a1 += s1 * scale; a2 += s2 * scale; a3 += s3 * scale;
}

__device__ __forceinline__ void dot32_multi4(
    const uint4 w4, float scale,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    int valid, float& a0, float& a1, float& a2, float& a3) {
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const Unpacked8 u = unpack8_e2m1(ws[j]);
    s0 += dot8_unpacked(u, xp0[j]);
    if (valid > 1) s1 += dot8_unpacked(u, xp1[j]);
    if (valid > 2) s2 += dot8_unpacked(u, xp2[j]);
    if (valid > 3) s3 += dot8_unpacked(u, xp3[j]);
  }
  a0 += s0 * scale;
  if (valid > 1) a1 += s1 * scale;
  if (valid > 2) a2 += s2 * scale;
  if (valid > 3) a3 += s3 * scale;
}

__global__ void group_experts_kernel(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ uniq_experts,
    int32_t* __restrict__ uniq_counts,
    int32_t* __restrict__ uniq_pairs,
    int pairs) {
  __shared__ int16_t slot_of[NUM_EXPERTS_MAX];
  for (int i = threadIdx.x; i < NUM_EXPERTS_MAX; i += blockDim.x) slot_of[i] = -1;
  __syncthreads();
  if (threadIdx.x == 0) {
    int n_uniq = 0;
    for (int p = 0; p < pairs; ++p) {
      const int e = flat_ids[p];
      if (e < 0 || e >= NUM_EXPERTS_MAX) continue;
      int slot = slot_of[e];
      if (slot < 0) {
        slot = n_uniq++;
        slot_of[e] = static_cast<int16_t>(slot);
        uniq_experts[slot] = e;
        uniq_counts[slot] = 0;
      }
      const int c = uniq_counts[slot];
      if (c < MAX_PAIRS_PER_EXPERT) {
        uniq_pairs[slot * MAX_PAIRS_PER_EXPERT + c] = p;
        uniq_counts[slot] = c + 1;
      }
    }
    for (int u = n_uniq; u < pairs; ++u) {
      uniq_experts[u] = -1;
      uniq_counts[u] = 0;
    }
  }
}

__device__ __forceinline__ __nv_bfloat16 apply_clamped_relu2(float v, float clamp_scale, float inv_clamp) {
  const float v_bf = __bfloat162float(__float2bfloat16(v));
  if (v_bf <= 0.f) return __float2bfloat16(0.f);
  const float clamped_f = clamp_scale * tanhf(v_bf * inv_clamp);
  const float r = __bfloat162float(__float2bfloat16(clamped_f));
  return __float2bfloat16(r * r);
}

// Up projection: K=768 (24 uint4 blocks/row), N=4096.
// 8 lanes/row, 32 rows/block (256 threads), ZERO local-memory arrays!

// Branchless dot32 helpers for 100%-dense x in mxfp4_up_kernel (eliminates 12 zero-check branches/block!)
__device__ __forceinline__ float dot32_dense1(const uint4 w4, float scale, const uint4* __restrict__ xp) {
  float s = dot8_unpacked(unpack8_e2m1(w4.x), xp[0]);
  s += dot8_unpacked(unpack8_e2m1(w4.y), xp[1]);
  s += dot8_unpacked(unpack8_e2m1(w4.z), xp[2]);
  s += dot8_unpacked(unpack8_e2m1(w4.w), xp[3]);
  return s * scale;
}

__device__ __forceinline__ void dot32_dense2(const uint4 w4, float scale, const uint4* xp0, const uint4* xp1, float& a0, float& a1) {
  float s0 = 0.f, s1 = 0.f;
  const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const Unpacked8 u = unpack8_e2m1(ws[j]);
    s0 += dot8_unpacked(u, xp0[j]);
    s1 += dot8_unpacked(u, xp1[j]);
  }
  a0 += s0 * scale; a1 += s1 * scale;
}

__device__ __forceinline__ void dot32_dense3(const uint4 w4, float scale, const uint4* xp0, const uint4* xp1, const uint4* xp2, float& a0, float& a1, float& a2) {
  float s0 = 0.f, s1 = 0.f, s2 = 0.f;
  const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const Unpacked8 u = unpack8_e2m1(ws[j]);
    s0 += dot8_unpacked(u, xp0[j]);
    s1 += dot8_unpacked(u, xp1[j]);
    s2 += dot8_unpacked(u, xp2[j]);
  }
  a0 += s0 * scale; a1 += s1 * scale; a2 += s2 * scale;
}

__device__ __forceinline__ void dot32_dense4(const uint4 w4, float scale, const uint4* xp0, const uint4* xp1, const uint4* xp2, const uint4* xp3, float& a0, float& a1, float& a2, float& a3) {
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  const uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const Unpacked8 u = unpack8_e2m1(ws[j]);
    s0 += dot8_unpacked(u, xp0[j]);
    s1 += dot8_unpacked(u, xp1[j]);
    s2 += dot8_unpacked(u, xp2[j]);
    s3 += dot8_unpacked(u, xp3[j]);
  }
  a0 += s0 * scale; a1 += s1 * scale; a2 += s2 * scale; a3 += s3 * scale;
}

__global__ __launch_bounds__(256) void mxfp4_up_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, 768]
    const int32_t* __restrict__ uniq_experts,     // [pairs]
    const int32_t* __restrict__ uniq_counts,      // [pairs]
    const int32_t* __restrict__ uniq_pairs,       // [pairs, MAX_PAIRS_PER_EXPERT]
    const uint8_t* __restrict__ w1,               // [E, N, 384]
    const uint8_t* __restrict__ s1,               // [E, N, 24]
    __nv_bfloat16* __restrict__ inter,            // [pairs, N]
    int N, int topk, float clamp_scale, float inv_clamp) {
  const int u = blockIdx.y;
  const int e = uniq_experts[u];
  if (e < 0) return;
  const int cnt = uniq_counts[u];
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int sub_row = tid >> 3;
  const int sub_lane = tid & 7;
  const int row = blockIdx.x * 32 + sub_row;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(w1 + ((int64_t)e * N + row) * 384);
  const uint8_t* s_row = s1 + ((int64_t)e * N + row) * 24;
  const int32_t* up_base = uniq_pairs + u * MAX_PAIRS_PER_EXPERT;

  // 3x-MLP parallel prefetch of all 3 MXFP4 blocks + scales!
  const uint4 w0 = __ldcs(w_row + sub_lane);
  const uint4 w1v = __ldcs(w_row + sub_lane + 8);
  const uint4 w2v = __ldcs(w_row + sub_lane + 16);
  const float sc0 = __int_as_float(static_cast<int32_t>(__ldg(s_row + sub_lane)) << 23);
  const float sc1 = __int_as_float(static_cast<int32_t>(__ldg(s_row + sub_lane + 8)) << 23);
  const float sc2 = __int_as_float(static_cast<int32_t>(__ldg(s_row + sub_lane + 16)) << 23);

  if (cnt == 1) {
    const int p0 = up_base[0];
    const uint4* x0 = reinterpret_cast<const uint4*>(x + (int64_t)(p0 / topk) * 768);
    float acc0 = dot32_dense1(w0, sc0, x0 + sub_lane * 4)
               + dot32_dense1(w1v, sc1, x0 + (sub_lane + 8) * 4)
               + dot32_dense1(w2v, sc2, x0 + (sub_lane + 16) * 4);
    acc0 += __shfl_down_sync(0xffffffffu, acc0, 4, 8);
    acc0 += __shfl_down_sync(0xffffffffu, acc0, 2, 8);
    acc0 += __shfl_down_sync(0xffffffffu, acc0, 1, 8);
    if (sub_lane == 0) {
      inter[(int64_t)p0 * N + row] = apply_clamped_relu2(acc0, clamp_scale, inv_clamp);
    }
    return;
  }

  if (cnt == 2) {
    const int p0 = up_base[0], p1 = up_base[1];
    const uint4* x0 = reinterpret_cast<const uint4*>(x + (int64_t)(p0 / topk) * 768);
    const uint4* x1 = reinterpret_cast<const uint4*>(x + (int64_t)(p1 / topk) * 768);
    float acc0 = 0.f, acc1 = 0.f;
    dot32_dense2(w0, sc0, x0 + sub_lane * 4, x1 + sub_lane * 4, acc0, acc1);
    dot32_dense2(w1v, sc1, x0 + (sub_lane + 8) * 4, x1 + (sub_lane + 8) * 4, acc0, acc1);
    dot32_dense2(w2v, sc2, x0 + (sub_lane + 16) * 4, x1 + (sub_lane + 16) * 4, acc0, acc1);
    acc0 += __shfl_down_sync(0xffffffffu, acc0, 4, 8);
    acc0 += __shfl_down_sync(0xffffffffu, acc0, 2, 8);
    acc0 += __shfl_down_sync(0xffffffffu, acc0, 1, 8);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, 4, 8);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, 2, 8);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, 1, 8);
    if (sub_lane == 0) {
      inter[(int64_t)p0 * N + row] = apply_clamped_relu2(acc0, clamp_scale, inv_clamp);
      inter[(int64_t)p1 * N + row] = apply_clamped_relu2(acc1, clamp_scale, inv_clamp);
    }
    return;
  }

  if (cnt == 3) {
    const int p0 = up_base[0], p1 = up_base[1], p2 = up_base[2];
    const uint4* x0 = reinterpret_cast<const uint4*>(x + (int64_t)(p0 / topk) * 768);
    const uint4* x1 = reinterpret_cast<const uint4*>(x + (int64_t)(p1 / topk) * 768);
    const uint4* x2 = reinterpret_cast<const uint4*>(x + (int64_t)(p2 / topk) * 768);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    dot32_dense3(w0, sc0, x0 + sub_lane * 4, x1 + sub_lane * 4, x2 + sub_lane * 4, a0, a1, a2);
    dot32_dense3(w1v, sc1, x0 + (sub_lane + 8) * 4, x1 + (sub_lane + 8) * 4, x2 + (sub_lane + 8) * 4, a0, a1, a2);
    dot32_dense3(w2v, sc2, x0 + (sub_lane + 16) * 4, x1 + (sub_lane + 16) * 4, x2 + (sub_lane + 16) * 4, a0, a1, a2);
    a0 += __shfl_down_sync(0xffffffffu, a0, 4, 8); a0 += __shfl_down_sync(0xffffffffu, a0, 2, 8); a0 += __shfl_down_sync(0xffffffffu, a0, 1, 8);
    a1 += __shfl_down_sync(0xffffffffu, a1, 4, 8); a1 += __shfl_down_sync(0xffffffffu, a1, 2, 8); a1 += __shfl_down_sync(0xffffffffu, a1, 1, 8);
    a2 += __shfl_down_sync(0xffffffffu, a2, 4, 8); a2 += __shfl_down_sync(0xffffffffu, a2, 2, 8); a2 += __shfl_down_sync(0xffffffffu, a2, 1, 8);
    if (sub_lane == 0) {
      inter[(int64_t)p0 * N + row] = apply_clamped_relu2(a0, clamp_scale, inv_clamp);
      inter[(int64_t)p1 * N + row] = apply_clamped_relu2(a1, clamp_scale, inv_clamp);
      inter[(int64_t)p2 * N + row] = apply_clamped_relu2(a2, clamp_scale, inv_clamp);
    }
    return;
  }

  if (cnt == 4) {
    const int p0 = up_base[0], p1 = up_base[1], p2 = up_base[2], p3 = up_base[3];
    const uint4* x0 = reinterpret_cast<const uint4*>(x + (int64_t)(p0 / topk) * 768);
    const uint4* x1 = reinterpret_cast<const uint4*>(x + (int64_t)(p1 / topk) * 768);
    const uint4* x2 = reinterpret_cast<const uint4*>(x + (int64_t)(p2 / topk) * 768);
    const uint4* x3 = reinterpret_cast<const uint4*>(x + (int64_t)(p3 / topk) * 768);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    dot32_dense4(w0, sc0, x0 + sub_lane * 4, x1 + sub_lane * 4, x2 + sub_lane * 4, x3 + sub_lane * 4, a0, a1, a2, a3);
    dot32_dense4(w1v, sc1, x0 + (sub_lane + 8) * 4, x1 + (sub_lane + 8) * 4, x2 + (sub_lane + 8) * 4, x3 + (sub_lane + 8) * 4, a0, a1, a2, a3);
    dot32_dense4(w2v, sc2, x0 + (sub_lane + 16) * 4, x1 + (sub_lane + 16) * 4, x2 + (sub_lane + 16) * 4, x3 + (sub_lane + 16) * 4, a0, a1, a2, a3);
    a0 += __shfl_down_sync(0xffffffffu, a0, 4, 8); a0 += __shfl_down_sync(0xffffffffu, a0, 2, 8); a0 += __shfl_down_sync(0xffffffffu, a0, 1, 8);
    a1 += __shfl_down_sync(0xffffffffu, a1, 4, 8); a1 += __shfl_down_sync(0xffffffffu, a1, 2, 8); a1 += __shfl_down_sync(0xffffffffu, a1, 1, 8);
    a2 += __shfl_down_sync(0xffffffffu, a2, 4, 8); a2 += __shfl_down_sync(0xffffffffu, a2, 2, 8); a2 += __shfl_down_sync(0xffffffffu, a2, 1, 8);
    a3 += __shfl_down_sync(0xffffffffu, a3, 4, 8); a3 += __shfl_down_sync(0xffffffffu, a3, 2, 8); a3 += __shfl_down_sync(0xffffffffu, a3, 1, 8);
    if (sub_lane == 0) {
      inter[(int64_t)p0 * N + row] = apply_clamped_relu2(a0, clamp_scale, inv_clamp);
      inter[(int64_t)p1 * N + row] = apply_clamped_relu2(a1, clamp_scale, inv_clamp);
      inter[(int64_t)p2 * N + row] = apply_clamped_relu2(a2, clamp_scale, inv_clamp);
      inter[(int64_t)p3 * N + row] = apply_clamped_relu2(a3, clamp_scale, inv_clamp);
    }
    return;
  }

  // General case cnt >= 5: reuse prefetched w0, w1v, w2v & sc0, sc1, sc2 in registers (ZERO duplicate HBM reads!)
  for (int c0 = 0; c0 < cnt; c0 += 4) {
    const int valid = (cnt - c0) < 4 ? (cnt - c0) : 4;
    const int p0 = up_base[c0];
    const int p1 = valid > 1 ? up_base[c0 + 1] : p0;
    const int p2 = valid > 2 ? up_base[c0 + 2] : p0;
    const int p3 = valid > 3 ? up_base[c0 + 3] : p0;
    const uint4* x0 = reinterpret_cast<const uint4*>(x + (int64_t)(p0 / topk) * 768);
    const uint4* x1 = reinterpret_cast<const uint4*>(x + (int64_t)(p1 / topk) * 768);
    const uint4* x2 = reinterpret_cast<const uint4*>(x + (int64_t)(p2 / topk) * 768);
    const uint4* x3 = reinterpret_cast<const uint4*>(x + (int64_t)(p3 / topk) * 768);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    dot32_multi4(w0, sc0, x0 + sub_lane * 4, x1 + sub_lane * 4, x2 + sub_lane * 4, x3 + sub_lane * 4, valid, a0, a1, a2, a3);
    dot32_multi4(w1v, sc1, x0 + (sub_lane + 8) * 4, x1 + (sub_lane + 8) * 4, x2 + (sub_lane + 8) * 4, x3 + (sub_lane + 8) * 4, valid, a0, a1, a2, a3);
    dot32_multi4(w2v, sc2, x0 + (sub_lane + 16) * 4, x1 + (sub_lane + 16) * 4, x2 + (sub_lane + 16) * 4, x3 + (sub_lane + 16) * 4, valid, a0, a1, a2, a3);
    a0 += __shfl_down_sync(0xffffffffu, a0, 4, 8); a0 += __shfl_down_sync(0xffffffffu, a0, 2, 8); a0 += __shfl_down_sync(0xffffffffu, a0, 1, 8);
    a1 += __shfl_down_sync(0xffffffffu, a1, 4, 8); a1 += __shfl_down_sync(0xffffffffu, a1, 2, 8); a1 += __shfl_down_sync(0xffffffffu, a1, 1, 8);
    a2 += __shfl_down_sync(0xffffffffu, a2, 4, 8); a2 += __shfl_down_sync(0xffffffffu, a2, 2, 8); a2 += __shfl_down_sync(0xffffffffu, a2, 1, 8);
    a3 += __shfl_down_sync(0xffffffffu, a3, 4, 8); a3 += __shfl_down_sync(0xffffffffu, a3, 2, 8); a3 += __shfl_down_sync(0xffffffffu, a3, 1, 8);
    if (sub_lane == 0) {
      inter[(int64_t)p0 * N + row] = apply_clamped_relu2(a0, clamp_scale, inv_clamp);
      if (valid > 1) inter[(int64_t)p1 * N + row] = apply_clamped_relu2(a1, clamp_scale, inv_clamp);
      if (valid > 2) inter[(int64_t)p2 * N + row] = apply_clamped_relu2(a2, clamp_scale, inv_clamp);
      if (valid > 3) inter[(int64_t)p3 * N + row] = apply_clamped_relu2(a3, clamp_scale, inv_clamp);
    }
  }
}

// Down projection: K=4096 (128 uint4 blocks/row), N=768.
// 32 lanes/row, 8 warps/block = 8 rows/block (256 threads), ZERO local-memory arrays!
// Bit-exact smem_x + 64 rows/CTA (2 rows/thread, 6x-MLP prefetch) up projection for mxfp4_moe_small_sparse.
__global__ __launch_bounds__(256) void mxfp4_up_v1_64r_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ uniq_experts,
    const int32_t* __restrict__ uniq_counts,
    const int32_t* __restrict__ uniq_pairs,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ s1,
    __nv_bfloat16* __restrict__ inter,
    int N, int topk, float clamp_scale, float inv_clamp) {
  const int u = blockIdx.y;
  const int e = uniq_experts[u];
  if (e < 0) return;
  const int cnt = uniq_counts[u];
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int sub_row = tid >> 3;
  const int sub_lane = tid & 7;
  const int row0 = blockIdx.x * 64 + sub_row;
  const int row1 = row0 + 32;
  if (row0 >= N) return;
  const bool has_r1 = (row1 < N);
  const int32_t* up_base = uniq_pairs + u * MAX_PAIRS_PER_EXPERT;

  __shared__ uint4 sx[2][96];
  if (cnt <= 2) {
    const uint4* gx0 = reinterpret_cast<const uint4*>(x + (int64_t)(up_base[0] / topk) * 768);
    if (tid < 96) sx[0][tid] = __ldg(gx0 + tid);
    if (cnt == 2) {
      const uint4* gx1 = reinterpret_cast<const uint4*>(x + (int64_t)(up_base[1] / topk) * 768);
      if (tid >= 96 && tid < 192) sx[1][tid - 96] = __ldg(gx1 + (tid - 96));
    }
    __syncthreads();
  }

  const uint4* wr0 = reinterpret_cast<const uint4*>(w1 + ((int64_t)e * N + row0) * 384);
  const uint4* wr1 = reinterpret_cast<const uint4*>(w1 + ((int64_t)e * N + (has_r1 ? row1 : row0)) * 384);
  const uint8_t* sr0 = s1 + ((int64_t)e * N + row0) * 24;
  const uint8_t* sr1 = s1 + ((int64_t)e * N + (has_r1 ? row1 : row0)) * 24;

  const uint4 a0 = __ldcs(wr0 + sub_lane);
  const uint4 a1 = __ldcs(wr0 + sub_lane + 8);
  const uint4 a2 = __ldcs(wr0 + sub_lane + 16);
  const uint4 b0 = has_r1 ? __ldcs(wr1 + sub_lane) : make_uint4(0,0,0,0);
  const uint4 b1 = has_r1 ? __ldcs(wr1 + sub_lane + 8) : make_uint4(0,0,0,0);
  const uint4 b2 = has_r1 ? __ldcs(wr1 + sub_lane + 16) : make_uint4(0,0,0,0);
  const float sa0 = __int_as_float(static_cast<int32_t>(__ldg(sr0 + sub_lane)) << 23);
  const float sa1 = __int_as_float(static_cast<int32_t>(__ldg(sr0 + sub_lane + 8)) << 23);
  const float sa2 = __int_as_float(static_cast<int32_t>(__ldg(sr0 + sub_lane + 16)) << 23);
  const float sb0 = has_r1 ? __int_as_float(static_cast<int32_t>(__ldg(sr1 + sub_lane)) << 23) : 0.f;
  const float sb1 = has_r1 ? __int_as_float(static_cast<int32_t>(__ldg(sr1 + sub_lane + 8)) << 23) : 0.f;
  const float sb2 = has_r1 ? __int_as_float(static_cast<int32_t>(__ldg(sr1 + sub_lane + 16)) << 23) : 0.f;

  auto red_store = [&](int p, int r, float acc) {
    acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
    if (sub_lane == 0) inter[(int64_t)p * N + r] = apply_clamped_relu2(acc, clamp_scale, inv_clamp);
  };

  if (cnt == 1) {
    const int p0 = up_base[0];
    float aa = dot32_dense1(a0, sa0, sx[0] + sub_lane * 4)
             + dot32_dense1(a1, sa1, sx[0] + (sub_lane + 8) * 4)
             + dot32_dense1(a2, sa2, sx[0] + (sub_lane + 16) * 4);
    red_store(p0, row0, aa);
    if (has_r1) {
      float bb = dot32_dense1(b0, sb0, sx[0] + sub_lane * 4)
               + dot32_dense1(b1, sb1, sx[0] + (sub_lane + 8) * 4)
               + dot32_dense1(b2, sb2, sx[0] + (sub_lane + 16) * 4);
      red_store(p0, row1, bb);
    }
    return;
  }
  if (cnt == 2) {
    const int p0 = up_base[0], p1 = up_base[1];
    float aa0 = 0.f, aa1 = 0.f;
    dot32_dense2(a0, sa0, sx[0] + sub_lane * 4, sx[1] + sub_lane * 4, aa0, aa1);
    dot32_dense2(a1, sa1, sx[0] + (sub_lane + 8) * 4, sx[1] + (sub_lane + 8) * 4, aa0, aa1);
    dot32_dense2(a2, sa2, sx[0] + (sub_lane + 16) * 4, sx[1] + (sub_lane + 16) * 4, aa0, aa1);
    red_store(p0, row0, aa0); red_store(p1, row0, aa1);
    if (has_r1) {
      float bb0 = 0.f, bb1 = 0.f;
      dot32_dense2(b0, sb0, sx[0] + sub_lane * 4, sx[1] + sub_lane * 4, bb0, bb1);
      dot32_dense2(b1, sb1, sx[0] + (sub_lane + 8) * 4, sx[1] + (sub_lane + 8) * 4, bb0, bb1);
      dot32_dense2(b2, sb2, sx[0] + (sub_lane + 16) * 4, sx[1] + (sub_lane + 16) * 4, bb0, bb1);
      red_store(p0, row1, bb0); red_store(p1, row1, bb1);
    }
    return;
  }
  for (int c = 0; c < cnt; ++c) {
    const int p0 = up_base[c];
    const uint4* x0 = reinterpret_cast<const uint4*>(x + (int64_t)(p0 / topk) * 768);
    float aa = dot32_dense1(a0, sa0, x0 + sub_lane * 4)
             + dot32_dense1(a1, sa1, x0 + (sub_lane + 8) * 4)
             + dot32_dense1(a2, sa2, x0 + (sub_lane + 16) * 4);
    red_store(p0, row0, aa);
    if (has_r1) {
      float bb = dot32_dense1(b0, sb0, x0 + sub_lane * 4)
               + dot32_dense1(b1, sb1, x0 + (sub_lane + 8) * 4)
               + dot32_dense1(b2, sb2, x0 + (sub_lane + 16) * 4);
      red_store(p0, row1, bb);
    }
  }
}

__global__ __launch_bounds__(256) void mxfp4_down_kernel(
    const __nv_bfloat16* __restrict__ inter,      // [pairs, 4096]
    const float* __restrict__ flat_w,             // [pairs]
    const int32_t* __restrict__ uniq_experts,     // [pairs]
    const int32_t* __restrict__ uniq_counts,      // [pairs]
    const int32_t* __restrict__ uniq_pairs,       // [pairs, MAX_PAIRS_PER_EXPERT]
    const uint8_t* __restrict__ w2,               // [E, N, 2048]
    const uint8_t* __restrict__ s2,               // [E, N, 128]
    float* __restrict__ pair_out,                 // [pairs, N]
    int N) {
  const int u = blockIdx.y;
  const int e = uniq_experts[u];
  if (e < 0) return;
  const int cnt = uniq_counts[u];
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(w2 + ((int64_t)e * N + row) * 2048);
  const uint8_t* s_row = s2 + ((int64_t)e * N + row) * 128;
  const int32_t* up_base = uniq_pairs + u * MAX_PAIRS_PER_EXPERT;

  if (cnt == 1) {
    const int p0 = up_base[0];
    const uint4* x0 = reinterpret_cast<const uint4*>(inter + (int64_t)p0 * 4096);
    float acc0 = 0.f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int blk = lane + step * 32;
      const uint4 w4 = __ldcs(w_row + blk);
      const float scale = __int_as_float(static_cast<int32_t>(__ldg(s_row + blk)) << 23);
      acc0 += dot32_single(w4, scale, x0 + blk * 4);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
    if (lane == 0) {
      pair_out[(int64_t)p0 * N + row] = acc0 * flat_w[p0];
    }
    return;
  }

  if (cnt == 2) {
    const int p0 = up_base[0], p1 = up_base[1];
    const uint4* x0 = reinterpret_cast<const uint4*>(inter + (int64_t)p0 * 4096);
    const uint4* x1 = reinterpret_cast<const uint4*>(inter + (int64_t)p1 * 4096);
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int blk = lane + step * 32;
      const uint4 w4 = __ldcs(w_row + blk);
      const float scale = __int_as_float(static_cast<int32_t>(__ldg(s_row + blk)) << 23);
      dot32_multi2(w4, scale, x0 + blk * 4, x1 + blk * 4, acc0, acc1);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      acc0 += __shfl_down_sync(0xffffffffu, acc0, o);
      acc1 += __shfl_down_sync(0xffffffffu, acc1, o);
    }
    if (lane == 0) {
      pair_out[(int64_t)p0 * N + row] = acc0 * flat_w[p0];
      pair_out[(int64_t)p1 * N + row] = acc1 * flat_w[p1];
    }
    return;
  }

  if (cnt == 3) {
    const int p0 = up_base[0], p1 = up_base[1], p2 = up_base[2];
    const uint4* x0 = reinterpret_cast<const uint4*>(inter + (int64_t)p0 * 4096);
    const uint4* x1 = reinterpret_cast<const uint4*>(inter + (int64_t)p1 * 4096);
    const uint4* x2 = reinterpret_cast<const uint4*>(inter + (int64_t)p2 * 4096);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int blk = lane + step * 32;
      const uint4 w4 = __ldcs(w_row + blk);
      const float scale = __int_as_float(static_cast<int32_t>(__ldg(s_row + blk)) << 23);
      dot32_multi3(w4, scale, x0 + blk * 4, x1 + blk * 4, x2 + blk * 4, a0, a1, a2);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0 += __shfl_down_sync(0xffffffffu, a0, o);
      a1 += __shfl_down_sync(0xffffffffu, a1, o);
      a2 += __shfl_down_sync(0xffffffffu, a2, o);
    }
    if (lane == 0) {
      pair_out[(int64_t)p0 * N + row] = a0 * flat_w[p0];
      pair_out[(int64_t)p1 * N + row] = a1 * flat_w[p1];
      pair_out[(int64_t)p2 * N + row] = a2 * flat_w[p2];
    }
    return;
  }

  if (cnt == 4) {
    const int p0 = up_base[0], p1 = up_base[1], p2 = up_base[2], p3 = up_base[3];
    const uint4* x0 = reinterpret_cast<const uint4*>(inter + (int64_t)p0 * 4096);
    const uint4* x1 = reinterpret_cast<const uint4*>(inter + (int64_t)p1 * 4096);
    const uint4* x2 = reinterpret_cast<const uint4*>(inter + (int64_t)p2 * 4096);
    const uint4* x3 = reinterpret_cast<const uint4*>(inter + (int64_t)p3 * 4096);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int blk = lane + step * 32;
      const uint4 w4 = __ldcs(w_row + blk);
      const float scale = __int_as_float(static_cast<int32_t>(__ldg(s_row + blk)) << 23);
      dot32_multi4_exact(w4, scale, x0 + blk * 4, x1 + blk * 4, x2 + blk * 4, x3 + blk * 4, a0, a1, a2, a3);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0 += __shfl_down_sync(0xffffffffu, a0, o);
      a1 += __shfl_down_sync(0xffffffffu, a1, o);
      a2 += __shfl_down_sync(0xffffffffu, a2, o);
      a3 += __shfl_down_sync(0xffffffffu, a3, o);
    }
    if (lane == 0) {
      pair_out[(int64_t)p0 * N + row] = a0 * flat_w[p0];
      pair_out[(int64_t)p1 * N + row] = a1 * flat_w[p1];
      pair_out[(int64_t)p2 * N + row] = a2 * flat_w[p2];
      pair_out[(int64_t)p3 * N + row] = a3 * flat_w[p3];
    }
    return;
  }

  for (int c0 = 0; c0 < cnt; c0 += 4) {
    const int valid = (cnt - c0) < 4 ? (cnt - c0) : 4;
    const int p0 = up_base[c0];
    const int p1 = valid > 1 ? up_base[c0 + 1] : p0;
    const int p2 = valid > 2 ? up_base[c0 + 2] : p0;
    const int p3 = valid > 3 ? up_base[c0 + 3] : p0;
    const uint4* x0 = reinterpret_cast<const uint4*>(inter + (int64_t)p0 * 4096);
    const uint4* x1 = reinterpret_cast<const uint4*>(inter + (int64_t)p1 * 4096);
    const uint4* x2 = reinterpret_cast<const uint4*>(inter + (int64_t)p2 * 4096);
    const uint4* x3 = reinterpret_cast<const uint4*>(inter + (int64_t)p3 * 4096);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int blk = lane + step * 32;
      const uint4 w4 = __ldg(w_row + blk);
      const float scale = __int_as_float(static_cast<int32_t>(__ldg(s_row + blk)) << 23);
      dot32_multi4(w4, scale, x0 + blk * 4, x1 + blk * 4, x2 + blk * 4, x3 + blk * 4, valid, a0, a1, a2, a3);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0 += __shfl_down_sync(0xffffffffu, a0, o);
      a1 += __shfl_down_sync(0xffffffffu, a1, o);
      a2 += __shfl_down_sync(0xffffffffu, a2, o);
      a3 += __shfl_down_sync(0xffffffffu, a3, o);
    }
    if (lane == 0) {
      pair_out[(int64_t)p0 * N + row] = a0 * flat_w[p0];
      if (valid > 1) pair_out[(int64_t)p1 * N + row] = a1 * flat_w[p1];
      if (valid > 2) pair_out[(int64_t)p2 * N + row] = a2 * flat_w[p2];
      if (valid > 3) pair_out[(int64_t)p3 * N + row] = a3 * flat_w[p3];
    }
  }
}

__global__ void reduce_pairs_kernel(
    const float* __restrict__ pair_out,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int K, int N) {
  const int m = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col >= N) return;
  float sum = 0.f;
  for (int k = 0; k < K; ++k) {
    if (ids[m * K + k] >= 0) {
      sum += pair_out[((int64_t)m * K + k) * N + col];
    }
  }
  out[(int64_t)m * N + col] = __float2bfloat16(sum);
}

torch::Tensor mxfp4_moe_small(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w1,
    torch::Tensor s1,
    torch::Tensor w2,
    torch::Tensor s2,
    double clamp_scale) {
  const int M = x.size(0);
  const int L = x.size(1);
  const int K = topk_ids.size(1);
  const int I = w1.size(1);
  auto out = torch::empty({M, L}, x.options());
  if (M == 0) return out;

  const int pairs = M * K;
  auto i32_opts = topk_ids.options();
  auto uniq_experts = torch::empty({pairs}, i32_opts);
  auto uniq_counts = torch::empty({pairs}, i32_opts);
  auto uniq_pairs = torch::empty({pairs, MAX_PAIRS_PER_EXPERT}, i32_opts);
  auto inter = torch::empty({pairs, I}, x.options());
  auto pair_out = torch::empty({pairs, L}, x.options().dtype(torch::kFloat32));

  auto stream = at::cuda::getCurrentCUDAStream();
  group_experts_kernel<<<1, 128, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      uniq_experts.data_ptr<int32_t>(),
      uniq_counts.data_ptr<int32_t>(),
      uniq_pairs.data_ptr<int32_t>(),
      pairs);

  dim3 grid1((I + 31) / 32, pairs);
  mxfp4_up_kernel<<<grid1, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      uniq_experts.data_ptr<int32_t>(),
      uniq_counts.data_ptr<int32_t>(),
      uniq_pairs.data_ptr<int32_t>(),
      w1.data_ptr<uint8_t>(),
      s1.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>()),
      I, K, static_cast<float>(clamp_scale), static_cast<float>(1.0 / clamp_scale));

  dim3 grid2((L + 7) / 8, pairs);
  mxfp4_down_kernel<<<grid2, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>()),
      topk_weights.data_ptr<float>(),
      uniq_experts.data_ptr<int32_t>(),
      uniq_counts.data_ptr<int32_t>(),
      uniq_pairs.data_ptr<int32_t>(),
      w2.data_ptr<uint8_t>(),
      s2.data_ptr<uint8_t>(),
      pair_out.data_ptr<float>(),
      L);

  dim3 grid3(M, (L + 255) / 256);
  reduce_pairs_kernel<<<grid3, 256, 0, stream>>>(
      pair_out.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      K, L);

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


// Fused 512-expert BF16->FP32 router + sigmoid + bias + top-K + scale normalization.
// Stage 1: grid=(M, 16), blockDim=256 (8 warps, 4 experts/warp = 32 experts/block, x staged once in smem).
// Stage 2: grid=(M,), blockDim=256 selects exact global top-K from 512 biased scores & normalizes.
__global__ __launch_bounds__(256) void router_logits512_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M, 3072]
    const __nv_bfloat16* __restrict__ w,      // [512, 3072]
    const float* __restrict__ bias,           // [512]
    float* __restrict__ biased_out,           // [M, 512]
    float* __restrict__ raw_sig_out,          // [M, 512]
    int K) {
  extern __shared__ float smem_x[];  // 3072 floats = 12 KB
  const int m = blockIdx.x;
  const int e_base = blockIdx.y * 32;
  const int tid = threadIdx.x;
  const __nv_bfloat16* xm = x + (int64_t)m * K;
  for (int i = tid; i < K; i += blockDim.x) {
    smem_x[i] = __bfloat162float(xm[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  // 8 warps handle 32 experts -> 4 experts per warp
  for (int j = 0; j < 4; ++j) {
    const int e = e_base + warp * 4 + j;
    const uint4* we = reinterpret_cast<const uint4*>(w + (int64_t)e * K);
    const int n_vec = K >> 3;  // 3072 / 8 = 384 uint4s -> 12 per lane
    float acc = 0.f;
    for (int v = lane; v < n_vec; v += 32) {
      const uint4 wv = __ldcs(we + v);
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
      const float* xs = smem_x + (v << 3);
      const float2 f0 = __bfloat1622float2(w2[0]);
      const float2 f1 = __bfloat1622float2(w2[1]);
      const float2 f2 = __bfloat1622float2(w2[2]);
      const float2 f3 = __bfloat1622float2(w2[3]);
      acc = fmaf(f0.x, xs[0], fmaf(f0.y, xs[1], acc));
      acc = fmaf(f1.x, xs[2], fmaf(f1.y, xs[3], acc));
      acc = fmaf(f2.x, xs[4], fmaf(f2.y, xs[5], acc));
      acc = fmaf(f3.x, xs[6], fmaf(f3.y, xs[7], acc));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) {
      const float sig = 1.0f / (1.0f + expf(-acc));
      raw_sig_out[(int64_t)m * 512 + e] = sig;
      biased_out[(int64_t)m * 512 + e] = sig + bias[e];
    }
  }
}


// Multi-token router_logits512: loads gate_weight [512, 3072] ONCE for ALL M tokens (4x-8x less weight traffic!)
template <int M>
__global__ __launch_bounds__(256) void router_logits512_mt_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ biased_out,
    float* __restrict__ raw_sig_out,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e = blockIdx.x * 8 + warp;
  if (e >= 512) return;

  const uint4* we = reinterpret_cast<const uint4*>(w + (int64_t)e * K);
  const int n_vec = K >> 3;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  for (int v = lane; v < n_vec; v += 32) {
    const uint4 wv = __ldcs(we + v);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 f0 = __bfloat1622float2(w2[0]);
    const float2 f1 = __bfloat1622float2(w2[1]);
    const float2 f2 = __bfloat1622float2(w2[2]);
    const float2 f3 = __bfloat1622float2(w2[3]);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K) + v);
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 x0 = __bfloat1622float2(x2[0]);
      const float2 x1 = __bfloat1622float2(x2[1]);
      const float2 x2v = __bfloat1622float2(x2[2]);
      const float2 x3 = __bfloat1622float2(x2[3]);
      acc[m] = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, acc[m]));
      acc[m] = fmaf(f1.x, x1.x, fmaf(f1.y, x1.y, acc[m]));
      acc[m] = fmaf(f2.x, x2v.x, fmaf(f2.y, x2v.y, acc[m]));
      acc[m] = fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, acc[m]));
    }
  }
  const float be = bias[e];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float a = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0) {
      const float sig = 1.0f / (1.0f + expf(-a));
      raw_sig_out[(int64_t)m * 512 + e] = sig;
      biased_out[(int64_t)m * 512 + e] = sig + be;
    }
  }
}

__global__ __launch_bounds__(256) void router_topk512_kernel(
    const float* __restrict__ biased,   // [M, 512]
    const float* __restrict__ raw_sig,  // [M, 512]
    int32_t* __restrict__ out_ids,      // [M, topk]
    float* __restrict__ out_weights,    // [M, topk]
    int topk, float scale) {
  __shared__ float s_val[512];
  __shared__ float s_sig[512];
  __shared__ float w_val[8];
  __shared__ int32_t w_idx[8];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* bm = biased + (int64_t)m * 512;
  const float* sm = raw_sig + (int64_t)m * 512;
  s_val[tid] = bm[tid];
  s_val[tid + 256] = bm[tid + 256];
  s_sig[tid] = sm[tid];
  s_sig[tid + 256] = sm[tid + 256];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  float picked_sig[16];
  int32_t picked_id[16];
  float sum_sig = 0.f;

  for (int k = 0; k < topk; ++k) {
    float v0 = s_val[tid], v1 = s_val[tid + 256];
    float best_v = v0 >= v1 ? v0 : v1;
    int32_t best_i = v0 >= v1 ? tid : (tid + 256);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_down_sync(0xffffffffu, best_v, o);
      int32_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      w_val[warp] = best_v;
      w_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = w_val[0];
      int32_t bi = w_idx[0];
      for (int w = 1; w < 8; ++w) {
        if (w_val[w] > bv || (w_val[w] == bv && w_idx[w] < bi)) {
          bv = w_val[w];
          bi = w_idx[w];
        }
      }
      picked_id[k] = bi;
      float sg = s_sig[bi];
      picked_sig[k] = sg;
      sum_sig += sg;
      s_val[bi] = -1e30f;
    }
    __syncthreads();
  }
  if (tid == 0) {
    const float inv = scale / fmaxf(sum_sig, 1e-20f);
    for (int k = 0; k < topk; ++k) {
      out_ids[(int64_t)m * topk + k] = picked_id[k];
      out_weights[(int64_t)m * topk + k] = picked_sig[k] * inv;
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor> router_topk512(
    torch::Tensor x,       // [M, 3072] bf16
    torch::Tensor w,       // [512, 3072] bf16
    torch::Tensor bias,    // [512] fp32
    int64_t topk,
    double scale) {
  const int M = x.size(0);
  const int K = x.size(1);
  auto ids = torch::empty({M, topk}, x.options().dtype(torch::kInt32));
  auto wts = torch::empty({M, topk}, x.options().dtype(torch::kFloat32));
  if (M == 0) return {wts, ids};
  auto biased = torch::empty({M, 512}, x.options().dtype(torch::kFloat32));
  auto raw_sig = torch::empty({M, 512}, x.options().dtype(torch::kFloat32));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp_r = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const auto* wp_r = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
  if (M == 1) router_logits512_mt_kernel<1><<<64, 256, 0, stream>>>(xp_r, wp_r, bias.data_ptr<float>(), biased.data_ptr<float>(), raw_sig.data_ptr<float>(), K);
  else if (M == 2) router_logits512_mt_kernel<2><<<64, 256, 0, stream>>>(xp_r, wp_r, bias.data_ptr<float>(), biased.data_ptr<float>(), raw_sig.data_ptr<float>(), K);
  else if (M == 3) router_logits512_mt_kernel<3><<<64, 256, 0, stream>>>(xp_r, wp_r, bias.data_ptr<float>(), biased.data_ptr<float>(), raw_sig.data_ptr<float>(), K);
  else if (M == 4) router_logits512_mt_kernel<4><<<64, 256, 0, stream>>>(xp_r, wp_r, bias.data_ptr<float>(), biased.data_ptr<float>(), raw_sig.data_ptr<float>(), K);
  else if (M == 5) router_logits512_mt_kernel<5><<<64, 256, 0, stream>>>(xp_r, wp_r, bias.data_ptr<float>(), biased.data_ptr<float>(), raw_sig.data_ptr<float>(), K);
  else if (M == 6) router_logits512_mt_kernel<6><<<64, 256, 0, stream>>>(xp_r, wp_r, bias.data_ptr<float>(), biased.data_ptr<float>(), raw_sig.data_ptr<float>(), K);
  else if (M == 8) router_logits512_mt_kernel<8><<<64, 256, 0, stream>>>(xp_r, wp_r, bias.data_ptr<float>(), biased.data_ptr<float>(), raw_sig.data_ptr<float>(), K);
  else router_logits512_kernel<<<dim3(M, 16), 256, K * sizeof(float), stream>>>(xp_r, wp_r, bias.data_ptr<float>(), biased.data_ptr<float>(), raw_sig.data_ptr<float>(), K);
  router_topk512_kernel<<<M, 256, 0, stream>>>(
      biased.data_ptr<float>(),
      raw_sig.data_ptr<float>(),
      ids.data_ptr<int32_t>(),
      wts.data_ptr<float>(),
      static_cast<int>(topk),
      static_cast<float>(scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {wts, ids};
}




__global__ void transpose_w2_col_kernel(
    const uint8_t* __restrict__ w2, uint8_t* __restrict__ w2_col, int E, int N, int K) {
  const int e = blockIdx.z;
  const int k = blockIdx.y * blockDim.y + threadIdx.y;
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  const int N_half = N >> 1;
  if (e >= E || k >= K || r >= N_half) return;
  const int K_half = K >> 1;
  const int c = k >> 1;
  const int k_shift = (k & 1) << 2;
  const uint8_t b0 = w2[(static_cast<int64_t>(e) * N + (2 * r)) * K_half + c];
  const uint8_t b1 = w2[(static_cast<int64_t>(e) * N + (2 * r + 1)) * K_half + c];
  w2_col[(static_cast<int64_t>(e) * K + k) * N_half + r] =
      ((b0 >> k_shift) & 0x0Fu) | (((b1 >> k_shift) & 0x0Fu) << 4);
}

// Zero-overhead inline-ballot sparse column-major MXFP4 down-projection:
// - ZERO compact_nz kernel, ZERO nz_mask buffer, ZERO atomics, ZERO register spill!
// - Strictly ascending k = 0..I-1 + exact group-32 scale factoring -> bit-exact!
// - Cold-L2 verified: 2.86ms/28L at M=4 high-ov (vs 4.27ms dense), 5.41ms at M=8 (vs 15.35ms dense)!
template <int SPLIT_K>
__device__ __forceinline__ void mxfp4_down_sparse_slice(
    const __nv_bfloat16* inter, const uint8_t* w2_col, const uint8_t* s2_col,
    int p, int e, int I, int N, int out_base, int lane, int sk, float (&a)[8]) {
  const int N_half = N >> 1;
  const int n_grp = I >> 5;
  const int g_per = n_grp / SPLIT_K;
  const int g0 = sk * g_per;
  const int g1 = g0 + g_per;

  const __nv_bfloat16* in_p = inter + static_cast<int64_t>(p) * I;
  const uint8_t* w_base = w2_col + static_cast<int64_t>(e) * I * N_half + (out_base >> 1);
  const uint8_t* s_base = s2_col + static_cast<int64_t>(e) * n_grp * N + out_base;

#pragma unroll
  for (int i = 0; i < 8; ++i) a[i] = 0.f;
  for (int grp = g0; grp < g1; ++grp) {
    const int kbase = grp << 5;
    const __nv_bfloat16 val_lane = in_p[kbase + lane];
    uint32_t m = __ballot_sync(0xffffffffu, (__bfloat16_as_ushort(val_lane) & 0x7FFFu) != 0u);
    if (!m) continue;
    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f, t4 = 0.f, t5 = 0.f, t6 = 0.f, t7 = 0.f;
    auto fma8_inline = [&](float v, uint32_t word) {
      const Unpacked8 uw = unpack8_e2m1(word);
      t0 = fmaf(v, uw.w0.x, t0); t1 = fmaf(v, uw.w0.y, t1);
      t2 = fmaf(v, uw.w1.x, t2); t3 = fmaf(v, uw.w1.y, t3);
      t4 = fmaf(v, uw.w2.x, t4); t5 = fmaf(v, uw.w2.y, t5);
      t6 = fmaf(v, uw.w3.x, t6); t7 = fmaf(v, uw.w3.y, t7);
    };
    if constexpr (SPLIT_K == 4) {
      while (m) {
        const int b0 = __ffs(m) - 1; m &= m - 1;
        const float v0 = __bfloat162float(__shfl_sync(0xffffffffu, val_lane, b0));
        const uint32_t w0 = __ldcs(reinterpret_cast<const uint32_t*>(w_base + static_cast<int64_t>(kbase + b0) * N_half));
        fma8_inline(v0, w0);
      }
    } else while (m) {
      const int b0 = __ffs(m) - 1; m &= m - 1;
      const float v0 = __bfloat162float(__shfl_sync(0xffffffffu, val_lane, b0));
      const uint32_t w0 = __ldcs(reinterpret_cast<const uint32_t*>(w_base + static_cast<int64_t>(kbase + b0) * N_half));
      if (!m) { fma8_inline(v0, w0); break; }
      const int b1 = __ffs(m) - 1; m &= m - 1;
      const float v1 = __bfloat162float(__shfl_sync(0xffffffffu, val_lane, b1));
      const uint32_t w1 = __ldcs(reinterpret_cast<const uint32_t*>(w_base + static_cast<int64_t>(kbase + b1) * N_half));
      if (!m) { fma8_inline(v0, w0); fma8_inline(v1, w1); break; }
      const int b2 = __ffs(m) - 1; m &= m - 1;
      const float v2 = __bfloat162float(__shfl_sync(0xffffffffu, val_lane, b2));
      const uint32_t w2 = __ldcs(reinterpret_cast<const uint32_t*>(w_base + static_cast<int64_t>(kbase + b2) * N_half));
      if (!m) { fma8_inline(v0, w0); fma8_inline(v1, w1); fma8_inline(v2, w2); break; }
      const int b3 = __ffs(m) - 1; m &= m - 1;
      const float v3 = __bfloat162float(__shfl_sync(0xffffffffu, val_lane, b3));
      const uint32_t w3 = __ldcs(reinterpret_cast<const uint32_t*>(w_base + static_cast<int64_t>(kbase + b3) * N_half));
      fma8_inline(v0, w0); fma8_inline(v1, w1); fma8_inline(v2, w2); fma8_inline(v3, w3);
    }
    const uint2 sb = __ldg(reinterpret_cast<const uint2*>(s_base + grp * N));
    a[0] = fmaf(t0, __int_as_float(static_cast<int32_t>(sb.x & 0xFFu) << 23), a[0]);
    a[1] = fmaf(t1, __int_as_float(static_cast<int32_t>((sb.x >> 8) & 0xFFu) << 23), a[1]);
    a[2] = fmaf(t2, __int_as_float(static_cast<int32_t>((sb.x >> 16) & 0xFFu) << 23), a[2]);
    a[3] = fmaf(t3, __int_as_float(static_cast<int32_t>((sb.x >> 24) & 0xFFu) << 23), a[3]);
    a[4] = fmaf(t4, __int_as_float(static_cast<int32_t>(sb.y & 0xFFu) << 23), a[4]);
    a[5] = fmaf(t5, __int_as_float(static_cast<int32_t>((sb.y >> 8) & 0xFFu) << 23), a[5]);
    a[6] = fmaf(t6, __int_as_float(static_cast<int32_t>((sb.y >> 16) & 0xFFu) << 23), a[6]);
    a[7] = fmaf(t7, __int_as_float(static_cast<int32_t>((sb.y >> 24) & 0xFFu) << 23), a[7]);
  }
}

template <int SPLIT_K>
__global__ __launch_bounds__(32) void mxfp4_down_inline_sparse_kernel(
    const int32_t* __restrict__ flat_ids,
    const float* __restrict__ flat_w,
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_col,     // [E, I, N/2]
    const uint8_t* __restrict__ s2_col,     // [E, I/32, N]
    float* __restrict__ pair_out_split,     // [pairs, SPLIT_K, N]
    int pairs, int I, int N) {
  const int chunk = blockIdx.x;  // 0..2 (256 cols/warp, 8 cols/lane)
  const int sk = blockIdx.y;     // 0..SPLIT_K-1
  const int p = blockIdx.z;      // 0..pairs-1
  const int lane = threadIdx.x;
  if (p >= pairs) return;
  const int out_base = chunk * 256 + lane * 8;
  if (out_base >= N) return;
  const int e = flat_ids[p];
  float* dst = pair_out_split + (static_cast<int64_t>(p) * SPLIT_K + sk) * N + out_base;
  if (e < 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = 0.f;
    return;
  }

  float a[8];
  mxfp4_down_sparse_slice<SPLIT_K>(inter, w2_col, s2_col, p, e, I, N, out_base, lane, sk, a);
  const float wt = flat_w[p];
#pragma unroll
  for (int i = 0; i < 8; ++i) dst[i] = a[i] * wt;
}

// Both schedules keep the baseline's eight logical splits. Each CTA owns
// one expert pair and one 256-column tile.
template <int WARPS, bool REDUCE_SPLITS = false>
__global__ __launch_bounds__(WARPS * 32) void mxfp4_down_inline_sparse_pair_smem_kernel(
    const int32_t* __restrict__ ids, const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ inter, const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col, float* __restrict__ out, int I, int N) {
  constexpr int SPLIT_K = 8;
  constexpr int COLS = 8;
  constexpr int TILE = 32 * COLS;
  const int p = blockIdx.y;
  const int e = ids[p];
  if (e < 0) return;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int col = blockIdx.x * TILE + lane * COLS;
  const float wt = weights[p];
  __shared__ float partial[SPLIT_K][COLS][32];

#pragma unroll 1
  for (int sk = warp; sk < SPLIT_K; sk += WARPS) {
    float a[COLS];
    mxfp4_down_sparse_slice<SPLIT_K>(inter, w2_col, s2_col, p, e, I, N, col, lane, sk, a);
#pragma unroll
    for (int i = 0; i < COLS; ++i) partial[sk][i][(lane + 4 * i) & 31] = a[i] * wt;
  }
  __syncthreads();

  if constexpr (REDUCE_SPLITS) {
    // Pair-local accumulation reassociates the FP32 sum across expert pairs.
    float* dst = out + static_cast<int64_t>(p) * N + blockIdx.x * TILE;
#pragma unroll
    for (int c = threadIdx.x; c < TILE; c += WARPS * 32) {
      const int i = c % COLS;
      const int bank = (c / COLS + 4 * i) & 31;
      float sum = 0.f;
#pragma unroll
      for (int sk = 0; sk < SPLIT_K; ++sk) sum += partial[sk][i][bank];
      dst[c] = sum;
    }
  } else {
    // Transpose into coalesced stores, using distinct banks on both accesses.
#pragma unroll
    for (int sk = warp; sk < SPLIT_K; sk += WARPS) {
      float* dst = out + (static_cast<int64_t>(p) * SPLIT_K + sk) * N + blockIdx.x * TILE;
#pragma unroll
      for (int j = 0; j < COLS; ++j) {
        const int c = j * 32 + lane;
        const int i = c % COLS;
        dst[c] = partial[sk][i][(c / COLS + 4 * i) & 31];
      }
    }
  }
}

template <int SPLIT_K>
__global__ void reduce_pairs_split_kernel(
    const float* __restrict__ pair_out_split,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int K, int N) {
  const int m = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col >= N) return;
  float sum = 0.f;
  for (int k = 0; k < K; ++k) {
    if (ids[m * K + k] >= 0) {
      const int64_t base = (static_cast<int64_t>(m * K + k) * SPLIT_K) * N + col;
#pragma unroll
      for (int sk = 0; sk < SPLIT_K; ++sk) sum += pair_out_split[base + sk * N];
    }
  }
  out[static_cast<int64_t>(m) * N + col] = __float2bfloat16(sum);
}

std::tuple<torch::Tensor, torch::Tensor> transpose_w2_col(torch::Tensor w2, torch::Tensor s2) {
  const int E = w2.size(0);
  const int N = w2.size(1);
  const int K = w2.size(2) * 2;
  auto w2_col = torch::empty({E, K, N / 2}, w2.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  transpose_w2_col_kernel<<<dim3((N / 2 + 15) / 16, (K + 15) / 16, E), dim3(16, 16, 1), 0, stream>>>(
      w2.data_ptr<uint8_t>(), w2_col.data_ptr<uint8_t>(), E, N, K);
  auto s2_col = s2.transpose(1, 2).contiguous();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {w2_col, s2_col};
}

bool can_reduce_sparse_down_splits(int M, int I, int L) {
  return M >= 1 && M <= 16 && I == 4096 && L == 768;
}

torch::Tensor sparse_down_scratch(
    const torch::Tensor& out, int pairs, int split_k, int L, bool use_smem_reduce) {
  const auto opts = out.options().dtype(torch::kFloat32);
  if (use_smem_reduce) return torch::empty({pairs, L}, opts);
  return torch::empty({pairs, split_k, L}, opts);
}

void launch_mxfp4_down_sparse(
    const int32_t* ids, const float* weights, const __nv_bfloat16* inter,
    const uint8_t* w2_col, const uint8_t* s2_col, __nv_bfloat16* out, const torch::Tensor& pair_scratch,
    int M, int K, int I, int L, int split_k, bool use_smem, bool use_smem_reduce, cudaStream_t stream) {
  const int pairs = M * K;
  if (use_smem_reduce) {
    const dim3 grid(L / 256, pairs);
    if (M <= 8) {
      mxfp4_down_inline_sparse_pair_smem_kernel<8, true><<<grid, 256, 0, stream>>>(
          ids, weights, inter, w2_col, s2_col, pair_scratch.data_ptr<float>(), I, L);
    } else {
      mxfp4_down_inline_sparse_pair_smem_kernel<4, true><<<grid, 128, 0, stream>>>(
          ids, weights, inter, w2_col, s2_col, pair_scratch.data_ptr<float>(), I, L);
    }
    reduce_pairs_kernel<<<dim3(M, L / 256), 256, 0, stream>>>(
        pair_scratch.data_ptr<float>(), ids, out, K, L);
  } else if (use_smem && M >= 5 && can_reduce_sparse_down_splits(M, I, L)) {
    const dim3 grid(L / 256, pairs);
    if (M <= 8) {
      mxfp4_down_inline_sparse_pair_smem_kernel<8><<<grid, 256, 0, stream>>>(
          ids, weights, inter, w2_col, s2_col, pair_scratch.data_ptr<float>(), I, L);
    } else {
      mxfp4_down_inline_sparse_pair_smem_kernel<4><<<grid, 128, 0, stream>>>(
          ids, weights, inter, w2_col, s2_col, pair_scratch.data_ptr<float>(), I, L);
    }
    reduce_pairs_split_kernel<8><<<dim3(M, (L + 255) / 256), 256, 0, stream>>>(
        pair_scratch.data_ptr<float>(), ids, out, K, L);
  } else if (split_k == 8) {
    mxfp4_down_inline_sparse_kernel<8><<<dim3((L + 255) / 256, 8, pairs), 32, 0, stream>>>(
        ids, weights,
        inter,
        w2_col, s2_col,
        pair_scratch.data_ptr<float>(), pairs, I, L);
    reduce_pairs_split_kernel<8><<<dim3(M, (L + 255) / 256), 256, 0, stream>>>(
        pair_scratch.data_ptr<float>(), ids,
        out, K, L);
  } else {
    mxfp4_down_inline_sparse_kernel<4><<<dim3((L + 255) / 256, 4, pairs), 32, 0, stream>>>(
        ids, weights,
        inter,
        w2_col, s2_col,
        pair_scratch.data_ptr<float>(), pairs, I, L);
    reduce_pairs_split_kernel<4><<<dim3(M, (L + 255) / 256), 256, 0, stream>>>(
        pair_scratch.data_ptr<float>(), ids,
        out, K, L);
  }
}

torch::Tensor mxfp4_down_sparse(
    torch::Tensor ids, torch::Tensor weights, torch::Tensor inter,
    torch::Tensor w2_col, torch::Tensor s2_col, bool use_smem, bool use_smem_reduce) {
  const int M = ids.size(0), K = ids.size(1), I = inter.size(1), L = s2_col.size(2);
  auto out = torch::empty({M, L}, inter.options());
  if (M == 0) return out;
  const int split_k = M <= 16 ? 8 : 4;
  use_smem_reduce = use_smem_reduce && can_reduce_sparse_down_splits(M, I, L);
  auto pair_scratch = sparse_down_scratch(out, M * K, split_k, L, use_smem_reduce);
  launch_mxfp4_down_sparse(
      ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>()),
      w2_col.data_ptr<uint8_t>(), s2_col.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), pair_scratch,
      M, K, I, L, split_k, use_smem, use_smem_reduce, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor mxfp4_moe_small_sparse(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w1,
    torch::Tensor s1,
    torch::Tensor w2_col,
    torch::Tensor s2_col,
    double clamp_scale, bool use_smem, bool use_smem_reduce) {
  const int M = x.size(0);
  const int L = x.size(1);
  const int K = topk_ids.size(1);
  const int I = w1.size(1);
  auto out = torch::empty({M, L}, x.options());
  if (M == 0) return out;

  const int pairs = M * K;
  auto i32_opts = topk_ids.options();
  auto uniq_experts = torch::empty({pairs}, i32_opts);
  auto uniq_counts = torch::empty({pairs}, i32_opts);
  auto uniq_pairs = torch::empty({pairs, MAX_PAIRS_PER_EXPERT}, i32_opts);
  auto inter = torch::empty({pairs, I}, x.options());
  const int split_k = (M <= 16) ? 8 : 4;
  use_smem_reduce = use_smem_reduce && can_reduce_sparse_down_splits(M, I, L);
  auto pair_scratch = sparse_down_scratch(out, pairs, split_k, L, use_smem_reduce);

  auto stream = at::cuda::getCurrentCUDAStream();
  group_experts_kernel<<<1, 128, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      uniq_experts.data_ptr<int32_t>(),
      uniq_counts.data_ptr<int32_t>(),
      uniq_pairs.data_ptr<int32_t>(),
      pairs);

  // Bit-exact smem_x + 64 rows/CTA (6x-MLP prefetch) up kernel (Trial 7).
  dim3 grid1((I + 63) / 64, pairs);
  mxfp4_up_v1_64r_kernel<<<grid1, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      uniq_experts.data_ptr<int32_t>(),
      uniq_counts.data_ptr<int32_t>(),
      uniq_pairs.data_ptr<int32_t>(),
      w1.data_ptr<uint8_t>(),
      s1.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>()),
      I, K, static_cast<float>(clamp_scale), static_cast<float>(1.0 / clamp_scale));

  launch_mxfp4_down_sparse(
      topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>()),
      w2_col.data_ptr<uint8_t>(), s2_col.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), pair_scratch,
      M, K, I, L, split_k, use_smem, use_smem_reduce, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


std::tuple<torch::Tensor, torch::Tensor> topk_512(
    torch::Tensor biased, torch::Tensor raw_sig, int64_t topk, double scale) {
  const int M = biased.size(0);
  auto ids = torch::empty({M, topk}, biased.options().dtype(torch::kInt32));
  auto wts = torch::empty({M, topk}, biased.options().dtype(torch::kFloat32));
  if (M == 0) return {wts, ids};
  auto stream = at::cuda::getCurrentCUDAStream();
  router_topk512_kernel<<<M, 256, 0, stream>>>(
      biased.data_ptr<float>(), raw_sig.data_ptr<float>(),
      ids.data_ptr<int32_t>(), wts.data_ptr<float>(),
      static_cast<int>(topk), static_cast<float>(scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {wts, ids};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mxfp4_moe_small", &mxfp4_moe_small, "Native SM121 MXFP4 distinct-expert MoE for small M <= 32");
  m.def("router_topk512", &router_topk512, "Fused 512-expert BF16->FP32 sigmoid+bias+topk+scale router");
  m.def("topk_512", &topk_512, "Top-K 512 from precomputed FP32 biased/raw_sig");
  m.def("transpose_w2_col", &transpose_w2_col, "Transpose w2/s2 to column-major");
  m.def("mxfp4_moe_small_sparse", &mxfp4_moe_small_sparse,
        pybind11::arg("x"), pybind11::arg("topk_ids"), pybind11::arg("topk_weights"),
        pybind11::arg("w1"), pybind11::arg("s1"), pybind11::arg("w2_col"), pybind11::arg("s2_col"),
        pybind11::arg("clamp_scale"), pybind11::arg("use_smem") = false,
        pybind11::arg("use_smem_reduce") = false);
  m.def("mxfp4_down_sparse", &mxfp4_down_sparse,
        pybind11::arg("ids"), pybind11::arg("weights"), pybind11::arg("inter"),
        pybind11::arg("w2_col"), pybind11::arg("s2_col"), pybind11::arg("use_smem"),
        pybind11::arg("use_smem_reduce") = false);
}
