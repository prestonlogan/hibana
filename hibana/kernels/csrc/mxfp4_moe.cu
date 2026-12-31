// Native MXFP4 routed experts for NemoChonk decode, verify & prefill on GB10 (SM120/SM121):
//   w1 [E, I, K/2] uint8 (E2M1, low nibble first) + s1 [E, I, K/32] uint8 (UE8M0, linear or 128x4 swizzled)
//   clamped_relu2(clamp_scale=16.0): relu(bf16(16 * tanh(bf16(x) / 16)))^2
//   w2 [E, K, I/2] uint8 + s2 [E, K, I/32] uint8
//   Deterministic weighted sum in selection order over [M, topk] pairs.
//
// Small-M (M <= 64, M*topk <= 1024, E <= 1024):
//   - SM120/SM121 Tensor Core W4A8 path (K % 128 == 0 && I % 128 == 0):
//       Uses mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0
//       with compact GPU-built expert plan + MXFP8 x quant + fused clamped_relu2->MXFP8 epilogue + PDL.
//   - BF16-act / scalar fallback path (M <= 8, !allow_w4a8 or non-128-aligned dims):
//       Dequantizes E2M1 + E8M0 (linear or 128x4 swizzled) in registers.
//
// Large-M prefill (M > 64):
//   - Zero-CPU-sync GPU-only mxfp4_plan_padded4 (upper-bounded static buffers).
//   - Multi-row vectorized grouped_quant_mxfp8_cuda with coalesced uint32_t scale writes.
//   - Vectorized multi-row mxfp4_combine_sorted_cuda.
//   - Chunked in-place swizzle_sfb_128x4_inplace_cuda (<= 2 MB transient, 0 persistent UMA).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace {

constexpr int kWarps = 8;
constexpr int kRowsPerWarp = 4;
constexpr int kBlockRows = kWarps * kRowsPerWarp;  // 32 output rows per block (scalar fallback)
constexpr int kPass = 8;                           // pairs per pass (BF16-activation kernel)
constexpr int kTileElems = 1024;                   // 32 groups of 32 elements staged per K-tile
constexpr int kMaxBitmapWords = 32;                // supports up to 1024 experts
constexpr int kMaxPairs = 1024;                    // supports up to M*topk <= 1024

// SM120/SM121 Tensor Core small-M constants
constexpr int kTcPass = 16;      // pairs per pass (up to 2 n8 MMA tiles)
constexpr int kTcKChunk = 128;   // 4 k32 MMA steps per K-chunk
constexpr int kTcQStride = 144;  // 128 + 16 padding bytes to eliminate SMEM bank conflicts

__device__ __forceinline__ void grid_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void grid_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
  return e == 0 ? 0.0f : __int_as_float(static_cast<int>(e) << 23);
}

__device__ __forceinline__ float clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
  x = __bfloat162float(__float2bfloat16_rn(x));  // the prefill path activates the BF16 output of w1
  if (x <= 0.0f) return 0.0f;
  const float c = clamp_scale * tanhf(x * inv_clamp_scale);
  const float cb = __bfloat162float(__float2bfloat16_rn(c));
  return cb > 0.0f ? (cb * cb) : 0.0f;
}

__device__ __forceinline__ uint8_t swizzled_sf_read(
    const uint8_t* __restrict__ S, int e, int row, int g, int N_dim, int n_groups) {
  const int64_t tile_idx =
      (static_cast<int64_t>(e) * (N_dim >> 7) + (row >> 7)) * (n_groups >> 2) + (g >> 2);
  return __ldcs(S + tile_idx * 512 + (row & 31) * 16 + ((row >> 5) & 3) * 4 + (g & 3));
}

__device__ __forceinline__ uint32_t swizzled_sf_read_u32(
    const uint8_t* __restrict__ S, int e, int row, int gt, int N_dim, int n_groups) {
  const int64_t tile_idx =
      (static_cast<int64_t>(e) * (N_dim >> 7) + (row >> 7)) * (n_groups >> 2) + gt;
  return __ldcs(reinterpret_cast<const uint32_t*>(
      S + tile_idx * 512 + (row & 31) * 16 + ((row >> 5) & 3) * 4));
}

// -----------------------------------------------------------------------------
// Scalar fallback path (also handles K/I % 128 != 0 and scales_swizzled)
// -----------------------------------------------------------------------------

struct Plan {
  unsigned used[kMaxBitmapWords];
  int D;
};

__device__ __forceinline__ void plan_build(const int32_t* __restrict__ ids, int P, int E, Plan& pl) {
  const int words = (E + 31) >> 5;
  if (threadIdx.x < words) pl.used[threadIdx.x] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < P; i += blockDim.x) {
    const int e = __ldg(ids + i);
    if (e >= 0 && e < E) atomicOr(pl.used + (e >> 5), 1u << (e & 31));
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int d = 0;
    for (int w = 0; w < words; ++w) d += __popc(pl.used[w]);
    pl.D = d;
  }
  __syncthreads();
}

__device__ __forceinline__ int plan_expert(const Plan& pl, int d, int E) {
  const int words = (E + 31) >> 5;
  int w = 0;
  for (; w < words; ++w) {
    const int c = __popc(pl.used[w]);
    if (d < c) break;
    d -= c;
  }
  return 32 * w + __fns(pl.used[w], 0, d + 1);
}

__device__ __forceinline__ int plan_pairs(const int32_t* __restrict__ ids, int P, int e, int* list, int* count) {
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    int n = 0;
    for (int i0 = 0; i0 < P; i0 += 32) {
      const int i = i0 + lane;
      const bool hit = i < P && __ldg(ids + i) == e;
      const unsigned b = __ballot_sync(0xffffffffu, hit);
      if (hit) list[n + __popc(b & ((1u << lane) - 1u))] = i;
      n += __popc(b);
    }
    if (lane == 0) *count = n;
  }
  __syncthreads();
  return *count;
}

__device__ __forceinline__ void group_dot_pass(
    const uint4& w_bytes, float scale, const __nv_bfloat16 (*x_smem)[kTileElems], int local_off, int cols,
    float (&acc)[kPass]) {
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w_bytes);
  float w_f[32];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(wb[i], __NV_E2M1);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    w_f[2 * i] = f.x;
    w_f[2 * i + 1] = f.y;
  }
  for (int c = 0; c < cols; ++c) {
    const uint4* xp = reinterpret_cast<const uint4*>(x_smem[c] + local_off);
    float gdot = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 xv = xp[q];
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(xb[j]);
        gdot = fmaf(w_f[8 * q + 2 * j], xf.x, gdot);
        gdot = fmaf(w_f[8 * q + 2 * j + 1], xf.y, gdot);
      }
    }
    acc[c] = fmaf(gdot, scale, acc[c]);
  }
}

struct MoeParams {
  const __nv_bfloat16* x;     // [M, K]
  const int32_t* ids;         // [M, topk]
  const float* weights;       // [M, topk]
  const uint8_t *w1, *s1;     // [E, I, K/2], [E, I, K/32]
  const uint8_t *w2, *s2;     // [E, K, I/2], [E, K, I/32]
  __nv_bfloat16* h;           // [P, I]
  __nv_bfloat16* y_pairs;     // [P, K]
  __nv_bfloat16* out;         // [M, K]
  int M, E, K, I, topk, P;
  float clamp_scale, inv_clamp_scale;
};

template <bool kIsUp, bool kSwizzled>
__global__ void __launch_bounds__(kWarps * 32) mxfp4_expert_kernel(const MoeParams p) {
  __shared__ __align__(16) __nv_bfloat16 act_smem[kPass][kTileElems];
  __shared__ Plan pl;
  __shared__ int list[kMaxPairs];
  __shared__ int count;

  grid_wait();
  plan_build(p.ids, p.P, p.E, pl);

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_warp = lane >> 3;  // 0..3
  const int lane_in_row = lane & 7;   // 0..7
  const int out_row = blockIdx.x * kBlockRows + warp * kRowsPerWarp + row_in_warp;

  const int N_dim = kIsUp ? p.I : p.K;
  const int K_dim = kIsUp ? p.K : p.I;
  const int num_groups = K_dim >> 5;
  const uint8_t* W = kIsUp ? p.w1 : p.w2;
  const uint8_t* S = kIsUp ? p.s1 : p.s2;
  const int64_t row_w_stride = K_dim >> 1;
  const int64_t row_s_stride = num_groups;

  for (int d = blockIdx.y; d < pl.D; d += gridDim.y) {
    const int e = plan_expert(pl, d, p.E);
    const int n = plan_pairs(p.ids, p.P, e, list, &count);
    const int64_t global_row = static_cast<int64_t>(e) * N_dim + out_row;
    const uint8_t* w_row = W + global_row * row_w_stride;
    const uint8_t* s_row = S + global_row * row_s_stride;

    for (int base = 0; base < n; base += kPass) {
      const int cols = min(kPass, n - base);
      float acc[kPass];
#pragma unroll
      for (int c = 0; c < kPass; ++c) acc[c] = 0.0f;

      for (int k0 = 0; k0 < K_dim; k0 += kTileElems) {
        const int tile_elems = min(kTileElems, K_dim - k0);
        const int tile_groups = tile_elems >> 5;
        const int g0 = k0 >> 5;

        for (int i = threadIdx.x; i < cols * (tile_elems >> 3); i += blockDim.x) {
          const int c = i / (tile_elems >> 3);
          const int vec = i % (tile_elems >> 3);
          const int pair_idx = list[base + c];
          const __nv_bfloat16* src = kIsUp ? (p.x + static_cast<int64_t>(pair_idx / p.topk) * p.K + k0)
                                           : (p.h + static_cast<int64_t>(pair_idx) * p.I + k0);
          *reinterpret_cast<uint4*>(act_smem[c] + vec * 8) = *reinterpret_cast<const uint4*>(src + vec * 8);
        }
        __syncthreads();

        if (out_row < N_dim) {
          for (int lg = lane_in_row; lg < tile_groups; lg += 8) {
            const int g = g0 + lg;
            const uint4 wb = __ldcs(reinterpret_cast<const uint4*>(w_row + g * 16));
            uint8_t s_byte;
            if constexpr (kSwizzled) {
              s_byte = swizzled_sf_read(S, e, out_row, g, N_dim, num_groups);
            } else {
              s_byte = __ldcs(s_row + g);
            }
            const float sc = e8m0_to_f32(s_byte);
            group_dot_pass(wb, sc, act_smem, lg * 32, cols, acc);
          }
        }
        __syncthreads();
      }

      if (out_row < N_dim) {
        for (int c = 0; c < cols; ++c) {
          float v = acc[c];
          v += __shfl_xor_sync(0xffffffffu, v, 4);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          if (lane_in_row == 0) {
            const int pair_idx = list[base + c];
            if constexpr (kIsUp) {
              const float act = clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
              p.h[static_cast<int64_t>(pair_idx) * p.I + out_row] = __float2bfloat16_rn(act);
            } else {
              p.y_pairs[static_cast<int64_t>(pair_idx) * p.K + out_row] = __float2bfloat16_rn(v);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

// -----------------------------------------------------------------------------
// SM120/SM121 Block-Scaled Tensor Core Small-M MoE (W4A8: e2m1 x e4m3, ue8m0)
// -----------------------------------------------------------------------------

struct TcMoeParams {
  const __nv_bfloat16* x;   // [M, K]
  const int32_t* ids;       // [M, topk]
  const float* weights;     // [M, topk]
  const uint8_t *w1, *s1;   // [E, I, K/2], [E, I, K/32]
  const uint8_t *w2, *s2;   // [E, K, I/2], [E, K, I/32]
  uint8_t *xq, *xs;         // [M, K] e4m3, [M, K/32] ue8m0
  uint8_t *hq, *hs;         // [P, I] e4m3, [P, I/32] ue8m0
  __nv_bfloat16* y_pairs;   // [P, K]
  __nv_bfloat16* out;       // [M, K]
  int32_t* plan_buf;        // [1 + E + (E+1) + P]: D, active_exp[E], exp_offsets[E+1], pair_list[P]
  int M, E, K, I, topk, P;
  float clamp_scale, inv_clamp_scale;
};

__device__ __forceinline__ uint4 tc_quad_transpose(uint4 v, int t) {
  const bool hb = (t & 2) != 0, lb = (t & 1) != 0;
  const uint32_t k0 = hb ? v.z : v.x, k1 = hb ? v.w : v.y;
  const uint32_t r0 = __shfl_xor_sync(0xffffffffu, hb ? v.x : v.z, 2);
  const uint32_t r1 = __shfl_xor_sync(0xffffffffu, hb ? v.y : v.w, 2);
  const uint32_t u00 = hb ? r0 : k0, u01 = hb ? r1 : k1, u10 = hb ? k0 : r0, u11 = hb ? k1 : r1;
  const uint32_t s0 = __shfl_xor_sync(0xffffffffu, lb ? u00 : u01, 1);
  const uint32_t s1 = __shfl_xor_sync(0xffffffffu, lb ? u10 : u11, 1);
  const uint32_t m0 = lb ? u01 : u00, m1 = lb ? u11 : u10;
  return lb ? make_uint4(s0, m0, s1, m1) : make_uint4(m0, s0, m1, s1);
}

// Re-pack 16 bytes (32 E2M1 nibbles) loaded for step t so quad_transpose produces
// {lo16 = nibbles [4*t'..4*t'+3], hi16 = nibbles [16+4*t'..16+4*t'+3]} in lane t'.
__device__ __forceinline__ uint4 tc_prepack_e2m1(const uint4 u) {
  return make_uint4(
      (u.x & 0x0000FFFFu) | (u.z << 16),
      (u.x >> 16) | (u.z & 0xFFFF0000u),
      (u.y & 0x0000FFFFu) | (u.w << 16),
      (u.y >> 16) | (u.w & 0xFFFF0000u));
}

// Unpack 4 E2M1 nibbles in low 16 bits of w16 into 4 bytes shifted left by 2 (0b00ABCD00).
__device__ __forceinline__ uint32_t tc_unpack_e2m1_x4(uint32_t w16) {
  const uint32_t t = (w16 & 0x00FFu) | ((w16 & 0xFF00u) << 8);
  return ((t & 0x000F000Fu) << 2) | ((t & 0x00F000F0u) << 6);
}

__device__ __forceinline__ void tc_mma_w4a8(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint8_t sfa0, uint8_t sfb0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const uint16_t z = 0;
  const uint32_t sfa = static_cast<uint32_t>(sfa0);
  const uint32_t sfb = static_cast<uint32_t>(sfb0);
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
#endif
}

__device__ __forceinline__ int tc_e8m0_from_amax(float mx, float& inv) {
  const float raw = mx * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw);
  const int exp = (bits >> 23) & 0xFF;
  const uint32_t mant = bits & 0x7FFFFFu;
  const bool round_up = (mant != 0u) && ((exp != 0) || (mant > 0x400000u));
  const int e8m0 = (raw == 0.0f) ? 0 : min(exp + (round_up ? 1 : 0), 254);
  inv = (e8m0 == 0) ? 0.0f : __int_as_float((254 - e8m0) << 23);
  return e8m0;
}

template <bool kSwizzled>
__device__ __forceinline__ void tc_mma_e2m1_tile16(
    float (&acc0)[4], float (&acc1)[4],
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    int e, int row0, int N_dim, int64_t row_w_stride, int n_groups,
    int k0, int cols, int g, int t,
    const uint8_t (&act_q)[kTcPass][kTcQStride], const uint8_t (&act_s)[kTcPass][4]) {
  const int gt = k0 >> 5;
  const int gt4 = k0 >> 7;
  const int64_t k_byte_off = (k0 >> 1) + t * 16;
  const int r0 = row0 + g;
  const int r1 = r0 + 8;
  const uint4 u0 = __ldcs(reinterpret_cast<const uint4*>(
      W + (static_cast<int64_t>(e) * N_dim + r0) * row_w_stride + k_byte_off));
  const uint4 u1 = __ldcs(reinterpret_cast<const uint4*>(
      W + (static_cast<int64_t>(e) * N_dim + r1) * row_w_stride + k_byte_off));
  const uint4 q0 = tc_quad_transpose(tc_prepack_e2m1(u0), t);
  const uint4 q1 = tc_quad_transpose(tc_prepack_e2m1(u1), t);

  const int s_row = row0 + 8 * (t & 1) + g;
  uint32_t s4_a;
  if constexpr (kSwizzled) {
    s4_a = swizzled_sf_read_u32(S, e, s_row, gt4, N_dim, n_groups);
  } else {
    s4_a = __ldcs(reinterpret_cast<const uint32_t*>(
        S + (static_cast<int64_t>(e) * N_dim + s_row) * n_groups + gt));
  }

  const uint32_t q0_arr[4] = {q0.x, q0.y, q0.z, q0.w};
  const uint32_t q1_arr[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint32_t w0_packed = q0_arr[s];
    const uint32_t w1_packed = q1_arr[s];
    const uint32_t a0 = tc_unpack_e2m1_x4(w0_packed & 0xFFFFu);
    const uint32_t a2 = tc_unpack_e2m1_x4(w0_packed >> 16);
    const uint32_t a1 = tc_unpack_e2m1_x4(w1_packed & 0xFFFFu);
    const uint32_t a3 = tc_unpack_e2m1_x4(w1_packed >> 16);
    const uint8_t sfa = static_cast<uint8_t>((s4_a >> (8 * s)) & 0xFFu);
    {
      const bool v0 = (g < cols);
      const uint32_t b0 = v0 ? *reinterpret_cast<const uint32_t*>(act_q[g] + s * 32 + 4 * t) : 0u;
      const uint32_t b1 = v0 ? *reinterpret_cast<const uint32_t*>(act_q[g] + s * 32 + 16 + 4 * t) : 0u;
      tc_mma_w4a8(acc0, a0, a1, a2, a3, b0, b1, sfa, v0 ? act_s[g][s] : 127);
    }
    if (cols > 8) {
      const int cg = 8 + g;
      const bool v1 = (cg < cols);
      const uint32_t b0 = v1 ? *reinterpret_cast<const uint32_t*>(act_q[cg] + s * 32 + 4 * t) : 0u;
      const uint32_t b1 = v1 ? *reinterpret_cast<const uint32_t*>(act_q[cg] + s * 32 + 16 + 4 * t) : 0u;
      tc_mma_w4a8(acc1, a0, a1, a2, a3, b0, b1, sfa, v1 ? act_s[cg][s] : 127);
    }
  }
}

// Kernel 0: Block 0..M-1 quantize x[r] -> xq[r], xs[r]; Block M builds compact GPU plan in plan_buf.
__global__ void __launch_bounds__(128) tc_plan_and_quant_x_kernel(const TcMoeParams p) {
  const int tid = threadIdx.x;

  if (blockIdx.x == static_cast<unsigned>(p.M)) {
    __shared__ uint32_t used[kMaxBitmapWords];
    __shared__ int32_t exp_slot[1024];
    __shared__ int32_t active_exp[1024];
    __shared__ int32_t counts[1024];
    __shared__ int32_t offsets[1025];
    __shared__ int32_t cursor[1024];
    __shared__ int32_t pair_list[kMaxPairs];
    __shared__ int D_smem;

    const int words = (p.E + 31) >> 5;
    if (tid < words) used[tid] = 0u;
    for (int e = tid; e < p.E; e += 128) exp_slot[e] = -1;
    __syncthreads();

    for (int i = tid; i < p.P; i += 128) {
      const int e = __ldg(p.ids + i);
      if (e >= 0 && e < p.E) atomicOr(used + (e >> 5), 1u << (e & 31));
    }
    __syncthreads();

    if (tid < 32) {
      uint32_t u = (tid < words) ? used[tid] : 0u;
      const int pop = __popc(u);
      int pref = pop;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, pref, off);
        if (tid >= off) pref += v;
      }
      int pos = pref - pop;
      const int total_d = __shfl_sync(0xffffffffu, pref, 31);
      if (tid == 0) D_smem = total_d;
      while (u) {
        const int b = __ffs(u) - 1;
        u &= (u - 1u);
        const int e = (tid << 5) + b;
        active_exp[pos] = e;
        exp_slot[e] = pos;
        ++pos;
      }
    }
    __syncthreads();

    const int D = D_smem;
    for (int d = tid; d < D; d += 128) counts[d] = 0;
    __syncthreads();

    for (int i = tid; i < p.P; i += 128) {
      const int e = __ldg(p.ids + i);
      if (e >= 0 && e < p.E) atomicAdd(counts + exp_slot[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
      int32_t acc = 0;
      for (int d = 0; d < D; ++d) {
        offsets[d] = acc;
        cursor[d] = acc;
        acc += counts[d];
      }
      offsets[D] = acc;
    }
    __syncthreads();

    for (int i = tid; i < p.P; i += 128) {
      const int e = __ldg(p.ids + i);
      if (e >= 0 && e < p.E) {
        const int pos = atomicAdd(cursor + exp_slot[e], 1);
        pair_list[pos] = i;
      }
    }
    __syncthreads();

    int32_t* out_active = p.plan_buf + 1;
    int32_t* out_offsets = out_active + p.E;
    int32_t* out_pairs = out_offsets + (p.E + 1);
    if (tid == 0) p.plan_buf[0] = D;
    for (int d = tid; d < D; d += 128) out_active[d] = active_exp[d];
    for (int d = tid; d <= D; d += 128) out_offsets[d] = offsets[d];
    const int total_pairs = offsets[D];
    for (int i = tid; i < total_pairs; i += 128) out_pairs[i] = pair_list[i];
  } else {
    const int r = static_cast<int>(blockIdx.x);
    const int n_groups = p.K >> 5;
    const int sub = tid & 3;
    const __nv_bfloat16* row_x = p.x + static_cast<int64_t>(r) * p.K;
    uint8_t* row_xq = p.xq + static_cast<int64_t>(r) * p.K;
    uint8_t* row_xs = p.xs + static_cast<int64_t>(r) * n_groups;

    for (int g = tid >> 2; g < n_groups; g += 32) {
      const int col = g * 32 + sub * 8;
      const uint4 ld = *reinterpret_cast<const uint4*>(row_x + col);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ld);
      float vals[8];
      float mx = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        vals[2 * i + 0] = f.x;
        vals[2 * i + 1] = f.y;
        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
      const uint32_t quad_mask = 0xfu << ((tid & 31) & ~3);
      mx = fmaxf(mx, __shfl_xor_sync(quad_mask, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(quad_mask, mx, 2));
      float inv;
      const int e8m0 = tc_e8m0_from_amax(mx, inv);

      uint16_t fp8x2[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float v0 = fminf(fmaxf(vals[2 * i + 0] * inv, -448.0f), 448.0f);
        const float v1 = fminf(fmaxf(vals[2 * i + 1] * inv, -448.0f), 448.0f);
        fp8x2[i] = static_cast<uint16_t>(
            __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
      }
      uint2 st;
      st.x = static_cast<uint32_t>(fp8x2[0]) | (static_cast<uint32_t>(fp8x2[1]) << 16);
      st.y = static_cast<uint32_t>(fp8x2[2]) | (static_cast<uint32_t>(fp8x2[3]) << 16);
      *reinterpret_cast<uint2*>(row_xq + col) = st;
      if (sub == 0) row_xs[g] = static_cast<uint8_t>(e8m0);
    }
  }
}

// Kernel 1: Up projection W1 [E, I, K/2] x Xq [M, K] -> clamped_relu2 -> Hq [P, I] e4m3 + Hs [P, I/32] ue8m0
// 4 warps/CTA, each warp computes 32 consecutive rows (1 full MXFP8 scale group!) -> 128 rows/CTA.
template <bool kSwizzled>
__global__ void __launch_bounds__(128) tc_mxfp4_up_kernel(const TcMoeParams p) {
  const int D = p.plan_buf[0];
  if (D <= 0) return;

  __shared__ __align__(16) uint8_t act_q[kTcPass][kTcQStride];
  __shared__ uint8_t act_s[kTcPass][4];
  __shared__ int32_t pair_s[kTcPass];
  __shared__ __align__(16) uint8_t out_q[4][kTcPass][32];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int32_t* active_exp = p.plan_buf + 1;
  const int32_t* offsets = active_exp + p.E;
  const int32_t* pair_list = offsets + (p.E + 1);

  const int n_groups_k = p.K >> 5;
  const int n_groups_i = p.I >> 5;
  const int64_t row_w_stride = p.K >> 1;
  const int warp_row0 = static_cast<int>(blockIdx.x) * 128 + warp * 32;
  if (warp_row0 >= p.I) return;

  for (int d = static_cast<int>(blockIdx.y); d < D; d += static_cast<int>(gridDim.y)) {
    const int e = active_exp[d];
    const int start = offsets[d];
    const int end = offsets[d + 1];
    const int n = end - start;

    for (int base = 0; base < n; base += kTcPass) {
      const int cols = min(kTcPass, n - base);
      if (threadIdx.x < static_cast<unsigned>(cols)) {
        pair_s[threadIdx.x] = pair_list[start + base + threadIdx.x];
      }
      __syncthreads();

      float acc[2][2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[m][nt][r] = 0.0f;

      for (int k0 = 0; k0 < p.K; k0 += kTcKChunk) {
        // Cooperative load of cols x 128 E4M3 bytes and cols x 4 UE8M0 bytes across 128 threads
        for (int idx = threadIdx.x; idx < cols * 8; idx += 128) {
          const int c = idx >> 3;
          const int seg = idx & 7;  // 16 bytes each
          const int tok = pair_s[c] / p.topk;
          *reinterpret_cast<uint4*>(act_q[c] + seg * 16) =
              *reinterpret_cast<const uint4*>(p.xq + static_cast<int64_t>(tok) * p.K + k0 + seg * 16);
        }
        if (threadIdx.x < static_cast<unsigned>(cols)) {
          const int tok = pair_s[threadIdx.x] / p.topk;
          *reinterpret_cast<uint32_t*>(act_s[threadIdx.x]) =
              *reinterpret_cast<const uint32_t*>(p.xs + static_cast<int64_t>(tok) * n_groups_k + (k0 >> 5));
        }
        __syncthreads();

#pragma unroll
        for (int m = 0; m < 2; ++m) {
          tc_mma_e2m1_tile16<kSwizzled>(
              acc[m][0], acc[m][1], p.w1, p.s1, e, warp_row0 + m * 16, p.I, row_w_stride, n_groups_k,
              k0, cols, g, t, act_q, act_s);
        }
        __syncthreads();
      }

      // Epilogue: clamped_relu2(16.0) + inline MXFP8 quantize per 32-element group (1 group/warp!)
      const int g_out = warp_row0 >> 5;
      const int nt_count = (cols > 8) ? 2 : 1;
      for (int nt = 0; nt < nt_count; ++nt) {
        const int c_even = nt * 8 + 2 * t;
        const int c_odd = c_even + 1;
        float vals_e[4] = {
            clamped_relu2(acc[0][nt][0], p.clamp_scale, p.inv_clamp_scale),
            clamped_relu2(acc[0][nt][2], p.clamp_scale, p.inv_clamp_scale),
            clamped_relu2(acc[1][nt][0], p.clamp_scale, p.inv_clamp_scale),
            clamped_relu2(acc[1][nt][2], p.clamp_scale, p.inv_clamp_scale),
        };
        float vals_o[4] = {
            clamped_relu2(acc[0][nt][1], p.clamp_scale, p.inv_clamp_scale),
            clamped_relu2(acc[0][nt][3], p.clamp_scale, p.inv_clamp_scale),
            clamped_relu2(acc[1][nt][1], p.clamp_scale, p.inv_clamp_scale),
            clamped_relu2(acc[1][nt][3], p.clamp_scale, p.inv_clamp_scale),
        };

        float mx_e = fmaxf(fmaxf(fabsf(vals_e[0]), fabsf(vals_e[1])), fmaxf(fabsf(vals_e[2]), fabsf(vals_e[3])));
        float mx_o = fmaxf(fmaxf(fabsf(vals_o[0]), fabsf(vals_o[1])), fmaxf(fabsf(vals_o[2]), fabsf(vals_o[3])));
        mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 4));
        mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 8));
        mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 16));
        mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 4));
        mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 8));
        mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 16));

        float inv_e, inv_o;
        const int e8m0_e = tc_e8m0_from_amax(mx_e, inv_e);
        const int e8m0_o = tc_e8m0_from_amax(mx_o, inv_o);

        auto quant_store_4 = [&](int c, const float (&v)[4], float inv, int e8m0) {
          if (c >= cols) return;
          const uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
              make_float2(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f), fminf(fmaxf(v[1] * inv, -448.0f), 448.0f)),
              __NV_SATFINITE, __NV_E4M3));
          const uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
              make_float2(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f), fminf(fmaxf(v[3] * inv, -448.0f), 448.0f)),
              __NV_SATFINITE, __NV_E4M3));
          out_q[warp][c][g] = static_cast<uint8_t>(p01 & 0xFFu);
          out_q[warp][c][g + 8] = static_cast<uint8_t>(p01 >> 8);
          out_q[warp][c][g + 16] = static_cast<uint8_t>(p23 & 0xFFu);
          out_q[warp][c][g + 24] = static_cast<uint8_t>(p23 >> 8);
          if (g == 0) {
            p.hs[static_cast<int64_t>(pair_s[c]) * n_groups_i + g_out] = static_cast<uint8_t>(e8m0);
          }
        };
        quant_store_4(c_even, vals_e, inv_e, e8m0_e);
        quant_store_4(c_odd, vals_o, inv_o, e8m0_o);
        __syncwarp();

        const int local_c_end = min(8, cols - nt * 8);
        if (lane < local_c_end * 2) {
          const int c = nt * 8 + (lane >> 1);
          const int half = (lane & 1) * 16;
          *reinterpret_cast<uint4*>(p.hq + static_cast<int64_t>(pair_s[c]) * p.I + warp_row0 + half) =
              *reinterpret_cast<const uint4*>(out_q[warp][c] + half);
        }
        __syncwarp();
      }
      __syncthreads();
    }
  }
}

// Kernel 2: Down projection W2 [E, K, I/2] x Hq [P, I] -> Y_pairs [P, K] BF16
// 4 warps/CTA, 16 rows per warp -> 64 rows/CTA.
template <bool kSwizzled>
__global__ void __launch_bounds__(128) tc_mxfp4_down_kernel(const TcMoeParams p) {
  const int D = p.plan_buf[0];
  if (D <= 0) return;

  __shared__ __align__(16) uint8_t act_q[kTcPass][kTcQStride];
  __shared__ uint8_t act_s[kTcPass][4];
  __shared__ int32_t pair_s[kTcPass];
  __shared__ __align__(16) __nv_bfloat16 out_bf[4][kTcPass][16];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int32_t* active_exp = p.plan_buf + 1;
  const int32_t* offsets = active_exp + p.E;
  const int32_t* pair_list = offsets + (p.E + 1);

  const int n_groups_i = p.I >> 5;
  const int64_t row_w_stride = p.I >> 1;
  const int warp_row0 = static_cast<int>(blockIdx.x) * 64 + warp * 16;
  if (warp_row0 >= p.K) return;

  for (int d = static_cast<int>(blockIdx.y); d < D; d += static_cast<int>(gridDim.y)) {
    const int e = active_exp[d];
    const int start = offsets[d];
    const int end = offsets[d + 1];
    const int n = end - start;

    for (int base = 0; base < n; base += kTcPass) {
      const int cols = min(kTcPass, n - base);
      if (threadIdx.x < static_cast<unsigned>(cols)) {
        pair_s[threadIdx.x] = pair_list[start + base + threadIdx.x];
      }
      __syncthreads();

      float acc[2][4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[nt][r] = 0.0f;

      for (int k0 = 0; k0 < p.I; k0 += kTcKChunk) {
        for (int idx = threadIdx.x; idx < cols * 8; idx += 128) {
          const int c = idx >> 3;
          const int seg = idx & 7;
          const int pair_idx = pair_s[c];
          *reinterpret_cast<uint4*>(act_q[c] + seg * 16) =
              *reinterpret_cast<const uint4*>(p.hq + static_cast<int64_t>(pair_idx) * p.I + k0 + seg * 16);
        }
        if (threadIdx.x < static_cast<unsigned>(cols)) {
          const int pair_idx = pair_s[threadIdx.x];
          *reinterpret_cast<uint32_t*>(act_s[threadIdx.x]) =
              *reinterpret_cast<const uint32_t*>(p.hs + static_cast<int64_t>(pair_idx) * n_groups_i + (k0 >> 5));
        }
        __syncthreads();

        tc_mma_e2m1_tile16<kSwizzled>(
            acc[0], acc[1], p.w2, p.s2, e, warp_row0, p.K, row_w_stride, n_groups_i,
            k0, cols, g, t, act_q, act_s);
        __syncthreads();
      }

      const int nt_count = (cols > 8) ? 2 : 1;
      for (int nt = 0; nt < nt_count; ++nt) {
        const int c_even = nt * 8 + 2 * t;
        const int c_odd = c_even + 1;
        if (c_even < cols) {
          out_bf[warp][c_even][g] = __float2bfloat16_rn(acc[nt][0]);
          out_bf[warp][c_even][g + 8] = __float2bfloat16_rn(acc[nt][2]);
        }
        if (c_odd < cols) {
          out_bf[warp][c_odd][g] = __float2bfloat16_rn(acc[nt][1]);
          out_bf[warp][c_odd][g + 8] = __float2bfloat16_rn(acc[nt][3]);
        }
        __syncwarp();
        const int local_c_end = min(8, cols - nt * 8);
        if (lane < local_c_end * 2) {
          const int c = nt * 8 + (lane >> 1);
          const int half = (lane & 1) * 8;
          *reinterpret_cast<uint4*>(p.y_pairs + static_cast<int64_t>(pair_s[c]) * p.K + warp_row0 + half) =
              *reinterpret_cast<const uint4*>(out_bf[warp][c] + half);
        }
        __syncwarp();
      }
      __syncthreads();
    }
  }
}

// -----------------------------------------------------------------------------
// Exact BF16-activation x MXFP4 Tensor Core Small-M MoE (SM80+, mma.m16n8k16.bf16)
// Zero activation quantization; exact register-only E2M1 -> BF16 dequant + per-32 UE8M0 scaling.
// Row-count invariant across all M = 1..64.
// -----------------------------------------------------------------------------

constexpr int kBf16ActStride = 136;  // 128 + 8 BF16 padding (zero SMEM bank conflicts)

struct Bf16TcMoeParams {
  const __nv_bfloat16* x;
  const int32_t* ids;
  const uint8_t *w1, *s1, *w2, *s2;
  __nv_bfloat16 *h, *y_pairs;
  int32_t* plan_buf;  // [1 + E + (E+1) + P]
  int M, E, K, I, topk, P;
  float clamp_scale, inv_clamp_scale;
};

__device__ __forceinline__ uint4 bf16_prepack_e2m1(uint4 u) {
  const uint32_t a0 = __byte_perm(u.x, u.y, 0x5140u);
  const uint32_t a1 = __byte_perm(u.z, u.w, 0x5140u);
  const uint32_t b0 = __byte_perm(u.x, u.y, 0x7362u);
  const uint32_t b1 = __byte_perm(u.z, u.w, 0x7362u);
  return make_uint4(
      __byte_perm(a0, a1, 0x5410u),
      __byte_perm(a0, a1, 0x7632u),
      __byte_perm(b0, b1, 0x5410u),
      __byte_perm(b0, b1, 0x7632u));
}

__device__ __forceinline__ uint32_t e2m1_byte_to_bf16x2(uint32_t b) {
  const uint32_t m0 = b & 7u;
  const uint32_t m1 = (b >> 4) & 7u;
  const uint32_t lo = __byte_perm(0xC0800000u, 0xC0804000u, m0 | (m1 << 8));
  const uint32_t hi = __byte_perm(0x3F3F3F00u, 0x40404040u, (m0 << 4) | (m1 << 12));
  const uint32_t sgn = ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
  return lo | hi | sgn;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__global__ void __launch_bounds__(256) bf16_tc_plan_kernel(const Bf16TcMoeParams p) {
  __shared__ uint32_t used[kMaxBitmapWords];
  __shared__ int32_t exp_slot[1024];
  __shared__ int32_t active_exp[1024];
  __shared__ int32_t counts[1024];
  __shared__ int32_t offsets[1025];
  __shared__ int32_t cursor[1024];
  __shared__ int32_t D_smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int words = (p.E + 31) >> 5;
  if (tid < words) used[tid] = 0u;
  for (int e = tid; e < p.E; e += 256) exp_slot[e] = -1;
  __syncthreads();
  grid_wait();

  for (int i = tid; i < p.P; i += 256) {
    const int e = __ldg(p.ids + i);
    if (e >= 0 && e < p.E) atomicOr(used + (e >> 5), 1u << (e & 31));
  }
  __syncthreads();

  if (tid < 32) {
    uint32_t u = (tid < words) ? used[tid] : 0u;
    const int pop = __popc(u);
    int pref = pop;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, pref, off);
      if (tid >= off) pref += v;
    }
    int pos = pref - pop;
    const int total_d = __shfl_sync(0xffffffffu, pref, 31);
    if (tid == 0) D_smem = total_d;
    while (u) {
      const int b = __ffs(u) - 1;
      u &= (u - 1u);
      const int e = (tid << 5) + b;
      active_exp[pos] = e;
      exp_slot[e] = pos;
      ++pos;
    }
  }
  __syncthreads();

  const int D = D_smem;
  for (int d = tid; d < D; d += 256) counts[d] = 0;
  __syncthreads();

  for (int i = tid; i < p.P; i += 256) {
    const int e = __ldg(p.ids + i);
    if (e >= 0 && e < p.E) {
      const int d = exp_slot[e];
      if (d >= 0) atomicAdd(counts + d, 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int sum = 0;
    for (int d = 0; d < D; ++d) {
      offsets[d] = sum;
      cursor[d] = sum;
      sum += counts[d];
    }
    offsets[D] = sum;
    p.plan_buf[0] = D;
  }
  __syncthreads();

  int32_t* out_active = p.plan_buf + 1;
  int32_t* out_offsets = out_active + p.E;
  int32_t* out_pairs = out_offsets + (p.E + 1);

  for (int d = tid; d < D; d += 256) {
    out_active[d] = active_exp[d];
    out_offsets[d] = offsets[d];
  }
  if (tid == 0) out_offsets[D] = offsets[D];

  for (int i = tid; i < p.P; i += 256) {
    const int e = __ldg(p.ids + i);
    if (e >= 0 && e < p.E) {
      const int d = exp_slot[e];
      if (d >= 0) {
        const int pos = atomicAdd(cursor + d, 1);
        out_pairs[pos] = i;
      }
    }
  }
  grid_launch();
}

template <bool kSwizzled>
__device__ __forceinline__ void bf16_load_w_chunk(
    uint4& u0, uint4& u1, uint32_t& s4_0, uint32_t& s4_1,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    int e, int row0, int N_dim, int64_t row_w_stride, int n_groups,
    int k0, int g, int t) {
  const int gt = k0 >> 5;
  const int gt4 = k0 >> 7;
  const int64_t k_byte_off = (k0 >> 1) + t * 16;
  const int r0 = row0 + g;
  const int r1 = r0 + 8;
  u0 = __ldcs(reinterpret_cast<const uint4*>(
      W + (static_cast<int64_t>(e) * N_dim + r0) * row_w_stride + k_byte_off));
  u1 = __ldcs(reinterpret_cast<const uint4*>(
      W + (static_cast<int64_t>(e) * N_dim + r1) * row_w_stride + k_byte_off));
  if constexpr (kSwizzled) {
    s4_0 = swizzled_sf_read_u32(S, e, r0, gt4, N_dim, n_groups);
    s4_1 = swizzled_sf_read_u32(S, e, r1, gt4, N_dim, n_groups);
  } else {
    s4_0 = __ldcs(reinterpret_cast<const uint32_t*>(S + (static_cast<int64_t>(e) * N_dim + r0) * n_groups + gt));
    s4_1 = __ldcs(reinterpret_cast<const uint32_t*>(S + (static_cast<int64_t>(e) * N_dim + r1) * n_groups + gt));
  }
}

template <int kPassCap, int kNT>
__device__ __forceinline__ void bf16_mma_loaded(
    float (&acc)[kNT][4],
    uint4 u0, uint4 u1, uint32_t s4_0, uint32_t s4_1,
    int cols, int g, int t,
    const __nv_bfloat16 (&act)[kPassCap][kBf16ActStride]) {
  const uint4 q0 = tc_quad_transpose(bf16_prepack_e2m1(u0), t);
  const uint4 q1 = tc_quad_transpose(bf16_prepack_e2m1(u1), t);
  const uint32_t q0_arr[4] = {q0.x, q0.y, q0.z, q0.w};
  const uint32_t q1_arr[4] = {q1.x, q1.y, q1.z, q1.w};

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint32_t w0 = q0_arr[s];
    const uint32_t w1 = q1_arr[s];
    const float sc0 = e8m0_to_f32(static_cast<uint8_t>((s4_0 >> (8 * s)) & 0xFFu));
    const float sc1 = e8m0_to_f32(static_cast<uint8_t>((s4_1 >> (8 * s)) & 0xFFu));

    const uint32_t a0_lo = e2m1_byte_to_bf16x2(w0 & 0xFFu);
    const uint32_t a1_lo = e2m1_byte_to_bf16x2(w1 & 0xFFu);
    const uint32_t a2_lo = e2m1_byte_to_bf16x2((w0 >> 8) & 0xFFu);
    const uint32_t a3_lo = e2m1_byte_to_bf16x2((w1 >> 8) & 0xFFu);

    const uint32_t a0_hi = e2m1_byte_to_bf16x2((w0 >> 16) & 0xFFu);
    const uint32_t a1_hi = e2m1_byte_to_bf16x2((w1 >> 16) & 0xFFu);
    const uint32_t a2_hi = e2m1_byte_to_bf16x2((w0 >> 24) & 0xFFu);
    const uint32_t a3_hi = e2m1_byte_to_bf16x2((w1 >> 24) & 0xFFu);

#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      const int cg = nt * 8 + g;
      const bool valid = (cg < cols);
      float gacc[4] = {0.f, 0.f, 0.f, 0.f};
      {
        const uint32_t b0 = valid ? *reinterpret_cast<const uint32_t*>(act[cg] + s * 32 + 2 * t) : 0u;
        const uint32_t b1 = valid ? *reinterpret_cast<const uint32_t*>(act[cg] + s * 32 + 8 + 2 * t) : 0u;
        mma_m16n8k16_bf16(gacc, a0_lo, a1_lo, a2_lo, a3_lo, b0, b1);
      }
      {
        const uint32_t b0 = valid ? *reinterpret_cast<const uint32_t*>(act[cg] + s * 32 + 16 + 2 * t) : 0u;
        const uint32_t b1 = valid ? *reinterpret_cast<const uint32_t*>(act[cg] + s * 32 + 24 + 2 * t) : 0u;
        mma_m16n8k16_bf16(gacc, a0_hi, a1_hi, a2_hi, a3_hi, b0, b1);
      }
      acc[nt][0] = fmaf(gacc[0], sc0, acc[nt][0]);
      acc[nt][1] = fmaf(gacc[1], sc0, acc[nt][1]);
      acc[nt][2] = fmaf(gacc[2], sc1, acc[nt][2]);
      acc[nt][3] = fmaf(gacc[3], sc1, acc[nt][3]);
    }
  }
}

__device__ __forceinline__ void cp_async16_bf16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}

template <bool kSwizzled, int kPassCap, int kNT>
__device__ __forceinline__ void bf16_mma_tile16(
    float (&acc)[kNT][4],
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    int e, int row0, int N_dim, int64_t row_w_stride, int n_groups,
    int k0, int cols, int g, int t,
    const __nv_bfloat16 (&act)[kPassCap][kBf16ActStride]) {
  uint4 u0, u1;
  uint32_t s4_0, s4_1;
  bf16_load_w_chunk<kSwizzled>(u0, u1, s4_0, s4_1, W, S, e, row0, N_dim, row_w_stride, n_groups, k0, g, t);
  bf16_mma_loaded<kPassCap, kNT>(acc, u0, u1, s4_0, s4_1, cols, g, t, act);
}

template <bool kIsUp, bool kSwizzled, int kTilesPerWarp, int kMaxNT>
__global__ void __launch_bounds__(128) bf16_tc_mxfp4_kernel(const Bf16TcMoeParams p) {
  constexpr int kPassCap = kMaxNT * 8;
  constexpr int kStages = (kMaxNT == 1) ? 1 : 2;
  __shared__ __align__(16) __nv_bfloat16 act_smem[kStages][kPassCap][kBf16ActStride];
  __shared__ int32_t pair_smem[kPassCap];

  grid_wait();

  const int D = __ldg(p.plan_buf);
  const int32_t* active_exp = p.plan_buf + 1;
  const int32_t* exp_offsets = active_exp + p.E;
  const int32_t* pair_list = exp_offsets + (p.E + 1);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  constexpr int kBlockN = 4 * kTilesPerWarp * 16;
  const int N_dim = kIsUp ? p.I : p.K;
  const int K_dim = kIsUp ? p.K : p.I;
  const int n_groups = K_dim >> 5;
  const int64_t row_w_stride = K_dim >> 1;
  const uint8_t* W = kIsUp ? p.w1 : p.w2;
  const uint8_t* S = kIsUp ? p.s1 : p.s2;
  const int warp_row0 = static_cast<int>(blockIdx.x) * kBlockN + warp * (kTilesPerWarp * 16);

  for (int d = static_cast<int>(blockIdx.y); d < D; d += static_cast<int>(gridDim.y)) {
    const int e = __ldg(active_exp + d);
    const int start = __ldg(exp_offsets + d);
    const int n = __ldg(exp_offsets + d + 1) - start;

    for (int base = 0; base < n; base += kPassCap) {
      const int cols = min(kPassCap, n - base);
      if (tid < cols) pair_smem[tid] = __ldg(pair_list + start + base + tid);
      __syncthreads();

      auto stage_act = [&](int stage, int k0) {
        const int total_vecs = cols * 16;
        for (int idx = tid; idx < total_vecs; idx += 128) {
          const int c = idx >> 4;
          const int v = idx & 15;
          const int pair_idx = pair_smem[c];
          const __nv_bfloat16* src = kIsUp ? (p.x + static_cast<int64_t>(pair_idx / p.topk) * p.K + k0)
                                           : (p.h + static_cast<int64_t>(pair_idx) * p.I + k0);
          cp_async16_bf16(act_smem[stage][c] + (v << 3), src + (v << 3));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
      };

      auto run_pass = [&](auto nt_tag) {
        constexpr int kNT = decltype(nt_tag)::value;
        float acc[kTilesPerWarp][kNT][4];
#pragma unroll
        for (int m = 0; m < kTilesPerWarp; ++m)
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][nt][i] = 0.0f;

        if constexpr (kMaxNT == 1) {
          // Low-register single-stage loop for M <= 8 (highest occupancy on small-M latency).
          for (int k0 = 0; k0 < K_dim; k0 += kTcKChunk) {
            const int total_vecs = cols * 16;
            for (int idx = tid; idx < total_vecs; idx += 128) {
              const int c = idx >> 4;
              const int v = idx & 15;
              const int pair_idx = pair_smem[c];
              const __nv_bfloat16* src = kIsUp ? (p.x + static_cast<int64_t>(pair_idx / p.topk) * p.K + k0)
                                               : (p.h + static_cast<int64_t>(pair_idx) * p.I + k0);
              *reinterpret_cast<uint4*>(act_smem[0][c] + (v << 3)) =
                  *reinterpret_cast<const uint4*>(src + (v << 3));
            }
            __syncthreads();
#pragma unroll
            for (int m = 0; m < kTilesPerWarp; ++m) {
              bf16_mma_tile16<kSwizzled, kPassCap, kNT>(
                  acc[m], W, S, e, warp_row0 + m * 16, N_dim, row_w_stride, n_groups,
                  k0, cols, g, t, act_smem[0]);
            }
            __syncthreads();
          }
        } else {
          // Software-pipelined weight prefetch + 2-stage cp.async activations for M >= 9.
          stage_act(0, 0);
          uint4 u0_cur[kTilesPerWarp], u1_cur[kTilesPerWarp];
          uint32_t s0_cur[kTilesPerWarp], s1_cur[kTilesPerWarp];
#pragma unroll
          for (int m = 0; m < kTilesPerWarp; ++m) {
            bf16_load_w_chunk<kSwizzled>(u0_cur[m], u1_cur[m], s0_cur[m], s1_cur[m],
                                         W, S, e, warp_row0 + m * 16, N_dim, row_w_stride, n_groups, 0, g, t);
          }

          const int n_chunks = K_dim / kTcKChunk;
          for (int ch = 0; ch < n_chunks; ++ch) {
            const int st = ch & 1;
            if (ch + 1 < n_chunks) {
              stage_act(st ^ 1, (ch + 1) * kTcKChunk);
              asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
              asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            uint4 u0_nxt[kTilesPerWarp], u1_nxt[kTilesPerWarp];
            uint32_t s0_nxt[kTilesPerWarp], s1_nxt[kTilesPerWarp];
            if (ch + 1 < n_chunks) {
#pragma unroll
              for (int m = 0; m < kTilesPerWarp; ++m) {
                bf16_load_w_chunk<kSwizzled>(u0_nxt[m], u1_nxt[m], s0_nxt[m], s1_nxt[m],
                                             W, S, e, warp_row0 + m * 16, N_dim, row_w_stride, n_groups,
                                             (ch + 1) * kTcKChunk, g, t);
              }
            }

#pragma unroll
            for (int m = 0; m < kTilesPerWarp; ++m) {
              bf16_mma_loaded<kPassCap, kNT>(acc[m], u0_cur[m], u1_cur[m], s0_cur[m], s1_cur[m],
                                             cols, g, t, act_smem[st]);
              u0_cur[m] = u0_nxt[m];
              u1_cur[m] = u1_nxt[m];
              s0_cur[m] = s0_nxt[m];
              s1_cur[m] = s1_nxt[m];
            }
            __syncthreads();
          }
        }

        // Reuse act_smem[0] as warp-local coalesced uint4 staging buffer: [4 warps][8 cols][16 bf16] = 1024 B <= 2176 B.
        __nv_bfloat16 (*out_bf)[8][16] = reinterpret_cast<__nv_bfloat16 (*)[8][16]>(&act_smem[0][0][0]);
#pragma unroll
        for (int m = 0; m < kTilesPerWarp; ++m) {
          const int row_base = warp_row0 + m * 16;
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) {
            if (nt * 8 >= cols) break;
            const int c_even = nt * 8 + 2 * t;
            const int c_odd = c_even + 1;
            if (c_even < cols) {
              if constexpr (kIsUp) {
                out_bf[warp][2 * t][g] = __float2bfloat16_rn(clamped_relu2(acc[m][nt][0], p.clamp_scale, p.inv_clamp_scale));
                out_bf[warp][2 * t][g + 8] = __float2bfloat16_rn(clamped_relu2(acc[m][nt][2], p.clamp_scale, p.inv_clamp_scale));
              } else {
                out_bf[warp][2 * t][g] = __float2bfloat16_rn(acc[m][nt][0]);
                out_bf[warp][2 * t][g + 8] = __float2bfloat16_rn(acc[m][nt][2]);
              }
            }
            if (c_odd < cols) {
              if constexpr (kIsUp) {
                out_bf[warp][2 * t + 1][g] = __float2bfloat16_rn(clamped_relu2(acc[m][nt][1], p.clamp_scale, p.inv_clamp_scale));
                out_bf[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(clamped_relu2(acc[m][nt][3], p.clamp_scale, p.inv_clamp_scale));
              } else {
                out_bf[warp][2 * t + 1][g] = __float2bfloat16_rn(acc[m][nt][1]);
                out_bf[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(acc[m][nt][3]);
              }
            }
            __syncwarp();
            const int local_c = min(8, cols - nt * 8);
            if (lane < local_c * 2) {
              const int lc = lane >> 1;
              const int half = (lane & 1) * 8;
              const int pair_idx = pair_smem[nt * 8 + lc];
              __nv_bfloat16* dst = kIsUp ? (p.h + static_cast<int64_t>(pair_idx) * p.I + row_base + half)
                                         : (p.y_pairs + static_cast<int64_t>(pair_idx) * p.K + row_base + half);
              *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out_bf[warp][lc] + half);
            }
            __syncwarp();
          }
        }
        __syncthreads();  // Finish reading pair_smem and using act_smem[0] before next base/d iteration overwrites them.
      };

      if constexpr (kMaxNT == 1) {
        run_pass(std::integral_constant<int, 1>{});
      } else if constexpr (kMaxNT == 2) {
        if (cols <= 8) run_pass(std::integral_constant<int, 1>{});
        else run_pass(std::integral_constant<int, 2>{});
      } else {
        if (cols <= 8) run_pass(std::integral_constant<int, 1>{});
        else if (cols <= 16) run_pass(std::integral_constant<int, 2>{});
        else run_pass(std::integral_constant<int, 4>{});
      }
      __syncthreads();
    }
  }
  grid_launch();
}

// Kernel 3: Vectorized deterministic combine over [M, topk] pairs using uint4 (8 BF16/thread).
__global__ void combine_pairs_vec_kernel(
    const __nv_bfloat16* __restrict__ y_pairs,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int M, int K, int topk, int E) {
  const int row = blockIdx.x;
  const int k8 = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int col = k8 * 8;
  if (row >= M || col >= K) return;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < topk; ++k) {
    const int e = ids[static_cast<int64_t>(row) * topk + k];
    if (e >= 0 && e < E) {
      const float w = weights[static_cast<int64_t>(row) * topk + k];
      const uint4 ld = *reinterpret_cast<const uint4*>(
          y_pairs + static_cast<int64_t>(row * topk + k) * K + col);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ld);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        acc[2 * i + 0] = fmaf(w, f.x, acc[2 * i + 0]);
        acc[2 * i + 1] = fmaf(w, f.y, acc[2 * i + 1]);
      }
    }
  }
  uint4 st;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&st);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o2[i] = __float22bfloat162_rn(make_float2(acc[2 * i + 0], acc[2 * i + 1]));
  }
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * K + col) = st;
}

template <typename F, typename... Args>
void launch_pdl(F kernel, dim3 grid, unsigned block, cudaStream_t stream, const Args&... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(block);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

// -----------------------------------------------------------------------------
// K9 Prefill helpers: GPU-only padded-4 plan, swizzled SFB, grouped MXFP8 quant, combine
// -----------------------------------------------------------------------------
__global__ void plan_count_kernel(const int32_t* __restrict__ ids, int P, int E, int32_t* __restrict__ counts) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < P) {
    const int e = __ldg(ids + i);
    if (e >= 0 && e < E) atomicAdd(counts + e, 1);
  }
}

__global__ void plan_scan_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ m_indptr,
    int32_t* __restrict__ sf_offsets,
    int32_t* __restrict__ cursor,
    int E) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int32_t cum = 0;
  for (int e = 0; e < E; ++e) {
    m_indptr[e] = cum;
    cursor[e] = cum;
    sf_offsets[e] = ((cum + e * 127) / 128) * 128;
    const int32_t c = counts[e];
    cum += (c + 3) & ~3;
  }
  m_indptr[E] = cum;
}

__global__ void plan_scatter_kernel(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ m_indptr,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ tok_idx,
    int32_t* __restrict__ row_exp,
    int32_t* __restrict__ row_loc,
    int64_t* __restrict__ where,
    int P, int E, int topk) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= P) return;
  const int e = __ldg(ids + i);
  if (e >= 0 && e < E) {
    const int pos = atomicAdd(cursor + e, 1);
    tok_idx[pos] = i / topk;
    row_exp[pos] = e;
    row_loc[pos] = pos - m_indptr[e];
    where[i] = static_cast<int64_t>(pos);
  } else {
    where[i] = -1;
  }
}

__global__ void plan_pad_meta_kernel(
    const int32_t* __restrict__ m_indptr,
    const int32_t* __restrict__ cursor,
    int32_t* __restrict__ tok_idx,
    int32_t* __restrict__ row_exp,
    int32_t* __restrict__ row_loc,
    int E) {
  const int e = blockIdx.x;
  if (e >= E) return;
  const int32_t base = m_indptr[e];
  const int32_t start = cursor[e];
  const int32_t end = m_indptr[e + 1];
  for (int pos = start + threadIdx.x; pos < end; pos += blockDim.x) {
    tok_idx[pos] = -1;
    row_exp[pos] = e;
    row_loc[pos] = pos - base;
  }
}

__global__ void __launch_bounds__(128) swizzle_sfb_128x4_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int E, int N, int G) {
  __shared__ uint32_t tile[128];
  const int g_tiles = G >> 2;
  const int n_tiles = N >> 7;
  const int tile_idx = static_cast<int>(blockIdx.x);
  const int gt = tile_idx % g_tiles;
  const int rem = tile_idx / g_tiles;
  const int nt = rem % n_tiles;
  const int e = rem / n_tiles;
  if (e >= E) return;

  const int r = threadIdx.x;
  const uint32_t val = *reinterpret_cast<const uint32_t*>(
      src + (static_cast<int64_t>(e) * N + nt * 128 + r) * G + gt * 4);
  tile[(r & 31) * 4 + (r >> 5)] = val;
  __syncthreads();

  if (r < 32) {
    uint8_t* dst_tile = dst + static_cast<int64_t>(tile_idx) * 512;
    *reinterpret_cast<uint4*>(dst_tile + r * 16) = *reinterpret_cast<const uint4*>(&tile[r * 4]);
  }
}

template <bool kActRelu2>
__device__ __forceinline__ void quant_group_body(
    const __nv_bfloat16* __restrict__ src, int64_t src_s0,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ row_exp,
    const int32_t* __restrict__ row_loc,
    const int32_t* __restrict__ sf_offsets,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sfa_out,
    int r, int g, int sub, int K, int n_groups, float clamp_scale, float inv_clamp_scale) {
  const int32_t tok = __ldg(tok_idx + r);
  const int64_t col = static_cast<int64_t>(g) * 32 + sub * 8;

  float vals[8];
  if (tok < 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] = 0.0f;
  } else {
    const int64_t src_row = kActRelu2 ? static_cast<int64_t>(r) : static_cast<int64_t>(tok);
    const uint4 ld = __ldg(reinterpret_cast<const uint4*>(src + src_row * src_s0 + col));
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ld);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(b2[i]);
      if constexpr (kActRelu2) {
        f.x = clamped_relu2(f.x, clamp_scale, inv_clamp_scale);
        f.y = clamped_relu2(f.y, clamp_scale, inv_clamp_scale);
        f.x = __bfloat162float(__float2bfloat16_rn(f.x));
        f.y = __bfloat162float(__float2bfloat16_rn(f.y));
      }
      vals[2 * i + 0] = f.x;
      vals[2 * i + 1] = f.y;
    }
  }

  const uint32_t quad_mask = 0xfu << ((threadIdx.x & 31) & ~3);
  float mx = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(vals[i]));
  mx = fmaxf(mx, __shfl_xor_sync(quad_mask, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(quad_mask, mx, 2));

  float inv;
  const int e8m0 = tc_e8m0_from_amax(mx, inv);

  uint16_t fp8x2[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v0 = fminf(fmaxf(vals[2 * i + 0] * inv, -448.0f), 448.0f);
    const float v1 = fminf(fmaxf(vals[2 * i + 1] * inv, -448.0f), 448.0f);
    fp8x2[i] = static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
  }
  uint2 st;
  st.x = static_cast<uint32_t>(fp8x2[0]) | (static_cast<uint32_t>(fp8x2[1]) << 16);
  st.y = static_cast<uint32_t>(fp8x2[2]) | (static_cast<uint32_t>(fp8x2[3]) << 16);
  *reinterpret_cast<uint2*>(q_out + static_cast<int64_t>(r) * K + col) = st;

  // Coalesce 4 consecutive scale bytes (g & 3 == 0..3) into one uint32_t write inside the warp!
  const uint32_t half_mask = 0xffffu << ((threadIdx.x & 31) & 16);
  const uint32_t s0 = static_cast<uint32_t>(e8m0) & 0xFFu;
  const uint32_t s1 = __shfl_xor_sync(half_mask, s0, 4);
  const uint32_t s2 = __shfl_xor_sync(half_mask, s0, 8);
  const uint32_t s3 = __shfl_xor_sync(half_mask, s1, 8);
  if (sub == 0 && (g & 3) == 0) {
    const int e = __ldg(row_exp + r);
    const int rl = __ldg(row_loc + r);
    const int64_t sf_base = static_cast<int64_t>(__ldg(sf_offsets + e)) * n_groups;
    const int64_t sf_off = sf_base
        + (g >> 2) * 512
        + (rl & 31) * 16
        + ((rl & 127) >> 5) * 4
        + static_cast<int64_t>(rl >> 7) * 128 * n_groups;
    const uint32_t packed = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<uint32_t*>(sfa_out + sf_off) = packed;
  }
}

// Fast 4-row CTA kernel for K=768 (n_groups=24 -> 96 threads/row, 384 threads/CTA, 0 idle threads)
template <bool kActRelu2>
__global__ void __launch_bounds__(384) grouped_quant_mxfp8_k768_kernel(
    const __nv_bfloat16* __restrict__ src, int64_t src_s0,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ row_exp,
    const int32_t* __restrict__ row_loc,
    const int32_t* __restrict__ sf_offsets,
    const int32_t* __restrict__ p_pad_ptr,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sfa_out,
    int P_max, float clamp_scale, float inv_clamp_scale) {
  const int tid = threadIdx.x;
  const int row_in_blk = tid / 96;  // 0..3
  const int tid_in_row = tid - row_in_blk * 96;
  const int g = tid_in_row >> 2;    // 0..23
  const int sub = tid_in_row & 3;   // 0..3
  const int r = static_cast<int>(blockIdx.x) * 4 + row_in_blk;
  const int P_live = p_pad_ptr ? __ldg(p_pad_ptr) : P_max;
  if (r >= P_live) return;

  quant_group_body<kActRelu2>(
      src, src_s0, tok_idx, row_exp, row_loc, sf_offsets, q_out, sfa_out,
      r, g, sub, 768, 24, clamp_scale, inv_clamp_scale);
}

// Fast 2-row CTA kernel for generic K % 128 == 0 (e.g., K=4096 -> n_groups=128)
template <bool kActRelu2>
__global__ void __launch_bounds__(256) grouped_quant_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src, int64_t src_s0,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ row_exp,
    const int32_t* __restrict__ row_loc,
    const int32_t* __restrict__ sf_offsets,
    const int32_t* __restrict__ p_pad_ptr,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sfa_out,
    int P_max, int K, float clamp_scale, float inv_clamp_scale) {
  const int tid = threadIdx.x;
  const int row_in_blk = tid >> 7;   // 0..1
  const int tid_in_row = tid & 127;
  const int g = static_cast<int>(blockIdx.y) * 32 + (tid_in_row >> 2);
  const int sub = tid_in_row & 3;
  const int r = static_cast<int>(blockIdx.x) * 2 + row_in_blk;
  const int n_groups = K >> 5;
  const int P_live = p_pad_ptr ? __ldg(p_pad_ptr) : P_max;
  if (r >= P_live || g >= n_groups) return;

  quant_group_body<kActRelu2>(
      src, src_s0, tok_idx, row_exp, row_loc, sf_offsets, q_out, sfa_out,
      r, g, sub, K, n_groups, clamp_scale, inv_clamp_scale);
}

__global__ void __launch_bounds__(384) mxfp4_combine_sorted_k768_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int64_t* __restrict__ where,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int M, int topk) {
  const int tid = threadIdx.x;
  const int row_in_blk = tid / 96;  // 0..3
  const int k8 = tid - row_in_blk * 96;
  const int row = static_cast<int>(blockIdx.x) * 4 + row_in_blk;
  const int col = k8 * 8;
  if (row >= M) return;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < topk; ++k) {
    const int64_t dst = __ldg(where + static_cast<int64_t>(row) * topk + k);
    if (dst >= 0) {
      const float w = __ldg(weights + static_cast<int64_t>(row) * topk + k);
      const uint4 ld = __ldg(reinterpret_cast<const uint4*>(y_sorted + dst * 768 + col));
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ld);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        acc[2 * i + 0] = fmaf(w, f.x, acc[2 * i + 0]);
        acc[2 * i + 1] = fmaf(w, f.y, acc[2 * i + 1]);
      }
    }
  }
  uint4 st;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&st);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o2[i] = __float22bfloat162_rn(make_float2(acc[2 * i + 0], acc[2 * i + 1]));
  }
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * 768 + col) = st;
}

__global__ void mxfp4_combine_sorted_kernel(
    const __nv_bfloat16* __restrict__ y_sorted,
    const int64_t* __restrict__ where,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int M, int K, int topk) {
  const int row = blockIdx.x;
  const int k8 = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int col = k8 * 8;
  if (row >= M || col >= K) return;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < topk; ++k) {
    const int64_t dst = __ldg(where + static_cast<int64_t>(row) * topk + k);
    if (dst >= 0) {
      const float w = __ldg(weights + static_cast<int64_t>(row) * topk + k);
      const uint4 ld = __ldg(reinterpret_cast<const uint4*>(y_sorted + dst * K + col));
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ld);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        acc[2 * i + 0] = fmaf(w, f.x, acc[2 * i + 0]);
        acc[2 * i + 1] = fmaf(w, f.y, acc[2 * i + 1]);
      }
    }
  }
  uint4 st;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&st);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o2[i] = __float22bfloat162_rn(make_float2(acc[2 * i + 0], acc[2 * i + 1]));
  }
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * K + col) = st;
}

// -----------------------------------------------------------------------------
// Compact 2-kernel bitonic sigmoid_score_route_budget (zero per-call allocs)
// -----------------------------------------------------------------------------
constexpr int kBudgetMaxR = 128;
constexpr int kBudgetMaxE = 1024;
constexpr int kBudgetCand = 20;

struct DeviceWorkspaceCache {
  std::mutex mu;
  std::unordered_map<int, torch::Tensor> small_ws;
  std::vector<torch::Tensor> retired;
  std::unordered_map<int, torch::Tensor> budget_ws;
  std::unordered_map<int, bool> sm12x_dev;
};

DeviceWorkspaceCache& ws_cache() {
  static DeviceWorkspaceCache cache;
  return cache;
}

template <typename T>
__device__ __forceinline__ float budget_ld_f32(const T* p) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(__ldg(p));
  else return static_cast<float>(__ldg(p));
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  if (f == 0.0f) f = 0.0f;
  const uint32_t u = __float_as_uint(f);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

template <int kN>
__device__ __forceinline__ void block_bitonic_sort_desc(uint64_t* s_sort, int tid) {
  for (int k = 2; k <= kN; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int mask = j - 1;
      for (int p = tid; p < (kN >> 1); p += 256) {
        const int i = ((p & ~mask) << 1) | (p & mask);
        const int ixj = i + j;
        const bool dir = ((i & k) == 0);
        const uint64_t a = s_sort[i];
        const uint64_t b = s_sort[ixj];
        if ((a < b) == dir) {
          s_sort[i] = b;
          s_sort[ixj] = a;
        }
      }
      if (j >= 64 || (k >= 64 && j == 1)) __syncthreads();
      else __syncwarp();
    }
  }
}

template <typename scalar_t, typename bias_t, int kN>
__global__ void __launch_bounds__(256) budget_route_rank_kernel(
    const scalar_t* __restrict__ logits,
    const bias_t* __restrict__ bias,
    const int32_t* __restrict__ slots,
    int32_t* __restrict__ d_cand_id,
    float* __restrict__ d_cand_sc,
    uint32_t* __restrict__ d_core,
    uint32_t* __restrict__ d_top1,
    uint8_t* __restrict__ d_real,
    int E, int stride_l, int keep, int min_keep, int budget, int per_request, int min_cap, int steps,
    bool has_bias, bool has_slots) {
  __shared__ uint64_t s_sort[kN];
  __shared__ float s_sc[kN];

  const int r = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const bool real = (!has_slots || __ldg(slots + (r / steps)) != 0);
  // a graph captured for b requests also replays fewer: the guarantee follows the live requests, like the cap
  const bool live_guar = has_slots && min_keep >= 0;
  const bool live_req = live_guar && (tid + 1) * steps <= static_cast<int>(gridDim.x) && __ldg(slots + tid) != 0;

  for (int col = tid; col < kN; col += 256) {
    uint64_t packed = static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(col));
    float sc = 0.0f;
    if (col < E) {
      const float lg = budget_ld_f32(logits + static_cast<int64_t>(r) * stride_l + col);
      sc = 1.0f / (1.0f + expf(-lg));
      float ky = has_bias ? (sc + budget_ld_f32(bias + col)) : sc;
      if (isnan(ky)) ky = INFINITY;
      packed |= (static_cast<uint64_t>(float_to_ordered_u32(ky)) << 32);
    }
    s_sc[col] = sc;
    s_sort[col] = packed;
  }
  const int reqs = __syncthreads_count(live_req);  // the barrier the sort needs, counting live requests on the way
  int guar = keep;
  if (live_guar) {  // max(min(min_keep, keep), min(keep, 2 * cap / rows)) counted down: a division lengthens the kernel
    const int cap = per_request > 0 ? min(budget, max(min_cap, per_request * reqs)) : budget;
    const int floor_g = min(min_keep, keep);
    while (guar > floor_g && guar * reqs * steps > 2 * cap) --guar;
  }

  block_bitonic_sort_desc<kN>(s_sort, tid);

  if (tid < kBudgetCand) {
    const int eid = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(s_sort[tid] & 0xFFFFFFFFULL));
    d_cand_id[r * kBudgetCand + tid] = eid;
    d_cand_sc[r * kBudgetCand + tid] = (eid < E) ? s_sc[eid] : 0.0f;
    if (real && eid < E) {
      if (tid == 0) atomicOr(&d_top1[eid >> 5], 1u << (eid & 31));
      if (tid < guar) atomicOr(&d_core[eid >> 5], 1u << (eid & 31));
    }
  }
  if (tid == 0) {
    d_real[r] = real ? 1 : 0;
  }
}

template <typename scalar_t, typename bias_t, int kN, bool kStrict>
__global__ void __launch_bounds__(256) budget_route_select_pick_kernel(
    const scalar_t* __restrict__ logits,
    const bias_t* __restrict__ bias,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ d_cand_id,
    const float* __restrict__ d_cand_sc,
    uint32_t* __restrict__ d_core,
    uint32_t* __restrict__ d_top1,
    const uint8_t* __restrict__ d_real,
    int32_t* __restrict__ ids_out,
    float* __restrict__ w_out,
    int R, int E, int stride_l,
    int K, int budget, int per_request, int min_cap, int steps,
    float routed_scale, bool has_bias, bool has_slots) {
  __shared__ union {
    float warp_score[8][kN];
    uint64_t sort[kN];
  } u;
  __shared__ float s_score[kBudgetMaxE];
  __shared__ uint32_t s_core[32];
  __shared__ uint32_t s_top1[32];
  __shared__ uint32_t s_sel[32];
  __shared__ int32_t s_budget;
  __shared__ int32_t s_ncore;
  __shared__ int32_t s_ntop1;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int i = tid; i < 8 * kN; i += 256) {
    u.warp_score[0][i] = 0.0f;
  }
  if (tid < 32) {
    s_core[tid] = d_core[tid];
    s_top1[tid] = d_top1[tid];
    s_sel[tid] = 0u;
    d_core[tid] = 0u;
    d_top1[tid] = 0u;
  }
  __syncthreads();

  {
    const int r_start = (R * warp) >> 3;
    const int r_end = (R * (warp + 1)) >> 3;
    for (int r = r_start; r < r_end; ++r) {
      if (lane < K && d_real[r]) {
        const int cid = d_cand_id[r * kBudgetCand + lane];
        if (cid < E) {
          u.warp_score[warp][cid] += d_cand_sc[r * kBudgetCand + lane];
        }
      }
    }
  }
  if (warp == 0) {
    int nc = __popc(s_core[lane]);
    int nt = __popc(s_top1[lane]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      nc += __shfl_xor_sync(0xffffffffu, nc, off);
      nt += __shfl_xor_sync(0xffffffffu, nt, off);
    }
    if (lane == 0) {
      int eff_budget = budget;
      if (per_request > 0) {
        int reqs = R / steps;
        if (has_slots) {
          reqs = 0;
          const int n_req = R / steps;
          for (int q = 0; q < n_req; ++q) {
            if (__ldg(slots + q) != 0) ++reqs;
          }
        }
        eff_budget = min(budget, max(min_cap, per_request * reqs));
      }
      s_budget = eff_budget;
      s_ncore = nc;
      s_ntop1 = nt;
    }
  }
  __syncthreads();

  for (int e = tid; e < E; e += 256) {
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      acc += u.warp_score[w][e];
    }
    s_score[e] = acc;
  }
  __syncthreads();

  const int eff_budget = s_budget;
  const int n_core = s_ncore;
  const int n_top1 = s_ntop1;
  const bool use_normal = (!kStrict) || (n_core <= eff_budget);
  const bool use_mid = kStrict && (n_core > eff_budget) && (n_top1 <= eff_budget);
  const int rank_limit = use_normal ? (eff_budget - n_core) : (use_mid ? (eff_budget - n_top1) : eff_budget);

  for (int e = tid; e < kN; e += 256) {
    uint64_t packed = static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(e));
    if (e < E) {
      const bool incore = ((s_core[e >> 5] >> (e & 31)) & 1u) != 0u;
      const bool intop1 = ((s_top1[e >> 5] >> (e & 31)) & 1u) != 0u;
      const float sc = s_score[e];
      float mk = -1.0f;
      bool forced_on = false;
      if (use_normal) {
        forced_on = incore;
        if (!incore && sc > 0.0f) mk = sc;
      } else if (use_mid) {
        forced_on = intop1;
        if (incore && !intop1) mk = sc;
      } else {
        if (intop1) mk = sc;
      }
      if (forced_on) atomicOr(&s_sel[e >> 5], 1u << (e & 31));
      packed |= (static_cast<uint64_t>(float_to_ordered_u32(mk)) << 32);
    }
    u.sort[e] = packed;
  }
  __syncthreads();

  block_bitonic_sort_desc<kN>(u.sort, tid);

  for (int pos = tid; pos < kN; pos += 256) {
    if (pos < rank_limit) {
      const uint64_t kv = u.sort[pos];
      const uint32_t kb = static_cast<uint32_t>(kv >> 32);
      const int eid = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(kv & 0xFFFFFFFFULL));
      if (eid < E && kb >= 0x80000000u) {
        atomicOr(&s_sel[eid >> 5], 1u << (eid & 31));
      }
    }
  }
  __syncthreads();

  for (int r = warp; r < R; r += 8) {
    const bool real = (d_real[r] != 0);
    const int cid = (lane < kBudgetCand) ? d_cand_id[r * kBudgetCand + lane] : 0;
    const float csc = (lane < kBudgetCand) ? d_cand_sc[r * kBudgetCand + lane] : 0.0f;
    const bool pull = real && (lane < kBudgetCand) && (cid < E) && (((s_sel[cid >> 5] >> (cid & 31)) & 1u) != 0u);
    const uint32_t pmask = __ballot_sync(0xffffffffu, pull);
    const int slot = __popc(pmask & ((1u << lane) - 1u));
    int used = real ? min(__popc(pmask), K) : 0;
    const bool chosen = pull && (slot < K);

    float my_sc = chosen ? csc : 0.0f;
    float total = my_sc;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);

    if (chosen) {
      ids_out[r * K + slot] = cid;
      w_out[r * K + slot] = (total > 0.0f) ? (csc / total * routed_scale) : 0.0f;
    }

    if constexpr (kStrict) {
      if (real && used == 0) {
        float my_best = -INFINITY;
        int my_idx = E;
        for (int col = lane; col < E; col += 32) {
          if (((s_sel[col >> 5] >> (col & 31)) & 1u) != 0u) {
            const float lg = budget_ld_f32(logits + static_cast<int64_t>(r) * stride_l + col);
            const float sc = 1.0f / (1.0f + expf(-lg));
            float ky = has_bias ? (sc + budget_ld_f32(bias + col)) : sc;
            if (isnan(ky)) ky = INFINITY;
            if (ky > my_best || (ky == my_best && col < my_idx)) {
              my_best = ky;
              my_idx = col;
            }
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, my_best, off);
          const int oi = __shfl_xor_sync(0xffffffffu, my_idx, off);
          if (ov > my_best || (ov == my_best && oi < my_idx)) {
            my_best = ov;
            my_idx = oi;
          }
        }
        if (my_idx < E) {
          if (lane == 0) {
            ids_out[r * K] = my_idx;
            w_out[r * K] = routed_scale;
          }
          used = 1;
        }
      }
    }

    if (lane >= used && lane < K) {
      ids_out[r * K + lane] = E;
      w_out[r * K + lane] = 0.0f;
    }
  }
}

torch::Tensor acquire_budget_ws(
    int dev_idx,
    const torch::TensorOptions& u8_opts,
    cudaStream_t stream) {
  constexpr int64_t kBudgetWsBytes = 32768;
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &cap_status);
  const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

  std::lock_guard<std::mutex> lock(ws_cache().mu);
  auto& buf = ws_cache().budget_ws[dev_idx];
  if (buf.defined()) return buf;
  auto tmp = torch::empty({kBudgetWsBytes}, u8_opts);
  C10_CUDA_CHECK(cudaMemsetAsync(tmp.data_ptr(), 0, kBudgetWsBytes, stream));
  if (capturing) return tmp;
  buf = tmp;
  return buf;
}

bool is_sm12x_device(int dev_idx) {
  std::lock_guard<std::mutex> lock(ws_cache().mu);
  auto it = ws_cache().sm12x_dev.find(dev_idx);
  if (it != ws_cache().sm12x_dev.end()) return it->second;
  const auto* props = at::cuda::getCurrentDeviceProperties();
  const bool ok = (props != nullptr && props->major >= 12);
  ws_cache().sm12x_dev[dev_idx] = ok;
  return ok;
}

inline int64_t align256(int64_t n) { return (n + 255) & ~int64_t(255); }

torch::Tensor acquire_small_ws(
    int dev_idx,
    int64_t needed_bytes,
    const torch::TensorOptions& u8_opts,
    cudaStream_t stream) {
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &cap_status);
  const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

  std::lock_guard<std::mutex> lock(ws_cache().mu);
  auto& buf = ws_cache().small_ws[dev_idx];
  if (buf.defined() && buf.numel() >= needed_bytes) {
    return buf;
  }
  if (capturing) {
    return torch::empty({needed_bytes}, u8_opts);
  }
  const int64_t alloc_bytes = buf.defined() ? needed_bytes : std::max<int64_t>(needed_bytes, 16LL * 1024 * 1024);
  if (buf.defined()) ws_cache().retired.push_back(buf);  // a captured graph may still hold its address
  buf = torch::empty({alloc_bytes}, u8_opts);
  return buf;
}

}  // namespace

torch::Tensor mxfp4_moe_small(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor weights,
    torch::Tensor w1,
    torch::Tensor s1,
    torch::Tensor w2,
    torch::Tensor s2,
    double clamp_scale,
    int64_t max_experts,
    bool scales_swizzled,
    bool allow_w4a8) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int E = static_cast<int>(w1.size(0));
  const int I = static_cast<int>(w1.size(1));
  const int topk = static_cast<int>(ids.size(1));
  const int P = M * topk;

  TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.is_contiguous());
  TORCH_CHECK(ids.dtype() == torch::kInt32 && ids.is_contiguous() && ids.size(0) == M);
  TORCH_CHECK(weights.dtype() == torch::kFloat && weights.is_contiguous() && weights.size(0) == M && weights.size(1) == topk);
  TORCH_CHECK(w1.dtype() == torch::kUInt8 && w1.is_contiguous() && s1.dtype() == torch::kUInt8 && s1.is_contiguous());
  TORCH_CHECK(w2.dtype() == torch::kUInt8 && w2.is_contiguous() && s2.dtype() == torch::kUInt8 && s2.is_contiguous());
  TORCH_CHECK(K > 0 && I > 0 && K % 32 == 0 && I % 32 == 0, "mxfp4_moe_small: K and I must be positive multiples of 32");
  TORCH_CHECK(E <= kMaxBitmapWords * 32, "mxfp4_moe_small: E exceeds bitmap capacity");
  TORCH_CHECK(P <= kMaxPairs, "mxfp4_moe_small: P exceeds small-M pair buffer");
  if (scales_swizzled) {
    TORCH_CHECK(I % 128 == 0 && (K >> 5) % 4 == 0 && K % 128 == 0 && (I >> 5) % 4 == 0,
                "mxfp4_moe_small(scales_swizzled=True) requires K, I multiples of 128");
  }

  if (M == 0) {
    return torch::empty({0, K}, x.options());
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned exp_grid = static_cast<unsigned>(std::min<int64_t>(std::max<int64_t>(1, max_experts), E));

  const bool is_sm12x = is_sm12x_device(x.device().index());
  const auto* dev_props = at::cuda::getCurrentDeviceProperties();
  const bool is_sm8x = (dev_props != nullptr && dev_props->major >= 8);
  const bool is_sm9x = (dev_props != nullptr && dev_props->major >= 9);
  // M <= 8 (including spec=0 M=1, exact spec=3 M=4, and B=1 spec=5 M=6): BF16-act kernel avoids E4M3
  // activation quantization sensitivity; M > 8 uses SM121 W4A8 Tensor Core MMA unless the caller keeps
  // BF16 activations (!allow_w4a8), where our BF16xMXFP4 Tensor Core kernel runs identically across all M=1..64.
  const bool use_tc = allow_w4a8 && is_sm12x && (M > 8) && (K % 128 == 0) && (I % 128 == 0);
  const bool use_bf16_tc = !use_tc && is_sm8x && (K % 128 == 0) && (I % 128 == 0);

  auto out = torch::empty({M, K}, x.options());
  const int k8 = K >> 3;
  const unsigned c_blk = static_cast<unsigned>(std::min(128, ((k8 + 31) / 32) * 32));
  const dim3 c_grid(static_cast<unsigned>(M), static_cast<unsigned>((k8 + c_blk - 1) / c_blk));

  if (use_tc) {
    const int64_t off_xq = 0;
    const int64_t off_xs = align256(off_xq + static_cast<int64_t>(M) * K);
    const int64_t off_hq = align256(off_xs + static_cast<int64_t>(M) * (K >> 5));
    const int64_t off_hs = align256(off_hq + static_cast<int64_t>(P) * I);
    const int64_t off_yp = align256(off_hs + static_cast<int64_t>(P) * (I >> 5));
    const int64_t off_plan = align256(off_yp + static_cast<int64_t>(P) * K * 2);
    const int64_t plan_bytes = static_cast<int64_t>(1 + 2 * E + 1 + P) * 4;
    auto ws = acquire_small_ws(x.device().index(), align256(off_plan + plan_bytes), w1.options(), stream);
    auto* ws_ptr = ws.data_ptr<uint8_t>();

    TcMoeParams tp{};
    tp.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    tp.ids = ids.data_ptr<int32_t>();
    tp.weights = weights.data_ptr<float>();
    tp.w1 = w1.data_ptr<uint8_t>();
    tp.s1 = s1.data_ptr<uint8_t>();
    tp.w2 = w2.data_ptr<uint8_t>();
    tp.s2 = s2.data_ptr<uint8_t>();
    tp.xq = ws_ptr + off_xq;
    tp.xs = ws_ptr + off_xs;
    tp.hq = ws_ptr + off_hq;
    tp.hs = ws_ptr + off_hs;
    tp.y_pairs = reinterpret_cast<__nv_bfloat16*>(ws_ptr + off_yp);
    tp.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    tp.plan_buf = reinterpret_cast<int32_t*>(ws_ptr + off_plan);
    tp.M = M;
    tp.E = E;
    tp.K = K;
    tp.I = I;
    tp.topk = topk;
    tp.P = P;
    tp.clamp_scale = static_cast<float>(clamp_scale);
    tp.inv_clamp_scale = 1.0f / tp.clamp_scale;

    tc_plan_and_quant_x_kernel<<<dim3(static_cast<unsigned>(M + 1)), 128, 0, stream>>>(tp);
    if (scales_swizzled) {
      tc_mxfp4_up_kernel<true><<<dim3(static_cast<unsigned>((I + 127) / 128), exp_grid), 128, 0, stream>>>(tp);
      tc_mxfp4_down_kernel<true><<<dim3(static_cast<unsigned>((K + 63) / 64), exp_grid), 128, 0, stream>>>(tp);
    } else {
      tc_mxfp4_up_kernel<false><<<dim3(static_cast<unsigned>((I + 127) / 128), exp_grid), 128, 0, stream>>>(tp);
      tc_mxfp4_down_kernel<false><<<dim3(static_cast<unsigned>((K + 63) / 64), exp_grid), 128, 0, stream>>>(tp);
    }
    combine_pairs_vec_kernel<<<c_grid, c_blk, 0, stream>>>(
        tp.y_pairs, tp.ids, tp.weights, tp.out, M, K, topk, E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  if (use_bf16_tc) {
    const int64_t off_h = 0;
    const int64_t off_yp = align256(off_h + static_cast<int64_t>(P) * I * 2);
    const int64_t off_plan = align256(off_yp + static_cast<int64_t>(P) * K * 2);
    const int64_t plan_bytes = static_cast<int64_t>(1 + 2 * E + 1 + P) * 4;
    auto ws_bf = acquire_small_ws(x.device().index(), align256(off_plan + plan_bytes), w1.options(), stream);
    auto* wp = ws_bf.data_ptr<uint8_t>();

    Bf16TcMoeParams bp{};
    bp.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    bp.ids = ids.data_ptr<int32_t>();
    bp.w1 = w1.data_ptr<uint8_t>();
    bp.s1 = s1.data_ptr<uint8_t>();
    bp.w2 = w2.data_ptr<uint8_t>();
    bp.s2 = s2.data_ptr<uint8_t>();
    bp.h = reinterpret_cast<__nv_bfloat16*>(wp + off_h);
    bp.y_pairs = reinterpret_cast<__nv_bfloat16*>(wp + off_yp);
    bp.plan_buf = reinterpret_cast<int32_t*>(wp + off_plan);
    bp.M = M;
    bp.E = E;
    bp.K = K;
    bp.I = I;
    bp.topk = topk;
    bp.P = P;
    bp.clamp_scale = static_cast<float>(clamp_scale);
    bp.inv_clamp_scale = 1.0f / bp.clamp_scale;

    auto launch_bf = [&](auto kfn, dim3 grid, unsigned block) {
      if (is_sm9x) launch_pdl(kfn, grid, block, stream, bp);
      else kfn<<<grid, block, 0, stream>>>(bp);
    };
    launch_bf(bf16_tc_plan_kernel, dim3(1), 256);
    auto dispatch_swz = [&](auto swz_c) {
      constexpr bool kSwz = decltype(swz_c)::value;
      if (M <= 8) {
        launch_bf(bf16_tc_mxfp4_kernel<true, kSwz, 1, 1>, dim3(static_cast<unsigned>(I / 64), exp_grid), 128);
        launch_bf(bf16_tc_mxfp4_kernel<false, kSwz, 1, 1>, dim3(static_cast<unsigned>(K / 64), exp_grid), 128);
      } else if (M <= 16) {
        launch_bf(bf16_tc_mxfp4_kernel<true, kSwz, 2, 2>, dim3(static_cast<unsigned>(I / 128), exp_grid), 128);
        launch_bf(bf16_tc_mxfp4_kernel<false, kSwz, 1, 2>, dim3(static_cast<unsigned>(K / 64), exp_grid), 128);
      } else {
        launch_bf(bf16_tc_mxfp4_kernel<true, kSwz, 2, 4>, dim3(static_cast<unsigned>(I / 128), exp_grid), 128);
        launch_bf(bf16_tc_mxfp4_kernel<false, kSwz, 1, 4>, dim3(static_cast<unsigned>(K / 64), exp_grid), 128);
      }
    };
    if (scales_swizzled) dispatch_swz(std::true_type{});
    else dispatch_swz(std::false_type{});
    combine_pairs_vec_kernel<<<c_grid, c_blk, 0, stream>>>(
        bp.y_pairs, ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, topk, E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  const int64_t off_h = 0;
  const int64_t off_yp = align256(off_h + static_cast<int64_t>(P) * I * 2);
  auto ws_fb = acquire_small_ws(
      x.device().index(), align256(off_yp + static_cast<int64_t>(P) * K * 2), w1.options(), stream);
  auto* ws_fb_ptr = ws_fb.data_ptr<uint8_t>();

  MoeParams p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int32_t>();
  p.weights = weights.data_ptr<float>();
  p.w1 = w1.data_ptr<uint8_t>();
  p.s1 = s1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.s2 = s2.data_ptr<uint8_t>();
  p.h = reinterpret_cast<__nv_bfloat16*>(ws_fb_ptr + off_h);
  p.y_pairs = reinterpret_cast<__nv_bfloat16*>(ws_fb_ptr + off_yp);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.M = M;
  p.E = E;
  p.K = K;
  p.I = I;
  p.topk = topk;
  p.P = P;
  p.clamp_scale = static_cast<float>(clamp_scale);
  p.inv_clamp_scale = 1.0f / p.clamp_scale;

  if (scales_swizzled) {
    launch_pdl(mxfp4_expert_kernel<true, true>, dim3((I + kBlockRows - 1) / kBlockRows, exp_grid), kWarps * 32, stream, p);
    launch_pdl(mxfp4_expert_kernel<false, true>, dim3((K + kBlockRows - 1) / kBlockRows, exp_grid), kWarps * 32, stream, p);
  } else {
    launch_pdl(mxfp4_expert_kernel<true, false>, dim3((I + kBlockRows - 1) / kBlockRows, exp_grid), kWarps * 32, stream, p);
    launch_pdl(mxfp4_expert_kernel<false, false>, dim3((K + kBlockRows - 1) / kBlockRows, exp_grid), kWarps * 32, stream, p);
  }
  combine_pairs_vec_kernel<<<c_grid, c_blk, 0, stream>>>(
      p.y_pairs, p.ids, p.weights, p.out, M, K, topk, E);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void sigmoid_score_route_budget_cuda(
    torch::Tensor logits,
    c10::optional<torch::Tensor> bias_opt,
    c10::optional<torch::Tensor> slots_opt,
    torch::Tensor ids,
    torch::Tensor weights,
    int64_t K,
    int64_t keep,
    int64_t budget,
    double routed_scale,
    int64_t steps,
    int64_t per_request,
    int64_t min_cap,
    bool strict,
    int64_t min_keep) {
  const c10::cuda::CUDAGuard guard(logits.device());
  const int R = static_cast<int>(logits.size(0));
  const int E = static_cast<int>(logits.size(1));
  const int stride_l = static_cast<int>(logits.stride(0));
  if (R == 0) return;

  TORCH_CHECK(R <= kBudgetMaxR && E <= kBudgetMaxE && K <= kBudgetCand && steps > 0);

  const bool has_bias = bias_opt.has_value() && bias_opt.value().defined();
  const bool has_slots = slots_opt.has_value() && slots_opt.value().defined();
  const int32_t* slots_ptr = has_slots ? slots_opt.value().data_ptr<int32_t>() : nullptr;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

  auto bws = acquire_budget_ws(logits.device().index(), logits.options().dtype(torch::kUInt8), stream);
  uint8_t* ws_ptr = bws.data_ptr<uint8_t>();
  int32_t* d_cand_id = reinterpret_cast<int32_t*>(ws_ptr);
  float* d_cand_sc = reinterpret_cast<float*>(ws_ptr + 10240);
  uint32_t* d_core = reinterpret_cast<uint32_t*>(ws_ptr + 20480);
  uint32_t* d_top1 = reinterpret_cast<uint32_t*>(ws_ptr + 20736);
  uint8_t* d_real = ws_ptr + 20992;

  auto dispatch_cfg = [&](auto l_dummy, auto b_dummy, auto n_c, auto strict_c) {
    using scalar_t = decltype(l_dummy);
    using bias_t = decltype(b_dummy);
    constexpr int kN = decltype(n_c)::value;
    const bias_t* bias_ptr = has_bias ? reinterpret_cast<const bias_t*>(bias_opt.value().data_ptr()) : nullptr;
    budget_route_rank_kernel<scalar_t, bias_t, kN><<<static_cast<unsigned>(R), 256, 0, stream>>>(
        reinterpret_cast<const scalar_t*>(logits.data_ptr()),
        bias_ptr, slots_ptr, d_cand_id, d_cand_sc, d_core, d_top1, d_real,
        E, stride_l, static_cast<int>(keep), static_cast<int>(min_keep), static_cast<int>(budget),
        static_cast<int>(per_request), static_cast<int>(min_cap), static_cast<int>(steps), has_bias, has_slots);
    budget_route_select_pick_kernel<scalar_t, bias_t, kN, decltype(strict_c)::value>
        <<<1, 256, 0, stream>>>(
            reinterpret_cast<const scalar_t*>(logits.data_ptr()),
            bias_ptr, slots_ptr, d_cand_id, d_cand_sc, d_core, d_top1, d_real,
            ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
            R, E, stride_l, static_cast<int>(K), static_cast<int>(budget),
            static_cast<int>(per_request), static_cast<int>(min_cap), static_cast<int>(steps),
            static_cast<float>(routed_scale), has_bias, has_slots);
  };

  auto dispatch_flags = [&](auto l_dummy, auto b_dummy, auto n_c) {
    if (strict) dispatch_cfg(l_dummy, b_dummy, n_c, std::true_type{});
    else dispatch_cfg(l_dummy, b_dummy, n_c, std::false_type{});
  };

  auto dispatch_n = [&](auto l_dummy, auto b_dummy) {
    if (E <= 512) dispatch_flags(l_dummy, b_dummy, std::integral_constant<int, 512>{});
    else dispatch_flags(l_dummy, b_dummy, std::integral_constant<int, 1024>{});
  };

  auto dispatch_bias = [&](auto l_dummy) {
    if (!has_bias || bias_opt.value().dtype() == torch::kFloat) {
      dispatch_n(l_dummy, float{});
    } else {
      dispatch_n(l_dummy, __nv_bfloat16{});
    }
  };

  if (logits.dtype() == torch::kBFloat16) dispatch_bias(__nv_bfloat16{});
  else dispatch_bias(float{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// 100% GPU-resident, zero-CPU-sync padded-4 MoE routing plan with deterministic upper-bounded buffers.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t>
mxfp4_plan_padded4(torch::Tensor ids, int64_t E) {
  const c10::cuda::CUDAGuard guard(ids.device());
  const int M = static_cast<int>(ids.size(0));
  const int topk = static_cast<int>(ids.size(1));
  const int64_t P = static_cast<int64_t>(M) * topk;
  const int64_t active_bound = std::min<int64_t>(P, E);
  const int64_t P_max = ((P + 3 * active_bound + 3) / 4) * 4;
  const int64_t sf_rows_max = (P_max == 0) ? 0 : (((P_max + E * 127 + 127) / 128) * 128);

  auto i32_opts = ids.options().dtype(torch::kInt32);
  auto counts = torch::zeros({E}, i32_opts);
  auto m_indptr = torch::empty({E + 1}, i32_opts);
  auto sf_offsets = torch::empty({E}, i32_opts);
  auto cursor = torch::empty({E}, i32_opts);

  auto tok_idx = torch::empty({P_max}, i32_opts);
  auto row_exp = torch::empty({P_max}, i32_opts);
  auto row_loc = torch::empty({P_max}, i32_opts);
  auto where = torch::empty({P}, ids.options().dtype(torch::kInt64));

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (P > 0) {
    plan_count_kernel<<<static_cast<unsigned>((P + 255) / 256), 256, 0, stream>>>(
        ids.data_ptr<int32_t>(), static_cast<int>(P), static_cast<int>(E), counts.data_ptr<int32_t>());
  }
  plan_scan_kernel<<<1, 1, 0, stream>>>(
      counts.data_ptr<int32_t>(), m_indptr.data_ptr<int32_t>(),
      sf_offsets.data_ptr<int32_t>(), cursor.data_ptr<int32_t>(),
      static_cast<int>(E));

  if (P > 0 && P_max > 0) {
    plan_scatter_kernel<<<static_cast<unsigned>((P + 255) / 256), 256, 0, stream>>>(
        ids.data_ptr<int32_t>(), m_indptr.data_ptr<int32_t>(), cursor.data_ptr<int32_t>(),
        tok_idx.data_ptr<int32_t>(), row_exp.data_ptr<int32_t>(), row_loc.data_ptr<int32_t>(),
        where.data_ptr<int64_t>(), static_cast<int>(P), static_cast<int>(E), topk);
    plan_pad_meta_kernel<<<static_cast<unsigned>(E), 32, 0, stream>>>(
        m_indptr.data_ptr<int32_t>(), cursor.data_ptr<int32_t>(),
        tok_idx.data_ptr<int32_t>(), row_exp.data_ptr<int32_t>(),
        row_loc.data_ptr<int32_t>(), static_cast<int>(E));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {m_indptr, sf_offsets, tok_idx, row_exp, row_loc, where, P_max, sf_rows_max};
}

torch::Tensor swizzle_sfb_128x4_cuda(torch::Tensor s) {
  const c10::cuda::CUDAGuard guard(s.device());
  const int E = static_cast<int>(s.size(0));
  const int N = static_cast<int>(s.size(1));
  const int G = static_cast<int>(s.size(2));
  TORCH_CHECK(N % 128 == 0 && G % 4 == 0, "swizzle_sfb_128x4_cuda requires N%128==0 and G%4==0");
  auto out = torch::empty_like(s);
  const int total_tiles = E * (N >> 7) * (G >> 2);
  if (total_tiles == 0) return out;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  swizzle_sfb_128x4_kernel<<<static_cast<unsigned>(total_tiles), 128, 0, stream>>>(
      s.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), E, N, G);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void swizzle_sfb_128x4_inplace_cuda(torch::Tensor s) {
  const c10::cuda::CUDAGuard guard(s.device());
  const int E = static_cast<int>(s.size(0));
  const int N = static_cast<int>(s.size(1));
  const int G = static_cast<int>(s.size(2));
  TORCH_CHECK(s.is_contiguous() && s.dtype() == torch::kUInt8);
  TORCH_CHECK(N % 128 == 0 && G % 4 == 0, "swizzle_sfb_128x4_inplace_cuda requires N%128==0 and G%4==0");
  if (E == 0 || N == 0 || G == 0) return;

  // Bounded <= 2 MB transient chunk buffer, 0 persistent UMA growth
  const int64_t bytes_per_exp = static_cast<int64_t>(N) * G;
  const int chunk_e = std::max(1, std::min<int>(E, static_cast<int>((2 * 1024 * 1024) / std::max<int64_t>(1, bytes_per_exp))));
  auto tmp = torch::empty({chunk_e, N, G}, s.options());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int tiles_per_exp = (N >> 7) * (G >> 2);

  for (int e0 = 0; e0 < E; e0 += chunk_e) {
    const int cur_e = std::min(chunk_e, E - e0);
    auto slice = s.narrow(0, e0, cur_e);
    auto tmp_view = tmp.narrow(0, 0, cur_e);
    const int total_tiles = cur_e * tiles_per_exp;
    swizzle_sfb_128x4_kernel<<<static_cast<unsigned>(total_tiles), 128, 0, stream>>>(
        slice.data_ptr<uint8_t>(), tmp_view.data_ptr<uint8_t>(), cur_e, N, G);
    slice.copy_(tmp_view);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> grouped_quant_mxfp8_cuda(
    torch::Tensor src,
    torch::Tensor tok_idx,
    torch::Tensor row_exp,
    torch::Tensor row_loc,
    torch::Tensor sf_offsets,
    int64_t sf_rows,
    bool act_relu2,
    double clamp_scale,
    c10::optional<torch::Tensor> m_indptr_opt) {
  const c10::cuda::CUDAGuard guard(src.device());
  const int P_max = static_cast<int>(tok_idx.size(0));
  const int K = static_cast<int>(src.size(1));
  TORCH_CHECK(K % 32 == 0 && (K >> 5) % 4 == 0, "K must be multiple of 128");
  const int n_groups = K >> 5;
  auto q = torch::empty({P_max, K}, src.options().dtype(torch::kFloat8_e4m3fn));
  // Zero-initialize so expert SF padding rows [len_e, ceil(len_e/128)*128) never hold 0xFF (NaN in e8m0fnu).
  auto sfa = torch::zeros({sf_rows, n_groups}, src.options().dtype(torch::kUInt8));
  if (P_max == 0) return {q, sfa};

  const int32_t* p_pad_ptr = nullptr;
  if (m_indptr_opt.has_value() && m_indptr_opt->defined()) {
    p_pad_ptr = m_indptr_opt->data_ptr<int32_t>() + (m_indptr_opt->size(0) - 1);
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const float cs = static_cast<float>(clamp_scale);
  auto dispatch_act = [&](auto act_c) {
    constexpr bool kAct = decltype(act_c)::value;
    if (K == 768) {
      grouped_quant_mxfp8_k768_kernel<kAct><<<dim3(static_cast<unsigned>((P_max + 3) / 4)), 384, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()), src.stride(0),
          tok_idx.data_ptr<int32_t>(), row_exp.data_ptr<int32_t>(),
          row_loc.data_ptr<int32_t>(), sf_offsets.data_ptr<int32_t>(), p_pad_ptr,
          reinterpret_cast<uint8_t*>(q.data_ptr()), sfa.data_ptr<uint8_t>(),
          P_max, cs, 1.0f / cs);
    } else {
      dim3 grid(static_cast<unsigned>((P_max + 1) / 2), static_cast<unsigned>((n_groups + 31) / 32));
      grouped_quant_mxfp8_kernel<kAct><<<grid, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()), src.stride(0),
          tok_idx.data_ptr<int32_t>(), row_exp.data_ptr<int32_t>(),
          row_loc.data_ptr<int32_t>(), sf_offsets.data_ptr<int32_t>(), p_pad_ptr,
          reinterpret_cast<uint8_t*>(q.data_ptr()), sfa.data_ptr<uint8_t>(),
          P_max, K, cs, 1.0f / cs);
    }
  };
  if (act_relu2) dispatch_act(std::true_type{});
  else dispatch_act(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, sfa};
}

torch::Tensor mxfp4_combine_sorted_cuda(
    torch::Tensor y_sorted, torch::Tensor where, torch::Tensor weights, int64_t K) {
  const c10::cuda::CUDAGuard guard(y_sorted.device());
  const int M = static_cast<int>(weights.size(0));
  const int topk = static_cast<int>(weights.size(1));
  auto out = torch::empty({M, K}, y_sorted.options());
  if (M == 0) return out;
  TORCH_CHECK(K % 8 == 0, "K must be multiple of 8");
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (K == 768) {
    mxfp4_combine_sorted_k768_kernel<<<static_cast<unsigned>((M + 3) / 4), 384, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
        where.data_ptr<int64_t>(), weights.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, topk);
  } else {
    const int k8 = static_cast<int>(K >> 3);
    dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>((k8 + 127) / 128));
    mxfp4_combine_sorted_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(y_sorted.data_ptr()),
        where.data_ptr<int64_t>(), weights.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, static_cast<int>(K), topk);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mxfp4_moe_small", &mxfp4_moe_small,
        "Small-M native MXFP4 non-gated MoE with clamped_relu2",
        py::arg("x"), py::arg("ids"), py::arg("weights"),
        py::arg("w1"), py::arg("s1"), py::arg("w2"), py::arg("s2"),
        py::arg("clamp_scale"), py::arg("max_experts"),
        py::arg("scales_swizzled") = false, py::arg("allow_w4a8") = true);
  m.def("sigmoid_score_route_budget_cuda", &sigmoid_score_route_budget_cuda,
        "2-kernel bitonic budgeted sigmoid routing");
  m.def("mxfp4_plan_padded4", &mxfp4_plan_padded4, "Build 4-padded MoE routing plan on GPU without CPU sync");
  m.def("swizzle_sfb_128x4_cuda", &swizzle_sfb_128x4_cuda, "Vectorized 3D 128x4 scale swizzle");
  m.def("swizzle_sfb_128x4_inplace_cuda", &swizzle_sfb_128x4_inplace_cuda, "In-place chunked 3D 128x4 scale swizzle");
  m.def("grouped_quant_mxfp8_cuda", &grouped_quant_mxfp8_cuda,
        "Grouped gather/clamped_relu2 + swizzled MXFP8 quant",
        py::arg("src"), py::arg("tok_idx"), py::arg("row_exp"), py::arg("row_loc"),
        py::arg("sf_offsets"), py::arg("sf_rows"), py::arg("act_relu2"), py::arg("clamp_scale"),
        py::arg("m_indptr") = c10::nullopt);
  m.def("mxfp4_combine_sorted_cuda", &mxfp4_combine_sorted_cuda, "Vectorized sorted MoE combine");
}
