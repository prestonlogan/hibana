// SPDX-License-Identifier: Apache-2.0
// Small-M (1..16 rows) BF16-activation x NVFP4-weight tensor-core GEMM for SM120/121.
// Weights are pre-packed once at load time into warp-coalesced MMA tile order:
//   w_pack: uint8 [N/16, K/64, 32, 16] -> 1 coalesced 128-bit LDG per lane per 64-k step (4 x m16n8k16 MMAs)
//   sf_pack: uint32 [N/16, K/64, 16] -> 64 bytes per warp per 64-k step (lanes 0..15 load, shfl_sync to all 32)
// Activations x [M, K] stay BF16, avoiding 4-bit activation quantization error and extra quant launches.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <torch/extension.h>

namespace {

constexpr int kMaxRows = 16;
constexpr int kSplitK = 8;  // 8 warps = 256 threads/block, each warp owns 16 output rows and K / 8 columns

__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
  const uint32_t sign = (nib & 8u) << 28;
  const uint32_t mag = nib & 7u;
  const uint32_t bits = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3f000000u : (0x3f000000u + (mag << 22)));
  return __uint_as_float(sign | bits);
}

__device__ __forceinline__ uint32_t dequant_pair_bf16x2(uint32_t byte, float sf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte & 0xFFu), __NV_E2M1);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
  const __nv_bfloat162 v = __floats2bfloat162_rn(f.x * sf, f.y * sf);
#else
  const __nv_bfloat162 v = __floats2bfloat162_rn(
      e2m1_to_f32(byte & 0xFu) * sf,
      e2m1_to_f32((byte >> 4) & 0xFu) * sf);
#endif
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint32_t raw) {
  const uint8_t b = static_cast<uint8_t>(raw & 0xFFu);
  const __nv_fp8_e4m3 v = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
  return static_cast<float>(v);
}

__device__ __forceinline__ void mma_m16n8k16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t silu_mul_bf16x2(uint32_t g_bits, uint32_t u_bits) {
  const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g_bits));
  const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_bits));
  const float y0 = (g.x / (1.0f + expf(-g.x))) * u.x;
  const float y1 = (g.y / (1.0f + expf(-g.y))) * u.y;
  const __nv_bfloat162 r = __floats2bfloat162_rn(y0, y1);
  return *reinterpret_cast<const uint32_t*>(&r);
}

template <int NT, bool SPLIT2, bool SILU_MUL = false, int PF = 1>
__global__ void __launch_bounds__(kSplitK * 32) nvfp4_w4a16_tc_kernel(
    const uint16_t* __restrict__ x,
    const uint4* __restrict__ w_pack,
    const uint32_t* __restrict__ sf_pack,
    const float* __restrict__ inv_gs_w,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ out2,
    int M, int N, int n1, int n2, int K) {
  const int tile0 = blockIdx.x * 2;
  const int row0 = tile0 * 16;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int steps_total = K >> 6;  // K / 64
  const int steps_per_split = steps_total / kSplitK;
  const int s0 = warp * steps_per_split;
  const int s1 = s0 + steps_per_split;

  const size_t tb0 = static_cast<size_t>(tile0) * steps_total;
  const size_t tb1 = static_cast<size_t>(tile0 + 1) * steps_total;
  const uint4* __restrict__ wp0 = w_pack + (tb0 + s0) * 32 + lane;
  const uint4* __restrict__ wp1 = w_pack + (tb1 + s0) * 32 + lane;
  const uint32_t* __restrict__ sfp0 = sf_pack + (tb0 + s0) * 16 + (lane & 15);
  const uint32_t* __restrict__ sfp1 = sf_pack + (tb1 + s0) * 16 + (lane & 15);

  const uint16_t* __restrict__ x_row[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m = nt * 8 + g;
    x_row[nt] = (m < M) ? (x + static_cast<size_t>(m) * (SILU_MUL ? (2 * K) : K)) : nullptr;
  }

  float acc0[NT][4], acc1[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    acc0[nt][0] = 0.f; acc0[nt][1] = 0.f; acc0[nt][2] = 0.f; acc0[nt][3] = 0.f;
    acc1[nt][0] = 0.f; acc1[nt][1] = 0.f; acc1[nt][2] = 0.f; acc1[nt][3] = 0.f;
  }

  if constexpr (PF > 1) {
    // HIBANA_NVFP4_TC_PF: PF steps of each tile in flight per warp (ring of registers), the same MMAs in the same order.
    uint4 w0r[PF], w1r[PF];
    uint32_t sf0r[PF], sf1r[PF];
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      if (s0 + i < s1) {
        w0r[i] = __ldcs(wp0 + i * 32);
        w1r[i] = __ldcs(wp1 + i * 32);
        sf0r[i] = (lane < 16) ? __ldcs(sfp0 + i * 16) : 0u;
        sf1r[i] = (lane < 16) ? __ldcs(sfp1 + i * 16) : 0u;
      }
    }
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    for (int sb = s0; sb < s1; sb += PF) {
#pragma unroll
      for (int slot = 0; slot < PF; ++slot) {
        const int st = sb + slot;
        if (st < s1) {
          const uint4 w0_cur = w0r[slot], w1_cur = w1r[slot];
          const uint32_t sf0_cur = sf0r[slot], sf1_cur = sf1r[slot];
          if (st + PF < s1) {
            const int ahead = st + PF - s0;
            w0r[slot] = __ldcs(wp0 + ahead * 32);
            w1r[slot] = __ldcs(wp1 + ahead * 32);
            sf0r[slot] = (lane < 16) ? __ldcs(sfp0 + ahead * 16) : 0u;
            sf1r[slot] = (lane < 16) ? __ldcs(sfp1 + ahead * 16) : 0u;
          }
          const uint32_t s0a = __shfl_sync(0xffffffffu, sf0_cur, g);
          const uint32_t s0b = __shfl_sync(0xffffffffu, sf0_cur, g + 8);
          const uint32_t s1a = __shfl_sync(0xffffffffu, sf1_cur, g);
          const uint32_t s1b = __shfl_sync(0xffffffffu, sf1_cur, g + 8);
          const uint32_t w0v[4] = {w0_cur.x, w0_cur.y, w0_cur.z, w0_cur.w};
          const uint32_t w1v[4] = {w1_cur.x, w1_cur.y, w1_cur.z, w1_cur.w};
          const int k_base = (st << 6) + (t << 1);

      #pragma unroll
          for (int sub = 0; sub < 4; ++sub) {
            const int k_off = k_base + (sub << 4);
            uint32_t b0[NT], b1[NT];
      #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
              if (x_row[nt] != nullptr) {
                if constexpr (SILU_MUL) {
                  b0[nt] = silu_mul_bf16x2(*reinterpret_cast<const uint32_t*>(x_row[nt] + k_off),
                                           *reinterpret_cast<const uint32_t*>(x_row[nt] + K + k_off));
                  b1[nt] = silu_mul_bf16x2(*reinterpret_cast<const uint32_t*>(x_row[nt] + k_off + 8),
                                           *reinterpret_cast<const uint32_t*>(x_row[nt] + K + k_off + 8));
                } else {
                  b0[nt] = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off);
                  b1[nt] = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off + 8);
                }
              } else {
                b0[nt] = 0u;
                b1[nt] = 0u;
              }
            }
            {
              const float sc0 = fp8_e4m3_to_f32(s0a >> (sub * 8));
              const float sc1 = fp8_e4m3_to_f32(s0b >> (sub * 8));
              const uint32_t packed = w0v[sub];
              const uint32_t a0 = dequant_pair_bf16x2(packed, sc0);
              const uint32_t a1 = dequant_pair_bf16x2(packed >> 8, sc1);
              const uint32_t a2 = dequant_pair_bf16x2(packed >> 16, sc0);
              const uint32_t a3 = dequant_pair_bf16x2(packed >> 24, sc1);
      #pragma unroll
              for (int nt = 0; nt < NT; ++nt) {
                mma_m16n8k16(acc0[nt][0], acc0[nt][1], acc0[nt][2], acc0[nt][3], a0, a1, a2, a3, b0[nt], b1[nt]);
              }
            }
            {
              const float sc0 = fp8_e4m3_to_f32(s1a >> (sub * 8));
              const float sc1 = fp8_e4m3_to_f32(s1b >> (sub * 8));
              const uint32_t packed = w1v[sub];
              const uint32_t a0 = dequant_pair_bf16x2(packed, sc0);
              const uint32_t a1 = dequant_pair_bf16x2(packed >> 8, sc1);
              const uint32_t a2 = dequant_pair_bf16x2(packed >> 16, sc0);
              const uint32_t a3 = dequant_pair_bf16x2(packed >> 24, sc1);
      #pragma unroll
              for (int nt = 0; nt < NT; ++nt) {
                mma_m16n8k16(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3], a0, a1, a2, a3, b0[nt], b1[nt]);
              }
            }
          }
        }
      }
    }
  } else {
    // Prefetch next step while computing current 4 MMAs; stream weights (__ldcs) under PDL overlap.
    uint4 w0_cur = __ldcs(wp0);
    uint4 w1_cur = __ldcs(wp1);
    uint32_t sf0_cur = (lane < 16) ? __ldcs(sfp0) : 0u;
    uint32_t sf1_cur = (lane < 16) ? __ldcs(sfp1) : 0u;
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

    for (int st = s0; st < s1; ++st) {
      uint4 w0_next, w1_next;
      uint32_t sf0_next = 0u, sf1_next = 0u;
      if (st + 1 < s1) {
        w0_next = __ldcs(wp0 + 32);
        w1_next = __ldcs(wp1 + 32);
        if (lane < 16) {
          sf0_next = __ldcs(sfp0 + 16);
          sf1_next = __ldcs(sfp1 + 16);
        }
      }
      const uint32_t s0a = __shfl_sync(0xffffffffu, sf0_cur, g);
      const uint32_t s0b = __shfl_sync(0xffffffffu, sf0_cur, g + 8);
      const uint32_t s1a = __shfl_sync(0xffffffffu, sf1_cur, g);
      const uint32_t s1b = __shfl_sync(0xffffffffu, sf1_cur, g + 8);
      const uint32_t w0v[4] = {w0_cur.x, w0_cur.y, w0_cur.z, w0_cur.w};
      const uint32_t w1v[4] = {w1_cur.x, w1_cur.y, w1_cur.z, w1_cur.w};
      const int k_base = (st << 6) + (t << 1);

  #pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int k_off = k_base + (sub << 4);
        uint32_t b0[NT], b1[NT];
  #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (x_row[nt] != nullptr) {
            if constexpr (SILU_MUL) {
              b0[nt] = silu_mul_bf16x2(*reinterpret_cast<const uint32_t*>(x_row[nt] + k_off),
                                       *reinterpret_cast<const uint32_t*>(x_row[nt] + K + k_off));
              b1[nt] = silu_mul_bf16x2(*reinterpret_cast<const uint32_t*>(x_row[nt] + k_off + 8),
                                       *reinterpret_cast<const uint32_t*>(x_row[nt] + K + k_off + 8));
            } else {
              b0[nt] = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off);
              b1[nt] = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off + 8);
            }
          } else {
            b0[nt] = 0u;
            b1[nt] = 0u;
          }
        }
        {
          const float sc0 = fp8_e4m3_to_f32(s0a >> (sub * 8));
          const float sc1 = fp8_e4m3_to_f32(s0b >> (sub * 8));
          const uint32_t packed = w0v[sub];
          const uint32_t a0 = dequant_pair_bf16x2(packed, sc0);
          const uint32_t a1 = dequant_pair_bf16x2(packed >> 8, sc1);
          const uint32_t a2 = dequant_pair_bf16x2(packed >> 16, sc0);
          const uint32_t a3 = dequant_pair_bf16x2(packed >> 24, sc1);
  #pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k16(acc0[nt][0], acc0[nt][1], acc0[nt][2], acc0[nt][3], a0, a1, a2, a3, b0[nt], b1[nt]);
          }
        }
        {
          const float sc0 = fp8_e4m3_to_f32(s1a >> (sub * 8));
          const float sc1 = fp8_e4m3_to_f32(s1b >> (sub * 8));
          const uint32_t packed = w1v[sub];
          const uint32_t a0 = dequant_pair_bf16x2(packed, sc0);
          const uint32_t a1 = dequant_pair_bf16x2(packed >> 8, sc1);
          const uint32_t a2 = dequant_pair_bf16x2(packed >> 16, sc0);
          const uint32_t a3 = dequant_pair_bf16x2(packed >> 24, sc1);
  #pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            mma_m16n8k16(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3], a0, a1, a2, a3, b0[nt], b1[nt]);
          }
        }
      }
      w0_cur = w0_next;
      w1_cur = w1_next;
      sf0_cur = sf0_next;
      sf1_cur = sf1_next;
      wp0 += 32;
      wp1 += 32;
      sfp0 += 16;
      sfp1 += 16;
    }
  }

  __shared__ float red[kSplitK][32][kMaxRows + 1];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int c0 = nt * 8 + (t << 1);
    red[warp][g][c0] = acc0[nt][0];
    red[warp][g][c0 + 1] = acc0[nt][1];
    red[warp][g + 8][c0] = acc0[nt][2];
    red[warp][g + 8][c0 + 1] = acc0[nt][3];
    red[warp][16 + g][c0] = acc1[nt][0];
    red[warp][16 + g][c0 + 1] = acc1[nt][1];
    red[warp][24 + g][c0] = acc1[nt][2];
    red[warp][24 + g][c0 + 1] = acc1[nt][3];
  }
  __syncthreads();

  const float scale = __ldg(inv_gs_w);
  for (int idx = threadIdx.x; idx < 32 * M; idx += kSplitK * 32) {
    const int r = idx & 31;
    const int m = idx >> 5;
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < kSplitK; ++w) sum += red[w][r][m];
    const __nv_bfloat16 val = __float2bfloat16_rn(sum * scale);
    if constexpr (SPLIT2) {
      if (row0 + r < n1) {
        out[static_cast<size_t>(m) * n1 + row0 + r] = val;
      } else {
        out2[static_cast<size_t>(m) * n2 + (row0 + r - n1)] = val;
      }
    } else {
      out[static_cast<size_t>(m) * N + row0 + r] = val;
    }
  }
}

// 1N-tile variant for small N (N <= 2048, e.g. shared_gu 1024, gdn_out/attn_o/shared_dn/dflash 2048):
// Grid = N / 16 (64 blocks for N=1024, 128 blocks for N=2048 -> eliminates idle SMs and tail waves) and half smem.
template <int NT, bool SILU_MUL = false, bool TILE_GS = false>
__global__ void __launch_bounds__(kSplitK * 32) nvfp4_w4a16_tc_1n_kernel(
    const uint16_t* __restrict__ x,
    const uint4* __restrict__ w_pack,
    const uint32_t* __restrict__ sf_pack,
    const float* __restrict__ inv_gs_w,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  const int tile0 = blockIdx.x;
  const int row0 = tile0 * 16;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int steps_total = K >> 6;
  const int steps_per_split = steps_total / kSplitK;
  const int s0 = warp * steps_per_split;
  const int s1 = s0 + steps_per_split;

  const size_t tb0 = static_cast<size_t>(tile0) * steps_total;
  const uint4* __restrict__ wp0 = w_pack + (tb0 + s0) * 32 + lane;
  const uint32_t* __restrict__ sfp0 = sf_pack + (tb0 + s0) * 16 + (lane & 15);

  const int x_stride = SILU_MUL ? (2 * K) : K;
  const uint16_t* __restrict__ x_row[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m = nt * 8 + g;
    x_row[nt] = (m < M) ? (x + static_cast<size_t>(m) * x_stride) : nullptr;
  }

  float acc0[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    acc0[nt][0] = 0.f; acc0[nt][1] = 0.f; acc0[nt][2] = 0.f; acc0[nt][3] = 0.f;
  }

  uint4 w0_cur = __ldcs(wp0);
  uint32_t sf0_cur = (lane < 16) ? __ldcs(sfp0) : 0u;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  for (int st = s0; st < s1; ++st) {
    uint4 w0_next;
    uint32_t sf0_next = 0u;
    if (st + 1 < s1) {
      w0_next = __ldcs(wp0 + 32);
      if (lane < 16) sf0_next = __ldcs(sfp0 + 16);
    }
    const uint32_t s0a = __shfl_sync(0xffffffffu, sf0_cur, g);
    const uint32_t s0b = __shfl_sync(0xffffffffu, sf0_cur, g + 8);
    const uint32_t w0v[4] = {w0_cur.x, w0_cur.y, w0_cur.z, w0_cur.w};
    const int k_base = (st << 6) + (t << 1);

#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int k_off = k_base + (sub << 4);
      const float sc0 = fp8_e4m3_to_f32(s0a >> (sub * 8));
      const float sc1 = fp8_e4m3_to_f32(s0b >> (sub * 8));
      const uint32_t packed = w0v[sub];
      const uint32_t a0 = dequant_pair_bf16x2(packed, sc0);
      const uint32_t a1 = dequant_pair_bf16x2(packed >> 8, sc1);
      const uint32_t a2 = dequant_pair_bf16x2(packed >> 16, sc0);
      const uint32_t a3 = dequant_pair_bf16x2(packed >> 24, sc1);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t b0 = 0u, b1 = 0u;
        if (x_row[nt] != nullptr) {
          if constexpr (SILU_MUL) {
            b0 = silu_mul_bf16x2(*reinterpret_cast<const uint32_t*>(x_row[nt] + k_off),
                                 *reinterpret_cast<const uint32_t*>(x_row[nt] + K + k_off));
            b1 = silu_mul_bf16x2(*reinterpret_cast<const uint32_t*>(x_row[nt] + k_off + 8),
                                 *reinterpret_cast<const uint32_t*>(x_row[nt] + K + k_off + 8));
          } else {
            b0 = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off);
            b1 = *reinterpret_cast<const uint32_t*>(x_row[nt] + k_off + 8);
          }
        }
        mma_m16n8k16(acc0[nt][0], acc0[nt][1], acc0[nt][2], acc0[nt][3], a0, a1, a2, a3, b0, b1);
      }
    }
    w0_cur = w0_next;
    sf0_cur = sf0_next;
    wp0 += 32;
    sfp0 += 16;
  }

  __shared__ float red[kSplitK][16][kMaxRows + 1];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int c0 = nt * 8 + (t << 1);
    red[warp][g][c0] = acc0[nt][0];
    red[warp][g][c0 + 1] = acc0[nt][1];
    red[warp][g + 8][c0] = acc0[nt][2];
    red[warp][g + 8][c0 + 1] = acc0[nt][3];
  }
  __syncthreads();

  // TILE_GS: one global scale per 16-row tile (several weights concatenated along N, each with its own scale)
  const float scale = __ldg(inv_gs_w + (TILE_GS ? tile0 : 0));
  for (int idx = threadIdx.x; idx < 16 * M; idx += kSplitK * 32) {
    const int r = idx & 15;
    const int m = idx >> 4;
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < kSplitK; ++w) sum += red[w][r][m];
    out[static_cast<size_t>(m) * N + row0 + r] = __float2bfloat16_rn(sum * scale);
  }
}

void launch_nvfp4_tc(
    const uint16_t* xp, const uint4* wp, const uint32_t* sfp, const float* gp,
    __nv_bfloat16* op, __nv_bfloat16* op2, int M, int N, int n1, int n2, int K, bool split2, bool silu_mul = false) {
  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(kSplitK * 32);
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  // HIBANA_NVFP4_TC_1N_MAXN (default 1024): one 16-row tile per block up to this N. A tile's arithmetic is the two-tile
  // kernel's (same K split, MMA order and reduction), so outputs are bitwise equal; N = 2048 runs 128 blocks on 48 SMs
  // instead of 64 (busiest SM 3 tiles vs 2.67 average, not 4 vs 2.67).
  int max_1n = 1024;
  if (const char* v = std::getenv("HIBANA_NVFP4_TC_1N_MAXN")) max_1n = std::atoi(v);
  if (!split2 && (N <= max_1n || (N <= 2048 && K <= 512))) {
    cfg.gridDim = dim3(N / 16);
    if (silu_mul) {
      if (M <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_1n_kernel<1, true>, xp, wp, sfp, gp, op, M, N, K));
      else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_1n_kernel<2, true>, xp, wp, sfp, gp, op, M, N, K));
    } else {
      if (M <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_1n_kernel<1, false>, xp, wp, sfp, gp, op, M, N, K));
      else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_1n_kernel<2, false>, xp, wp, sfp, gp, op, M, N, K));
    }
    return;
  }
  cfg.gridDim = dim3(N / 32);
  int pf = 1;  // HIBANA_NVFP4_TC_PF=2|4|8 (read per call; graphs capture it once)
  if (const char* v = std::getenv("HIBANA_NVFP4_TC_PF")) {  // "P" or rules "P:minN,P:minN,..." (first with N >= minN)
    while (*v) {
      int p = 1, min_n = 0, used = 0;
      if (std::sscanf(v, "%d:%d%n", &p, &min_n, &used) == 2) {
        if (N >= min_n) { pf = p; break; }
        v += used;
      } else if (std::sscanf(v, "%d%n", &p, &used) == 1) {
        pf = p;
        break;
      } else {
        break;
      }
      while (*v == ',') ++v;
    }
  }
  if (pf > 1) {
#define HB_PF_LAUNCH(P)                                                                                                        \
  if (split2) {                                                                                                                \
    if (M <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<1, true, false, P>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K)); \
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<2, true, false, P>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K));      \
  } else if (silu_mul) {                                                                                                       \
    if (M <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<1, false, true, P>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K)); \
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<2, false, true, P>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K));      \
  } else {                                                                                                                     \
    if (M <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<1, false, false, P>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K)); \
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<2, false, false, P>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K));     \
  }                                                                                                                            \
  return;
    if (pf == 2) { HB_PF_LAUNCH(2) }
    if (pf == 4) { HB_PF_LAUNCH(4) }
    if (pf == 3) { HB_PF_LAUNCH(3) }
    if (pf == 6) { HB_PF_LAUNCH(6) }
    if (pf == 8) { HB_PF_LAUNCH(8) }
#undef HB_PF_LAUNCH
    TORCH_CHECK(false, "HIBANA_NVFP4_TC_PF must be 1, 2, 3, 4, 6 or 8");
  }
  if (split2) {
    if (M <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<1, true, false>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K));
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<2, true, false>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K));
  } else if (silu_mul) {
    if (M <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<1, false, true>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K));
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<2, false, true>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K));
  } else {
    if (M <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<1, false, false>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K));
    else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_kernel<2, false, false>, xp, wp, sfp, gp, op, op2, M, N, n1, n2, K));
  }
}

}  // namespace

torch::Tensor nvfp4_w4a16_tc(
    torch::Tensor x,
    torch::Tensor w_pack,
    torch::Tensor sf_pack,
    torch::Tensor inv_gs_w,
    int64_t n_out) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16,
              "x must be contiguous BF16 [M, K]");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(n_out);
  TORCH_CHECK(M >= 1 && M <= kMaxRows, "nvfp4_w4a16_tc supports M in 1..16");
  TORCH_CHECK(N % 32 == 0 && K % (kSplitK * 64) == 0, "unexpected nvfp4_w4a16_tc shape");
  TORCH_CHECK(w_pack.is_cuda() && w_pack.is_contiguous() && w_pack.nbytes() == static_cast<size_t>(N) * (K / 2),
              "w_pack byte size mismatch");
  TORCH_CHECK(sf_pack.is_cuda() && sf_pack.is_contiguous() && sf_pack.nbytes() == static_cast<size_t>(N) * (K / 16),
              "sf_pack byte size mismatch");
  TORCH_CHECK(inv_gs_w.is_cuda() && inv_gs_w.scalar_type() == at::kFloat && inv_gs_w.numel() == 1,
              "inv_gs_w must be 1-element FP32 tensor");

  auto out = torch::empty({M, N}, x.options());
  launch_nvfp4_tc(
      reinterpret_cast<const uint16_t*>(x.data_ptr()),
      reinterpret_cast<const uint4*>(w_pack.data_ptr()),
      reinterpret_cast<const uint32_t*>(sf_pack.data_ptr()),
      inv_gs_w.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      nullptr, M, N, N, 0, K, false);
  return out;
}

// Several packed weights concatenated along N (tile-major packs concatenate as bytes), each 16-row tile with its own
// global scale inv_gs_tiles[N / 16]: always the one-tile kernel, whose per-tile arithmetic is the separate launches'.
torch::Tensor nvfp4_w4a16_tc_tiles(
    torch::Tensor x,
    torch::Tensor w_pack,
    torch::Tensor sf_pack,
    torch::Tensor inv_gs_tiles,
    int64_t n_out) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16,
              "x must be contiguous BF16 [M, K]");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(n_out);
  TORCH_CHECK(M >= 1 && M <= kMaxRows, "nvfp4_w4a16_tc_tiles supports M in 1..16");
  TORCH_CHECK(N % 16 == 0 && K % (kSplitK * 64) == 0, "unexpected nvfp4_w4a16_tc_tiles shape");
  TORCH_CHECK(w_pack.is_cuda() && w_pack.is_contiguous() && w_pack.nbytes() == static_cast<size_t>(N) * (K / 2),
              "w_pack byte size mismatch");
  TORCH_CHECK(sf_pack.is_cuda() && sf_pack.is_contiguous() && sf_pack.nbytes() == static_cast<size_t>(N) * (K / 16),
              "sf_pack byte size mismatch");
  TORCH_CHECK(inv_gs_tiles.is_cuda() && inv_gs_tiles.scalar_type() == at::kFloat && inv_gs_tiles.is_contiguous() &&
              inv_gs_tiles.numel() == N / 16, "inv_gs_tiles must be FP32 [N / 16]");
  auto out = torch::empty({M, N}, x.options());
  cudaLaunchConfig_t cfg = {};
  cfg.blockDim = dim3(kSplitK * 32);
  cfg.gridDim = dim3(N / 16);
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint4*>(w_pack.data_ptr());
  const auto* sfp = reinterpret_cast<const uint32_t*>(sf_pack.data_ptr());
  const float* gp = inv_gs_tiles.data_ptr<float>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (M <= 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_1n_kernel<1, false, true>, xp, wp, sfp, gp, op, M, N, K));
  else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nvfp4_w4a16_tc_1n_kernel<2, false, true>, xp, wp, sfp, gp, op, M, N, K));
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> nvfp4_w4a16_tc_split2(
    torch::Tensor x,
    torch::Tensor w_pack,
    torch::Tensor sf_pack,
    torch::Tensor inv_gs_w,
    int64_t n1_out,
    int64_t n2_out) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.scalar_type() == at::kBFloat16,
              "x must be contiguous BF16 [M, K]");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int n1 = static_cast<int>(n1_out);
  const int n2 = static_cast<int>(n2_out);
  const int N = n1 + n2;
  TORCH_CHECK(M >= 1 && M <= kMaxRows, "nvfp4_w4a16_tc_split2 supports M in 1..16");
  TORCH_CHECK(n1 > 0 && n2 > 0 && n1 % 16 == 0 && n2 % 16 == 0 && N % 32 == 0 && K % (kSplitK * 64) == 0,
              "unexpected nvfp4_w4a16_tc_split2 shape");
  TORCH_CHECK(w_pack.is_cuda() && w_pack.is_contiguous() && w_pack.nbytes() == static_cast<size_t>(N) * (K / 2),
              "w_pack byte size mismatch");
  TORCH_CHECK(sf_pack.is_cuda() && sf_pack.is_contiguous() && sf_pack.nbytes() == static_cast<size_t>(N) * (K / 16),
              "sf_pack byte size mismatch");
  TORCH_CHECK(inv_gs_w.is_cuda() && inv_gs_w.scalar_type() == at::kFloat && inv_gs_w.numel() == 1,
              "inv_gs_w must be 1-element FP32 tensor");

  auto out1 = torch::empty({M, n1}, x.options());
  auto out2 = torch::empty({M, n2}, x.options());
  launch_nvfp4_tc(
      reinterpret_cast<const uint16_t*>(x.data_ptr()),
      reinterpret_cast<const uint4*>(w_pack.data_ptr()),
      reinterpret_cast<const uint32_t*>(sf_pack.data_ptr()),
      inv_gs_w.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out1.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out2.data_ptr()),
      M, N, n1, n2, K, true);
  return std::make_tuple(out1, out2);
}

torch::Tensor nvfp4_w4a16_tc_silu_mul(
    torch::Tensor gu,
    torch::Tensor w_pack,
    torch::Tensor sf_pack,
    torch::Tensor inv_gs_w,
    int64_t n_out) {
  TORCH_CHECK(gu.is_cuda() && gu.is_contiguous() && gu.dim() == 2 && gu.scalar_type() == at::kBFloat16,
              "gu must be contiguous BF16 [M, 2*K]");
  const int M = static_cast<int>(gu.size(0));
  const int K = static_cast<int>(gu.size(1)) / 2;
  const int N = static_cast<int>(n_out);
  TORCH_CHECK(M >= 1 && M <= kMaxRows, "nvfp4_w4a16_tc_silu_mul supports M in 1..16");
  TORCH_CHECK(N % 32 == 0 && K % (kSplitK * 64) == 0, "unexpected nvfp4_w4a16_tc_silu_mul shape");
  TORCH_CHECK(w_pack.is_cuda() && w_pack.is_contiguous() && w_pack.nbytes() == static_cast<size_t>(N) * (K / 2),
              "w_pack byte size mismatch");
  TORCH_CHECK(sf_pack.is_cuda() && sf_pack.is_contiguous() && sf_pack.nbytes() == static_cast<size_t>(N) * (K / 16),
              "sf_pack byte size mismatch");
  auto out = torch::empty({M, N}, gu.options());
  launch_nvfp4_tc(
      reinterpret_cast<const uint16_t*>(gu.data_ptr()),
      reinterpret_cast<const uint4*>(w_pack.data_ptr()),
      reinterpret_cast<const uint32_t*>(sf_pack.data_ptr()),
      inv_gs_w.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      nullptr, M, N, N, 0, K, false, true);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nvfp4_w4a16_tc", &nvfp4_w4a16_tc, "SM120/121 BF16-act x packed NVFP4-weight tensor-core GEMM (1..16 rows)");
  m.def("nvfp4_w4a16_tc_tiles", &nvfp4_w4a16_tc_tiles, "packed NVFP4 GEMM over concatenated weights, one global scale per 16-row tile");
  m.def("nvfp4_w4a16_tc_split2", &nvfp4_w4a16_tc_split2, "SM120/121 BF16-act x packed NVFP4-weight split-2 GEMM (1..16 rows)");
  m.def("nvfp4_w4a16_tc_silu_mul", &nvfp4_w4a16_tc_silu_mul, "SM120/121 fused SiLU-mul + packed NVFP4-weight tensor-core GEMM (1..16 rows)");
}
