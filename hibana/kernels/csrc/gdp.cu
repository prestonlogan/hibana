// Native CUDA kernels for NemoChonk Gated Delta Product (GDP, U=3) on GB10 (SM120/SM121):
//   - K2: gdp_decode_prep: fused causal conv1d (width=4, SiLU) + w_decay_beta GEMV for decode & verify
//   - K3: gdp_decode / gdp_verify / gdp_commit: single-pass over state S [24, 64, 128] FP32 in registers
//         across all 3 Householder updates per token; gdp_commit replays gdp_verify bit-for-bit
//   - K5: rms_norm_gated: grouped RMSNormGated (group_size=64, norm_before_gate=False, SiLU)

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace {

constexpr int kK = 128;
constexpr int kV = 64;
constexpr int kU = 3;
constexpr int kRunBlockV = 32;  // 1 block (8 warps = 256 threads) owns 32 value rows of [V=64, K=128]
constexpr int kTB = 8;          // tokens staged in shared memory per iteration

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float subwarp8_sum(float v) {
  const uint32_t mask = 0xffu << ((threadIdx.x & 31) & ~7);
  v += __shfl_xor_sync(mask, v, 4);
  v += __shfl_xor_sync(mask, v, 2);
  v += __shfl_xor_sync(mask, v, 1);
  return v;
}

__device__ __forceinline__ float quad_max(float v) {
  const uint32_t mask = 0xfu << ((threadIdx.x & 31) & ~3);
  v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 2));
  return v;
}

// L2 normalization of a 128-vector held 4 floats per lane in a 32-thread warp.
__device__ __forceinline__ void l2norm4(float (&x)[4]) {
  float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = 1.0f / sqrtf(ss + 1e-6f);
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] *= inv;
}

// 8-lane-per-row Householder delta-rule update (with optional decay `eg` on u=0).
// Each lane holds 16 floats: h[4*i + 0..3] at column base (i * 32 + sub_lane * 4).
template <bool WITH_DECAY>
__device__ __forceinline__ void step16(
    float (&h)[16], const float* __restrict__ kn, float eg, float v, float beta, int sub_lane) {
  float4 kv[4];
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    kv[i] = *reinterpret_cast<const float4*>(kn + i * 32 + sub_lane * 4);
    if constexpr (WITH_DECAY) {
      h[4 * i + 0] *= eg;
      h[4 * i + 1] *= eg;
      h[4 * i + 2] *= eg;
      h[4 * i + 3] *= eg;
    }
    acc = fmaf(h[4 * i + 0], kv[i].x, acc);
    acc = fmaf(h[4 * i + 1], kv[i].y, acc);
    acc = fmaf(h[4 * i + 2], kv[i].z, acc);
    acc = fmaf(h[4 * i + 3], kv[i].w, acc);
  }
  const float vp = (v - subwarp8_sum(acc)) * beta;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[4 * i + 0] = fmaf(kv[i].x, vp, h[4 * i + 0]);
    h[4 * i + 1] = fmaf(kv[i].y, vp, h[4 * i + 1]);
    h[4 * i + 2] = fmaf(kv[i].z, vp, h[4 * i + 2]);
    h[4 * i + 3] = fmaf(kv[i].w, vp, h[4 * i + 3]);
  }
}

__device__ __forceinline__ float dot_k16(const float (&h)[16], const float* __restrict__ x, int sub_lane) {
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 xv = *reinterpret_cast<const float4*>(x + i * 32 + sub_lane * 4);
    acc = fmaf(h[4 * i + 0], xv.x, acc);
    acc = fmaf(h[4 * i + 1], xv.y, acc);
    acc = fmaf(h[4 * i + 2], xv.z, acc);
    acc = fmaf(h[4 * i + 3], xv.w, acc);
  }
  return subwarp8_sum(acc);
}

// Coalesced direct 128-byte load/store across 8 lanes per row (ZERO shared memory!).
__device__ __forceinline__ void load_row16(float (&h)[16], const float* __restrict__ row_ptr, int sub_lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 x = __ldcs(reinterpret_cast<const float4*>(row_ptr + i * 32 + sub_lane * 4));
    h[4 * i + 0] = x.x;
    h[4 * i + 1] = x.y;
    h[4 * i + 2] = x.z;
    h[4 * i + 3] = x.w;
  }
}

__device__ __forceinline__ void store_row16(float* __restrict__ row_ptr, const float (&h)[16], int sub_lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __stcs(reinterpret_cast<float4*>(row_ptr + i * 32 + sub_lane * 4),
           make_float4(h[4 * i + 0], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3]));
  }
}

// ================================================================
// K2: Fused Conv1d (width=4, SiLU) + w_decay_beta GEMV
// ================================================================

constexpr int kPrepConvBlock = 512;  // 128 threads x 4 channels/thread
constexpr int kGemvWarps = 4;
constexpr int kGemvTileM = 4;

struct PrepParams {
  const __nv_bfloat16* x;          // [T, D]
  __nv_bfloat16* x_out;            // [T, D]
  __nv_bfloat16* conv_state;       // [slots, D, state_len]
  const __nv_bfloat16* conv_w;     // [D, 4]
  const int32_t* slots;            // [B]
  __nv_bfloat16* conv_windows;     // [B, steps, D, 3] or null
  const __nv_bfloat16* hidden;     // [T, H_in]
  const __nv_bfloat16* w_db;       // [N_db, H_in]
  __nv_bfloat16* db_out;           // [T, N_db]
  int64_t stride_x, stride_xout;
  int64_t stride_cs0, stride_cs1, stride_cs2;
  int64_t stride_win0, stride_win1, stride_win2, stride_win3;
  int64_t stride_h, stride_wdb, stride_dbout;
  int D, H_in, N_db, B, T, steps;
  int num_gemv_blocks;
  int num_conv_blocks_per_seq;
  bool is_verify;
  bool compact_raw;  // true: conv_windows is [B, steps, D] raw pre-conv inputs (3x less write traffic)
};

__global__ void __launch_bounds__(128) gdp_decode_prep_kernel(const PrepParams p) {
  __shared__ __align__(16) union {
    uint32_t cs[512 * 3 / 2];  // 3072 bytes for coalesced [512, 3] conv transpose
    float red[4][16][8];       // 2048 bytes for TC w_db Split-K reduction
  } sm_u;
  const int pid = blockIdx.x;
  if (pid < p.num_gemv_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (p.T > 4 && (p.H_in & 63) == 0 && (p.N_db & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(p.w_db) & 3) == 0) && ((p.stride_wdb & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(p.hidden) & 3) == 0) && ((p.stride_h & 1) == 0)) {
      const int g = lane >> 2;
      const int t = lane & 3;
      const int n_m_tiles = (p.T + 15) >> 4;
      const int n_tile = pid / n_m_tiles;
      const int m_tile = pid % n_m_tiles;
      const int n0 = n_tile * 8;
      const int m0 = m_tile * 16;
      if (n0 >= p.N_db) return;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const __nv_bfloat16* wp_base = p.w_db + static_cast<int64_t>(n0 + g) * p.stride_wdb;
      const __nv_bfloat16* hp0_base = (m0 + g < p.T) ? (p.hidden + static_cast<int64_t>(m0 + g) * p.stride_h) : nullptr;
      const __nv_bfloat16* hp1_base = (m0 + g + 8 < p.T) ? (p.hidden + static_cast<int64_t>(m0 + g + 8) * p.stride_h) : nullptr;
      for (int k0 = warp * 64; k0 < p.H_in; k0 += 256) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int ko = k0 + ks * 16;
          const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(wp_base + ko + 2 * t));
          const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(wp_base + ko + 8 + 2 * t));
          const uint32_t a0 = hp0_base ? __ldg(reinterpret_cast<const uint32_t*>(hp0_base + ko + 2 * t)) : 0u;
          const uint32_t a1 = hp1_base ? __ldg(reinterpret_cast<const uint32_t*>(hp1_base + ko + 2 * t)) : 0u;
          const uint32_t a2 = hp0_base ? __ldg(reinterpret_cast<const uint32_t*>(hp0_base + ko + 8 + 2 * t)) : 0u;
          const uint32_t a3 = hp1_base ? __ldg(reinterpret_cast<const uint32_t*>(hp1_base + ko + 8 + 2 * t)) : 0u;
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
      sm_u.red[warp][g][2 * t] = d[0];
      sm_u.red[warp][g][2 * t + 1] = d[1];
      sm_u.red[warp][g + 8][2 * t] = d[2];
      sm_u.red[warp][g + 8][2 * t + 1] = d[3];
      __syncthreads();
      const int tn = min(16, p.T - m0);
      if (threadIdx.x < static_cast<unsigned>(tn * 8)) {
        const int m = threadIdx.x >> 3;
        const int c = threadIdx.x & 7;
        const float tot = sm_u.red[0][m][c] + sm_u.red[1][m][c] + sm_u.red[2][m][c] + sm_u.red[3][m][c];
        p.db_out[static_cast<int64_t>(m0 + m) * p.stride_dbout + n0 + c] = f32_to_bf16(tot);
      }
      return;
    }
#endif
    // GEMV/small-M matrix multiply: hidden [T, H_in] @ w_db^T [H_in, N_db]
    const int n_tiles_m = (p.T + kGemvTileM - 1) / kGemvTileM;
    const int row_blk = pid / n_tiles_m;
    const int m_tile = pid % n_tiles_m;
    const int row = row_blk * kGemvWarps + warp;
    if (row >= p.N_db) return;

    const int t0 = m_tile * kGemvTileM;
    const int tn = min(kGemvTileM, p.T - t0);
    const __nv_bfloat16* w_ptr = p.w_db + static_cast<int64_t>(row) * p.stride_wdb;

    float acc[kGemvTileM];
#pragma unroll
    for (int m = 0; m < kGemvTileM; ++m) acc[m] = 0.0f;

    for (int k = lane * 8; k < p.H_in; k += 32 * 8) {
      const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w_ptr + k));
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
      float wf[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(wb[i]);
        wf[2 * i] = f.x;
        wf[2 * i + 1] = f.y;
      }
      for (int m = 0; m < tn; ++m) {
        const uint4 hv = __ldg(reinterpret_cast<const uint4*>(p.hidden + static_cast<int64_t>(t0 + m) * p.stride_h + k));
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(hb[i]);
          acc[m] = fmaf(wf[2 * i], f.x, acc[m]);
          acc[m] = fmaf(wf[2 * i + 1], f.y, acc[m]);
        }
      }
    }
    for (int m = 0; m < tn; ++m) {
      const float s = warp_sum(acc[m]);
      if (lane == 0) p.db_out[static_cast<int64_t>(t0 + m) * p.stride_dbout + row] = f32_to_bf16(s);
    }
    return;
  }

  // Vectorized Conv1d + SiLU blocks: 128 threads x 4 channels/thread = 512 channels/block
  uint32_t* cs_smem = sm_u.cs;
  const int c_pid = pid - p.num_gemv_blocks;
  const int b = c_pid / p.num_conv_blocks_per_seq;
  const int c_blk = c_pid % p.num_conv_blocks_per_seq;
  const int c0 = c_blk * kPrepConvBlock;
  const int c = c0 + threadIdx.x * 4;
  const bool active = (c + 3) < p.D;

  // Prefetch 4 x 4 conv weights (2 x uint4) before waiting on PDL producer
  float w0[4], w1[4], w2[4], w3[4];
  if (active) {
    const uint4 wr0 = __ldg(reinterpret_cast<const uint4*>(p.conv_w + static_cast<int64_t>(c) * 4));
    const uint4 wr1 = __ldg(reinterpret_cast<const uint4*>(p.conv_w + static_cast<int64_t>(c) * 4 + 8));
    const __nv_bfloat16* wb0 = reinterpret_cast<const __nv_bfloat16*>(&wr0);
    const __nv_bfloat16* wb1 = reinterpret_cast<const __nv_bfloat16*>(&wr1);
    w0[0] = bf16_to_f32(wb0[0]); w1[0] = bf16_to_f32(wb0[1]); w2[0] = bf16_to_f32(wb0[2]); w3[0] = bf16_to_f32(wb0[3]);
    w0[1] = bf16_to_f32(wb0[4]); w1[1] = bf16_to_f32(wb0[5]); w2[1] = bf16_to_f32(wb0[6]); w3[1] = bf16_to_f32(wb0[7]);
    w0[2] = bf16_to_f32(wb1[0]); w1[2] = bf16_to_f32(wb1[1]); w2[2] = bf16_to_f32(wb1[2]); w3[2] = bf16_to_f32(wb1[3]);
    w0[3] = bf16_to_f32(wb1[4]); w1[3] = bf16_to_f32(wb1[5]); w2[3] = bf16_to_f32(wb1[6]); w3[3] = bf16_to_f32(wb1[7]);
  }

  const int32_t slot = p.slots[b];
  if (slot < 0) return;

  const int bos = b * p.steps;
  const int seqlen = p.steps;
  if (seqlen <= 0) return;

  const bool fast_cs =
      (p.stride_cs2 == 1) && (p.stride_cs1 == 3) && ((p.stride_cs0 & 1) == 0) &&
      ((reinterpret_cast<uintptr_t>(p.conv_state) & 3u) == 0) && (c0 + kPrepConvBlock <= p.D);
  __nv_bfloat16 s0_b[4], s1_b[4], s2_b[4];

  if (fast_cs) {
    const uint32_t* cs_blk = reinterpret_cast<const uint32_t*>(
        p.conv_state + static_cast<int64_t>(slot) * p.stride_cs0 + static_cast<int64_t>(c0) * 3);
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      cs_smem[i * 128 + threadIdx.x] = cs_blk[i * 128 + threadIdx.x];
    }
    __syncthreads();
    const __nv_bfloat16* sm = reinterpret_cast<const __nv_bfloat16*>(cs_smem) + threadIdx.x * 12;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s0_b[k] = sm[k * 3 + 0];
      s1_b[k] = sm[k * 3 + 1];
      s2_b[k] = sm[k * 3 + 2];
    }
  } else if (active) {
    __nv_bfloat16* cs = p.conv_state + static_cast<int64_t>(slot) * p.stride_cs0 + static_cast<int64_t>(c) * p.stride_cs1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      __nv_bfloat16* csr = cs + k * p.stride_cs1;
      s0_b[k] = csr[0 * p.stride_cs2];
      s1_b[k] = csr[1 * p.stride_cs2];
      s2_b[k] = csr[2 * p.stride_cs2];
    }
  } else {
    for (int k = 0; k < 4; ++k) {
      if (c + k < p.D) {
        __nv_bfloat16* csr = p.conv_state + static_cast<int64_t>(slot) * p.stride_cs0 + static_cast<int64_t>(c + k) * p.stride_cs1;
        s0_b[k] = csr[0 * p.stride_cs2];
        s1_b[k] = csr[1 * p.stride_cs2];
        s2_b[k] = csr[2 * p.stride_cs2];
      }
    }
  }

  auto step_and_store = [&](int tok_idx, bool fast_dst, __nv_bfloat16* dst_base, int64_t ds0, int64_t ds1, int64_t ds2) {
    if (active) {
      const uint2 xraw = *reinterpret_cast<const uint2*>(p.x + static_cast<int64_t>(tok_idx) * p.stride_x + c);
      const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xraw);
      uint2 oraw;
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&oraw);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float acc = bf16_to_f32(s0_b[k]) * w0[k] + bf16_to_f32(s1_b[k]) * w1[k] +
                    bf16_to_f32(s2_b[k]) * w2[k] + bf16_to_f32(xb[k]) * w3[k];
        ob[k] = f32_to_bf16(acc / (1.0f + __expf(-acc)));
        s0_b[k] = s1_b[k];
        s1_b[k] = s2_b[k];
        s2_b[k] = xb[k];
      }
      *reinterpret_cast<uint2*>(p.x_out + static_cast<int64_t>(tok_idx) * p.stride_xout + c) = oraw;
    }
    if (fast_dst) {
      __syncthreads();
      __nv_bfloat16* sm = reinterpret_cast<__nv_bfloat16*>(cs_smem) + threadIdx.x * 12;
#pragma unroll
      for (int k = 0; k < 4; ++k) { sm[k * 3 + 0] = s0_b[k]; sm[k * 3 + 1] = s1_b[k]; sm[k * 3 + 2] = s2_b[k]; }
      __syncthreads();
      uint32_t* blk = reinterpret_cast<uint32_t*>(dst_base + static_cast<int64_t>(c0) * 3);
#pragma unroll
      for (int i = 0; i < 6; ++i) blk[i * 128 + threadIdx.x] = cs_smem[i * 128 + threadIdx.x];
    } else {
      for (int k = 0; k < 4; ++k) {
        if (c + k < p.D) {
          __nv_bfloat16* dst = dst_base + static_cast<int64_t>(c + k) * ds1;
          dst[0] = s0_b[k]; dst[ds2] = s1_b[k]; dst[2 * ds2] = s2_b[k];
        }
      }
    }
  };

  if (!p.is_verify) {
    step_and_store(bos, fast_cs, p.conv_state + static_cast<int64_t>(slot) * p.stride_cs0,
                   p.stride_cs0, p.stride_cs1, p.stride_cs2);
  } else if (p.compact_raw) {
    const bool fast_raw =
        active && ((reinterpret_cast<uintptr_t>(p.conv_windows) & 7u) == 0u) &&
        ((p.stride_win0 & 3) == 0) && ((p.stride_win1 & 3) == 0);
    for (int t = 0; t < seqlen; ++t) {
      const int tok_idx = bos + t;
      if (active) {
        const uint2 xraw = *reinterpret_cast<const uint2*>(p.x + static_cast<int64_t>(tok_idx) * p.stride_x + c);
        __nv_bfloat16* rdst = p.conv_windows + static_cast<int64_t>(b) * p.stride_win0 +
                              static_cast<int64_t>(t) * p.stride_win1 + c;
        if (fast_raw) {
          __stcs(reinterpret_cast<uint2*>(rdst), xraw);
        } else {
          const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&xraw);
#pragma unroll
          for (int k = 0; k < 4; ++k) rdst[k] = xb0[k];
        }
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xraw);
        uint2 oraw;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&oraw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float acc = bf16_to_f32(s0_b[k]) * w0[k] + bf16_to_f32(s1_b[k]) * w1[k] +
                      bf16_to_f32(s2_b[k]) * w2[k] + bf16_to_f32(xb[k]) * w3[k];
          ob[k] = f32_to_bf16(acc / (1.0f + __expf(-acc)));
          s0_b[k] = s1_b[k];
          s1_b[k] = s2_b[k];
          s2_b[k] = xb[k];
        }
        *reinterpret_cast<uint2*>(p.x_out + static_cast<int64_t>(tok_idx) * p.stride_xout + c) = oraw;
      }
    }
  } else {
    const bool fast_win =
        fast_cs && (p.stride_win3 == 1) && (p.stride_win2 == 3) &&
        ((p.stride_win0 & 1) == 0) && ((p.stride_win1 & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(p.conv_windows) & 3u) == 0);
    for (int t = 0; t < seqlen; ++t) {
      step_and_store(bos + t, fast_win,
                     p.conv_windows + static_cast<int64_t>(b) * p.stride_win0 + static_cast<int64_t>(t) * p.stride_win1,
                     p.stride_win0, p.stride_win2, p.stride_win3);
    }
  }
}

// Reconstructs final width-3 conv_state from existing conv_state + compact raw_x [L, B, steps, D].
__global__ void __launch_bounds__(128) gdp_commit_conv_raw_kernel(
    __nv_bfloat16* __restrict__ conv_all,
    const __nv_bfloat16* __restrict__ raw_x,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ counts,
    int64_t cs_layer, int64_t cs_slot,
    int64_t rx_layer, int64_t rx_b, int64_t rx_s,
    int D, int steps) {
  __shared__ __align__(16) uint4 cs_smem[192];
  const int l = static_cast<int>(blockIdx.z);
  const int b = static_cast<int>(blockIdx.y);
  const int c0 = static_cast<int>(blockIdx.x) * kPrepConvBlock;
  const int c = c0 + static_cast<int>(threadIdx.x) * 4;
  const int32_t slot = slots[b];
  const int cnt = min(counts[b], steps);
  if (slot < 0 || cnt <= 0) return;

  __nv_bfloat16* cs_base = conv_all + static_cast<int64_t>(l) * cs_layer + static_cast<int64_t>(slot) * cs_slot;
  const __nv_bfloat16* rx_base = raw_x + static_cast<int64_t>(l) * rx_layer + static_cast<int64_t>(b) * rx_b;

  const bool fast_vec =
      (c0 + kPrepConvBlock <= D) &&
      ((reinterpret_cast<uintptr_t>(cs_base + static_cast<int64_t>(c0) * 3) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(rx_base + c) & 7u) == 0u) &&
      ((rx_s & 3) == 0);

  if (fast_vec) {
    __nv_bfloat16 s0[4], s1[4], s2[4];
    __nv_bfloat16* cs_ptr = cs_base + static_cast<int64_t>(c0) * 3;
    if (cnt < 3) {
      const uint4* cs4 = reinterpret_cast<const uint4*>(cs_ptr);
      cs_smem[threadIdx.x] = __ldcs(cs4 + threadIdx.x);
      if (threadIdx.x < 64) cs_smem[128 + threadIdx.x] = __ldcs(cs4 + 128 + threadIdx.x);
      __syncthreads();
      const __nv_bfloat16* sm = reinterpret_cast<const __nv_bfloat16*>(cs_smem) + threadIdx.x * 12;
      const uint2 r0 = __ldcs(reinterpret_cast<const uint2*>(rx_base + c));
      const __nv_bfloat16* rb0 = reinterpret_cast<const __nv_bfloat16*>(&r0);
      if (cnt == 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { s0[k] = sm[k * 3 + 1]; s1[k] = sm[k * 3 + 2]; s2[k] = rb0[k]; }
      } else {
        const uint2 r1 = __ldcs(reinterpret_cast<const uint2*>(rx_base + rx_s + c));
        const __nv_bfloat16* rb1 = reinterpret_cast<const __nv_bfloat16*>(&r1);
#pragma unroll
        for (int k = 0; k < 4; ++k) { s0[k] = sm[k * 3 + 2]; s1[k] = rb0[k]; s2[k] = rb1[k]; }
      }
      __syncthreads();
    } else {
      const uint2 r0 = __ldcs(reinterpret_cast<const uint2*>(rx_base + static_cast<int64_t>(cnt - 3) * rx_s + c));
      const uint2 r1 = __ldcs(reinterpret_cast<const uint2*>(rx_base + static_cast<int64_t>(cnt - 2) * rx_s + c));
      const uint2 r2 = __ldcs(reinterpret_cast<const uint2*>(rx_base + static_cast<int64_t>(cnt - 1) * rx_s + c));
      const __nv_bfloat16* rb0 = reinterpret_cast<const __nv_bfloat16*>(&r0);
      const __nv_bfloat16* rb1 = reinterpret_cast<const __nv_bfloat16*>(&r1);
      const __nv_bfloat16* rb2 = reinterpret_cast<const __nv_bfloat16*>(&r2);
#pragma unroll
      for (int k = 0; k < 4; ++k) { s0[k] = rb0[k]; s1[k] = rb1[k]; s2[k] = rb2[k]; }
    }
    __nv_bfloat16* smw = reinterpret_cast<__nv_bfloat16*>(cs_smem) + threadIdx.x * 12;
#pragma unroll
    for (int k = 0; k < 4; ++k) { smw[k * 3 + 0] = s0[k]; smw[k * 3 + 1] = s1[k]; smw[k * 3 + 2] = s2[k]; }
    __syncthreads();
    uint4* dst4 = reinterpret_cast<uint4*>(cs_ptr);
    __stcs(dst4 + threadIdx.x, cs_smem[threadIdx.x]);
    if (threadIdx.x < 64) __stcs(dst4 + 128 + threadIdx.x, cs_smem[128 + threadIdx.x]);
  } else {
    for (int k = 0; k < 4; ++k) {
      const int ch = c + k;
      if (ch < D) {
        __nv_bfloat16* dst = cs_base + static_cast<int64_t>(ch) * 3;
        if (cnt == 1) {
          const __nv_bfloat16 s1 = dst[1], s2 = dst[2];
          dst[0] = s1; dst[1] = s2; dst[2] = rx_base[ch];
        } else if (cnt == 2) {
          const __nv_bfloat16 s2 = dst[2];
          dst[0] = s2; dst[1] = rx_base[ch]; dst[2] = rx_base[rx_s + ch];
        } else {
          dst[0] = rx_base[static_cast<int64_t>(cnt - 3) * rx_s + ch];
          dst[1] = rx_base[static_cast<int64_t>(cnt - 2) * rx_s + ch];
          dst[2] = rx_base[static_cast<int64_t>(cnt - 1) * rx_s + ch];
        }
      }
    }
  }
}

// ================================================================
// K3: GDP Decode / Verify / Commit (U = 3, H = 24, V = 64, K = 128)
// ================================================================

struct GdpParams {
  const __nv_bfloat16 *q, *k, *v;
  const void *decay, *beta_logits;  // BF16 or FP32
  bool decay_f32, beta_f32;
  int64_t stride_q, stride_k, stride_v, stride_d, stride_b;
  const float* A_log;
  const void* dt_bias;
  bool dt_bias_f32;
  float scale;
  float* h0;  // [slots, HV, V=64, K=128]
  int64_t h0_stride;
  const int32_t* h0_indices;
  int T;  // tokens per sequence
  __nv_bfloat16* o;
  // optional intermediate states
  void* inter;
  bool inter_bf16;
  const int32_t* inter_indices;
  int64_t inter_steps;
  // optional commit ring: raw_k [slots, H, L, 3, 128], raw_v [slots, HV, L, 3, 64], g [slots, HV, L], beta [slots, HV, L, 3]
  __nv_bfloat16 *ring_k, *ring_v;
  float *ring_g, *ring_beta;
  int64_t ring_k_slot, ring_v_slot, ring_g_slot, ring_beta_slot;
  int ring_len;
  const int32_t* ring_indices;
  int H, HV;
  bool inplace_update;  // true for gdp_decode, false for gdp_verify
};

__device__ __forceinline__ float load_val(const void* ptr, int64_t idx, bool is_f32) {
  if (is_f32) return static_cast<const float*>(ptr)[idx];
  return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

// One block (8 warps = 256 threads, 8 lanes per row) processes 32 value rows of one (sequence n, value head hv, vh in {0, 1}).
__global__ void __launch_bounds__(256) gdp_run_kernel(const GdpParams p) {
  __shared__ __align__(16) float sq[kTB][kK];
  __shared__ __align__(16) float sk[kTB][kU][kK];
  __shared__ __align__(16) __nv_bfloat16 sv[kTB][kU][kV];
  __shared__ float sg[kTB], sbeta[kTB][kU];

  const int n = blockIdx.x;
  const int hv_blk = blockIdx.y;
  const int hv = hv_blk >> 1;
  const int vh = hv_blk & 1;  // 0..1 -> 32 rows each of V=64
  const int head = hv / (p.HV / p.H);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wgrp = warp >> 2;         // 0..1: 2 warp-groups normalize 2 tokens in parallel
  const int wrole = warp & 3;         // 0=q, 1..3=k[0..2]
  const int row_in_warp = lane >> 3;  // 0..3
  const int sub_lane = lane & 7;      // 0..7 (8 lanes per row, 16 floats/lane)
  const int row = vh * kRunBlockV + warp * 4 + row_in_warp;

  const int bos = n * p.T;
  const int T = p.T;

  const int64_t slot = p.h0_indices[n];
  const int64_t ring_slot = p.ring_k ? p.ring_indices[n] : -1;
  const int64_t inter_slot = p.inter ? p.inter_indices[n] : -1;
  const float neg_a = -__expf(p.A_log[hv]);
  const float dtb = load_val(p.dt_bias, hv, p.dt_bias_f32);
  const bool ring_k_writer = (vh == 0) && (hv % (p.HV / p.H) == 0);
  const bool v_vec_ok = ((reinterpret_cast<uintptr_t>(p.v) & 15u) == 0u) && ((p.stride_v & 7) == 0);
  const bool rv_vec_ok = (p.ring_v != nullptr) && ((reinterpret_cast<uintptr_t>(p.ring_v) & 15u) == 0u) && ((p.ring_v_slot & 7) == 0);

  float h[16];
  if (slot >= 0) {
    load_row16(h, p.h0 + slot * p.h0_stride + (static_cast<int64_t>(hv) * kV + row) * kK, sub_lane);
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) h[i] = 0.0f;
  }

  for (int t0 = 0; t0 < T; t0 += kTB) {
    const int tn = min(kTB, T - t0);
    // 2 warp-groups normalize q (wrole 0) and k[0..2] (wrole 1..3) for 2 tokens in parallel!
    for (int j = wgrp; j < tn; j += 2) {
      const int t = t0 + j;
      const int64_t tok = bos + t;
      if (wrole == 0) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p.q + tok * p.stride_q + static_cast<int64_t>(head) * kK + 4 * lane);
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float x[4] = {__low2float(r2[0]), __high2float(r2[0]), __low2float(r2[1]), __high2float(r2[1])};
        l2norm4(x);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= p.scale;
        *reinterpret_cast<float4*>(sq[j] + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
      } else {
        const int u = wrole - 1;
        const __nv_bfloat16* ksrc = p.k + tok * p.stride_k + (static_cast<int64_t>(head) * kU + u) * kK + 4 * lane;
        const uint2 raw = *reinterpret_cast<const uint2*>(ksrc);
        if (ring_slot >= 0 && t < p.ring_len && ring_k_writer) {
          __stcs(reinterpret_cast<uint2*>(p.ring_k + ring_slot * p.ring_k_slot +
                                          ((static_cast<int64_t>(head) * p.ring_len + t) * kU + u) * kK + 4 * lane),
                 raw);
        }
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float x[4] = {__low2float(r2[0]), __high2float(r2[0]), __low2float(r2[1]), __high2float(r2[1])};
        l2norm4(x);
        *reinterpret_cast<float4*>(sk[j][u] + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
      }
    }

    if (warp == 0 && lane < tn) {
      const int t = t0 + lane;
      const int64_t tok = bos + t;
      const float x = load_val(p.decay, tok * p.stride_d + hv, p.decay_f32) + dtb;
      const float sp = x <= 20.0f ? log1pf(__expf(x)) : x;
      const float g = neg_a * sp;
      sg[lane] = g;
      if (ring_slot >= 0 && t < p.ring_len && vh == 0) {
        p.ring_g[ring_slot * p.ring_g_slot + static_cast<int64_t>(hv) * p.ring_len + t] = g;
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const float bl = load_val(p.beta_logits, tok * p.stride_b + static_cast<int64_t>(hv) * kU + u, p.beta_f32);
        const float beta = 1.0f / (1.0f + __expf(-bl));
        sbeta[lane][u] = beta;
        if (ring_slot >= 0 && t < p.ring_len && vh == 0) {
          p.ring_beta[ring_slot * p.ring_beta_slot + (static_cast<int64_t>(hv) * p.ring_len + t) * kU + u] = beta;
        }
      }
    }

    // Coalesced load of v[tn, 3, 64] into SMEM + coalesced __stcs streaming store to ring_v!
    if (v_vec_ok) {
      const int total_v_vec = tn * 24;
      for (int idx = tid; idx < total_v_vec; idx += 256) {
        const int j = idx / 24;
        const int rem = idx - j * 24;
        const int u = rem >> 3;
        const int v8 = (rem & 7) << 3;
        const int t = t0 + j;
        const int64_t tok = bos + t;
        const uint4 vv = *reinterpret_cast<const uint4*>(p.v + tok * p.stride_v + (static_cast<int64_t>(hv) * kU + u) * kV + v8);
        *reinterpret_cast<uint4*>(&sv[j][u][v8]) = vv;
        if (ring_slot >= 0 && t < p.ring_len && vh == 0) {
          __nv_bfloat16* rdst = p.ring_v + ring_slot * p.ring_v_slot +
                                ((static_cast<int64_t>(hv) * p.ring_len + t) * kU + u) * kV + v8;
          if (rv_vec_ok) {
            __stcs(reinterpret_cast<uint4*>(rdst), vv);
          } else {
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
            for (int m = 0; m < 8; ++m) rdst[m] = vb[m];
          }
        }
      }
    } else {
      const int total_v = tn * kU * kV;
      for (int idx = tid; idx < total_v; idx += 256) {
        const int j = idx / (kU * kV);
        const int rem = idx - j * (kU * kV);
        const int u = rem / kV;
        const int r_v = rem - u * kV;
        const int t = t0 + j;
        const int64_t tok = bos + t;
        const __nv_bfloat16 vv = p.v[tok * p.stride_v + (static_cast<int64_t>(hv) * kU + u) * kV + r_v];
        sv[j][u][r_v] = vv;
        if (ring_slot >= 0 && t < p.ring_len && vh == 0) {
          p.ring_v[ring_slot * p.ring_v_slot + ((static_cast<int64_t>(hv) * p.ring_len + t) * kU + u) * kV + r_v] = vv;
        }
      }
    }
    __syncthreads();

#pragma unroll 1
    for (int j = 0; j < tn; ++j) {
      const int t = t0 + j;
      step16<true>(h, sk[j][0], __expf(sg[j]), __bfloat162float(sv[j][0][row]), sbeta[j][0], sub_lane);
      step16<false>(h, sk[j][1], 1.f, __bfloat162float(sv[j][1][row]), sbeta[j][1], sub_lane);
      step16<false>(h, sk[j][2], 1.f, __bfloat162float(sv[j][2][row]), sbeta[j][2], sub_lane);
      const float o_val = dot_k16(h, sq[j], sub_lane);
      if (sub_lane == 0) {
        p.o[(static_cast<int64_t>(bos + t) * p.HV + hv) * kV + row] = f32_to_bf16(o_val);
      }
      if (inter_slot >= 0) {
        const int64_t at =
            ((inter_slot * p.inter_steps + t) * p.HV + hv) * kV * kK + static_cast<int64_t>(row) * kK;
        if (p.inter_bf16) {
          __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(p.inter) + at;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            uint2 bpack;
            __nv_bfloat162 b0 = __floats2bfloat162_rn(h[4 * i + 0], h[4 * i + 1]);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(h[4 * i + 2], h[4 * i + 3]);
            bpack.x = *reinterpret_cast<const uint32_t*>(&b0);
            bpack.y = *reinterpret_cast<const uint32_t*>(&b1);
            *reinterpret_cast<uint2*>(dst + i * 32 + sub_lane * 4) = bpack;
          }
        } else {
          store_row16(static_cast<float*>(p.inter) + at, h, sub_lane);
        }
      }
    }
    __syncthreads();
  }

  if (p.inplace_update && slot >= 0) {
    store_row16(p.h0 + slot * p.h0_stride + (static_cast<int64_t>(hv) * kV + row) * kK, h, sub_lane);
  }
}

__device__ __forceinline__ void gdp_grid_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

struct GdpW3Params {
  const __nv_bfloat16 *q, *k, *v, *z, *o_norm_w;
  const void *decay, *beta_logits, *dt_bias;
  bool decay_f32, beta_f32, dt_bias_f32;
  const float* A_log;
  float* h0;
  const int32_t* h0_indices;
  uint8_t* q_out;   // [B*T, HV*64] E4M3
  float* s_out;     // [B*T, HV*2] FP32
  __nv_bfloat16 *ring_k, *ring_v;
  float *ring_g, *ring_beta;
  const int32_t* ring_indices;
  int64_t stride_q, stride_k, stride_v, stride_z, stride_d, stride_b, h0_stride;
  int64_t ring_k_slot, ring_v_slot, ring_g_slot, ring_beta_slot;
  int T, H, HV, ring_len;
  float scale, eps;
  bool inplace_update;
};

constexpr int kTBW3 = 4;

// Fused 64-row GDP recurrence + rms_norm_gated_w3 epilogue (512 threads = 16 warps own all 64 value rows of one
// (sequence, hv) pair; 4 warp-groups normalize up to 4 tokens in parallel, PDL overlaps cold h0 load with prep).
__global__ void __launch_bounds__(512) gdp_run_v64_w3_kernel(const GdpW3Params p) {
  __shared__ __align__(16) float sq[kTBW3][kK];
  __shared__ __align__(16) float sk[kTBW3][kU][kK];
  __shared__ __align__(16) __nv_bfloat16 sv[kTBW3][kU][kV];
  __shared__ __align__(16) __nv_bfloat16 so[kTBW3][kV];
  __shared__ float sg[kTBW3], sbeta[kTBW3][kU];

  const int n = blockIdx.x;
  const int hv = blockIdx.y;
  const int head = hv / (p.HV / p.H);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wgrp = warp >> 2;
  const int wrole = warp & 3;
  const int row_in_warp = lane >> 3;
  const int sub_lane = lane & 7;
  const int row = warp * 4 + row_in_warp;

  const int bos = n * p.T;
  const int T = p.T;
  const float neg_a = -__expf(p.A_log[hv]);
  const float dtb = load_val(p.dt_bias, hv, p.dt_bias_f32);
  const bool ring_k_writer = (hv % (p.HV / p.H) == 0);
  const bool v_vec_ok = ((reinterpret_cast<uintptr_t>(p.v) & 15u) == 0u) && ((p.stride_v & 7) == 0);
  const bool rv_vec_ok = (p.ring_v != nullptr) && ((reinterpret_cast<uintptr_t>(p.ring_v) & 15u) == 0u) && ((p.ring_v_slot & 7) == 0);

  gdp_grid_wait();
  const int64_t slot = p.h0_indices[n];
  const int64_t ring_slot = p.ring_k ? p.ring_indices[n] : -1;
  float h[16];
  if (slot >= 0) {
    load_row16(h, p.h0 + slot * p.h0_stride + (static_cast<int64_t>(hv) * kV + row) * kK, sub_lane);
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) h[i] = 0.0f;
  }

  for (int t0 = 0; t0 < T; t0 += kTBW3) {
    const int tn = min(kTBW3, T - t0);
    if (wgrp < tn) {
      const int j = wgrp;
      const int t = t0 + j;
      const int64_t tok = bos + t;
      if (wrole == 0) {
        const uint2 raw = *reinterpret_cast<const uint2*>(p.q + tok * p.stride_q + static_cast<int64_t>(head) * kK + 4 * lane);
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float x[4] = {__low2float(r2[0]), __high2float(r2[0]), __low2float(r2[1]), __high2float(r2[1])};
        l2norm4(x);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= p.scale;
        *reinterpret_cast<float4*>(sq[j] + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
      } else {
        const int u = wrole - 1;
        const uint2 raw = *reinterpret_cast<const uint2*>(p.k + tok * p.stride_k + (static_cast<int64_t>(head) * kU + u) * kK + 4 * lane);
        if (ring_slot >= 0 && t < p.ring_len && ring_k_writer) {
          __stcs(reinterpret_cast<uint2*>(p.ring_k + ring_slot * p.ring_k_slot +
                                          ((static_cast<int64_t>(head) * p.ring_len + t) * kU + u) * kK + 4 * lane),
                 raw);
        }
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float x[4] = {__low2float(r2[0]), __high2float(r2[0]), __low2float(r2[1]), __high2float(r2[1])};
        l2norm4(x);
        *reinterpret_cast<float4*>(sk[j][u] + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
      }
    }
    if (warp == 0 && lane < tn) {
      const int t = t0 + lane;
      const int64_t tok = bos + t;
      const float x = load_val(p.decay, tok * p.stride_d + hv, p.decay_f32) + dtb;
      const float sp = x <= 20.0f ? log1pf(__expf(x)) : x;
      const float g = neg_a * sp;
      sg[lane] = g;
      if (ring_slot >= 0 && t < p.ring_len) {
        p.ring_g[ring_slot * p.ring_g_slot + static_cast<int64_t>(hv) * p.ring_len + t] = g;
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const float bl = load_val(p.beta_logits, tok * p.stride_b + static_cast<int64_t>(hv) * kU + u, p.beta_f32);
        const float beta = 1.0f / (1.0f + __expf(-bl));
        sbeta[lane][u] = beta;
        if (ring_slot >= 0 && t < p.ring_len) {
          p.ring_beta[ring_slot * p.ring_beta_slot + (static_cast<int64_t>(hv) * p.ring_len + t) * kU + u] = beta;
        }
      }
    }
    if (v_vec_ok) {
      const int total_v_vec = tn * 24;
      if (tid < total_v_vec) {
        const int j = tid / 24, rem = tid - j * 24, u = rem >> 3, v8 = (rem & 7) << 3;
        const int t = t0 + j;
        const int64_t tok = bos + t;
        const uint4 vv = *reinterpret_cast<const uint4*>(p.v + tok * p.stride_v + (static_cast<int64_t>(hv) * kU + u) * kV + v8);
        *reinterpret_cast<uint4*>(&sv[j][u][v8]) = vv;
        if (ring_slot >= 0 && t < p.ring_len) {
          __nv_bfloat16* dst = p.ring_v + ring_slot * p.ring_v_slot + ((static_cast<int64_t>(hv) * p.ring_len + t) * kU + u) * kV + v8;
          if (rv_vec_ok) __stcs(reinterpret_cast<uint4*>(dst), vv);
          else {
            const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
            for (int c = 0; c < 8; ++c) dst[c] = src[c];
          }
        }
      }
    } else {
      const int total_v = tn * (kU * kV);
      for (int idx = tid; idx < total_v; idx += 512) {
        const int j = idx / (kU * kV), rem = idx - j * (kU * kV), u = rem / kV, vv_idx = rem - u * kV;
        const int t = t0 + j;
        const int64_t tok = bos + t;
        const __nv_bfloat16 val = p.v[tok * p.stride_v + (static_cast<int64_t>(hv) * kU + u) * kV + vv_idx];
        sv[j][u][vv_idx] = val;
        if (ring_slot >= 0 && t < p.ring_len) {
          p.ring_v[ring_slot * p.ring_v_slot + ((static_cast<int64_t>(hv) * p.ring_len + t) * kU + u) * kV + vv_idx] = val;
        }
      }
    }
    __syncthreads();

#pragma unroll 1
    for (int j = 0; j < tn; ++j) {
      step16<true>(h, sk[j][0], __expf(sg[j]), __bfloat162float(sv[j][0][row]), sbeta[j][0], sub_lane);
      step16<false>(h, sk[j][1], 1.f, __bfloat162float(sv[j][1][row]), sbeta[j][1], sub_lane);
      step16<false>(h, sk[j][2], 1.f, __bfloat162float(sv[j][2][row]), sbeta[j][2], sub_lane);
      const float o_val = dot_k16(h, sq[j], sub_lane);
      if (sub_lane == 0) so[j][row] = f32_to_bf16(o_val);
    }
    __syncthreads();

    if (warp == 0) {
      const int j = lane >> 3;
      const int sl = lane & 7;
      if (j < tn) {
        const int64_t tok = bos + t0 + j;
        const int col = hv * 64 + sl * 8;
        const uint4 xv = *reinterpret_cast<const uint4*>(&so[j][sl * 8]);
        const uint4 zv = __ldcs(reinterpret_cast<const uint4*>(p.z + tok * p.stride_z + col));
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(p.o_norm_w + col));
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float vals[8], wvals[8], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 xf = __bfloat1622float2(xb[i]);
          const float2 zf = __bfloat1622float2(zb[i]);
          const float2 wf = __bfloat1622float2(wb[i]);
          const float g0 = xf.x * (zf.x / (1.0f + __expf(-zf.x)));
          const float g1 = xf.y * (zf.y / (1.0f + __expf(-zf.y)));
          wvals[2 * i] = wf.x; wvals[2 * i + 1] = wf.y;
          vals[2 * i] = g0; vals[2 * i + 1] = g1;
          ss = fmaf(g0, g0, ss);
          ss = fmaf(g1, g1, ss);
        }
        const float rstd = rsqrtf(subwarp8_sum(ss) * (1.0f / 64.0f) + p.eps);
        float ybf[8], local_max = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const __nv_bfloat162 y2 = __floats2bfloat162_rn(
              vals[2 * i] * rstd * wvals[2 * i],
              vals[2 * i + 1] * rstd * wvals[2 * i + 1]);
          const float2 f = __bfloat1622float2(y2);
          ybf[2 * i] = f.x; ybf[2 * i + 1] = f.y;
          local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        const float amax = quad_max(local_max);
        const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f), inv = 1.0f / sc;
        if ((sl & 3) == 0) {
          p.s_out[tok * (p.HV * 2) + hv * 2 + (sl >> 2)] = sc;
        }
        uint2 packed;
        uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const __nv_fp8x2_storage_t two = __nv_cvt_float2_to_fp8x2(
              make_float2(ybf[2 * i] * inv, ybf[2 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
          pb[2 * i] = two & 0xFF;
          pb[2 * i + 1] = two >> 8;
        }
        *reinterpret_cast<uint2*>(p.q_out + tok * (p.HV * 64) + col) = packed;
      }
    }
    if (t0 + kTBW3 < T) __syncthreads();
  }

  if (p.inplace_update && slot >= 0) {
    store_row16(p.h0 + slot * p.h0_stride + (static_cast<int64_t>(hv) * kV + row) * kK, h, sub_lane);
  }
}

struct GdpCommitParams {
  float* state;  // [layers, slots, HV, 64, 128]
  int64_t state_layer, state_slot;
  const __nv_bfloat16 *raw_k, *raw_v;  // [layers, B, H, S, 3, 128], [layers, B, HV, S, 3, 64]
  const float *gates, *betas;          // [layers, B, HV, S], [layers, B, HV, S, 3]
  const int32_t *slots, *counts;
  int B, H, HV, S;
};

constexpr int kCommitBlockV = 32;  // 1 block (8 warps = 256 threads) owns 32 value rows of [V=64, K=128]

__global__ void __launch_bounds__(256) gdp_commit_kernel(const GdpCommitParams p) {
  __shared__ __align__(16) float sk[kTB][kU][kK];

  const int r = blockIdx.x;
  const int lhv_blk = blockIdx.y;
  const int lhv = lhv_blk >> 1;
  const int vh = lhv_blk & 1;
  const int layer = lhv / p.HV;
  const int hv = lhv % p.HV;
  const int head = hv / (p.HV / p.H);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_in_warp = lane >> 3;
  const int sub_lane = lane & 7;
  const int row = vh * kCommitBlockV + warp * 4 + row_in_warp;

  const int64_t slot = p.slots[r];
  const int count = min(p.counts[r], p.S);
  if (slot < 0 || count <= 0) return;

  float h[16];
  load_row16(h, p.state + layer * p.state_layer + slot * p.state_slot +
                    (static_cast<int64_t>(hv) * kV + row) * kK,
             sub_lane);

  const int64_t lb = static_cast<int64_t>(layer) * p.B + r;
  const int wgrp = warp >> 2;
  const int wrole = warp & 3;
  for (int t0 = 0; t0 < count; t0 += kTB) {
    const int tn = min(kTB, count - t0);
    for (int j = wgrp; j < tn; j += 2) {
      if (wrole < kU) {
        const int u = wrole;
        const uint2 raw = *reinterpret_cast<const uint2*>(
            p.raw_k + (((lb * p.H + head) * p.S + t0 + j) * kU + u) * kK + 4 * lane);
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float x[4] = {__low2float(r2[0]), __high2float(r2[0]), __low2float(r2[1]), __high2float(r2[1])};
        l2norm4(x);
        *reinterpret_cast<float4*>(sk[j][u] + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < tn; ++j) {
      const int64_t gi = (lb * p.HV + hv) * p.S + t0 + j;
      const float g = p.gates[gi];
      const __nv_bfloat16* vr = p.raw_v + gi * (kU * kV) + row;
      const float* bp = p.betas + gi * kU;
      step16<true>(h, sk[j][0], __expf(g), __bfloat162float(vr[0 * kV]), bp[0], sub_lane);
      step16<false>(h, sk[j][1], 1.f, __bfloat162float(vr[1 * kV]), bp[1], sub_lane);
      step16<false>(h, sk[j][2], 1.f, __bfloat162float(vr[2 * kV]), bp[2], sub_lane);
    }
    __syncthreads();
  }

  store_row16(p.state + layer * p.state_layer + slot * p.state_slot +
                  (static_cast<int64_t>(hv) * kV + row) * kK,
              h, sub_lane);
}

// ================================================================
// K5: Grouped RMSNormGated (group_size=64, norm_before_gate=False, SiLU)
// ================================================================

__global__ void __launch_bounds__(128) rms_norm_gated_64_vec_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Z,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int64_t stride_x, int64_t stride_z, int64_t stride_y,
    int M, int ngroups, float eps) {
  // 8 threads per 64-element group (uint4 = 8 BF16s per thread -> 128-byte coalesced).
  // 128 threads = 16 groups per step; grid-stride loop over all M * ngroups.
  const int total_groups = M * ngroups;
  const int sub_lane = threadIdx.x & 7;
  const int step = gridDim.x * 16;
  for (int gw = blockIdx.x * 16 + (threadIdx.x >> 3); gw < total_groups; gw += step) {
    const int row = gw / ngroups;
    const int grp = gw % ngroups;
    const int col = grp * 64 + sub_lane * 8;

    const uint4 xv = __ldcs(reinterpret_cast<const uint4*>(X + row * stride_x + col));
    const uint4 zv = __ldcs(reinterpret_cast<const uint4*>(Z + row * stride_z + col));
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + col));
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float vals[8];
    float wvals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __bfloat1622float2(xb[i]);
      const float2 zf = __bfloat1622float2(zb[i]);
      const float2 wf = __bfloat1622float2(wb[i]);
      const float sz0 = zf.x / (1.0f + __expf(-zf.x));
      const float sz1 = zf.y / (1.0f + __expf(-zf.y));
      wvals[2 * i + 0] = wf.x;
      wvals[2 * i + 1] = wf.y;
      const float g0 = xf.x * sz0;
      const float g1 = xf.y * sz1;
      vals[2 * i + 0] = g0;
      vals[2 * i + 1] = g1;
      ss = fmaf(g0, g0, ss);
      ss = fmaf(g1, g1, ss);
    }

    const float rstd = rsqrtf(subwarp8_sum(ss) * (1.0f / 64.0f) + eps);
    uint4 yv;
    __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      yb[i] = __floats2bfloat162_rn(vals[2 * i + 0] * rstd * wvals[2 * i + 0],
                                    vals[2 * i + 1] * rstd * wvals[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(Y + row * stride_y + col) = yv;
  }
}

// Fused Grouped RMSNormGated (group_size=64) -> bit-exact W3 (E4M3 [M, N], FP32 group scale [M, N/32]).
__global__ void __launch_bounds__(128) rms_norm_gated_64_w3_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Z,
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ Q,
    float* __restrict__ S,
    int64_t stride_x, int64_t stride_z,
    int M, int ngroups, float eps) {
  const int total_groups = M * ngroups;
  const int sub_lane = threadIdx.x & 7;
  const int step = gridDim.x * 16;
  const int N = ngroups * 64;
  const int G32 = ngroups * 2;
  for (int gw = blockIdx.x * 16 + (threadIdx.x >> 3); gw < total_groups; gw += step) {
    const int row = gw / ngroups;
    const int grp = gw % ngroups;
    const int col = grp * 64 + sub_lane * 8;

    const uint4 xv = __ldcs(reinterpret_cast<const uint4*>(X + row * stride_x + col));
    const uint4 zv = __ldcs(reinterpret_cast<const uint4*>(Z + row * stride_z + col));
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + col));
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float vals[8], wvals[8], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __bfloat1622float2(xb[i]);
      const float2 zf = __bfloat1622float2(zb[i]);
      const float2 wf = __bfloat1622float2(wb[i]);
      const float g0 = xf.x * (zf.x / (1.0f + __expf(-zf.x)));
      const float g1 = xf.y * (zf.y / (1.0f + __expf(-zf.y)));
      wvals[2 * i] = wf.x; wvals[2 * i + 1] = wf.y;
      vals[2 * i] = g0; vals[2 * i + 1] = g1;
      ss = fmaf(g0, g0, ss);
      ss = fmaf(g1, g1, ss);
    }

    const float rstd = rsqrtf(subwarp8_sum(ss) * (1.0f / 64.0f) + eps);
    float ybf[8], local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 y2 = __floats2bfloat162_rn(
          vals[2 * i] * rstd * wvals[2 * i],
          vals[2 * i + 1] * rstd * wvals[2 * i + 1]);
      const float2 f = __bfloat1622float2(y2);
      ybf[2 * i] = f.x; ybf[2 * i + 1] = f.y;
      local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    const float amax = quad_max(local_max);
    const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f), inv = 1.0f / sc;
    if ((sub_lane & 3) == 0) {
      S[static_cast<int64_t>(row) * G32 + grp * 2 + (sub_lane >> 2)] = sc;
    }
    uint2 packed;
    uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_fp8x2_storage_t two = __nv_cvt_float2_to_fp8x2(
          make_float2(ybf[2 * i] * inv, ybf[2 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
      pb[2 * i] = two & 0xFF;
      pb[2 * i + 1] = two >> 8;
    }
    *reinterpret_cast<uint2*>(Q + static_cast<int64_t>(row) * N + col) = packed;
  }
}

__global__ void __launch_bounds__(128) rms_norm_gated_general_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Z,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int64_t stride_x, int64_t stride_z, int64_t stride_y,
    int M, int ngroups, int group_size, float eps) {
  const int gw = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (gw >= M * ngroups) return;
  const int row = gw / ngroups;
  const int grp = gw % ngroups;
  const int lane = threadIdx.x & 31;
  const int base_col = grp * group_size;

  float ss = 0.0f;
  for (int i = lane; i < group_size; i += 32) {
    const float x = bf16_to_f32(X[row * stride_x + base_col + i]);
    const float z = bf16_to_f32(Z[row * stride_z + base_col + i]);
    const float g = x * (z / (1.0f + expf(-z)));
    ss += g * g;
  }
  const float rstd = rsqrtf(warp_sum(ss) / static_cast<float>(group_size) + eps);
  for (int i = lane; i < group_size; i += 32) {
    const float x = bf16_to_f32(X[row * stride_x + base_col + i]);
    const float z = bf16_to_f32(Z[row * stride_z + base_col + i]);
    const float w = bf16_to_f32(W[base_col + i]);
    const float sz = z / (1.0f + expf(-z));
    const float y = (x * sz) * rstd * w;
    Y[row * stride_y + base_col + i] = f32_to_bf16(y);
  }
}

const __nv_bfloat16* bf16_ptr(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()); }

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> gdp_decode_prep(
    torch::Tensor x, torch::Tensor conv_state, torch::Tensor conv_w, torch::Tensor slots,
    c10::optional<torch::Tensor> hidden, c10::optional<torch::Tensor> w_db,
    c10::optional<torch::Tensor> conv_windows, int64_t steps, bool inplace_conv,
    c10::optional<torch::Tensor> db_in, bool compact_raw = false) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int T = static_cast<int>(x.size(0)), D = static_cast<int>(x.size(1)), B = static_cast<int>(slots.size(0));
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.stride(1) == 1 && D % 4 == 0, "gdp_decode_prep requires BF16 contiguous last dim with D % 4 == 0");
  TORCH_CHECK(conv_state.dtype() == torch::kBFloat16 && conv_state.size(1) == D && conv_state.size(2) >= 3);
  TORCH_CHECK(conv_w.dtype() == torch::kBFloat16 && conv_w.is_contiguous() && conv_w.size(0) == D && conv_w.size(1) == 4);
  // the conv reads and writes 4 channels per thread (8-byte x/out rows, 16-byte weight rows) and skips a partial tail
  auto aligned = [](const torch::Tensor& t, uintptr_t bytes) { return (reinterpret_cast<uintptr_t>(t.data_ptr()) & (bytes - 1)) == 0; };
  auto rows = [T](const torch::Tensor& t, int64_t elems) { return T <= 1 || t.stride(0) % elems == 0; };
  TORCH_CHECK(rows(x, 4) && aligned(x, 8) && aligned(conv_w, 16),
              "gdp_decode_prep: x needs 8-byte aligned rows, conv_w 16-byte alignment");

  torch::Tensor x_out = inplace_conv ? x : torch::empty_like(x, torch::MemoryFormat::Contiguous);
  const bool has_db_in = db_in.has_value();
  torch::Tensor db_out;
  if (has_db_in) {
    TORCH_CHECK(db_in->dtype() == torch::kBFloat16 && db_in->stride(1) == 1 && db_in->size(0) >= T,
                "gdp_decode_prep: db_in must be [>=T, N_db] BF16 with stride(-1)==1");
    db_out = (db_in->size(0) == T) ? *db_in : db_in->slice(0, 0, T);
  } else {
    TORCH_CHECK(hidden.has_value() && w_db.has_value(),
                "gdp_decode_prep: hidden and w_decay_beta are required when db_in is None");
    TORCH_CHECK(hidden->dtype() == torch::kBFloat16 && hidden->stride(1) == 1 && hidden->size(0) >= T);
    TORCH_CHECK(w_db->dtype() == torch::kBFloat16 && w_db->stride(1) == 1 && w_db->size(1) == hidden->size(1));
    TORCH_CHECK(hidden->size(1) % 8 == 0, "gdp_decode_prep: H_in must be a multiple of 8");
    TORCH_CHECK(rows(*hidden, 8) && w_db->stride(0) % 8 == 0 && aligned(*hidden, 16) && aligned(*w_db, 16),
                "gdp_decode_prep: hidden and w_decay_beta need 16-byte aligned rows");
    db_out = torch::empty({T, w_db->size(0)}, hidden->options());
  }
  if (T == 0) return {x_out, db_out};

  PrepParams p{};
  p.x = bf16_ptr(x); p.x_out = reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr());
  p.conv_state = reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr()); p.conv_w = bf16_ptr(conv_w);
  p.slots = slots.data_ptr<int32_t>();
  p.is_verify = conv_windows.has_value();
  p.compact_raw = p.is_verify && compact_raw;
  TORCH_CHECK(p.is_verify || steps == 1, "gdp_decode_prep: multi-step calls require conv_windows");
  if (p.is_verify) {
    if (p.compact_raw) {
      TORCH_CHECK(conv_windows->dtype() == torch::kBFloat16 && conv_windows->dim() == 3 &&
                  conv_windows->size(2) == D && conv_windows->stride(2) == 1);
      p.conv_windows = reinterpret_cast<__nv_bfloat16*>(conv_windows->data_ptr());
      p.stride_win0 = conv_windows->stride(0); p.stride_win1 = conv_windows->stride(1);
      p.stride_win2 = 1; p.stride_win3 = 1;
    } else {
      TORCH_CHECK(conv_windows->dtype() == torch::kBFloat16 && conv_windows->size(2) == D && conv_windows->size(3) == 3);
      p.conv_windows = reinterpret_cast<__nv_bfloat16*>(conv_windows->data_ptr());
      p.stride_win0 = conv_windows->stride(0); p.stride_win1 = conv_windows->stride(1);
      p.stride_win2 = conv_windows->stride(2); p.stride_win3 = conv_windows->stride(3);
    }
  }
  p.stride_x = x.stride(0); p.stride_xout = x_out.stride(0);
  p.stride_cs0 = conv_state.stride(0); p.stride_cs1 = conv_state.stride(1); p.stride_cs2 = conv_state.stride(2);
  p.D = D; p.B = B; p.T = T; p.steps = static_cast<int>(steps);

  if (!has_db_in) {
    const int H_in = static_cast<int>(hidden->size(1)), N_db = static_cast<int>(w_db->size(0));
    p.hidden = bf16_ptr(*hidden); p.w_db = bf16_ptr(*w_db);
    p.db_out = reinterpret_cast<__nv_bfloat16*>(db_out.data_ptr());
    p.stride_h = hidden->stride(0); p.stride_wdb = w_db->stride(0); p.stride_dbout = db_out.stride(0);
    p.H_in = H_in; p.N_db = N_db;
    const bool use_tc_wdb =
        (T > 4) && ((H_in & 63) == 0) && ((N_db & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(p.w_db) & 3) == 0) && ((p.stride_wdb & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(p.hidden) & 3) == 0) && ((p.stride_h & 1) == 0);
    p.num_gemv_blocks = use_tc_wdb
        ? ((N_db / 8) * ((T + 15) / 16))
        : (((T + kGemvTileM - 1) / kGemvTileM) * ((N_db + kGemvWarps - 1) / kGemvWarps));
  }
  p.num_conv_blocks_per_seq = (D + kPrepConvBlock - 1) / kPrepConvBlock;
  gdp_decode_prep_kernel<<<dim3(static_cast<unsigned>(p.num_gemv_blocks + B * p.num_conv_blocks_per_seq)),
                           128, 0, c10::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {x_out, db_out};
}

torch::Tensor gdp_recurrence(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor decay,
    torch::Tensor beta_logits,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    double scale,
    torch::Tensor h0,
    torch::Tensor h0_indices,
    bool inplace_update,
    c10::optional<torch::Tensor> inter,
    c10::optional<torch::Tensor> inter_indices,
    c10::optional<torch::Tensor> ring_k,
    c10::optional<torch::Tensor> ring_v,
    c10::optional<torch::Tensor> ring_g,
    c10::optional<torch::Tensor> ring_beta,
    c10::optional<torch::Tensor> ring_indices) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int64_t tokens = q.size(0), n_seqs = h0_indices.numel();
  const int H = static_cast<int>(q.size(1));
  const int HV = static_cast<int>(v.size(1));
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && k.dtype() == torch::kBFloat16 && v.dtype() == torch::kBFloat16);
  TORCH_CHECK(q.size(2) == kK && k.size(2) == kU && k.size(3) == kK && v.size(2) == kU && v.size(3) == kV);
  TORCH_CHECK(q.stride(2) == 1 && k.stride(3) == 1 && v.stride(3) == 1);
  TORCH_CHECK(q.stride(1) == kK && k.stride(2) == kK && k.stride(1) == kU * kK &&
              v.stride(2) == kV && v.stride(1) == kU * kV);
  TORCH_CHECK(h0.dtype() == torch::kFloat && h0.size(1) == HV && h0.size(2) == kV && h0.size(3) == kK &&
              h0.stride(3) == 1 && h0.stride(2) == kK && h0.stride(1) == kV * kK);
  TORCH_CHECK(A_log.dtype() == torch::kFloat && A_log.numel() == HV);
  TORCH_CHECK(HV % H == 0);

  auto o = torch::empty({tokens, HV, kV}, q.options());
  if (tokens == 0) return o;
  TORCH_CHECK(n_seqs > 0, "n_seqs must be positive when tokens > 0");
  TORCH_CHECK(tokens % n_seqs == 0, "tokens must be divisible by the number of sequences");

  GdpParams p{};
  p.q = bf16_ptr(q); p.k = bf16_ptr(k); p.v = bf16_ptr(v);
  p.stride_q = q.stride(0); p.stride_k = k.stride(0); p.stride_v = v.stride(0);
  p.decay = decay.data_ptr(); p.decay_f32 = decay.dtype() == torch::kFloat; p.stride_d = decay.stride(0);
  p.beta_logits = beta_logits.data_ptr(); p.beta_f32 = beta_logits.dtype() == torch::kFloat; p.stride_b = beta_logits.stride(0);
  TORCH_CHECK(decay.stride(1) == 1 && beta_logits.stride(2) == 1 && beta_logits.stride(1) == kU);

  p.A_log = A_log.data_ptr<float>(); p.dt_bias = dt_bias.data_ptr(); p.dt_bias_f32 = dt_bias.dtype() == torch::kFloat;
  p.scale = static_cast<float>(scale); p.h0 = h0.data_ptr<float>(); p.h0_stride = h0.stride(0);
  p.h0_indices = h0_indices.data_ptr<int32_t>(); p.T = static_cast<int>(tokens / n_seqs);
  p.o = reinterpret_cast<__nv_bfloat16*>(o.data_ptr()); p.H = H; p.HV = HV; p.inplace_update = inplace_update;

  if (inter) {
    TORCH_CHECK(inter->stride(-1) == 1 && (inter->dtype() == torch::kFloat || inter->dtype() == torch::kBFloat16));
    p.inter = inter->data_ptr(); p.inter_bf16 = inter->dtype() == torch::kBFloat16;
    p.inter_indices = inter_indices->data_ptr<int32_t>();
    p.inter_steps = inter->stride(0) / (static_cast<int64_t>(HV) * kV * kK);
  }
  if (ring_k) {
    p.ring_k = reinterpret_cast<__nv_bfloat16*>(ring_k->data_ptr()); p.ring_v = reinterpret_cast<__nv_bfloat16*>(ring_v->data_ptr());
    p.ring_g = ring_g->data_ptr<float>(); p.ring_beta = ring_beta->data_ptr<float>();
    p.ring_k_slot = ring_k->stride(0); p.ring_v_slot = ring_v->stride(0);
    p.ring_g_slot = ring_g->stride(0); p.ring_beta_slot = ring_beta->stride(0);
    p.ring_len = static_cast<int>(ring_v->size(2)); p.ring_indices = ring_indices->data_ptr<int32_t>();
  }

  gdp_run_kernel<<<dim3(static_cast<unsigned>(n_seqs), static_cast<unsigned>(HV * 2)),
                   256, 0, c10::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return o;
}

void gdp_commit_conv_raw(
    torch::Tensor conv_all, torch::Tensor raw_x, torch::Tensor slots, torch::Tensor counts) {
  const c10::cuda::CUDAGuard guard(conv_all.device());
  TORCH_CHECK(conv_all.dtype() == torch::kBFloat16 && raw_x.dtype() == torch::kBFloat16);
  TORCH_CHECK(slots.is_cuda() && counts.is_cuda() && slots.device() == conv_all.device() &&
              counts.device() == conv_all.device() && slots.dtype() == torch::kInt32 &&
              counts.dtype() == torch::kInt32 && slots.is_contiguous() && counts.is_contiguous(),
              "gdp_commit_conv_raw: slots and counts must be contiguous int32 CUDA tensors on conv_all's device");
  TORCH_CHECK(conv_all.dim() == 4 && raw_x.dim() == 4 && conv_all.size(3) == 3);
  TORCH_CHECK(conv_all.stride(3) == 1 && conv_all.stride(2) == 3 && raw_x.stride(3) == 1);
  const int L = static_cast<int>(conv_all.size(0));
  const int B = static_cast<int>(slots.numel());
  const int D = static_cast<int>(conv_all.size(2));
  const int steps = static_cast<int>(raw_x.size(2));
  TORCH_CHECK(raw_x.size(0) == L && raw_x.size(1) >= B && raw_x.size(3) == D && counts.numel() == B);
  if (L == 0 || B == 0 || D == 0 || steps == 0) return;
  const int c_blks = (D + kPrepConvBlock - 1) / kPrepConvBlock;
  gdp_commit_conv_raw_kernel<<<dim3(static_cast<unsigned>(c_blks), static_cast<unsigned>(B), static_cast<unsigned>(L)),
                               128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(conv_all.data_ptr()),
      bf16_ptr(raw_x), slots.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
      conv_all.stride(0), conv_all.stride(1),
      raw_x.stride(0), raw_x.stride(1), raw_x.stride(2), D, steps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdp_commit(
    torch::Tensor state, torch::Tensor raw_k, torch::Tensor raw_v, torch::Tensor gates,
    torch::Tensor betas, torch::Tensor slots, torch::Tensor counts) {
  const c10::cuda::CUDAGuard guard(state.device());
  TORCH_CHECK(state.dtype() == torch::kFloat && state.size(3) == kV && state.size(4) == kK &&
              state.stride(4) == 1 && state.stride(3) == kK && state.stride(2) == kV * kK);
  TORCH_CHECK(raw_k.is_contiguous() && raw_v.is_contiguous() && gates.is_contiguous() && betas.is_contiguous());
  const int layers = static_cast<int>(raw_v.size(0));
  GdpCommitParams p{
      state.data_ptr<float>(), state.stride(0), state.stride(1),
      bf16_ptr(raw_k), bf16_ptr(raw_v), gates.data_ptr<float>(), betas.data_ptr<float>(),
      slots.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), static_cast<int>(raw_v.size(1)),
      static_cast<int>(raw_k.size(2)), static_cast<int>(raw_v.size(2)), static_cast<int>(raw_v.size(3))};
  if (slots.numel() == 0) return;
  gdp_commit_kernel<<<dim3(static_cast<unsigned>(slots.numel()), static_cast<unsigned>(layers * p.HV * 2)),
                      256, 0, c10::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor rms_norm_gated(
    torch::Tensor x, torch::Tensor z, torch::Tensor weight, int64_t group_size, double eps) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0)), N = static_cast<int>(x.size(1));
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && z.dtype() == torch::kBFloat16 && weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.stride(1) == 1 && z.stride(1) == 1 && weight.is_contiguous() && weight.numel() == N && N % group_size == 0);
  auto out = torch::empty({M, N}, x.options());
  if (M == 0) return out;
  const int ngroups = N / static_cast<int>(group_size);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto aligned16 = [](const torch::Tensor& t) { return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0; };
  const bool vec_ok = (group_size == 64) && (x.stride(0) % 8 == 0) && (z.stride(0) % 8 == 0) &&
                      (out.stride(0) % 8 == 0) && aligned16(x) && aligned16(z) && aligned16(weight) && aligned16(out);
  auto* xp = bf16_ptr(x); auto* zp = bf16_ptr(z); auto* wp = bf16_ptr(weight);
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (vec_ok) {
    rms_norm_gated_64_vec_kernel<<<std::min(384, (M * ngroups + 15) / 16), 128, 0, stream>>>(
        xp, zp, wp, op, x.stride(0), z.stride(0), out.stride(0), M, ngroups, static_cast<float>(eps));
  } else {
    rms_norm_gated_general_kernel<<<(M * ngroups + 3) / 4, 128, 0, stream>>>(
        xp, zp, wp, op, x.stride(0), z.stride(0), out.stride(0), M, ngroups, static_cast<int>(group_size), static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> rms_norm_gated_w3(
    torch::Tensor x, torch::Tensor z, torch::Tensor weight, double eps) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0)), N = static_cast<int>(x.size(1));
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && z.dtype() == torch::kBFloat16 && weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.stride(1) == 1 && z.stride(1) == 1 && weight.is_contiguous() && weight.numel() == N && N % 64 == 0);
  auto aligned16 = [](const torch::Tensor& t) { return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0; };
  TORCH_CHECK((x.stride(0) % 8 == 0) && (z.stride(0) % 8 == 0) && aligned16(x) && aligned16(z) && aligned16(weight),
              "rms_norm_gated_w3 requires 16-byte aligned inputs with stride(0) % 8 == 0");
  auto q = torch::empty({M, N}, x.options().dtype(torch::kFloat8_e4m3fn));
  auto s = torch::empty({M, N / 32}, x.options().dtype(torch::kFloat32));
  if (M == 0) return {q, s};
  const int ngroups = N / 64;
  rms_norm_gated_64_w3_kernel<<<std::min(384, (M * ngroups + 15) / 16), 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
      bf16_ptr(x), bf16_ptr(z), bf16_ptr(weight),
      reinterpret_cast<uint8_t*>(q.data_ptr()), s.data_ptr<float>(),
      x.stride(0), z.stride(0), M, ngroups, static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, s};
}

std::tuple<torch::Tensor, torch::Tensor> gdp_recurrence_w3(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor z, torch::Tensor o_norm_w,
    torch::Tensor decay, torch::Tensor beta_logits, torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, double eps, torch::Tensor h0, torch::Tensor h0_indices, bool inplace_update,
    c10::optional<torch::Tensor> ring_k, c10::optional<torch::Tensor> ring_v,
    c10::optional<torch::Tensor> ring_g, c10::optional<torch::Tensor> ring_beta,
    c10::optional<torch::Tensor> ring_indices) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int64_t tokens = q.size(0);
  const int H = static_cast<int>(q.size(1)), HV = static_cast<int>(v.size(1));
  const int64_t n_seqs = h0_indices.numel();
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && k.dtype() == torch::kBFloat16 && v.dtype() == torch::kBFloat16);
  TORCH_CHECK(z.dtype() == torch::kBFloat16 && o_norm_w.dtype() == torch::kBFloat16);
  TORCH_CHECK(q.size(2) == kK && k.size(2) == kU && k.size(3) == kK && v.size(2) == kU && v.size(3) == kV);
  TORCH_CHECK(q.stride(2) == 1 && q.stride(1) == kK && k.stride(3) == 1 && k.stride(2) == kK && k.stride(1) == kU * kK);
  TORCH_CHECK(v.stride(3) == 1 && v.stride(2) == kV && v.stride(1) == kU * kV);
  TORCH_CHECK(z.dim() == 2 && z.size(0) == tokens && z.size(1) == HV * kV && z.stride(1) == 1 && (z.stride(0) & 7) == 0);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(z.data_ptr()) & 15u) == 0u &&
              (reinterpret_cast<uintptr_t>(o_norm_w.data_ptr()) & 15u) == 0u &&
              o_norm_w.is_contiguous() && o_norm_w.numel() == HV * kV);
  TORCH_CHECK(h0.dtype() == torch::kFloat && h0.size(1) == HV && h0.size(2) == kV && h0.size(3) == kK);
  TORCH_CHECK(h0.stride(3) == 1 && h0.stride(2) == kK && h0.stride(1) == kV * kK);
  TORCH_CHECK(HV % H == 0);
  TORCH_CHECK(A_log.dtype() == torch::kFloat && A_log.numel() == HV);
  TORCH_CHECK(decay.stride(1) == 1 && beta_logits.stride(2) == 1 && beta_logits.stride(1) == kU);
  auto q_out = torch::empty({tokens, HV * kV}, q.options().dtype(torch::kFloat8_e4m3fn));
  auto s_out = torch::empty({tokens, HV * 2}, q.options().dtype(torch::kFloat32));
  if (tokens == 0) return {q_out, s_out};
  TORCH_CHECK(n_seqs > 0 && tokens % n_seqs == 0);

  GdpW3Params p{};
  p.q = bf16_ptr(q); p.k = bf16_ptr(k); p.v = bf16_ptr(v);
  p.z = bf16_ptr(z); p.o_norm_w = bf16_ptr(o_norm_w);
  p.stride_q = q.stride(0); p.stride_k = k.stride(0); p.stride_v = v.stride(0); p.stride_z = z.stride(0);
  p.decay = decay.data_ptr(); p.decay_f32 = decay.dtype() == torch::kFloat; p.stride_d = decay.stride(0);
  p.beta_logits = beta_logits.data_ptr(); p.beta_f32 = beta_logits.dtype() == torch::kFloat; p.stride_b = beta_logits.stride(0);
  p.A_log = A_log.data_ptr<float>(); p.dt_bias = dt_bias.data_ptr(); p.dt_bias_f32 = dt_bias.dtype() == torch::kFloat;
  p.h0 = h0.data_ptr<float>(); p.h0_stride = h0.stride(0); p.h0_indices = h0_indices.data_ptr<int32_t>();
  p.q_out = reinterpret_cast<uint8_t*>(q_out.data_ptr()); p.s_out = s_out.data_ptr<float>();
  p.T = static_cast<int>(tokens / n_seqs); p.H = H; p.HV = HV;
  p.scale = static_cast<float>(scale); p.eps = static_cast<float>(eps);
  p.inplace_update = inplace_update;
  if (ring_k) {
    p.ring_k = reinterpret_cast<__nv_bfloat16*>(ring_k->data_ptr());
    p.ring_v = reinterpret_cast<__nv_bfloat16*>(ring_v->data_ptr());
    p.ring_g = ring_g->data_ptr<float>(); p.ring_beta = ring_beta->data_ptr<float>();
    p.ring_k_slot = ring_k->stride(0); p.ring_v_slot = ring_v->stride(0);
    p.ring_g_slot = ring_g->stride(0); p.ring_beta_slot = ring_beta->stride(0);
    p.ring_len = static_cast<int>(ring_v->size(2)); p.ring_indices = ring_indices->data_ptr<int32_t>();
  }
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const auto* props = at::cuda::getCurrentDeviceProperties();
  if (props != nullptr && props->major >= 9) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(n_seqs), static_cast<unsigned>(HV));
    cfg.blockDim = dim3(512);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gdp_run_v64_w3_kernel, p));
  } else {
    gdp_run_v64_w3_kernel<<<dim3(static_cast<unsigned>(n_seqs), static_cast<unsigned>(HV)), 512, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {q_out, s_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_decode_prep", &gdp_decode_prep,
        "Fused causal conv1d (width=4, SiLU) + w_decay_beta GEMV for GDP decode/verify",
        py::arg("x"), py::arg("conv_state"), py::arg("conv_w"), py::arg("slots"),
        py::arg("hidden"), py::arg("w_db"), py::arg("conv_windows"), py::arg("steps"),
        py::arg("inplace_conv"), py::arg("db_in"), py::arg("compact_raw") = false);
  m.def("gdp_recurrence", &gdp_recurrence,
        "Native U=3 Householder GDP decode/verify recurrence over FP32 [slots, HV, 64, 128] state");
  m.def("gdp_recurrence_w3", &gdp_recurrence_w3,
        "Fused U=3 Householder GDP decode/verify recurrence + rms_norm_gated_w3 epilogue");
  m.def("gdp_commit", &gdp_commit,
        "Bit-exact replay of gdp_verify ring over committed FP32 states");
  m.def("gdp_commit_conv_raw", &gdp_commit_conv_raw,
        "Fused conv-state commit from compact [L, B, steps, D] raw pre-conv inputs");
  m.def("rms_norm_gated", &rms_norm_gated,
        "Grouped RMSNormGated (group_size=64, norm_before_gate=False, SiLU)");
  m.def("rms_norm_gated_w3", &rms_norm_gated_w3,
        "Fused Grouped RMSNormGated (group_size=64) + bit-exact W3 per-32 E4M3 quantization");
}
