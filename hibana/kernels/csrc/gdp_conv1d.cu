// Native CUDA K2 kernel for NemoChonk Row-Major Fused Conv1d (width=4) + SiLU + QKV Split on GB10 (SM120/SM121).
//
// Operates directly on row-major BF16 x [T, D] (stride(-1) == 1, arbitrary stride(0))
// without transposing to [D, T], streaming via vectorized uint4 (128-bit) loads/stores
// and parallel T-chunking across all SMs, writing directly to contiguous q, k, v (or conv_out)
// and updating conv_states [slots, D, >=3] in place.

#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int kVecBC = 256;       // 32 lanes x 8 BF16/lane
constexpr int kDefaultWarpsT = 2; // 64 threads/CTA
constexpr int kDefaultTokPerWarp = 64;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16_rn(x); }

struct Conv1dRowMajorParams {
  const __nv_bfloat16* x;             // [T, D]
  const __nv_bfloat16* w;             // [D, 4]
  __nv_bfloat16* conv_states;         // [num_slots, D, state_len]
  const int32_t* conv_state_indices;  // [B] or null
  const uint8_t* has_initial_state;   // [B] or null
  const int32_t* cu_seqlens;          // [B + 1]
  __nv_bfloat16* q_out;               // [T, q_dim] or null
  __nv_bfloat16* k_out;               // [T, k_dim] or null
  __nv_bfloat16* v_out;               // [T, v_dim] or null
  __nv_bfloat16* conv_out;            // [T, D] or null
  const int32_t* tile_seq;            // [max_tiles] or null
  const int32_t* tile_chunk;          // [max_tiles] or null
  const int32_t* num_tiles_ptr;       // [1] or null
  int64_t stride_x;
  int64_t stride_w0;
  int64_t stride_w1;
  int64_t stride_cs0;
  int64_t stride_cs1;
  int64_t stride_cs2;
  int64_t stride_q;
  int64_t stride_k;
  int64_t stride_v;
  int64_t stride_out;
  int D;
  int B;
  int q_dim;
  int k_dim;
  int pad_slot_id;
  bool use_pad_slot;
  bool w_contig;
  bool fast_cs;
  bool use_tile_map;
};

__global__ void build_conv_tiles_kernel(
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ conv_state_indices,
    int B,
    int chunk_T,
    int pad_slot_id,
    bool use_pad_slot,
    int32_t* __restrict__ tile_seq,
    int32_t* __restrict__ tile_chunk,
    int32_t* __restrict__ num_tiles_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int total = 0;
  for (int b = 0; b < B; ++b) {
    if (use_pad_slot && conv_state_indices != nullptr && conv_state_indices[b] == pad_slot_id) {
      continue;
    }
    const int seqlen = cu_seqlens[b + 1] - cu_seqlens[b];
    if (seqlen <= 0) continue;
    const int n_chunks = (seqlen + chunk_T - 1) / chunk_T;
    for (int c = 0; c < n_chunks; ++c) {
      tile_seq[total] = b;
      tile_chunk[total] = c;
      ++total;
    }
  }
  num_tiles_out[0] = total;
}

template <bool APPLY_SILU>
__device__ __forceinline__ uint4 conv_step_vec(
    uint4& h0,
    uint4& h1,
    uint4& h2,
    const uint4 xcur,
    const __nv_bfloat162 (&w0)[4],
    const __nv_bfloat162 (&w1)[4],
    const __nv_bfloat162 (&w2)[4],
    const __nv_bfloat162 (&w3)[4]) {
  const __nv_bfloat162* h0p = reinterpret_cast<const __nv_bfloat162*>(&h0);
  const __nv_bfloat162* h1p = reinterpret_cast<const __nv_bfloat162*>(&h1);
  const __nv_bfloat162* h2p = reinterpret_cast<const __nv_bfloat162*>(&h2);
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xcur);
  uint4 out_vec;
  __nv_bfloat162* outp = reinterpret_cast<__nv_bfloat162*>(&out_vec);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 a0 = __bfloat1622float2(h0p[i]);
    const float2 a1 = __bfloat1622float2(h1p[i]);
    const float2 a2 = __bfloat1622float2(h2p[i]);
    const float2 a3 = __bfloat1622float2(xp[i]);
    const float2 f0 = __bfloat1622float2(w0[i]);
    const float2 f1 = __bfloat1622float2(w1[i]);
    const float2 f2 = __bfloat1622float2(w2[i]);
    const float2 f3 = __bfloat1622float2(w3[i]);
    float r0 = fmaf(a3.x, f3.x, fmaf(a2.x, f2.x, fmaf(a1.x, f1.x, a0.x * f0.x)));
    float r1 = fmaf(a3.y, f3.y, fmaf(a2.y, f2.y, fmaf(a1.y, f1.y, a0.y * f0.y)));
    if constexpr (APPLY_SILU) {
      r0 = r0 / (1.0f + __expf(-r0));
      r1 = r1 / (1.0f + __expf(-r1));
    }
    outp[i] = __floats2bfloat162_rn(r0, r1);
  }

  h0 = h1;
  h1 = h2;
  h2 = xcur;
  return out_vec;
}

template <bool SPLIT_OUT>
__device__ __forceinline__ void resolve_out(
    const Conv1dRowMajorParams& p, int c, __nv_bfloat16*& out_base, int64_t& out_stride) {
  if constexpr (!SPLIT_OUT) {
    out_base = p.conv_out + c;
    out_stride = p.stride_out;
  } else if (c < p.q_dim) {
    out_base = p.q_out + c;
    out_stride = p.stride_q;
  } else if (c < p.q_dim + p.k_dim) {
    out_base = p.k_out + (c - p.q_dim);
    out_stride = p.stride_k;
  } else {
    out_base = p.v_out + (c - p.q_dim - p.k_dim);
    out_stride = p.stride_v;
  }
}

__device__ __forceinline__ bool conv_resolve_seq(
    const Conv1dRowMajorParams& p, int& b, int& chunk_idx, int32_t& slot, int& bos, int& eos, int& seqlen) {
  if (p.use_tile_map) {
    const int tile_id = blockIdx.x;
    if (tile_id >= p.num_tiles_ptr[0]) return false;
    b = p.tile_seq[tile_id];
    chunk_idx = p.tile_chunk[tile_id];
  } else {
    chunk_idx = blockIdx.x;
    b = blockIdx.z;
  }
  slot = p.conv_state_indices ? p.conv_state_indices[b] : b;
  if (p.use_pad_slot && slot == p.pad_slot_id) return false;
  bos = p.cu_seqlens[b];
  eos = p.cu_seqlens[b + 1];
  seqlen = eos - bos;
  return seqlen > 0;
}

template <bool APPLY_SILU, bool SPLIT_OUT, int WARPS_T, int TOK_PER_WARP>
__global__ void __launch_bounds__(WARPS_T * 32)
gdp_conv1d_rowmajor_vec_kernel(const Conv1dRowMajorParams p) {
  __shared__ __align__(16) uint32_t cs_smem[kVecBC * 3 / 2];  // 384 u32 = 1536B for warp 0 coalesced [256, 3]

  int b, chunk_idx, bos, eos, seqlen;
  int32_t slot;
  if (!conv_resolve_seq(p, b, chunk_idx, slot, bos, eos, seqlen)) return;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t_start = chunk_idx * (WARPS_T * TOK_PER_WARP) + warp_id * TOK_PER_WARP;
  if (t_start >= seqlen) return;
  const int t_end = min(t_start + TOK_PER_WARP, seqlen);

  const int c0 = blockIdx.y * kVecBC;
  const int c = c0 + lane * 8;
  const bool valid_c = (c < p.D);

  // Load 4-tap conv weights for 8 channels per thread.
  __nv_bfloat162 w0[4], w1[4], w2[4], w3[4];
  if (valid_c) {
    __nv_bfloat16* w0_b = reinterpret_cast<__nv_bfloat16*>(w0);
    __nv_bfloat16* w1_b = reinterpret_cast<__nv_bfloat16*>(w1);
    __nv_bfloat16* w2_b = reinterpret_cast<__nv_bfloat16*>(w2);
    __nv_bfloat16* w3_b = reinterpret_cast<__nv_bfloat16*>(w3);
    if (p.w_contig) {
      const __nv_bfloat16* wp = p.w + static_cast<int64_t>(c) * 4;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint4 r = __ldg(reinterpret_cast<const uint4*>(wp + k * 8));
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&r);
        w0_b[2 * k]     = b[0]; w1_b[2 * k]     = b[1]; w2_b[2 * k]     = b[2]; w3_b[2 * k]     = b[3];
        w0_b[2 * k + 1] = b[4]; w1_b[2 * k + 1] = b[5]; w2_b[2 * k + 1] = b[6]; w3_b[2 * k + 1] = b[7];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const __nv_bfloat16* wp = p.w + static_cast<int64_t>(c + i) * p.stride_w0;
        w0_b[i] = wp[0 * p.stride_w1];
        w1_b[i] = wp[1 * p.stride_w1];
        w2_b[i] = wp[2 * p.stride_w1];
        w3_b[i] = wp[3 * p.stride_w1];
      }
    }
  }

  // Load 3-token history window [t_start - 3, t_start - 2, t_start - 1].
  // Because TOK_PER_WARP >= 32, only t_start == 0 (chunk_idx == 0 && warp_id == 0) accesses conv_states.
  uint4 h0, h1, h2;
  if (t_start >= 3) {
    if (valid_c) {
      const __nv_bfloat16* xp = p.x + static_cast<int64_t>(bos + t_start) * p.stride_x + c;
      h0 = __ldg(reinterpret_cast<const uint4*>(xp - 3 * p.stride_x));
      h1 = __ldg(reinterpret_cast<const uint4*>(xp - 2 * p.stride_x));
      h2 = __ldg(reinterpret_cast<const uint4*>(xp - 1 * p.stride_x));
    }
  } else {
    const bool load_init = p.has_initial_state ? (p.has_initial_state[b] != 0) : false;
    const bool fast_tile_cs = p.fast_cs && (c0 + kVecBC <= p.D);
    if (load_init) {
      if (fast_tile_cs) {
        const uint32_t* cs_blk = reinterpret_cast<const uint32_t*>(
            p.conv_states + static_cast<int64_t>(slot) * p.stride_cs0 + static_cast<int64_t>(c0) * 3);
#pragma unroll
        for (int i = 0; i < 12; ++i) {
          cs_smem[i * 32 + lane] = cs_blk[i * 32 + lane];
        }
        __syncwarp();
        const __nv_bfloat16* sm = reinterpret_cast<const __nv_bfloat16*>(cs_smem) + lane * 24;
        __nv_bfloat16* h0_b = reinterpret_cast<__nv_bfloat16*>(&h0);
        __nv_bfloat16* h1_b = reinterpret_cast<__nv_bfloat16*>(&h1);
        __nv_bfloat16* h2_b = reinterpret_cast<__nv_bfloat16*>(&h2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          h0_b[i] = sm[i * 3 + 0];
          h1_b[i] = sm[i * 3 + 1];
          h2_b[i] = sm[i * 3 + 2];
        }
      } else if (valid_c) {
        __nv_bfloat16* h0_b = reinterpret_cast<__nv_bfloat16*>(&h0);
        __nv_bfloat16* h1_b = reinterpret_cast<__nv_bfloat16*>(&h1);
        __nv_bfloat16* h2_b = reinterpret_cast<__nv_bfloat16*>(&h2);
        const __nv_bfloat16* cs_base =
            p.conv_states + static_cast<int64_t>(slot) * p.stride_cs0 + static_cast<int64_t>(c) * p.stride_cs1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const __nv_bfloat16* csr = cs_base + i * p.stride_cs1;
          h0_b[i] = csr[0 * p.stride_cs2];
          h1_b[i] = csr[1 * p.stride_cs2];
          h2_b[i] = csr[2 * p.stride_cs2];
        }
      }
    } else {
      h0 = make_uint4(0, 0, 0, 0);
      h1 = make_uint4(0, 0, 0, 0);
      h2 = make_uint4(0, 0, 0, 0);
    }

    // Update conv_states with the final 3 tokens of sequence b (sole accessor of conv_states[slot, c, :]).
    uint4 ncs0, ncs1, ncs2;
    if (valid_c) {
      if (seqlen >= 3) {
        const __nv_bfloat16* x_end = p.x + static_cast<int64_t>(eos) * p.stride_x + c;
        ncs0 = __ldg(reinterpret_cast<const uint4*>(x_end - 3 * p.stride_x));
        ncs1 = __ldg(reinterpret_cast<const uint4*>(x_end - 2 * p.stride_x));
        ncs2 = __ldg(reinterpret_cast<const uint4*>(x_end - 1 * p.stride_x));
      } else if (seqlen == 2) {
        const __nv_bfloat16* x_bos = p.x + static_cast<int64_t>(bos) * p.stride_x + c;
        ncs0 = h2;
        ncs1 = __ldg(reinterpret_cast<const uint4*>(x_bos));
        ncs2 = __ldg(reinterpret_cast<const uint4*>(x_bos + p.stride_x));
      } else {  // seqlen == 1
        const __nv_bfloat16* x_bos = p.x + static_cast<int64_t>(bos) * p.stride_x + c;
        ncs0 = h1;
        ncs1 = h2;
        ncs2 = __ldg(reinterpret_cast<const uint4*>(x_bos));
      }
    }

    if (fast_tile_cs) {
      __nv_bfloat16* sm = reinterpret_cast<__nv_bfloat16*>(cs_smem) + lane * 24;
      const __nv_bfloat16* n0_b = reinterpret_cast<const __nv_bfloat16*>(&ncs0);
      const __nv_bfloat16* n1_b = reinterpret_cast<const __nv_bfloat16*>(&ncs1);
      const __nv_bfloat16* n2_b = reinterpret_cast<const __nv_bfloat16*>(&ncs2);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sm[i * 3 + 0] = n0_b[i];
        sm[i * 3 + 1] = n1_b[i];
        sm[i * 3 + 2] = n2_b[i];
      }
      __syncwarp();
      uint32_t* cs_blk = reinterpret_cast<uint32_t*>(
          p.conv_states + static_cast<int64_t>(slot) * p.stride_cs0 + static_cast<int64_t>(c0) * 3);
#pragma unroll
      for (int i = 0; i < 12; ++i) {
        cs_blk[i * 32 + lane] = cs_smem[i * 32 + lane];
      }
    } else if (valid_c) {
      const __nv_bfloat16* n0_b = reinterpret_cast<const __nv_bfloat16*>(&ncs0);
      const __nv_bfloat16* n1_b = reinterpret_cast<const __nv_bfloat16*>(&ncs1);
      const __nv_bfloat16* n2_b = reinterpret_cast<const __nv_bfloat16*>(&ncs2);
      __nv_bfloat16* cs_base =
          p.conv_states + static_cast<int64_t>(slot) * p.stride_cs0 + static_cast<int64_t>(c) * p.stride_cs1;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        __nv_bfloat16* csr = cs_base + i * p.stride_cs1;
        csr[0 * p.stride_cs2] = n0_b[i];
        csr[1 * p.stride_cs2] = n1_b[i];
        csr[2 * p.stride_cs2] = n2_b[i];
      }
    }
  }

  if (!valid_c) return;

  __nv_bfloat16* out_base;
  int64_t out_stride;
  resolve_out<SPLIT_OUT>(p, c, out_base, out_stride);

  int t = t_start;
  for (; t + 3 < t_end; t += 4) {
    const __nv_bfloat16* xp = p.x + static_cast<int64_t>(bos + t) * p.stride_x + c;
    const uint4 x0 = *reinterpret_cast<const uint4*>(xp + 0 * p.stride_x);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 1 * p.stride_x);
    const uint4 x2 = *reinterpret_cast<const uint4*>(xp + 2 * p.stride_x);
    const uint4 x3 = *reinterpret_cast<const uint4*>(xp + 3 * p.stride_x);
    const uint4 y0 = conv_step_vec<APPLY_SILU>(h0, h1, h2, x0, w0, w1, w2, w3);
    const uint4 y1 = conv_step_vec<APPLY_SILU>(h0, h1, h2, x1, w0, w1, w2, w3);
    const uint4 y2 = conv_step_vec<APPLY_SILU>(h0, h1, h2, x2, w0, w1, w2, w3);
    const uint4 y3 = conv_step_vec<APPLY_SILU>(h0, h1, h2, x3, w0, w1, w2, w3);
    __nv_bfloat16* op = out_base + static_cast<int64_t>(bos + t) * out_stride;
    *reinterpret_cast<uint4*>(op + 0 * out_stride) = y0;
    *reinterpret_cast<uint4*>(op + 1 * out_stride) = y1;
    *reinterpret_cast<uint4*>(op + 2 * out_stride) = y2;
    *reinterpret_cast<uint4*>(op + 3 * out_stride) = y3;
  }
  for (; t < t_end; ++t) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(p.x + static_cast<int64_t>(bos + t) * p.stride_x + c);
    const uint4 y0 = conv_step_vec<APPLY_SILU>(h0, h1, h2, x0, w0, w1, w2, w3);
    *reinterpret_cast<uint4*>(out_base + static_cast<int64_t>(bos + t) * out_stride) = y0;
  }
}

template <bool APPLY_SILU, bool SPLIT_OUT>
__global__ void __launch_bounds__(128)
gdp_conv1d_rowmajor_scalar_kernel(const Conv1dRowMajorParams p, int chunk_T) {
  int b, chunk_idx, bos, eos, seqlen;
  int32_t slot;
  if (!conv_resolve_seq(p, b, chunk_idx, slot, bos, eos, seqlen)) return;

  const int t_start = chunk_idx * chunk_T;
  if (t_start >= seqlen) return;
  const int t_end = min(t_start + chunk_T, seqlen);

  const int c = blockIdx.y * 128 + threadIdx.x;
  if (c >= p.D) return;

  const __nv_bfloat16* wp = p.w + static_cast<int64_t>(c) * p.stride_w0;
  const float w0 = bf16_to_f32(wp[0 * p.stride_w1]);
  const float w1 = bf16_to_f32(wp[1 * p.stride_w1]);
  const float w2 = bf16_to_f32(wp[2 * p.stride_w1]);
  const float w3 = bf16_to_f32(wp[3 * p.stride_w1]);

  __nv_bfloat16 h0_b, h1_b, h2_b;
  if (t_start >= 3) {
    h0_b = p.x[static_cast<int64_t>(bos + t_start - 3) * p.stride_x + c];
    h1_b = p.x[static_cast<int64_t>(bos + t_start - 2) * p.stride_x + c];
    h2_b = p.x[static_cast<int64_t>(bos + t_start - 1) * p.stride_x + c];
  } else {
    const bool load_init = p.has_initial_state ? (p.has_initial_state[b] != 0) : false;
    __nv_bfloat16* cs = p.conv_states + static_cast<int64_t>(slot) * p.stride_cs0 + static_cast<int64_t>(c) * p.stride_cs1;
    if (load_init) {
      h0_b = cs[0 * p.stride_cs2];
      h1_b = cs[1 * p.stride_cs2];
      h2_b = cs[2 * p.stride_cs2];
    } else {
      h0_b = f32_to_bf16(0.0f);
      h1_b = f32_to_bf16(0.0f);
      h2_b = f32_to_bf16(0.0f);
    }

    __nv_bfloat16 n0, n1, n2;
    if (seqlen >= 3) {
      n0 = p.x[static_cast<int64_t>(eos - 3) * p.stride_x + c];
      n1 = p.x[static_cast<int64_t>(eos - 2) * p.stride_x + c];
      n2 = p.x[static_cast<int64_t>(eos - 1) * p.stride_x + c];
    } else if (seqlen == 2) {
      n0 = h2_b;
      n1 = p.x[static_cast<int64_t>(bos + 0) * p.stride_x + c];
      n2 = p.x[static_cast<int64_t>(bos + 1) * p.stride_x + c];
    } else {
      n0 = h1_b;
      n1 = h2_b;
      n2 = p.x[static_cast<int64_t>(bos + 0) * p.stride_x + c];
    }
    cs[0 * p.stride_cs2] = n0;
    cs[1 * p.stride_cs2] = n1;
    cs[2 * p.stride_cs2] = n2;
  }

  float h0 = bf16_to_f32(h0_b);
  float h1 = bf16_to_f32(h1_b);
  float h2 = bf16_to_f32(h2_b);

  __nv_bfloat16* out_base;
  int64_t out_stride;
  resolve_out<SPLIT_OUT>(p, c, out_base, out_stride);

  for (int t = t_start; t < t_end; ++t) {
    const float xcur = bf16_to_f32(p.x[static_cast<int64_t>(bos + t) * p.stride_x + c]);
    float acc = fmaf(xcur, w3, fmaf(h2, w2, fmaf(h1, w1, h0 * w0)));
    if constexpr (APPLY_SILU) {
      acc = acc / (1.0f + __expf(-acc));
    }
    out_base[static_cast<int64_t>(bos + t) * out_stride] = f32_to_bf16(acc);
    h0 = h1;
    h1 = h2;
    h2 = xcur;
  }
}

inline bool is_16b_aligned(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
}

void causal_conv1d_rowmajor_split_cuda(
    torch::Tensor x, torch::Tensor w, torch::Tensor conv_states, torch::Tensor cu_seqlens,
    c10::optional<torch::Tensor> conv_state_indices, c10::optional<torch::Tensor> has_initial_state,
    c10::optional<torch::Tensor> q_out, c10::optional<torch::Tensor> k_out,
    c10::optional<torch::Tensor> v_out, c10::optional<torch::Tensor> conv_out,
    int64_t q_dim, int64_t k_dim, int64_t v_dim, bool apply_silu, int64_t pad_slot_id,
    bool use_pad_slot, int64_t max_seqlen_hint, int64_t total_chunks_hint) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.dim() == 2 && x.dtype() == torch::kBFloat16 && x.stride(1) == 1);
  const int64_t T = x.size(0), D = x.size(1);
  if (T == 0) return;
  TORCH_CHECK(w.dim() == 2 && w.dtype() == torch::kBFloat16 && w.size(0) == D && w.size(1) == 4);
  TORCH_CHECK(conv_states.dim() == 3 && conv_states.dtype() == torch::kBFloat16 && conv_states.size(1) == D && conv_states.size(2) >= 3);
  TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.dtype() == torch::kInt32 && cu_seqlens.is_contiguous());
  const int B = static_cast<int>(cu_seqlens.size(0) - 1);
  TORCH_CHECK(B >= 1);
  if (conv_state_indices) TORCH_CHECK(conv_state_indices->dim() == 1 && conv_state_indices->dtype() == torch::kInt32 && conv_state_indices->is_contiguous() && conv_state_indices->size(0) == B);
  if (has_initial_state) TORCH_CHECK(has_initial_state->dim() == 1 && (has_initial_state->dtype() == torch::kBool || has_initial_state->dtype() == torch::kUInt8) && has_initial_state->is_contiguous() && has_initial_state->size(0) == B);

  const bool split_out = q_out.has_value() || k_out.has_value() || v_out.has_value();
  if (split_out) {
    TORCH_CHECK(q_out && k_out && v_out && q_dim > 0 && k_dim > 0 && v_dim > 0 && q_dim + k_dim + v_dim == D);
    TORCH_CHECK(q_out->dtype() == torch::kBFloat16 && q_out->stride(1) == 1 && q_out->size(0) == T && q_out->size(1) == q_dim);
    TORCH_CHECK(k_out->dtype() == torch::kBFloat16 && k_out->stride(1) == 1 && k_out->size(0) == T && k_out->size(1) == k_dim);
    TORCH_CHECK(v_out->dtype() == torch::kBFloat16 && v_out->stride(1) == 1 && v_out->size(0) == T && v_out->size(1) == v_dim);
  } else {
    TORCH_CHECK(conv_out.has_value() && conv_out->dtype() == torch::kBFloat16 && conv_out->stride(1) == 1 && conv_out->size(0) == T && conv_out->size(1) == D);
  }

  Conv1dRowMajorParams p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.w = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  p.conv_states = reinterpret_cast<__nv_bfloat16*>(conv_states.data_ptr());
  p.conv_state_indices = conv_state_indices ? conv_state_indices->data_ptr<int32_t>() : nullptr;
  p.has_initial_state = has_initial_state ? reinterpret_cast<const uint8_t*>(has_initial_state->data_ptr()) : nullptr;
  p.cu_seqlens = cu_seqlens.data_ptr<int32_t>();
  p.stride_x = x.stride(0); p.stride_w0 = w.stride(0); p.stride_w1 = w.stride(1);
  p.stride_cs0 = conv_states.stride(0); p.stride_cs1 = conv_states.stride(1); p.stride_cs2 = conv_states.stride(2);
  p.D = static_cast<int>(D); p.B = B; p.q_dim = static_cast<int>(q_dim); p.k_dim = static_cast<int>(k_dim);
  p.pad_slot_id = static_cast<int>(pad_slot_id); p.use_pad_slot = use_pad_slot;
  p.w_contig = (p.stride_w1 == 1) && (p.stride_w0 == 4) && is_16b_aligned(p.w);
  p.fast_cs = (p.stride_cs2 == 1) && (p.stride_cs1 == 3) && ((reinterpret_cast<uintptr_t>(p.conv_states) & 3) == 0) && ((p.stride_cs0 & 1) == 0);

  bool vec_ok = (D % 8 == 0) && (p.stride_x % 8 == 0) && is_16b_aligned(p.x);
  if (split_out) {
    p.q_out = reinterpret_cast<__nv_bfloat16*>(q_out->data_ptr());
    p.k_out = reinterpret_cast<__nv_bfloat16*>(k_out->data_ptr());
    p.v_out = reinterpret_cast<__nv_bfloat16*>(v_out->data_ptr());
    p.stride_q = q_out->stride(0); p.stride_k = k_out->stride(0); p.stride_v = v_out->stride(0);
    vec_ok = vec_ok && (q_dim % 8 == 0) && (k_dim % 8 == 0) && (v_dim % 8 == 0) &&
             (p.stride_q % 8 == 0) && (p.stride_k % 8 == 0) && (p.stride_v % 8 == 0) &&
             is_16b_aligned(p.q_out) && is_16b_aligned(p.k_out) && is_16b_aligned(p.v_out);
  } else {
    p.conv_out = reinterpret_cast<__nv_bfloat16*>(conv_out->data_ptr());
    p.stride_out = conv_out->stride(0);
    vec_ok = vec_ok && (p.stride_out % 8 == 0) && is_16b_aligned(p.conv_out);
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  constexpr int kChunkT = kDefaultWarpsT * kDefaultTokPerWarp;
  const int64_t max_seq = (max_seqlen_hint > 0) ? max_seqlen_hint : T;
  const int64_t max_chunks_per_seq = (max_seq + kChunkT - 1) / kChunkT;
  const int64_t ub_tiles = (total_chunks_hint > 0) ? total_chunks_hint : (T / kChunkT + B);
  const bool use_tile_map = (B > 1) && ((B > 65535) || (static_cast<int64_t>(B) * max_chunks_per_seq > std::max<int64_t>(ub_tiles * 2, 128)));
  p.use_tile_map = use_tile_map;

  torch::Tensor tile_seq_t, tile_chunk_t, num_tiles_t;
  int grid_x = static_cast<int>(max_chunks_per_seq), grid_z = B;
  if (use_tile_map) {
    const int64_t max_tiles = std::max<int64_t>(ub_tiles, 1);
    auto iopts = cu_seqlens.options();
    tile_seq_t = torch::empty({max_tiles}, iopts);
    tile_chunk_t = torch::empty({max_tiles}, iopts);
    num_tiles_t = torch::empty({1}, iopts);
    p.tile_seq = tile_seq_t.data_ptr<int32_t>();
    p.tile_chunk = tile_chunk_t.data_ptr<int32_t>();
    p.num_tiles_ptr = num_tiles_t.data_ptr<int32_t>();
    build_conv_tiles_kernel<<<1, 1, 0, stream>>>(
        p.cu_seqlens, p.conv_state_indices, B, kChunkT, p.pad_slot_id, p.use_pad_slot,
        tile_seq_t.data_ptr<int32_t>(), tile_chunk_t.data_ptr<int32_t>(), num_tiles_t.data_ptr<int32_t>());
    grid_x = static_cast<int>(max_tiles); grid_z = 1;
  }

  auto dispatch_conv = [&](auto&& fn) {
    if (apply_silu) { if (split_out) fn(std::true_type{}, std::true_type{}); else fn(std::true_type{}, std::false_type{}); }
    else { if (split_out) fn(std::false_type{}, std::true_type{}); else fn(std::false_type{}, std::false_type{}); }
  };
  if (vec_ok) {
    const dim3 grid(grid_x, static_cast<int>((D + kVecBC - 1) / kVecBC), grid_z);
    dispatch_conv([&](auto silu, auto split) {
      gdp_conv1d_rowmajor_vec_kernel<decltype(silu)::value, decltype(split)::value, kDefaultWarpsT, kDefaultTokPerWarp>
          <<<grid, kDefaultWarpsT * 32, 0, stream>>>(p);
    });
  } else {
    const dim3 grid(grid_x, static_cast<int>((D + 127) / 128), grid_z);
    dispatch_conv([&](auto silu, auto split) {
      gdp_conv1d_rowmajor_scalar_kernel<decltype(silu)::value, decltype(split)::value><<<grid, 128, 0, stream>>>(p, kChunkT);
    });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("causal_conv1d_rowmajor_split", &causal_conv1d_rowmajor_split_cuda,
        "Row-major fused width-4 causal conv1d + SiLU + QKV split");
}
