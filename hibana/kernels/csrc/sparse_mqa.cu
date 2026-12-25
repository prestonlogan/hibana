// Native GB10 (SM 12.1) CUDA kernels for NemoChonk Sparse MQA Attention (K7).
// Geometry: H_q=16, H_kv=1, D=256, NoPE, scale=1/16, topk=2048.
// Supports:
//  1. Fused KV quantize+scatter into paged 528B uint8 pool:
//     [K0_e4m3(128) | K1_e4m3(128) | V0_e4m3(128) | V1_e4m3(128) | sk0, sk1, sv0, sv1 (4x fp32)]
//  2. Fused BF16 KV scatter into [N_pages, page_size, 1, 256] pools (MTP).
//  3. CUDA-graph safe Split-K Tensor-Core (m16n8k16) sparse & dense attention for both
//     Target FP8 528B KV and MTP BF16 KV.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int HQ = 16;
constexpr int HEAD_DIM = 256;
constexpr int GROUP_DIM = 128;
constexpr int FP8_ROW_BYTES = 528;
constexpr int BN = 32;
constexpr int STAGES = 2;
constexpr int Q_PITCH = HEAD_DIM + 8;   // 264 BF16 = 528 B (16B aligned)
constexpr int Q_FP8_PITCH = HEAD_DIM + 32;  // 288 B (16B aligned, bank-conflict-free 4B loads)
constexpr int V_PITCH = HEAD_DIM + 8;   // 264 BF16 = 528 B
constexpr int S_PITCH = BN + 4;         // 36 floats
constexpr int P_PITCH = BN + 8;         // 40 BF16 = 80 B (16B aligned)
constexpr float FP8_MAX = 448.0f;
constexpr float FP8_MIN = -448.0f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LOGE2 = 0.6931471805599453f;

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float subwarp8_reduce_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float ue8m0_pow2_scale(float amax) {
  float scale = __fdiv_rn(amax, FP8_MAX);
  uint32_t bits = (__float_as_uint(scale) + 0x007FFFFFu) & 0x7F800000u;
  if (bits > 0x7F000000u) bits = 0x7F000000u;
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  a = fminf(fmaxf(a, FP8_MIN), FP8_MAX);
  b = fminf(fmaxf(b, FP8_MIN), FP8_MAX);
  c = fminf(fmaxf(c, FP8_MIN), FP8_MAX);
  d = fminf(fmaxf(d, FP8_MIN), FP8_MAX);
  __nv_fp8_storage_t b0 = __nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8_storage_t b1 = __nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8_storage_t b2 = __nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8_storage_t b3 = __nv_cvt_float_to_fp8(d, __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
         (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint16_t raw2) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
  float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<uint32_t*>(&bf);
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void* smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

__device__ __forceinline__ void ldsm_x2_trans(uint32_t r[2], const void* smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(s));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// -----------------------------------------------------------------------------
// 1. Fused FP8 528B KV Cache Writer
// -----------------------------------------------------------------------------

template <typename SLOT_T>
__global__ void write_fp8_kv_528_kernel(
    const __nv_bfloat16* __restrict__ key, int64_t k_s0,
    const __nv_bfloat16* __restrict__ value, int64_t v_s0,
    uint8_t* __restrict__ cache, int64_t page_size, int64_t c_s0, int64_t c_s1,
    const SLOT_T* __restrict__ slots, int64_t num_tokens) {
  const int64_t tok = blockIdx.x;
  if (tok >= num_tokens) return;
  const int64_t slot = static_cast<int64_t>(slots[tok]);
  if (slot < 0) return;

  const int warp = threadIdx.x >> 5;  // 0:K0, 1:K1, 2:V0, 3:V1
  const int lane = threadIdx.x & 31;
  const bool is_v = (warp >= 2);
  const int grp = warp & 1;

  const __nv_bfloat16* src = (is_v ? (value + tok * v_s0) : (key + tok * k_s0)) + grp * GROUP_DIM + lane * 4;
  uint2 raw = *reinterpret_cast<const uint2*>(src);
  const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&raw);
  float x0 = __bfloat162float(kb[0]);
  float x1 = __bfloat162float(kb[1]);
  float x2 = __bfloat162float(kb[2]);
  float x3 = __bfloat162float(kb[3]);

  float amax = warp_reduce_max(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
  float scale = ue8m0_pow2_scale(amax);
  float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

  uint8_t* dst = cache + (slot / page_size) * c_s0 + (slot % page_size) * c_s1;
  *reinterpret_cast<uint32_t*>(dst + warp * GROUP_DIM + lane * 4) =
      pack_fp8x4(x0 * inv_scale, x1 * inv_scale, x2 * inv_scale, x3 * inv_scale);
  if (lane == 0) {
    *reinterpret_cast<float*>(dst + 512 + warp * 4) = scale;
  }
}

// -----------------------------------------------------------------------------
// 2. Fused BF16 KV Cache Writer (MTP)
// -----------------------------------------------------------------------------

template <typename SLOT_T>
__global__ void write_bf16_kv_paged_kernel(
    const __nv_bfloat16* __restrict__ key, int64_t k_s0,
    const __nv_bfloat16* __restrict__ value, int64_t v_s0,
    __nv_bfloat16* __restrict__ k_pool, int64_t kp_s0, int64_t kp_s1,
    __nv_bfloat16* __restrict__ v_pool, int64_t vp_s0, int64_t vp_s1,
    int64_t page_size, const SLOT_T* __restrict__ slots, int64_t num_tokens) {
  const int64_t tok = blockIdx.x;
  if (tok >= num_tokens) return;
  const int64_t slot = static_cast<int64_t>(slots[tok]);
  if (slot < 0) return;

  const int warp = threadIdx.x >> 5;  // 0:K, 1:V
  const int lane = threadIdx.x & 31;
  const int64_t pg = slot / page_size;
  const int64_t off = slot % page_size;
  const int col = lane * 8;

  if (warp == 0) {
    uint4 val = *reinterpret_cast<const uint4*>(key + tok * k_s0 + col);
    *reinterpret_cast<uint4*>(k_pool + pg * kp_s0 + off * kp_s1 + col) = val;
  } else {
    uint4 val = *reinterpret_cast<const uint4*>(value + tok * v_s0 + col);
    *reinterpret_cast<uint4*>(v_pool + pg * vp_s0 + off * vp_s1 + col) = val;
  }
}

// -----------------------------------------------------------------------------
// 3. Split-K Tensor-Core (m16n8k16) Sparse & Dense Attention Kernel
//    Handles BOTH Target FP8 528B KV (IS_FP8=true) AND MTP BF16 KV (IS_FP8=false),
//    and BOTH Sparse topk_indices (IS_DENSE=false, TOPK_KIND=0:pages,1:local)
//    AND Dense causal (IS_DENSE=true).
// -----------------------------------------------------------------------------

template <bool IS_FP8, bool IS_DENSE, int TOPK_KIND, typename ROW_T, typename POS_T>
__global__ void __launch_bounds__(128) sparse_mqa_splitk_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t q_s0, int64_t q_s1, int n_heads,
    // FP8 528B cache (when IS_FP8)
    const uint8_t* __restrict__ fp8_cache, int64_t fp8_s0, int64_t fp8_s1,
    // BF16 pools (when !IS_FP8)
    const __nv_bfloat16* __restrict__ k_pool, int64_t kp_s0, int64_t kp_s1,
    const __nv_bfloat16* __restrict__ v_pool, int64_t vp_s0, int64_t vp_s1,
    int64_t page_size,
    // Sparse indices (when !IS_DENSE)
    const int32_t* __restrict__ topk_indices, int64_t idx_s0, int index_topk,
    // Page table (when IS_DENSE or TOPK_KIND == 1)
    const int32_t* __restrict__ kv_indices, const int32_t* __restrict__ kv_indptr,
    const ROW_T* __restrict__ row_seq, const POS_T* __restrict__ positions,
    // Output buffers
    float* __restrict__ mid_out, int64_t mo_s0, int64_t mo_s1, int64_t mo_s2,
    float* __restrict__ mid_lse, int64_t ml_s0, int64_t ml_s1,
    __nv_bfloat16* __restrict__ direct_out, int64_t do_s0, int64_t do_s1,
    float sm_scale_log2, int splits) {
  extern __shared__ uint8_t smem[];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int64_t cur_q = blockIdx.x;
  const int split_id = blockIdx.y;

  // Shared memory layout:
  //   smem_q: [16, Q_PITCH] bf16 (8448 B)
  //   smem_s: [16, S_PITCH] float (2304 B) -- reused for smem_p0, smem_p1 (2560 B)
  //   smem_scales: [BN, 4] float (512 B)
  //   smem_alpha: [16] float (64 B)
  //   smem_valid: [BN] uint8 (32 B)
  //   smem_ptrs: [STAGES * BN * (1 or 2)] void*
  //   If IS_FP8:
  //     raw_kv[STAGES][BN * FP8_ROW_BYTES] (33792 B) -- stage is reused in-place for v_bf16[BN, V_PITCH]
  //   Else:
  //     k_bf16[STAGES][BN * Q_PITCH] bf16 (33792 B)
  //     v_bf16[STAGES][BN * V_PITCH] bf16 (33792 B)
  __nv_bfloat16* smem_q = reinterpret_cast<__nv_bfloat16*>(smem);
  size_t q_bytes = HQ * Q_PITCH * sizeof(__nv_bfloat16);
  float* smem_s = reinterpret_cast<float*>(smem + q_bytes);
  __nv_bfloat16* smem_p0 = reinterpret_cast<__nv_bfloat16*>(smem_s);
  __nv_bfloat16* smem_p1 = smem_p0 + HQ * P_PITCH;
  float* smem_scales = smem_s + ((HQ * S_PITCH * 4 > HQ * P_PITCH * 2 * 2) ? (HQ * S_PITCH) : (HQ * P_PITCH));
  float* smem_alpha = smem_scales + BN * 4;
  uint8_t* smem_valid = reinterpret_cast<uint8_t*>(smem_alpha + HQ);
  uintptr_t ptr_addr = (reinterpret_cast<uintptr_t>(smem_valid + BN) + 7) & ~uintptr_t(7);
  const void** smem_ptrs = reinterpret_cast<const void**>(ptr_addr);
  uintptr_t tail_addr = (ptr_addr + static_cast<size_t>(STAGES * BN * (IS_FP8 ? 1 : 2)) * sizeof(void*) + 15) & ~uintptr_t(15);
  uint8_t* stage_buf = reinterpret_cast<uint8_t*>(tail_addr);

  // Determine effective length & range for this split.
  int eff_len = 0;
  int64_t dense_base = 0;
  if constexpr (IS_DENSE) {
    const int seq = static_cast<int>(row_seq[cur_q]);
    dense_base = static_cast<int64_t>(kv_indptr[seq]);
    const int32_t seq_cap = kv_indptr[seq + 1] - kv_indptr[seq];
    const int64_t pos = static_cast<int64_t>(positions[cur_q]);
    eff_len = pos < 0 ? 0 : static_cast<int>(min(pos + 1, static_cast<int64_t>(seq_cap)));
  } else {
    if constexpr (TOPK_KIND == 1) {
      const int seq = static_cast<int>(row_seq[cur_q]);
      dense_base = static_cast<int64_t>(kv_indptr[seq]);
    }
    eff_len = index_topk;
  }

  const int split_chunk = (eff_len + splits - 1) / splits;
  const int split_start = split_id * split_chunk;
  const int loop_end = min(split_start + split_chunk, eff_len);

  // Load Q [n_heads, 256] BF16 into smem_q (16 rows x 32 uint4 = 512 uint4 -> 4 per thread).
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid + i * 128;
    const int h = e >> 5;
    const int c = (e & 31) * 8;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (h < n_heads) {
      val = *reinterpret_cast<const uint4*>(q + cur_q * q_s0 + h * q_s1 + c);
    }
    *reinterpret_cast<uint4*>(smem_q + h * Q_PITCH + c) = val;
  }

  float e_max = -CUDART_INF_F;
  float e_sum = 0.0f;

  // Output accumulators: each warp owns 64 columns = 8 tiles of m16n8k16.
  float acc[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int m = 0; m < 4; ++m) acc[nt][m] = 0.0f;
  }

  auto fetch_slot = [&](int k_idx) -> int64_t {
    if (k_idx >= loop_end) return -1;
    if constexpr (IS_DENSE) {
      return static_cast<int64_t>(__ldg(kv_indices + dense_base + k_idx));
    } else if constexpr (TOPK_KIND == 0) {
      return static_cast<int64_t>(__ldg(topk_indices + cur_q * idx_s0 + k_idx));
    } else {
      const int32_t idx = __ldg(topk_indices + cur_q * idx_s0 + k_idx);
      return (idx < 0) ? -1 : static_cast<int64_t>(__ldg(kv_indices + dense_base + idx));
    }
  };

  auto load_tile = [&](int stage, int start_k) {
    // Precompute 32 row pointers once (fast path when page_size == 1 avoids 64-bit idiv).
    if (tid < BN) {
      const int64_t slot = fetch_slot(start_k + tid);
      if (slot >= 0) {
        const int64_t pg = (page_size == 1) ? slot : (slot / page_size);
        const int64_t off = (page_size == 1) ? 0 : (slot % page_size);
        if constexpr (IS_FP8) {
          smem_ptrs[stage * BN + tid] = fp8_cache + pg * fp8_s0 + off * fp8_s1;
        } else {
          smem_ptrs[stage * (2 * BN) + tid] = k_pool + pg * kp_s0 + off * kp_s1;
          smem_ptrs[stage * (2 * BN) + BN + tid] = v_pool + pg * vp_s0 + off * vp_s1;
        }
      } else {
        if constexpr (IS_FP8) {
          smem_ptrs[stage * BN + tid] = nullptr;
        } else {
          smem_ptrs[stage * (2 * BN) + tid] = nullptr;
          smem_ptrs[stage * (2 * BN) + BN + tid] = nullptr;
        }
      }
    }
    __syncthreads();
    if constexpr (IS_FP8) {
      uint8_t* dst_stage = stage_buf + stage * BN * FP8_ROW_BYTES;
      // Each of BN=32 rows has 33 chunks of 16 bytes -> 1056 chunks; 128 threads -> 9 iterations.
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        const int e = tid + i * 128;
        if (e >= BN * 33) break;
        const int r = e / 33;
        const int c = e % 33;
        const uint8_t* base_p = static_cast<const uint8_t*>(smem_ptrs[stage * BN + r]);
        const bool ok = (base_p != nullptr);
        const uint8_t* src = ok ? (base_p + c * 16) : fp8_cache;
        cp_async16(dst_stage + r * FP8_ROW_BYTES + c * 16, src, ok);
      }
    } else {
      __nv_bfloat16* k_dst = reinterpret_cast<__nv_bfloat16*>(stage_buf) + stage * BN * Q_PITCH;
      __nv_bfloat16* v_dst = reinterpret_cast<__nv_bfloat16*>(stage_buf) + (STAGES + stage) * BN * V_PITCH;
      // 32 rows x 32 chunks of 16 bytes = 1024 chunks -> 8 iterations.
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int e = tid + i * 128;
        const int r = e >> 5;
        const int c = (e & 31) * 8;
        const __nv_bfloat16* kp = static_cast<const __nv_bfloat16*>(smem_ptrs[stage * (2 * BN) + r]);
        const __nv_bfloat16* vp = static_cast<const __nv_bfloat16*>(smem_ptrs[stage * (2 * BN) + BN + r]);
        const bool ok = (kp != nullptr);
        cp_async16(k_dst + r * Q_PITCH + c, ok ? (kp + c) : k_pool, ok);
        cp_async16(v_dst + r * V_PITCH + c, ok ? (vp + c) : v_pool, ok);
      }
    }
    cp_commit();
  };

  const int n_tiles = (loop_end > split_start) ? ((loop_end - split_start + BN - 1) / BN) : 0;
  if (n_tiles > 0) {
    load_tile(0, split_start);
  }
  __syncthreads();  // ensure smem_q is ready

  for (int it = 0; it < n_tiles; ++it) {
    const int stage = it & 1;
    const int tile_start = split_start + it * BN;
    if (it + 1 < n_tiles) {
      load_tile(stage ^ 1, split_start + (it + 1) * BN);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    // Record validity for this tile safely after previous iteration finished using smem_valid.
    if (tid < BN) {
      const bool ok = IS_FP8 ? (smem_ptrs[stage * BN + tid] != nullptr)
                             : (smem_ptrs[stage * (2 * BN) + tid] != nullptr);
      smem_valid[tid] = ok ? 1 : 0;
      if constexpr (IS_FP8) {
        const uint8_t* raw_row = stage_buf + stage * BN * FP8_ROW_BYTES + tid * FP8_ROW_BYTES;
        float4 sc = ok ? *reinterpret_cast<const float4*>(raw_row + 512) : make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(smem_scales + tid * 4) = sc;
      }
    }
    __syncthreads();

    // Quick skip if no valid entries in this tile (common for -1 padded tails).
    bool any_valid = false;
#pragma unroll
    for (int r = 0; r < BN; ++r) {
      if (smem_valid[r]) { any_valid = true; break; }
    }
    if (!any_valid) continue;

    // 1. Q @ K^T: each warp handles 8 keys (n0 = warp * 8).
    const int n0 = warp * 8;
    uint32_t v_codes[16];
    if constexpr (IS_FP8) {
      const uint8_t* raw_stage = stage_buf + stage * BN * FP8_ROW_BYTES;
      float s0[4] = {0.f, 0.f, 0.f, 0.f};
      float s1[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
      for (int k_step = 0; k_step < 8; ++k_step) {
        const int k_off = k_step * 16;
        uint32_t a[4];
        ldsm_x4(a, smem_q + (lane & 15) * Q_PITCH + k_off + ((lane >> 4) * 8));
        const uint8_t* krow = raw_stage + (n0 + group_id) * FP8_ROW_BYTES + k_off;
        uint16_t k_c0 = *reinterpret_cast<const uint16_t*>(krow + tid_in_grp * 2);
        uint16_t k_c1 = *reinterpret_cast<const uint16_t*>(krow + 8 + tid_in_grp * 2);
        mma_bf16_m16n8k16(s0, a, fp8x2_to_bf16x2(k_c0), fp8x2_to_bf16x2(k_c1));
      }
#pragma unroll
      for (int k_step = 0; k_step < 8; ++k_step) {
        const int k_off = GROUP_DIM + k_step * 16;
        uint32_t a[4];
        ldsm_x4(a, smem_q + (lane & 15) * Q_PITCH + k_off + ((lane >> 4) * 8));
        const uint8_t* krow = raw_stage + (n0 + group_id) * FP8_ROW_BYTES + k_off;
        uint16_t k_c0 = *reinterpret_cast<const uint16_t*>(krow + tid_in_grp * 2);
        uint16_t k_c1 = *reinterpret_cast<const uint16_t*>(krow + 8 + tid_in_grp * 2);
        mma_bf16_m16n8k16(s1, a, fp8x2_to_bf16x2(k_c0), fp8x2_to_bf16x2(k_c1));
      }

      const int c0 = n0 + tid_in_grp * 2;
      const int c1 = c0 + 1;
      const float sk0_0 = smem_scales[c0 * 4 + 0];
      const float sk1_0 = smem_scales[c0 * 4 + 1];
      const float sk0_1 = smem_scales[c1 * 4 + 0];
      const float sk1_1 = smem_scales[c1 * 4 + 1];
      const bool v0 = smem_valid[c0] != 0;
      const bool v1 = smem_valid[c1] != 0;
      smem_s[(group_id + 0) * S_PITCH + c0] = v0 ? ((s0[0] * sk0_0 + s1[0] * sk1_0) * sm_scale_log2) : -CUDART_INF_F;
      smem_s[(group_id + 0) * S_PITCH + c1] = v1 ? ((s0[1] * sk0_1 + s1[1] * sk1_1) * sm_scale_log2) : -CUDART_INF_F;
      smem_s[(group_id + 8) * S_PITCH + c0] = v0 ? ((s0[2] * sk0_0 + s1[2] * sk1_0) * sm_scale_log2) : -CUDART_INF_F;
      smem_s[(group_id + 8) * S_PITCH + c1] = v1 ? ((s0[3] * sk0_1 + s1[3] * sk1_1) * sm_scale_log2) : -CUDART_INF_F;

      // Stage V_fp8 [32, 256] into registers so we can overwrite raw_stage in-place with v_bf16 after syncthreads.
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int e = tid + i * 128;
        const int r = e >> 6;
        const int c4 = e & 63;
        v_codes[i] = *reinterpret_cast<const uint32_t*>(raw_stage + r * FP8_ROW_BYTES + HEAD_DIM + c4 * 4);
      }
    } else {
      const __nv_bfloat16* k_stage = reinterpret_cast<const __nv_bfloat16*>(stage_buf) + stage * BN * Q_PITCH;
      float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k_step = 0; k_step < 16; ++k_step) {
        const int k_off = k_step * 16;
        uint32_t a[4];
        ldsm_x4(a, smem_q + (lane & 15) * Q_PITCH + k_off + ((lane >> 4) * 8));
        const __nv_bfloat16* krow = k_stage + (n0 + group_id) * Q_PITCH + k_off;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + tid_in_grp * 2);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 8 + tid_in_grp * 2);
        mma_bf16_m16n8k16(s, a, b0, b1);
      }
      const int c0 = n0 + tid_in_grp * 2;
      const int c1 = c0 + 1;
      const bool v0 = smem_valid[c0] != 0;
      const bool v1 = smem_valid[c1] != 0;
      smem_s[(group_id + 0) * S_PITCH + c0] = v0 ? (s[0] * sm_scale_log2) : -CUDART_INF_F;
      smem_s[(group_id + 0) * S_PITCH + c1] = v1 ? (s[1] * sm_scale_log2) : -CUDART_INF_F;
      smem_s[(group_id + 8) * S_PITCH + c0] = v0 ? (s[2] * sm_scale_log2) : -CUDART_INF_F;
      smem_s[(group_id + 8) * S_PITCH + c1] = v1 ? (s[3] * sm_scale_log2) : -CUDART_INF_F;
    }
    __syncthreads();

    if constexpr (IS_FP8) {
      __nv_bfloat16* v_bf16 = reinterpret_cast<__nv_bfloat16*>(stage_buf + stage * BN * FP8_ROW_BYTES);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int e = tid + i * 128;
        const int r = e >> 6;
        const int c4 = e & 63;
        const uint32_t vc = v_codes[i];
        uint2 bp;
        bp.x = fp8x2_to_bf16x2(static_cast<uint16_t>(vc & 0xFFFFu));
        bp.y = fp8x2_to_bf16x2(static_cast<uint16_t>(vc >> 16));
        *reinterpret_cast<uint2*>(v_bf16 + r * V_PITCH + c4 * 4) = bp;
      }
    }

    // 2. Online softmax over smem_s [16, 32]: 8 threads per head row (16 rows x 8 = 128 threads).
    {
      const int r = tid >> 3;
      const int c_sub = tid & 7;  // owns keys c_sub*4 .. c_sub*4 + 3
      float logits[4];
      float local_max = -CUDART_INF_F;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        logits[j] = smem_s[r * S_PITCH + c_sub * 4 + j];
        local_max = fmaxf(local_max, logits[j]);
      }
      const float tile_max = subwarp8_reduce_max(local_max);
      const float n_max = fmaxf(e_max, tile_max);
      const float safe_max = (n_max == -CUDART_INF_F) ? 0.0f : n_max;
      const float alpha = (e_max == -CUDART_INF_F) ? 0.0f : exp2f(e_max - safe_max);

      float p[4];
      float local_sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = c_sub * 4 + j;
        const bool ok = smem_valid[col] != 0 && isfinite(logits[j]);
        p[j] = ok ? exp2f(logits[j] - safe_max) : 0.0f;
        local_sum += p[j];
      }
      const float tile_sum = subwarp8_reduce_sum(local_sum);
      e_sum = e_sum * alpha + tile_sum;
      e_max = n_max;
      if (c_sub == 0) smem_alpha[r] = alpha;

      // Sync before overwriting smem_s with smem_p0/smem_p1!
      __syncthreads();
      if constexpr (IS_FP8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = c_sub * 4 + j;
          const float sv0 = smem_scales[col * 4 + 2];
          const float sv1 = smem_scales[col * 4 + 3];
          smem_p0[r * P_PITCH + col] = __float2bfloat16_rn(p[j] * sv0);
          smem_p1[r * P_PITCH + col] = __float2bfloat16_rn(p[j] * sv1);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = c_sub * 4 + j;
          smem_p0[r * P_PITCH + col] = __float2bfloat16_rn(p[j]);
        }
      }
    }
    __syncthreads();

    // 3. P @ V: warps 0,1 compute cols 0..127 (V0, using smem_p0); warps 2,3 compute cols 128..255 (V1, using smem_p1 for FP8).
    const float a0 = smem_alpha[group_id + 0];
    const float a1 = smem_alpha[group_id + 8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc[nt][0] *= a0;
      acc[nt][1] *= a0;
      acc[nt][2] *= a1;
      acc[nt][3] *= a1;
    }

    const __nv_bfloat16* p_buf = (IS_FP8 && warp >= 2) ? smem_p1 : smem_p0;
    const __nv_bfloat16* v_buf = IS_FP8
        ? reinterpret_cast<const __nv_bfloat16*>(stage_buf + stage * BN * FP8_ROW_BYTES)
        : (reinterpret_cast<const __nv_bfloat16*>(stage_buf) + (STAGES + stage) * BN * V_PITCH);
    const int d0 = warp * 64;

#pragma unroll
    for (int k_step = 0; k_step < 2; ++k_step) {
      const int k_off = k_step * 16;
      uint32_t a[4];
      ldsm_x4(a, p_buf + (lane & 15) * P_PITCH + k_off + ((lane >> 4) * 8));
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        uint32_t b[2];
        ldsm_x2_trans(b, v_buf + (k_off + (lane & 15)) * V_PITCH + d0 + nt * 8);
        mma_bf16_m16n8k16(acc[nt], a, b[0], b[1]);
      }
    }
    __syncthreads();
  }

  // Publish e_max and e_sum per head row into smem_alpha / smem_scales for all warps.
  if ((tid & 7) == 0) {
    const int r = tid >> 3;
    smem_scales[r] = e_max;
    smem_alpha[r] = e_sum;
  }
  __syncthreads();

  const float max0 = smem_scales[group_id + 0];
  const float sum0 = smem_alpha[group_id + 0];
  const float max1 = smem_scales[group_id + 8];
  const float sum1 = smem_alpha[group_id + 8];
  const bool has0 = sum0 > 0.0f;
  const bool has1 = sum1 > 0.0f;
  const float inv0 = has0 ? (1.0f / sum0) : 0.0f;
  const float inv1 = has1 ? (1.0f / sum1) : 0.0f;
  const int d0 = warp * 64;

  if (splits == 1) {
    if (group_id < n_heads) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = d0 + nt * 8 + tid_in_grp * 2;
        __nv_bfloat162 out_bf = __floats2bfloat162_rn(has0 ? acc[nt][0] * inv0 : 0.0f,
                                                       has0 ? acc[nt][1] * inv0 : 0.0f);
        *reinterpret_cast<__nv_bfloat162*>(direct_out + cur_q * do_s0 + group_id * do_s1 + col) = out_bf;
      }
    }
    if (group_id + 8 < n_heads) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = d0 + nt * 8 + tid_in_grp * 2;
        __nv_bfloat162 out_bf = __floats2bfloat162_rn(has1 ? acc[nt][2] * inv1 : 0.0f,
                                                       has1 ? acc[nt][3] * inv1 : 0.0f);
        *reinterpret_cast<__nv_bfloat162*>(direct_out + cur_q * do_s0 + (group_id + 8) * do_s1 + col) = out_bf;
      }
    }
  } else {
    if (group_id < n_heads) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = d0 + nt * 8 + tid_in_grp * 2;
        *reinterpret_cast<float2*>(mid_out + cur_q * mo_s0 + split_id * mo_s1 + group_id * mo_s2 + col) =
            make_float2(has0 ? acc[nt][0] * inv0 : 0.0f, has0 ? acc[nt][1] * inv0 : 0.0f);
      }
      if (warp == 0 && tid_in_grp == 0) {
        mid_lse[cur_q * ml_s0 + split_id * ml_s1 + group_id] = has0 ? (max0 + log2f(sum0)) * LOGE2 : -CUDART_INF_F;
      }
    }
    if (group_id + 8 < n_heads) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int col = d0 + nt * 8 + tid_in_grp * 2;
        *reinterpret_cast<float2*>(mid_out + cur_q * mo_s0 + split_id * mo_s1 + (group_id + 8) * mo_s2 + col) =
            make_float2(has1 ? acc[nt][2] * inv1 : 0.0f, has1 ? acc[nt][3] * inv1 : 0.0f);
      }
      if (warp == 0 && tid_in_grp == 0) {
        mid_lse[cur_q * ml_s0 + split_id * ml_s1 + group_id + 8] = has1 ? (max1 + log2f(sum1)) * LOGE2 : -CUDART_INF_F;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// 4. Split-K Merge Kernel
// -----------------------------------------------------------------------------

__global__ void sparse_mqa_merge_kernel(
    const float* __restrict__ mid_out, int64_t mo_s0, int64_t mo_s1, int64_t mo_s2,
    const float* __restrict__ mid_lse, int64_t ml_s0, int64_t ml_s1,
    __nv_bfloat16* __restrict__ out, int64_t out_s0, int64_t out_s1,
    int n_heads, int splits) {
  const int64_t cur_q = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;  // 128 threads -> 2 dims each (256 / 128 = 2)
  if (head >= n_heads) return;

  float max_lse = -CUDART_INF_F;
  for (int s = 0; s < splits; ++s) {
    max_lse = fmaxf(max_lse, mid_lse[cur_q * ml_s0 + s * ml_s1 + head]);
  }

  if (max_lse == -CUDART_INF_F) {
    *reinterpret_cast<__nv_bfloat162*>(out + cur_q * out_s0 + head * out_s1 + tid * 2) =
        __floats2bfloat162_rn(0.0f, 0.0f);
    return;
  }

  float sum_w = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (int s = 0; s < splits; ++s) {
    float lse = mid_lse[cur_q * ml_s0 + s * ml_s1 + head];
    float w = isfinite(lse) ? expf(lse - max_lse) : 0.0f;
    sum_w += w;
    float2 v = *reinterpret_cast<const float2*>(mid_out + cur_q * mo_s0 + s * mo_s1 + head * mo_s2 + tid * 2);
    acc0 = fmaf(w, v.x, acc0);
    acc1 = fmaf(w, v.y, acc1);
  }

  const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
  *reinterpret_cast<__nv_bfloat162*>(out + cur_q * out_s0 + head * out_s1 + tid * 2) =
      __floats2bfloat162_rn(acc0 * inv, acc1 * inv);
}

size_t splitk_smem_bytes(bool is_fp8) {
  size_t base = HQ * Q_PITCH * sizeof(__nv_bfloat16);
  size_t sp_size = std::max(HQ * S_PITCH * sizeof(float), HQ * P_PITCH * 2 * sizeof(__nv_bfloat16));
  base += sp_size + (BN * 4 + HQ) * sizeof(float) + BN;
  base = (base + 7) & ~size_t(7);
  base += static_cast<size_t>(STAGES * BN * (is_fp8 ? 1 : 2)) * sizeof(void*);
  base = (base + 15) & ~size_t(15);
  if (is_fp8) {
    return base + STAGES * BN * FP8_ROW_BYTES;
  }
  return base + STAGES * BN * (Q_PITCH + V_PITCH) * sizeof(__nv_bfloat16);
}

}  // namespace

// -----------------------------------------------------------------------------
// C++ / PyTorch Entrypoints
// -----------------------------------------------------------------------------

inline torch::Tensor as_2d_kv(const torch::Tensor& t) {
  auto k = (t.dim() == 3 && t.size(1) == 1 && t.size(2) == HEAD_DIM) ? t.squeeze(1) : t.reshape({-1, HEAD_DIM});
  TORCH_CHECK(k.stride(-1) == 1);
  return k;
}

inline torch::Tensor unpack_paged(const torch::Tensor& t, int64_t& page_size, int64_t& s0, int64_t& s1) {
  auto c = (t.dim() == 4) ? t.squeeze(2) : t;
  page_size = (c.dim() == 3) ? c.size(1) : 1;
  s0 = c.stride(0);
  s1 = (c.dim() == 3) ? c.stride(1) : 0;
  return c;
}

template <typename FN>
inline void dispatch_slot_t(const torch::Tensor& slots, FN&& fn) {
  if (slots.dtype() == torch::kInt32) fn(int32_t{});
  else fn(int64_t{});
}

void write_fp8_kv_528(
    torch::Tensor key, torch::Tensor value, torch::Tensor kv_cache, torch::Tensor slots) {
  const c10::cuda::CUDAGuard guard(key.device());
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && kv_cache.is_cuda() && slots.is_cuda());
  TORCH_CHECK(key.dtype() == torch::kBFloat16 && value.dtype() == torch::kBFloat16);
  TORCH_CHECK(kv_cache.dtype() == torch::kUInt8 && kv_cache.size(-1) == FP8_ROW_BYTES);
  auto k2 = as_2d_kv(key), v2 = as_2d_kv(value);
  const int64_t T = slots.size(0);
  if (T == 0) return;

  int64_t page_size, c_s0, c_s1;
  auto cache = unpack_paged(kv_cache, page_size, c_s0, c_s1);
  auto stream = c10::cuda::getCurrentCUDAStream(key.device().index());
  dispatch_slot_t(slots, [&](auto slot_dummy) {
    using SLOT_T = decltype(slot_dummy);
    write_fp8_kv_528_kernel<SLOT_T><<<T, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k2.data_ptr()), k2.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(v2.data_ptr()), v2.stride(0),
        cache.data_ptr<uint8_t>(), page_size, c_s0, c_s1, slots.data_ptr<SLOT_T>(), T);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void write_bf16_kv(
    torch::Tensor key, torch::Tensor value, torch::Tensor k_pool, torch::Tensor v_pool, torch::Tensor slots) {
  const c10::cuda::CUDAGuard guard(key.device());
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && k_pool.is_cuda() && v_pool.is_cuda() && slots.is_cuda());
  auto k2 = as_2d_kv(key), v2 = as_2d_kv(value);
  const int64_t T = slots.size(0);
  if (T == 0) return;

  int64_t page_size, kp_s0, kp_s1, vp_s0, vp_s1;
  auto kp = unpack_paged(k_pool, page_size, kp_s0, kp_s1);
  auto vp = unpack_paged(v_pool, page_size, vp_s0, vp_s1);
  auto stream = c10::cuda::getCurrentCUDAStream(key.device().index());
  dispatch_slot_t(slots, [&](auto slot_dummy) {
    using SLOT_T = decltype(slot_dummy);
    write_bf16_kv_paged_kernel<SLOT_T><<<T, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k2.data_ptr()), k2.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(v2.data_ptr()), v2.stride(0),
        reinterpret_cast<__nv_bfloat16*>(kp.data_ptr()), kp_s0, kp_s1,
        reinterpret_cast<__nv_bfloat16*>(vp.data_ptr()), vp_s0, vp_s1, page_size, slots.data_ptr<SLOT_T>(), T);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sparse_mqa_fwd(
    torch::Tensor q,
    c10::optional<torch::Tensor> fp8_cache_opt,
    c10::optional<torch::Tensor> k_pool_opt,
    c10::optional<torch::Tensor> v_pool_opt,
    c10::optional<torch::Tensor> topk_indices_opt,
    c10::optional<torch::Tensor> kv_indices_opt,
    c10::optional<torch::Tensor> kv_indptr_opt,
    c10::optional<torch::Tensor> row_seq_opt,
    c10::optional<torch::Tensor> positions_opt,
    torch::Tensor mid_out, torch::Tensor mid_lse,
    torch::Tensor out,
    double sm_scale, int64_t splits, int64_t topk_kind) {
  const int64_t T = q.size(0);
  const int n_heads = static_cast<int>(q.size(1));
  TORCH_CHECK(n_heads <= HQ && q.size(2) == HEAD_DIM && q.stride(-1) == 1);
  if (T == 0) return;

  const bool is_fp8 = fp8_cache_opt.has_value();
  const bool is_dense = !topk_indices_opt.has_value();
  const float sm_scale_log2 = static_cast<float>(sm_scale) * LOG2E;
  auto stream = c10::cuda::getCurrentCUDAStream(q.device().index());

  const uint8_t* fp8_ptr = nullptr;
  int64_t fp8_s0 = 0, fp8_s1 = 0, page_size = 1;
  const __nv_bfloat16 *kp_ptr = nullptr, *vp_ptr = nullptr;
  int64_t kp_s0 = 0, kp_s1 = 0, vp_s0 = 0, vp_s1 = 0;

  if (is_fp8) {
    auto cache = (fp8_cache_opt->dim() == 4) ? fp8_cache_opt->squeeze(2) : *fp8_cache_opt;
    page_size = (cache.dim() == 3) ? cache.size(1) : 1;
    fp8_s0 = cache.stride(0);
    fp8_s1 = (cache.dim() == 3) ? cache.stride(1) : 0;
    fp8_ptr = cache.data_ptr<uint8_t>();
  } else {
    auto kp = (k_pool_opt->dim() == 4) ? k_pool_opt->squeeze(2) : *k_pool_opt;
    auto vp = (v_pool_opt->dim() == 4) ? v_pool_opt->squeeze(2) : *v_pool_opt;
    page_size = (kp.dim() == 3) ? kp.size(1) : 1;
    kp_s0 = kp.stride(0); kp_s1 = (kp.dim() == 3) ? kp.stride(1) : 0;
    vp_s0 = vp.stride(0); vp_s1 = (vp.dim() == 3) ? vp.stride(1) : 0;
    kp_ptr = reinterpret_cast<const __nv_bfloat16*>(kp.data_ptr());
    vp_ptr = reinterpret_cast<const __nv_bfloat16*>(vp.data_ptr());
  }

  const int32_t* idx_ptr = is_dense ? nullptr : topk_indices_opt->data_ptr<int32_t>();
  const int64_t idx_s0 = is_dense ? 0 : topk_indices_opt->stride(0);
  const int index_topk = is_dense ? 0 : static_cast<int>(topk_indices_opt->size(1));

  const bool need_kv = is_dense || (topk_kind == 1);
  const int32_t* kvi_ptr = need_kv ? kv_indices_opt->data_ptr<int32_t>() : nullptr;
  const int32_t* kvp_ptr = need_kv ? kv_indptr_opt->data_ptr<int32_t>() : nullptr;

  const c10::cuda::CUDAGuard guard(q.device());
  const int dev_idx = q.device().index();
  TORCH_CHECK(splits >= 1, "splits must be >= 1");
  const size_t smem = splitk_smem_bytes(is_fp8);
  dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(splits));

  auto dispatch = [&](auto fp8_tag, auto dense_tag, auto kind_tag, auto row_dummy, auto pos_dummy) {
    constexpr bool F = decltype(fp8_tag)::value;
    constexpr bool D = decltype(dense_tag)::value;
    constexpr int K = decltype(kind_tag)::value;
    using ROW_T = decltype(row_dummy);
    using POS_T = decltype(pos_dummy);
    auto kernel = sparse_mqa_splitk_kernel<F, D, K, ROW_T, POS_T>;
    static uint64_t configured_mask = 0;
    const uint64_t dev_bit = (dev_idx >= 0 && dev_idx < 64) ? (1ull << dev_idx) : 0ull;
    if (!dev_bit || (configured_mask & dev_bit) == 0) {
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
      configured_mask |= dev_bit;
    }
    const ROW_T* r_ptr = (D || K == 1) ? row_seq_opt->data_ptr<ROW_T>() : nullptr;
    const POS_T* p_ptr = D ? positions_opt->data_ptr<POS_T>() : nullptr;
    kernel<<<grid, 128, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1), n_heads,
        fp8_ptr, fp8_s0, fp8_s1,
        kp_ptr, kp_s0, kp_s1, vp_ptr, vp_s0, vp_s1, page_size,
        idx_ptr, idx_s0, index_topk,
        kvi_ptr, kvp_ptr, r_ptr, p_ptr,
        mid_out.data_ptr<float>(), mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
        mid_lse.data_ptr<float>(), mid_lse.stride(0), mid_lse.stride(1),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0), out.stride(1),
        sm_scale_log2, static_cast<int>(splits));
  };

  auto dispatch_dt = [&](auto fp8_tag, auto dense_tag, auto kind_tag) {
    constexpr bool D = decltype(dense_tag)::value;
    constexpr int K = decltype(kind_tag)::value;
    if constexpr (D) {
      if (row_seq_opt->dtype() == torch::kInt32) {
        if (positions_opt->dtype() == torch::kInt32) dispatch(fp8_tag, dense_tag, kind_tag, int32_t{}, int32_t{});
        else dispatch(fp8_tag, dense_tag, kind_tag, int32_t{}, int64_t{});
      } else {
        if (positions_opt->dtype() == torch::kInt32) dispatch(fp8_tag, dense_tag, kind_tag, int64_t{}, int32_t{});
        else dispatch(fp8_tag, dense_tag, kind_tag, int64_t{}, int64_t{});
      }
    } else if constexpr (K == 1) {
      if (row_seq_opt->dtype() == torch::kInt32) dispatch(fp8_tag, dense_tag, kind_tag, int32_t{}, int32_t{});
      else dispatch(fp8_tag, dense_tag, kind_tag, int64_t{}, int32_t{});
    } else {
      dispatch(fp8_tag, dense_tag, kind_tag, int32_t{}, int32_t{});
    }
  };

  if (is_fp8) {
    if (is_dense) dispatch_dt(std::true_type{}, std::true_type{}, std::integral_constant<int, 0>{});
    else if (topk_kind == 0) dispatch_dt(std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{});
    else dispatch_dt(std::true_type{}, std::false_type{}, std::integral_constant<int, 1>{});
  } else {
    if (is_dense) dispatch_dt(std::false_type{}, std::true_type{}, std::integral_constant<int, 0>{});
    else if (topk_kind == 0) dispatch_dt(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
    else dispatch_dt(std::false_type{}, std::false_type{}, std::integral_constant<int, 1>{});
  }

  if (splits > 1) {
    dim3 mgrid(static_cast<unsigned int>(T), static_cast<unsigned int>(n_heads));
    sparse_mqa_merge_kernel<<<mgrid, 128, 0, stream>>>(
        mid_out.data_ptr<float>(), mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
        mid_lse.data_ptr<float>(), mid_lse.stride(0), mid_lse.stride(1),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0), out.stride(1),
        n_heads, static_cast<int>(splits));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("write_fp8_kv_528", &write_fp8_kv_528);
  m.def("write_bf16_kv", &write_bf16_kv);
  m.def("sparse_mqa_fwd", &sparse_mqa_fwd);
}
