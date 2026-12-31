// Native GB10 (SM 12.1) CUDA kernels for NemoChonk DSA Lightning Indexer (K6).
// Geometry: H_idx=4, D_idx=128, topk=2048, norm_eps=1e-6, UE8M0 power-of-two FP8 quantization.
// Page aux layout: [N_pages, page_size, 132] uint8 ([128 E4M3 | 4-byte FP32 power-of-two scale]).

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

constexpr int IDX_HEADS = 4;
constexpr int IDX_DIM = 128;
constexpr int AUX_ROW_BYTES = 132;
constexpr int MAX_TOPK = 2048;
constexpr float FP8_E4M3_MAX = 448.0f;
constexpr float FP8_E4M3_MIN = -448.0f;

// Upward power-of-two UE8M0 scale: ((amax/448).bits + 0x7FFFFF) & 0x7F800000, clamped to exp <= 254.
__device__ __forceinline__ float ue8m0_pow2_scale(float amax, float amax_floor) {
  amax = fmaxf(amax, amax_floor);
  float scale = __fdiv_rn(amax, FP8_E4M3_MAX);
  uint32_t bits = __float_as_uint(scale);
  bits = (bits + 0x007FFFFFu) & 0x7F800000u;
  if (bits > 0x7F000000u) bits = 0x7F000000u;  // max finite E8M0 exponent 254 (avoid +Inf)
  return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
  a = fminf(fmaxf(a, FP8_E4M3_MIN), FP8_E4M3_MAX);
  b = fminf(fmaxf(b, FP8_E4M3_MIN), FP8_E4M3_MAX);
  c = fminf(fmaxf(c, FP8_E4M3_MIN), FP8_E4M3_MAX);
  d = fminf(fmaxf(d, FP8_E4M3_MIN), FP8_E4M3_MAX);
  __nv_fp8_storage_t b0 = __nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8_storage_t b1 = __nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8_storage_t b2 = __nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8_storage_t b3 = __nv_cvt_float_to_fp8(d, __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
         (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
}

// -----------------------------------------------------------------------------
// 1. LayerNorm BF16 (with weight + bias, eps=1e-6) for q_input_norm (D=3072 etc.)
// -----------------------------------------------------------------------------

template <typename WB_T>
__device__ __forceinline__ float load_wb(const WB_T* ptr, int idx) {
  if constexpr (std::is_same_v<WB_T, float>) {
    return ptr[idx];
  } else {
    return __bfloat162float(ptr[idx]);
  }
}

template <int kWarps>
__device__ __forceinline__ float block_reduce_sum(float v, float* smem, int warp, int lane, int num_warps) {
  v = warp_reduce_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = warp_reduce_sum((lane < num_warps) ? smem[lane] : 0.0f);
    if (lane == 0) smem[0] = s;
  }
  __syncthreads();
  const float total = smem[0];
  __syncthreads();  // prevent WAR on smem[0] across back-to-back reductions (e.g. mean -> var)
  return total;
}

template <typename WB_T>
__global__ void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t x_stride,
    const WB_T* __restrict__ weight, const WB_T* __restrict__ bias,
    __nv_bfloat16* __restrict__ out, int64_t out_stride,
    int D, float eps) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, num_warps = blockDim.x >> 5;
  __shared__ float smem[32];
  const __nv_bfloat16* x_row = x + blockIdx.x * x_stride;
  __nv_bfloat16* out_row = out + blockIdx.x * out_stride;

  float sum = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) sum += __bfloat162float(x_row[i]);
  const float mean = block_reduce_sum<32>(sum, smem, warp, lane, num_warps) / static_cast<float>(D);

  float var_sum = 0.0f;
  for (int i = tid; i < D; i += blockDim.x) {
    float d = __bfloat162float(x_row[i]) - mean;
    var_sum += d * d;
  }
  const float rstd = rsqrtf(block_reduce_sum<32>(var_sum, smem, warp, lane, num_warps) / static_cast<float>(D) + eps);

  for (int i = tid; i < D; i += blockDim.x) {
    float val = (__bfloat162float(x_row[i]) - mean) * rstd * load_wb(weight, i) + load_wb(bias, i);
    out_row[i] = __float2bfloat16_rn(val);
  }
}

// Specialized vectorized path for D == 3072 (128 threads -> 3 x uint4 = 24 BF16s per thread, single DRAM read).
template <typename WB_T>
__global__ void layernorm_3072_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t x_stride,
    const WB_T* __restrict__ weight, const WB_T* __restrict__ bias,
    __nv_bfloat16* __restrict__ out, int64_t out_stride,
    float eps) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float smem[4];
  const __nv_bfloat16* x_row = x + blockIdx.x * x_stride;
  __nv_bfloat16* out_row = out + blockIdx.x * out_stride;

  float vals[24], sum = 0.0f;
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    uint4 raw = *reinterpret_cast<const uint4*>(x_row + (c * 128 + tid) * 8);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = __bfloat162float(b[k]);
      vals[c * 8 + k] = v;
      sum += v;
    }
  }
  const float mean = block_reduce_sum<4>(sum, smem, warp, lane, 4) / 3072.0f;

  float var_sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 24; ++k) { vals[k] -= mean; var_sum += vals[k] * vals[k]; }
  const float rstd = rsqrtf(block_reduce_sum<4>(var_sum, smem, warp, lane, 4) / 3072.0f + eps);

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int idx = (c * 128 + tid) * 8;
    uint4 out_pack;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_pack);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ob[k] = __float2bfloat16_rn(vals[c * 8 + k] * rstd * load_wb(weight, idx + k) + load_wb(bias, idx + k));
    }
    *reinterpret_cast<uint4*>(out_row + idx) = out_pack;
  }
}

// -----------------------------------------------------------------------------
// 2. Fused Q UE8M0 FP8 quantization + weight scaling
// -----------------------------------------------------------------------------

template <typename W_T>
__global__ void fused_q_quant_scale_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t q_s0, int64_t q_s1,
    const W_T* __restrict__ weights, int64_t w_s0,
    uint8_t* __restrict__ q_fp8, int64_t qf_s0, int64_t qf_s1,
    float* __restrict__ w_out, int64_t wo_s0,
    int64_t num_tokens, int n_heads, float weights_scale, float amax_floor) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t tok = warp_id / n_heads;
  const int head = warp_id % n_heads;
  if (tok >= num_tokens) return;

  const __nv_bfloat16* q_ptr = q + tok * q_s0 + head * q_s1 + lane * 4;
  uint2 raw = *reinterpret_cast<const uint2*>(q_ptr);
  const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
  float v0 = __bfloat162float(b[0]);
  float v1 = __bfloat162float(b[1]);
  float v2 = __bfloat162float(b[2]);
  float v3 = __bfloat162float(b[3]);

  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  amax = warp_reduce_max(amax);
  const float q_scale = ue8m0_pow2_scale(amax, amax_floor);
  const float inv_scale = (q_scale == 0.0f) ? 0.0f : (1.0f / q_scale);

  uint32_t packed = pack_fp8x4(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
  *reinterpret_cast<uint32_t*>(q_fp8 + tok * qf_s0 + head * qf_s1 + lane * 4) = packed;

  if (lane == 0) {
    float w_val = load_wb(weights + tok * w_s0, head);
    w_out[tok * wo_s0 + head] = w_val * q_scale * weights_scale;
  }
}

// -----------------------------------------------------------------------------
// 3. Fused K LayerNorm (weight+bias) + UE8M0 FP8 quant + paged page_aux scatter
// -----------------------------------------------------------------------------

template <typename WB_T, typename SLOT_T>
__global__ void fused_k_norm_scatter_kernel(
    const __nv_bfloat16* __restrict__ k_raw, int64_t k_stride,
    const WB_T* __restrict__ weight, const WB_T* __restrict__ bias,
    uint8_t* __restrict__ page_aux, int64_t page_size, int64_t aux_s0, int64_t aux_s1,
    const SLOT_T* __restrict__ slots, int64_t num_tokens, float eps, float amax_floor) {
  const int64_t tok = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (tok >= num_tokens) return;

  const int64_t slot = static_cast<int64_t>(slots[tok]);
  if (slot < 0) return;

  const __nv_bfloat16* k_ptr = k_raw + tok * k_stride + lane * 4;
  uint2 raw = *reinterpret_cast<const uint2*>(k_ptr);
  const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&raw);
  float x0 = __bfloat162float(kb[0]);
  float x1 = __bfloat162float(kb[1]);
  float x2 = __bfloat162float(kb[2]);
  float x3 = __bfloat162float(kb[3]);

  const float mean = warp_reduce_sum(x0 + x1 + x2 + x3) / 128.0f;
  float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
  const float var = warp_reduce_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) / 128.0f;
  const float rstd = rsqrtf(var + eps);

  const int col = lane * 4;
  // Match BF16 LayerNorm output rounding before FP8 quantization.
  float n0 = __bfloat162float(__float2bfloat16_rn(d0 * rstd * load_wb(weight, col + 0) + load_wb(bias, col + 0)));
  float n1 = __bfloat162float(__float2bfloat16_rn(d1 * rstd * load_wb(weight, col + 1) + load_wb(bias, col + 1)));
  float n2 = __bfloat162float(__float2bfloat16_rn(d2 * rstd * load_wb(weight, col + 2) + load_wb(bias, col + 2)));
  float n3 = __bfloat162float(__float2bfloat16_rn(d3 * rstd * load_wb(weight, col + 3) + load_wb(bias, col + 3)));

  float amax = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
  amax = warp_reduce_max(amax);
  const float k_scale = ue8m0_pow2_scale(amax, amax_floor);
  const float inv_scale = (k_scale == 0.0f) ? 0.0f : (1.0f / k_scale);

  const int64_t pg = slot / page_size;
  const int64_t off = slot % page_size;
  uint8_t* dst = page_aux + pg * aux_s0 + off * aux_s1;
  *reinterpret_cast<uint32_t*>(dst + col) = pack_fp8x4(n0 * inv_scale, n1 * inv_scale, n2 * inv_scale, n3 * inv_scale);
  if (lane == 0) {
    *reinterpret_cast<float*>(dst + IDX_DIM) = k_scale;
  }
}

// -----------------------------------------------------------------------------
// 4. Native ReLU MQA FP8 Scoring
// -----------------------------------------------------------------------------

__device__ __forceinline__ void fp8x16_to_f2(uint4 v, float2 out[8]) {
  const uint32_t* vp = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(vp[i] & 0xFFFFu), __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(vp[i] >> 16), __NV_E4M3);
    out[2 * i + 0] = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    out[2 * i + 1] = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  }
}

// Decode / Verify / General warp-parallel ReLU MQA FP8 scorer.
// Grid: (num_rows, cdiv(max_len, 256)), Block: 128 threads (4 warps).
// Within a warp: 4 keys per step (8 lanes per key, 16 bytes = uint4 per lane).
template <bool kPageOne, bool kWriteMaskedInf, typename ROW_T, typename POS_T>
__global__ void __launch_bounds__(128) dsa_score_warp_kernel(
    const uint8_t* __restrict__ q_fp8, int64_t qf_s0, int64_t qf_s1,
    const float* __restrict__ w_scaled, int64_t w_s0,
    const uint8_t* __restrict__ page_aux, int64_t page_size, int64_t aux_s0, int64_t aux_s1,
    const int32_t* __restrict__ kv_indices, const int32_t* __restrict__ kv_indptr,
    const ROW_T* __restrict__ row_seq, const POS_T* __restrict__ positions,
    float* __restrict__ scores, int64_t sc_s0, int64_t row_offset, int max_len) {
  __shared__ float2 q_smem[IDX_HEADS][8][9];
  __shared__ float w_smem[IDX_HEADS];

  const int64_t row = row_offset + blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub_id = lane >> 3;     // 0..3 key in step
  const int sub_lane = lane & 7;    // 0..7 (16 bytes each -> 128 bytes)

  const int seq = static_cast<int>(row_seq[row]);
  const int32_t base = kv_indptr[seq];
  const int32_t seq_cap = kv_indptr[seq + 1] - base;
  const int64_t pos = static_cast<int64_t>(positions[row]);
  const int causal_len = pos < 0 ? 0 : static_cast<int>(min(pos + 1, static_cast<int64_t>(seq_cap)));
  const int valid_len = min(causal_len, max_len);

  const int g_block = blockIdx.y * 256;
  float* out_row = scores + static_cast<int64_t>(blockIdx.x) * sc_s0;

  if (g_block >= valid_len) {
    if constexpr (kWriteMaskedInf) {
      for (int i = tid; i < 256; i += blockDim.x) {
        int g = g_block + i;
        if (g < max_len) out_row[g] = -CUDART_INF_F;
      }
    }
    return;
  }

  // Cooperatively load and convert 4 heads of Q into bank-conflict-free smem ONCE.
  // 128 threads -> 32 chunks of 16 bytes across 4 heads * 8 sub_lanes = 32 chunks!
  {
    const int h = tid >> 3;
    const int sl = tid & 7;
    if (h < IDX_HEADS) {
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_fp8 + row * qf_s0 + h * qf_s1 + sl * 16));
      float2 qf[8];
      fp8x16_to_f2(qv, qf);
#pragma unroll
      for (int i = 0; i < 8; ++i) q_smem[h][i][sl] = qf[i];
      if (sl == 0) w_smem[h] = __ldg(w_scaled + row * w_s0 + h);
    }
  }
  __syncthreads();

  float wv[IDX_HEADS];
#pragma unroll
  for (int h = 0; h < IDX_HEADS; ++h) wv[h] = w_smem[h];

  // Each warp handles 64 keys in 16 steps of 4 keys.
  const int warp_start = g_block + warp * 64;
  const uint32_t ps32 = static_cast<uint32_t>(page_size);
  for (int step = 0; step < 16; ++step) {
    const int g = warp_start + step * 4 + sub_id;
    if (g >= valid_len) {
      if constexpr (kWriteMaskedInf) {
        if (g < max_len && sub_lane == 0) out_row[g] = -CUDART_INF_F;
      }
      continue;
    }
    const uint32_t slot = static_cast<uint32_t>(__ldg(kv_indices + base + g));
    const uint8_t* aux_row = kPageOne
        ? (page_aux + static_cast<int64_t>(slot) * aux_s0)
        : (page_aux + static_cast<int64_t>(slot / ps32) * aux_s0 + static_cast<int64_t>(slot % ps32) * aux_s1);
    const uint32_t* kp32 = reinterpret_cast<const uint32_t*>(aux_row + sub_lane * 16);
    const uint4 kv = make_uint4(kp32[0], kp32[1], kp32[2], kp32[3]);
    const float k_scale = (sub_lane == 0) ? *reinterpret_cast<const float*>(aux_row + IDX_DIM) : 0.0f;

    float2 kf[8];
    fp8x16_to_f2(kv, kf);

    const uint32_t sub_mask = 0xffu << (sub_id * 8);
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 qf2 = q_smem[h][i][sub_lane];
        d = fmaf(qf2.x, kf[i].x, d);
        d = fmaf(qf2.y, kf[i].y, d);
      }
      d += __shfl_xor_sync(sub_mask, d, 4);
      d += __shfl_xor_sync(sub_mask, d, 2);
      d += __shfl_xor_sync(sub_mask, d, 1);
      if (sub_lane == 0) {
        total = fmaf(wv[h], fmaxf(d, 0.0f), total);
      }
    }
    if (sub_lane == 0) {
      out_row[g] = total * k_scale;
    }
  }
}

// Fast FP8 Tensor-Core (m16n8k32) scorer for prefill sequence tiles [row0, row0 + n_rows) sharing a sequence.
// Grid: (num_tiles, cdiv(max_len, 256)), Block: 256 threads (8 warps = 4x2 M/N grid).
// Each block computes MMA_BM=64 rows x 256 keys (4 steps of MMA_BN=64 with cp.async 2-stage double-buffering).
__device__ __forceinline__ void mma_e4m3_m16n8k32(float d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void dsa_cp_async4(void* smem, const void* gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int n = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void dsa_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void dsa_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// Native FP8 Tensor-Core (mma.m16n8k32.e4m3) ReLU MQA scorer for decode (kSteps=1) and verify (kSteps=2..8).
// Zero Q SMEM, zero fp8->fp32 conversion; bit-identical across kSteps=1 and kSteps=2..8.
// When kCoal128=true (large context/batch), each warp streams 8 keys via 32x4B coalesced 128B bursts
// into 2-stage warp-local SMEM using cp.async.ca (4-byte aligned for 132B page_aux rows).
template <bool kPageOne, bool kWriteMaskedInf, int kSteps, typename ROW_T, typename POS_T, bool kCoal128 = false>
__global__ void __launch_bounds__(128) dsa_score_verify_tc_kernel(
    const uint8_t* __restrict__ q_fp8, int64_t qf_s0, int64_t qf_s1,
    const float* __restrict__ w_scaled, int64_t w_s0,
    const uint8_t* __restrict__ page_aux, int64_t page_size, int64_t aux_s0, int64_t aux_s1,
    const int32_t* __restrict__ kv_indices, const int32_t* __restrict__ kv_indptr,
    const ROW_T* __restrict__ row_seq, const POS_T* __restrict__ positions,
    float* __restrict__ scores, int64_t sc_s0, int64_t row_offset, int max_len) {
  static_assert(kSteps >= 1 && kSteps <= 8);
  constexpr int kMT = (kSteps + 3) / 4;
  const int local_row0 = static_cast<int>(blockIdx.x) * kSteps;
  const int64_t global_row0 = row_offset + local_row0;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int h0 = g_id & 3;

  const int seq = static_cast<int>(row_seq[global_row0]);
  const int32_t base = kv_indptr[seq];
  const int32_t seq_cap = kv_indptr[seq + 1] - base;

  __shared__ int valid_len[kSteps];
  __shared__ int s_max_valid;
  if (tid < kSteps) {
    const int64_t pos = static_cast<int64_t>(positions[global_row0 + tid]);
    const int cl = pos < 0 ? 0 : static_cast<int>(min(pos + 1, static_cast<int64_t>(seq_cap)));
    valid_len[tid] = min(cl, max_len);
  }
  __syncthreads();
  if (tid == 0) {
    int mv = 0;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) mv = max(mv, valid_len[s]);
    s_max_valid = mv;
  }
  __syncthreads();
  const int max_valid = s_max_valid;

  const int g_block = static_cast<int>(blockIdx.y) * 256;
  if (g_block >= max_valid) {
    if constexpr (kWriteMaskedInf) {
#pragma unroll
      for (int s = 0; s < kSteps; ++s) {
        float* out_row = scores + static_cast<int64_t>(local_row0 + s) * sc_s0;
        for (int i = tid; i < 256; i += blockDim.x) {
          const int g = g_block + i;
          if (g < max_len) out_row[g] = -CUDART_INF_F;
        }
      }
    }
    return;
  }

  uint32_t qa[kMT][4][4];
  float w0[kMT], w1[kMT];
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const int s0 = mt * 4 + (g_id >> 2);
    const int s1 = mt * 4 + ((g_id + 8) >> 2);
    const uint8_t* qp0 = (s0 < kSteps) ? (q_fp8 + (global_row0 + s0) * qf_s0 + h0 * qf_s1) : nullptr;
    const uint8_t* qp1 = (s1 < kSteps) ? (q_fp8 + (global_row0 + s1) * qf_s0 + h0 * qf_s1) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k0 = ks * 32;
      qa[mt][ks][0] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + t_id * 4)) : 0u;
      qa[mt][ks][1] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + t_id * 4)) : 0u;
      qa[mt][ks][2] = qp0 ? __ldg(reinterpret_cast<const uint32_t*>(qp0 + k0 + 16 + t_id * 4)) : 0u;
      qa[mt][ks][3] = qp1 ? __ldg(reinterpret_cast<const uint32_t*>(qp1 + k0 + 16 + t_id * 4)) : 0u;
    }
    w0[mt] = (s0 < kSteps) ? __ldg(w_scaled + (global_row0 + s0) * w_s0 + h0) : 0.0f;
    w1[mt] = (s1 < kSteps) ? __ldg(w_scaled + (global_row0 + s1) * w_s0 + h0) : 0.0f;
  }

  const bool can_f2 = ((sc_s0 & 1) == 0) && ((reinterpret_cast<uintptr_t>(scores) & 7) == 0);
  const uint32_t ps32 = static_cast<uint32_t>(page_size);
  const int warp_k0 = g_block + warp * 64;

  __shared__ __align__(16) uint8_t k_smem[kCoal128 ? 2 : 1][kCoal128 ? 4 : 1][kCoal128 ? 8 : 1][kCoal128 ? 128 : 4];
  __shared__ float k_sc_smem[kCoal128 ? 2 : 1][kCoal128 ? 4 : 1][kCoal128 ? 8 : 1];

  auto prefetch_keys = [&](int stage, int kb) {
    if constexpr (kCoal128) {
      int32_t my_slot = -1;
      if (lane < 8 && kb + lane < max_valid) {
        my_slot = __ldg(kv_indices + base + kb + lane);
      }
#pragma unroll
      for (int ki = 0; ki < 8; ++ki) {
        const int32_t slot_s = __shfl_sync(0xffffffffu, my_slot, ki);
        const uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&k_smem[stage][warp][ki][lane * 4]));
        if (slot_s >= 0) {
          const uint32_t slot = static_cast<uint32_t>(slot_s);
          const uint8_t* aux_row = kPageOne
              ? (page_aux + static_cast<int64_t>(slot) * aux_s0)
              : (page_aux + static_cast<int64_t>(slot / ps32) * aux_s0 + static_cast<int64_t>(slot % ps32) * aux_s1);
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sm_addr), "l"(aux_row + lane * 4) : "memory");
          if (lane == 0) k_sc_smem[stage][warp][ki] = __ldcs(reinterpret_cast<const float*>(aux_row + IDX_DIM));
        } else {
          *reinterpret_cast<uint32_t*>(&k_smem[stage][warp][ki][lane * 4]) = 0u;
          if (lane == 0) k_sc_smem[stage][warp][ki] = 0.0f;
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
  };

  if constexpr (kCoal128) {
    if (warp_k0 < max_valid) prefetch_keys(0, warp_k0);
  }

  for (int st = 0; st < 8; ++st) {
    const int k_base = warp_k0 + st * 8;
    if (k_base >= max_valid) {
      if constexpr (kWriteMaskedInf) {
        if (lane < 8 && k_base + lane < max_len) {
#pragma unroll
          for (int s = 0; s < kSteps; ++s) {
            scores[static_cast<int64_t>(local_row0 + s) * sc_s0 + k_base + lane] = -CUDART_INF_F;
          }
        }
        continue;
      } else {
        break;
      }
    }

    float k_sc_g = 0.0f;
    uint32_t b[4][2];
    if constexpr (kCoal128) {
      const int cur_s = st & 1;
      const bool has_nxt = (st + 1 < 8) && (k_base + 8 < max_valid);
      if (has_nxt) {
        prefetch_keys(cur_s ^ 1, k_base + 8);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncwarp();
      k_sc_g = k_sc_smem[cur_s][warp][g_id];
      const uint8_t* ks_row = k_smem[cur_s][warp][g_id];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int k0 = ks * 32;
        b[ks][0] = *reinterpret_cast<const uint32_t*>(ks_row + k0 + t_id * 4);
        b[ks][1] = *reinterpret_cast<const uint32_t*>(ks_row + k0 + 16 + t_id * 4);
      }
      __syncwarp();  // Finish reading cur_s before next iteration's prefetch overwrites it.
    } else {
      const int k_g = k_base + g_id;
      const int32_t slot_s = (k_g < max_valid) ? __ldg(kv_indices + base + k_g) : -1;
      if (slot_s >= 0) {
        const uint32_t slot = static_cast<uint32_t>(slot_s);
        const uint8_t* aux_row = kPageOne
            ? (page_aux + static_cast<int64_t>(slot) * aux_s0)
            : (page_aux + static_cast<int64_t>(slot / ps32) * aux_s0 + static_cast<int64_t>(slot % ps32) * aux_s1);
        k_sc_g = __ldcs(reinterpret_cast<const float*>(aux_row + IDX_DIM));
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int k0 = ks * 32;
          b[ks][0] = __ldcs(reinterpret_cast<const uint32_t*>(aux_row + k0 + t_id * 4));
          b[ks][1] = __ldcs(reinterpret_cast<const uint32_t*>(aux_row + k0 + 16 + t_id * 4));
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) { b[ks][0] = 0u; b[ks][1] = 0u; }
      }
    }

    const float sc_even = __shfl_sync(0xffffffffu, k_sc_g, (2 * t_id) * 4);
    const float sc_odd = __shfl_sync(0xffffffffu, k_sc_g, (2 * t_id + 1) * 4);
    const int c_even = k_base + 2 * t_id;
    const int c_odd = c_even + 1;

#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        mma_e4m3_m16n8k32(d, qa[mt][ks], b[ks]);
      }
      float v0 = fmaxf(d[0], 0.0f) * w0[mt];
      float v1 = fmaxf(d[1], 0.0f) * w0[mt];
      float v2 = fmaxf(d[2], 0.0f) * w1[mt];
      float v3 = fmaxf(d[3], 0.0f) * w1[mt];
      v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
      v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
      v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
      v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
      v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
      v3 += __shfl_xor_sync(0xffffffffu, v3, 8);

      if (h0 == 0) {
        auto store_step = [&](int s_idx, float a0, float a1) {
          if (s_idx >= kSteps) return;
          float* dst = scores + static_cast<int64_t>(local_row0 + s_idx) * sc_s0 + c_even;
          const bool ok0 = (c_even < valid_len[s_idx]);
          const bool ok1 = (c_odd < valid_len[s_idx]);
          if constexpr (kWriteMaskedInf) {
            const float o0 = ok0 ? (a0 * sc_even) : -CUDART_INF_F;
            const float o1 = ok1 ? (a1 * sc_odd) : -CUDART_INF_F;
            if (can_f2 && c_odd < max_len) {
              *reinterpret_cast<float2*>(dst) = make_float2(o0, o1);
            } else {
              if (c_even < max_len) dst[0] = o0;
              if (c_odd < max_len) dst[1] = o1;
            }
          } else if (ok0 || ok1) {
            if (ok0 && ok1 && can_f2) {
              *reinterpret_cast<float2*>(dst) = make_float2(a0 * sc_even, a1 * sc_odd);
            } else {
              if (ok0) dst[0] = a0 * sc_even;
              if (ok1) dst[1] = a1 * sc_odd;
            }
          }
        };
        store_step(mt * 4 + (g_id >> 2), v0, v1);
        store_step(mt * 4 + ((g_id + 8) >> 2), v2, v3);
      }
    }
  }
}

constexpr int MMA_BM = 64;
constexpr int MMA_BN = 32;
constexpr int MMA_PITCH = 144;  // 128 + 16 bytes for bank-conflict-free 4B loads
constexpr int MMA_K_GROUP = 256;

template <bool kPageOne, bool kWriteMaskedInf, typename POS_T>
__global__ void __launch_bounds__(256) dsa_score_mma_kernel(
    const uint8_t* __restrict__ q_fp8, int64_t qf_s0, int64_t qf_s1,
    const float* __restrict__ w_scaled, int64_t w_s0,
    const uint8_t* __restrict__ page_aux, int64_t page_size, int64_t aux_s0, int64_t aux_s1,
    const int32_t* __restrict__ kv_indices, const int32_t* __restrict__ kv_indptr,
    const int32_t* __restrict__ tiles, const int32_t* __restrict__ num_tiles_ptr,
    const POS_T* __restrict__ positions,
    float* __restrict__ scores, int64_t sc_s0, int64_t row_offset, int max_len) {
  if (blockIdx.x >= static_cast<unsigned int>(*num_tiles_ptr)) return;

  extern __shared__ uint8_t mma_smem[];
  // Layout (~47.0 KiB -> 2 CTAs/SM on GB10 99 KiB SMEM!):
  //   qs[4][64 * 144] u8 (36864 B)
  //   ks[2][32 * 144] u8 (9216 B)
  //   k_scales[2][32] f32 (256 B)
  //   w_smem[64][4] f32 (1024 B)
  //   row_vis[64] i32 (256 B)
  //   smem_ptrs[2][32] void* (512 B)
  uint8_t* qs = mma_smem;
  uint8_t* ks = qs + IDX_HEADS * MMA_BM * MMA_PITCH;
  float* k_scales = reinterpret_cast<float*>(ks + 2 * MMA_BN * MMA_PITCH);
  float* w_smem = k_scales + 2 * MMA_BN;
  int* row_vis = reinterpret_cast<int*>(w_smem + MMA_BM * IDX_HEADS);
  uintptr_t ptr_addr = (reinterpret_cast<uintptr_t>(row_vis + MMA_BM) + 7) & ~uintptr_t(7);
  const void** smem_ptrs = reinterpret_cast<const void**>(ptr_addr);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int warp_m = warp >> 1;  // 0..3 -> 16 rows each (64 rows)
  const int warp_n = warp & 1;   // 0..1 -> 16 cols each (2 n8 tiles = 32 keys)
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int local_row0 = tiles[3 * blockIdx.x + 0];
  const int n_rows = tiles[3 * blockIdx.x + 1];
  const int seq = tiles[3 * blockIdx.x + 2];
  const int32_t base = kv_indptr[seq];
  const int32_t seq_cap = kv_indptr[seq + 1] - base;

  if (tid < MMA_BM) {
    if (tid < n_rows) {
      int64_t pos = static_cast<int64_t>(positions[row_offset + local_row0 + tid]);
      int vis = pos < 0 ? 0 : static_cast<int>(min(pos + 1, static_cast<int64_t>(seq_cap)));
      row_vis[tid] = min(vis, max_len);
#pragma unroll
      for (int h = 0; h < IDX_HEADS; ++h) {
        w_smem[tid * IDX_HEADS + h] = w_scaled[(row_offset + local_row0 + tid) * w_s0 + h];
      }
    } else {
      row_vis[tid] = 0;
#pragma unroll
      for (int h = 0; h < IDX_HEADS; ++h) w_smem[tid * IDX_HEADS + h] = 0.0f;
    }
  }
  // Preload all 4 heads of Q [64, 4, 128] into qs ONCE per block (2048 uint4 / 256 threads = 8 each).
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = tid + i * 256;
    const int h = e >> 9;
    const int rem = e & 511;
    const int r_idx = rem >> 3;
    const int c_off = (rem & 7) * 16;
    uint4 qval = make_uint4(0, 0, 0, 0);
    if (r_idx < n_rows) {
      qval = *reinterpret_cast<const uint4*>(q_fp8 + (row_offset + local_row0 + r_idx) * qf_s0 + h * qf_s1 + c_off);
    }
    *reinterpret_cast<uint4*>(qs + (h * MMA_BM + r_idx) * MMA_PITCH + c_off) = qval;
  }
  __syncthreads();

  int max_vis = 0;
#pragma unroll
  for (int r = 0; r < MMA_BM; ++r) max_vis = max(max_vis, row_vis[r]);

  const int g_base = blockIdx.y * MMA_K_GROUP;
  if (g_base >= max_vis) {
    if constexpr (kWriteMaskedInf) {
      for (int e = tid; e < n_rows * MMA_K_GROUP; e += 256) {
        int r = e >> 8;
        int g = g_base + (e & 255);
        if (g < max_len) scores[static_cast<int64_t>(local_row0 + r) * sc_s0 + g] = -CUDART_INF_F;
      }
    }
    return;
  }

  const int m_base = warp_m * 16;
  const int n_base = warp_n * 16;
  float w_r0[IDX_HEADS], w_r1[IDX_HEADS];
#pragma unroll
  for (int h = 0; h < IDX_HEADS; ++h) {
    w_r0[h] = w_smem[(m_base + group_id) * IDX_HEADS + h];
    w_r1[h] = w_smem[(m_base + group_id + 8) * IDX_HEADS + h];
  }
  const int vis_r0 = row_vis[m_base + group_id];
  const int vis_r1 = row_vis[m_base + group_id + 8];
  const uint32_t ps32 = static_cast<uint32_t>(page_size);

  auto load_k_stage = [&](int stage, int g0) {
    if (tid < MMA_BN) {
      const int g = g0 + tid;
      if (g < max_vis) {
        const uint32_t slot = static_cast<uint32_t>(__ldg(kv_indices + base + g));
        const uint8_t* aux_row = kPageOne
            ? (page_aux + static_cast<int64_t>(slot) * aux_s0)
            : (page_aux + static_cast<int64_t>(slot / ps32) * aux_s0 + static_cast<int64_t>(slot % ps32) * aux_s1);
        smem_ptrs[stage * MMA_BN + tid] = aux_row;
        k_scales[stage * MMA_BN + tid] = __ldg(reinterpret_cast<const float*>(aux_row + IDX_DIM));
      } else {
        smem_ptrs[stage * MMA_BN + tid] = nullptr;
        k_scales[stage * MMA_BN + tid] = 0.0f;
      }
    }
    __syncthreads();
    uint8_t* ks_dst = ks + stage * MMA_BN * MMA_PITCH;
    // 32 keys * 32 chunks of 4 bytes = 1024 chunks -> 4 coalesced warp-wide iterations across 256 threads.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tid + i * 256;
      const int k_idx = e >> 5;
      const int c_off = (e & 31) * 4;
      const uint8_t* base_p = static_cast<const uint8_t*>(smem_ptrs[stage * MMA_BN + k_idx]);
      const bool ok = (base_p != nullptr);
      dsa_cp_async4(ks_dst + k_idx * MMA_PITCH + c_off, ok ? (base_p + c_off) : page_aux, ok);
    }
    dsa_cp_commit();
  };

  const int n_steps = min(MMA_K_GROUP / MMA_BN, (max_vis - g_base + MMA_BN - 1) / MMA_BN);
  if (n_steps > 0) load_k_stage(0, g_base);

  // Fill any tail steps >= max_vis with -inf cleanly when caller inspects full matrix.
  if constexpr (kWriteMaskedInf) {
    if (n_steps < (MMA_K_GROUP / MMA_BN)) {
      const int g_tail = g_base + n_steps * MMA_BN;
      const int rem_cols = min(MMA_K_GROUP, max_len - g_base) - n_steps * MMA_BN;
      if (rem_cols > 0) {
        for (int e = tid; e < n_rows * rem_cols; e += 256) {
          int r = e / rem_cols;
          int c = e % rem_cols;
          scores[static_cast<int64_t>(local_row0 + r) * sc_s0 + g_tail + c] = -CUDART_INF_F;
        }
      }
    }
  }

  const bool can_f2 = ((sc_s0 & 1) == 0) && ((reinterpret_cast<uintptr_t>(scores) & 7) == 0);

  for (int step = 0; step < n_steps; ++step) {
    const int stage = step & 1;
    const int g0 = g_base + step * MMA_BN;
    if (step + 1 < n_steps) {
      load_k_stage(stage ^ 1, g0 + MMA_BN);
      dsa_cp_wait<1>();
    } else {
      dsa_cp_wait<0>();
    }
    __syncthreads();

    const uint8_t* ks_stage = ks + stage * MMA_BN * MMA_PITCH;
    float acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int m = 0; m < 4; ++m) acc[nt][m] = 0.0f;
    }

#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
      const uint8_t* qh = qs + h * MMA_BM * MMA_PITCH;
      float d_head[2][4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int m = 0; m < 4; ++m) d_head[nt][m] = 0.0f;
      }
#pragma unroll
      for (int k_off = 0; k_off < IDX_DIM; k_off += 32) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(qh + (m_base + group_id + 0) * MMA_PITCH + k_off + tid_in_grp * 4);
        a[1] = *reinterpret_cast<const uint32_t*>(qh + (m_base + group_id + 8) * MMA_PITCH + k_off + tid_in_grp * 4);
        a[2] = *reinterpret_cast<const uint32_t*>(qh + (m_base + group_id + 0) * MMA_PITCH + k_off + 16 + tid_in_grp * 4);
        a[3] = *reinterpret_cast<const uint32_t*>(qh + (m_base + group_id + 8) * MMA_PITCH + k_off + 16 + tid_in_grp * 4);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          uint32_t b[2];
          b[0] = *reinterpret_cast<const uint32_t*>(ks_stage + (n_base + nt * 8 + group_id) * MMA_PITCH + k_off + tid_in_grp * 4);
          b[1] = *reinterpret_cast<const uint32_t*>(ks_stage + (n_base + nt * 8 + group_id) * MMA_PITCH + k_off + 16 + tid_in_grp * 4);
          mma_e4m3_m16n8k32(d_head[nt], a, b);
        }
      }
      const float wr0 = w_r0[h];
      const float wr1 = w_r1[h];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        acc[nt][0] = fmaf(wr0, fmaxf(d_head[nt][0], 0.0f), acc[nt][0]);
        acc[nt][1] = fmaf(wr0, fmaxf(d_head[nt][1], 0.0f), acc[nt][1]);
        acc[nt][2] = fmaf(wr1, fmaxf(d_head[nt][2], 0.0f), acc[nt][2]);
        acc[nt][3] = fmaf(wr1, fmaxf(d_head[nt][3], 0.0f), acc[nt][3]);
      }
    }

    const int r0_idx = m_base + group_id;
    const int r1_idx = r0_idx + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = n_base + nt * 8 + tid_in_grp * 2;
      const int c1 = c0 + 1;
      const float ks0 = k_scales[stage * MMA_BN + c0];
      const float ks1 = k_scales[stage * MMA_BN + c1];
      auto store_pair = [&](int r_idx, int vis_r, float a0, float a1) {
        if (r_idx >= n_rows) return;
        float* dst = scores + static_cast<int64_t>(local_row0 + r_idx) * sc_s0 + g0 + c0;
        const bool ok0 = g0 + c0 < vis_r;
        const bool ok1 = g0 + c1 < vis_r;
        if constexpr (kWriteMaskedInf) {
          const float v0 = ok0 ? (a0 * ks0) : -CUDART_INF_F;
          const float v1 = ok1 ? (a1 * ks1) : -CUDART_INF_F;
          if (can_f2 && g0 + c1 < max_len) {
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
          } else {
            if (g0 + c0 < max_len) dst[0] = v0;
            if (g0 + c1 < max_len) dst[1] = v1;
          }
        } else if (ok0 || ok1) {
          if (ok0 && ok1 && can_f2) {
            *reinterpret_cast<float2*>(dst) = make_float2(a0 * ks0, a1 * ks1);
          } else {
            if (ok0) dst[0] = a0 * ks0;
            if (ok1) dst[1] = a1 * ks1;
          }
        }
      };
      store_pair(r0_idx, vis_r0, acc[nt][0], acc[nt][1]);
      store_pair(r1_idx, vis_r1, acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// 5. Exact Top-2048 Radix Selection + Bitonic Sort + Page/Index Output
//    Fits in 40 KiB static shared memory (2 blocks/SM on GB10!).
// -----------------------------------------------------------------------------

constexpr int TOPK_THREADS = 512;
constexpr int TOPK_BINS = 2048;
constexpr int TOPK_CAP = 1536;
constexpr int TOPK_UNROLL = 4;

__device__ __forceinline__ uint32_t encode_score_key(float x) {
  if (!isfinite(x)) return 0u;
  uint32_t bits = __float_as_uint(x == 0.0f ? 0.0f : x);
  return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

template <typename ROW_T, typename POS_T>
__device__ __forceinline__ void compute_causal_bounds(
    const int32_t* __restrict__ kv_indptr, const ROW_T* __restrict__ row_seq,
    const POS_T* __restrict__ positions, int64_t global_row, int cols,
    int64_t& base, int& causal_len, int& row_cols) {
  const int seq = static_cast<int>(row_seq[global_row]);
  base = static_cast<int64_t>(kv_indptr[seq]);
  const int32_t seq_cap = kv_indptr[seq + 1] - kv_indptr[seq];
  const int64_t pos = static_cast<int64_t>(positions[global_row]);
  causal_len = (pos < 0) ? 0 : static_cast<int>(min(pos + 1, static_cast<int64_t>(seq_cap)));
  row_cols = min(cols, causal_len);
}

__device__ __forceinline__ int32_t map_topk_val(
    uint32_t idx, const int32_t* __restrict__ kv_indices, int64_t base, int output_kind) {
  return (output_kind == 0) ? kv_indices[base + idx] : static_cast<int32_t>(idx);
}

__device__ __forceinline__ void warp_push_u64(
    bool cond, uint64_t packed, uint64_t* dst, int32_t* cursor_ptr, int max_slots, int lane) {
  const uint32_t wmask = __ballot_sync(0xffffffffu, cond);
  if (!wmask) return;
  const int leader = __ffs(wmask) - 1;
  int base_slot = 0;
  if (lane == leader) base_slot = atomicAdd(cursor_ptr, static_cast<int>(__popc(wmask)));
  base_slot = __shfl_sync(wmask, base_slot, leader);
  if (cond) {
    const int slot = base_slot + __popc(wmask & ((1u << lane) - 1u));
    if (slot < max_slots) dst[slot] = packed;
  }
}

__device__ __forceinline__ void topk_hist8_pick_bin(
    const uint32_t* hist8, uint32_t& prefix, uint32_t& mask, int& remaining, int& threshold_ties, int shift) {
  int left = remaining;
  for (int b = 255; b >= 0; --b) {
    const int hb = static_cast<int>(hist8[b]);
    if (left > hb) {
      left -= hb;
    } else {
      prefix |= static_cast<uint32_t>(b) << shift;
      mask |= 255u << shift;
      remaining = left;
      if (shift == 0) threshold_ties = hb;
      break;
    }
  }
}

__device__ __forceinline__ int warp_prefix_alloc(int cnt, int* counter, int lane, int& total_out) {
  int inc = cnt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int up = __shfl_up_sync(0xffffffffu, inc, d);
    if (lane >= d) inc += up;
  }
  total_out = __shfl_sync(0xffffffffu, inc, 31);
  int base = (total_out > 0 && lane == 0) ? atomicAdd(counter, total_out) : 0;
  return __shfl_sync(0xffffffffu, base, 0) + inc - cnt;
}

template <typename FN>
__device__ __forceinline__ void topk_hist8_radix_pass(
    uint32_t* hist8, uint32_t& prefix, uint32_t& mask, int& remaining, int& threshold_ties,
    int count, int t, FN&& get_key) {
  for (int shift = 13; shift >= 0; shift = (shift == 13 ? 5 : (shift == 5 ? 0 : -1))) {
    if (t < 256) hist8[t] = 0u;
    __syncthreads();
    const uint32_t p = prefix, m = mask;
    for (int i = t; i < count; i += TOPK_THREADS) {
      const uint32_t key = get_key(i);
      if (key && (key & m) == p) atomicAdd(hist8 + ((key >> shift) & 255), 1u);
    }
    __syncthreads();
    if (t == 0) topk_hist8_pick_bin(hist8, prefix, mask, remaining, threshold_ties, shift);
    __syncthreads();
  }
}

__device__ __forceinline__ void topk_emit_ties(
    const float* __restrict__ srow, int row_cols, uint32_t threshold, int topk, int need,
    uint64_t* winners, int* warp_sum, int& ties_seen, int t, int lane, int warp) {
  for (int first = 0; first < row_cols; first += TOPK_THREADS) {
    const int g = first + t;
    const bool equal = (g < row_cols) && (encode_score_key(srow[g]) == threshold);
    const uint32_t ballot = __ballot_sync(0xffffffffu, equal);
    if (lane == 0) warp_sum[warp] = __popc(ballot);
    __syncthreads();
    if (t == 0) {
      int sum = ties_seen;
      for (int w = 0; w < TOPK_THREADS / 32; ++w) {
        int k = warp_sum[w];
        warp_sum[w] = sum;
        sum += k;
      }
      ties_seen = sum;
    }
    __syncthreads();
    const int rank = warp_sum[warp] + __popc(ballot & ((1u << lane) - 1u));
    if (equal && rank < need) {
      winners[topk - need + rank] = (static_cast<uint64_t>(threshold) << 32) | (0xffffffffu - static_cast<uint32_t>(g));
    }
    __syncthreads();
    if (ties_seen >= need) break;
  }
}

__device__ __forceinline__ void topk_bitonic_sort_and_store(
    uint64_t* winners, int target, int topk, const int32_t* __restrict__ kv_indices, int64_t base,
    int output_kind, int32_t* __restrict__ out, int64_t out_s0, int64_t global_row, int t, int lane) {
  int sort_n = 1;
  while (sort_n < target) sort_n <<= 1;

  if (sort_n < 128) {
    for (int size = 2; size <= sort_n; size <<= 1) {
      for (int distance = size >> 1; distance > 0; distance >>= 1) {
        for (int i = t; i < sort_n; i += TOPK_THREADS) {
          const int j = i ^ distance;
          if (j > i) {
            const uint64_t a = winners[i], b = winners[j];
            if (((i & size) == 0) ? (a < b) : (a > b)) { winners[i] = b; winners[j] = a; }
          }
        }
        __syncthreads();
      }
    }
    for (int i = t; i < topk; i += TOPK_THREADS) {
      out[global_row * out_s0 + i] =
          (i < target) ? map_topk_val(0xffffffffu - static_cast<uint32_t>(winners[i]), kv_indices, base, output_kind) : -1;
    }
    return;
  }

  const bool active = (4 * t) < sort_n;
  uint64_t r0 = active ? winners[4 * t + 0] : 0ull;
  uint64_t r1 = active ? winners[4 * t + 1] : 0ull;
  uint64_t r2 = active ? winners[4 * t + 2] : 0ull;
  uint64_t r3 = active ? winners[4 * t + 3] : 0ull;

  auto warp_bitonic_tail = [&](int size) {
    if (!active) return;
    const bool desc = ((4 * t) & size) == 0;
    for (int dist = min(64, size >> 1); dist >= 4; dist >>= 1) {
      const int dl = dist >> 2;
      const bool take_max = (((lane & dl) == 0) == desc);
      uint64_t p0 = __shfl_xor_sync(0xffffffffu, r0, dl), p1 = __shfl_xor_sync(0xffffffffu, r1, dl);
      uint64_t p2 = __shfl_xor_sync(0xffffffffu, r2, dl), p3 = __shfl_xor_sync(0xffffffffu, r3, dl);
      r0 = take_max ? (r0 > p0 ? r0 : p0) : (r0 < p0 ? r0 : p0);
      r1 = take_max ? (r1 > p1 ? r1 : p1) : (r1 < p1 ? r1 : p1);
      r2 = take_max ? (r2 > p2 ? r2 : p2) : (r2 < p2 ? r2 : p2);
      r3 = take_max ? (r3 > p3 ? r3 : p3) : (r3 < p3 ? r3 : p3);
    }
    if (size >= 4) {
      if (desc ? (r0 < r2) : (r0 > r2)) { uint64_t tmp = r0; r0 = r2; r2 = tmp; }
      if (desc ? (r1 < r3) : (r1 > r3)) { uint64_t tmp = r1; r1 = r3; r3 = tmp; }
    }
    const bool desc0 = ((4 * t) & size) == 0, desc2 = ((4 * t + 2) & size) == 0;
    if (desc0 ? (r0 < r1) : (r0 > r1)) { uint64_t tmp = r0; r0 = r1; r1 = tmp; }
    if (desc2 ? (r2 < r3) : (r2 > r3)) { uint64_t tmp = r2; r2 = r3; r3 = tmp; }
  };

  for (int size = 2; size <= 128; size <<= 1) warp_bitonic_tail(size);
  for (int size = 256; size <= sort_n; size <<= 1) {
    if (active) {
      winners[4 * t + 0] = r0; winners[4 * t + 1] = r1;
      winners[4 * t + 2] = r2; winners[4 * t + 3] = r3;
    }
    __syncthreads();
    for (int dist = size >> 1; dist >= 128; dist >>= 1) {
      for (int i = t; i < sort_n; i += TOPK_THREADS) {
        const int j = i ^ dist;
        if (j > i) {
          const uint64_t a = winners[i], b = winners[j];
          if (((i & size) == 0) ? (a < b) : (a > b)) { winners[i] = b; winners[j] = a; }
        }
      }
      __syncthreads();
    }
    if (active) {
      r0 = winners[4 * t + 0]; r1 = winners[4 * t + 1];
      r2 = winners[4 * t + 2]; r3 = winners[4 * t + 3];
    }
    warp_bitonic_tail(size);
  }

  const int base_out = 4 * t;
  auto map_w = [&](int pos, uint64_t w) -> int32_t {
    return (pos < target) ? map_topk_val(0xffffffffu - static_cast<uint32_t>(w), kv_indices, base, output_kind) : -1;
  };
  int32_t vals[4] = {map_w(base_out, r0), map_w(base_out + 1, r1), map_w(base_out + 2, r2), map_w(base_out + 3, r3)};
  int32_t* op = out + global_row * out_s0 + base_out;
  if (base_out + 3 < topk && (reinterpret_cast<uintptr_t>(op) & 15) == 0) {
    *reinterpret_cast<int4*>(op) = make_int4(vals[0], vals[1], vals[2], vals[3]);
  } else {
    for (int k = 0; k < 4 && base_out + k < topk; ++k) op[k] = vals[k];
  }
}

// output_kind: 0=physical pages (kv_indices[base + idx]), 1=local pos (idx)
template <typename ROW_T, typename POS_T>
__global__ __launch_bounds__(TOPK_THREADS) void dsa_topk_2048_kernel(
    const float* __restrict__ scores, int64_t sc_s0, int cols,
    const int32_t* __restrict__ kv_indices, const int32_t* __restrict__ kv_indptr,
    const ROW_T* __restrict__ row_seq, const POS_T* __restrict__ positions,
    int32_t* __restrict__ out, int64_t out_s0, int64_t row_offset, int topk, int output_kind) {
  __shared__ uint64_t winners[MAX_TOPK];        // 16 KiB
  __shared__ union {
    uint32_t hist[TOPK_BINS];                   // 8 KiB (Pass 1)
    struct {
      uint32_t cand[TOPK_CAP];                  // 6 KiB (Pass 2 + Radix)
      int32_t cand_index[TOPK_CAP];             // 6 KiB
    } st;
  } sm;                                         // max(8 KiB, 12 KiB) = 12 KiB
  __shared__ uint32_t hist8[256];               // 1 KiB -> Total ~29.2 KiB (3 blocks/SM!)
  __shared__ int valid_count, cursor, n_cand, greater, remaining, threshold_ties, ties_seen;
  __shared__ int warp_sum[TOPK_THREADS / 32];
  __shared__ uint32_t prefix, mask, top_bin;

  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int64_t local_row = blockIdx.x, global_row = row_offset + local_row;

  int64_t base;
  int causal_len, row_cols;
  compute_causal_bounds(kv_indptr, row_seq, positions, global_row, cols, base, causal_len, row_cols);

  if (row_cols <= 0) {
    for (int i = t; i < topk; i += TOPK_THREADS) out[global_row * out_s0 + i] = -1;
    return;
  }
  if (causal_len <= topk) {
    for (int i = t; i < topk; i += TOPK_THREADS) {
      out[global_row * out_s0 + i] = (i < causal_len) ? map_topk_val(static_cast<uint32_t>(i), kv_indices, base, output_kind) : -1;
    }
    return;
  }

  for (int i = t; i < TOPK_BINS; i += TOPK_THREADS) sm.hist[i] = 0u;
  for (int i = t; i < MAX_TOPK; i += TOPK_THREADS) winners[i] = 0ull;  // the sort runs over the next power of two
  if (t == 0) { valid_count = 0; cursor = 0; n_cand = 0; ties_seen = 0; threshold_ties = 0; }
  __syncthreads();

  const float* srow = scores + local_row * sc_s0;
  const bool can_f4 = ((sc_s0 & 3) == 0) && ((reinterpret_cast<uintptr_t>(srow) & 15) == 0);
  int mine = 0;
  for (int base_i = 0; base_i < row_cols; base_i += TOPK_THREADS * 4) {
    const int g4 = base_i + t * 4;
    float v[4] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
    if (can_f4 && g4 + 3 < row_cols) {
      float4 fv = __ldg(reinterpret_cast<const float4*>(srow + g4));
      v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
    } else {
#pragma unroll
      for (int u = 0; u < 4; ++u) { if (g4 + u < row_cols) v[u] = __ldg(srow + g4 + u); }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t key = encode_score_key(v[u]);
      const bool nz = (key != 0u);
      if (nz) ++mine;
      const uint32_t bin = nz ? (key >> 21) : 0xffffffffu;
      const uint32_t peers = __match_any_sync(0xffffffffu, bin);
      if (nz && lane == (__ffs(peers) - 1)) atomicAdd(sm.hist + bin, __popc(peers));
    }
  }
  {
    int w_mine = mine;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) w_mine += __shfl_xor_sync(0xffffffffu, w_mine, d);
    if (lane == 0 && w_mine > 0) atomicAdd(&valid_count, w_mine);
  }
  __syncthreads();

  const int valid = valid_count;
  if (valid <= 0) {
    for (int i = t; i < topk; i += TOPK_THREADS) out[global_row * out_s0 + i] = -1;
    return;
  }
  const int target = min(valid, topk);

  if (valid <= topk) {
    for (int base_i = 0; base_i < row_cols; base_i += TOPK_THREADS * TOPK_UNROLL) {
#pragma unroll
      for (int u = 0; u < TOPK_UNROLL; ++u) {
        const int g = base_i + u * TOPK_THREADS + t;
        const uint32_t key = (g < row_cols) ? encode_score_key(srow[g]) : 0u;
        const uint64_t packed = (static_cast<uint64_t>(key) << 32) | (0xffffffffu - static_cast<uint32_t>(g));
        warp_push_u64(key != 0u, packed, winners, &cursor, topk, lane);
      }
    }
  } else {
    uint32_t own = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) own += sm.hist[4 * t + b];
    uint32_t suffix = own;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      uint32_t v = __shfl_down_sync(0xffffffffu, suffix, d);
      if (lane + d < 32) suffix += v;
    }
    if (lane == 0) warp_sum[warp] = static_cast<int>(suffix);
    __syncthreads();
    uint32_t above = suffix - own;
    for (int w = warp + 1; w < TOPK_THREADS / 32; ++w) above += static_cast<uint32_t>(warp_sum[w]);
    if (above < static_cast<uint32_t>(topk) && above + own >= static_cast<uint32_t>(topk)) {
      for (int b = 3; b >= 0; --b) {
        const uint32_t n = sm.hist[4 * t + b];
        if (above + n >= static_cast<uint32_t>(topk)) {
          top_bin = static_cast<uint32_t>(4 * t + b);
          greater = static_cast<int>(above);
          break;
        }
        above += n;
      }
    }
    __syncthreads();

    const uint32_t bin = top_bin;
    const bool staged = sm.hist[bin] <= static_cast<uint32_t>(TOPK_CAP);
    __syncthreads();  // Wait for all warps to read sm.hist[bin] before overwriting union with sm.st.cand!

    for (int base_i = 0; base_i < row_cols; base_i += TOPK_THREADS * TOPK_UNROLL) {
      const int g4 = base_i + t * 4;
      float v[TOPK_UNROLL] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
      if (can_f4 && g4 + 3 < row_cols) {
        float4 fv = __ldg(reinterpret_cast<const float4*>(srow + g4));
        v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
      } else {
#pragma unroll
        for (int u = 0; u < TOPK_UNROLL; ++u) { if (g4 + u < row_cols) v[u] = __ldg(srow + g4 + u); }
      }
      uint32_t keys[TOPK_UNROLL];
      bool w_flag[TOPK_UNROLL], c_flag[TOPK_UNROLL];
      int wc = 0, cc = 0;
#pragma unroll
      for (int u = 0; u < TOPK_UNROLL; ++u) {
        const uint32_t key = encode_score_key(v[u]);
        keys[u] = key;
        const uint32_t b_hi = key >> 21;
        w_flag[u] = (key != 0u) && (b_hi > bin);
        c_flag[u] = staged && (key != 0u) && (b_hi == bin);
        wc += w_flag[u] ? 1 : 0;
        cc += c_flag[u] ? 1 : 0;
      }

      int w_tot = 0, slot = warp_prefix_alloc(wc, &cursor, lane, w_tot);
      if (w_tot > 0) {
#pragma unroll
        for (int u = 0; u < TOPK_UNROLL; ++u) {
          if (w_flag[u]) {
            if (slot < topk) winners[slot] = (static_cast<uint64_t>(keys[u]) << 32) | (0xffffffffu - static_cast<uint32_t>(g4 + u));
            ++slot;
          }
        }
      }
      if (staged) {
        int c_tot = 0, cslot = warp_prefix_alloc(cc, &n_cand, lane, c_tot);
        if (c_tot > 0) {
#pragma unroll
          for (int u = 0; u < TOPK_UNROLL; ++u) {
            if (c_flag[u]) { sm.st.cand[cslot] = keys[u]; sm.st.cand_index[cslot] = g4 + u; ++cslot; }
          }
        }
      }
    }
    if (t == 0) { remaining = topk - greater; prefix = bin << 21; mask = 0xffe00000u; }
    __syncthreads();

    const int n = n_cand;
    if (staged) {
      topk_hist8_radix_pass(hist8, prefix, mask, remaining, threshold_ties, n, t, [&](int i) { return sm.st.cand[i]; });
    } else {
      topk_hist8_radix_pass(hist8, prefix, mask, remaining, threshold_ties, row_cols, t, [&](int g) { return encode_score_key(srow[g]); });
    }

    const uint32_t threshold = prefix;
    const bool cut = threshold_ties > remaining;
    if (staged) {
      for (int base_i = 0; base_i < n; base_i += TOPK_THREADS) {
        const int i = base_i + t;
        const bool in_n = (i < n);
        const uint32_t ck = in_n ? sm.st.cand[i] : 0u;
        const bool match = in_n && (ck > threshold || (!cut && ck == threshold));
        const uint64_t packed = (static_cast<uint64_t>(ck) << 32) | (0xffffffffu - static_cast<uint32_t>(in_n ? sm.st.cand_index[i] : 0));
        warp_push_u64(match, packed, winners, &cursor, topk, lane);
      }
    } else {
      for (int base_i = 0; base_i < row_cols; base_i += TOPK_THREADS * TOPK_UNROLL) {
#pragma unroll
        for (int u = 0; u < TOPK_UNROLL; ++u) {
          const int g = base_i + u * TOPK_THREADS + t;
          const uint32_t key = (g < row_cols) ? encode_score_key(srow[g]) : 0u;
          const bool match = (key != 0u) && ((key >> 21) == bin) && (key > threshold || (!cut && key == threshold));
          const uint64_t packed = (static_cast<uint64_t>(key) << 32) | (0xffffffffu - static_cast<uint32_t>(g));
          warp_push_u64(match, packed, winners, &cursor, topk, lane);
        }
      }
    }
    if (cut) topk_emit_ties(srow, row_cols, threshold, topk, remaining, winners, warp_sum, ties_seen, t, lane, warp);
  }
  __syncthreads();
  topk_bitonic_sort_and_store(winners, target, topk, kv_indices, base, output_kind, out, out_s0, global_row, t, lane);
}

// Build contiguous-sequence tiles of up to MMA_BM=64 rows on GPU (zero host sync).
template <typename ROW_T>
__global__ void build_seq_tiles_kernel(
    const ROW_T* __restrict__ row_seq, int64_t row_offset, int num_rows,
    int32_t* __restrict__ tiles, int32_t* __restrict__ num_tiles_out) {
  const int tid = threadIdx.x;
  const int s0 = static_cast<int>(row_seq[row_offset]);
  int bad = 0;
  for (int i = tid; i < num_rows; i += 256) {
    if (static_cast<int>(row_seq[row_offset + i]) != s0) {
      bad = 1;
      break;
    }
  }
  if (!__syncthreads_or(bad)) {
    const int n_tiles = (num_rows + MMA_BM - 1) / MMA_BM;
    for (int k = tid; k < n_tiles; k += 256) {
      const int r0 = k * MMA_BM;
      tiles[3 * k + 0] = r0;
      tiles[3 * k + 1] = min(MMA_BM, num_rows - r0);
      tiles[3 * k + 2] = s0;
    }
    if (tid == 0) *num_tiles_out = n_tiles;
    return;
  }

  if (tid != 0) return;
  int n_tiles = 0;
  int i = 0;
  while (i < num_rows) {
    int s = static_cast<int>(row_seq[row_offset + i]);
    int j = i + 1;
    while (j < num_rows && (j - i) < MMA_BM && static_cast<int>(row_seq[row_offset + j]) == s) {
      ++j;
    }
    tiles[3 * n_tiles + 0] = i;
    tiles[3 * n_tiles + 1] = j - i;
    tiles[3 * n_tiles + 2] = s;
    ++n_tiles;
    i = j;
  }
  *num_tiles_out = n_tiles;
}

}  // namespace

// -----------------------------------------------------------------------------
// C++ / PyTorch Entrypoints
// -----------------------------------------------------------------------------

template <typename FN>
inline void dispatch_wb(const torch::Tensor& t, FN&& fn) {
  if (t.dtype() == torch::kFloat32) fn(float{});
  else fn(__nv_bfloat16{});
}

inline void unpack_page_aux(const torch::Tensor& pa, int64_t& page_size, int64_t& aux_s0, int64_t& aux_s1) {
  TORCH_CHECK(pa.dim() == 2 || pa.dim() == 3, "dsa_indexer: page_aux must be 2D or 3D");
  page_size = (pa.dim() == 3) ? pa.size(1) : 1;
  aux_s0 = pa.stride(0);
  aux_s1 = (pa.dim() == 3) ? pa.stride(1) : 0;
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(pa.data_ptr()) & 3) == 0) &&
                  ((aux_s0 & 3) == 0) && ((aux_s1 & 3) == 0),
              "dsa_indexer: page_aux rows must be 4-byte aligned");
}

template <typename FN>
inline void dispatch_row_pos(const torch::Tensor& row_seq, const torch::Tensor& positions, FN&& fn) {
  if (row_seq.dtype() == torch::kInt32) {
    if (positions.dtype() == torch::kInt32) fn(int32_t{}, int32_t{});
    else fn(int32_t{}, int64_t{});
  } else {
    if (positions.dtype() == torch::kInt32) fn(int64_t{}, int32_t{});
    else fn(int64_t{}, int64_t{});
  }
}

torch::Tensor layernorm_bf16(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(-1) == 1);
  TORCH_CHECK(weight.is_cuda() && bias.is_cuda() && weight.is_contiguous() && bias.is_contiguous());
  TORCH_CHECK(weight.dtype() == bias.dtype(), "weight and bias dtypes must match");
  const int64_t T = x.size(0);
  const int D = static_cast<int>(x.size(1));
  auto out = torch::empty_like(x);
  if (T == 0) return out;
  auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
  const bool fast_3072 = D == 3072 && x.stride(0) % 8 == 0 && out.stride(0) % 8 == 0 &&
                         reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                         reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0;
  dispatch_wb(weight, [&](auto wb_dummy) {
    using WB_T = decltype(wb_dummy);
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* wp = reinterpret_cast<const WB_T*>(weight.data_ptr());
    auto* bp = reinterpret_cast<const WB_T*>(bias.data_ptr());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (fast_3072) {
      layernorm_3072_bf16_kernel<WB_T><<<T, 128, 0, stream>>>(xp, x.stride(0), wp, bp, op, out.stride(0), static_cast<float>(eps));
    } else {
      layernorm_bf16_kernel<WB_T><<<T, (D >= 1024) ? 256 : 128, 0, stream>>>(xp, x.stride(0), wp, bp, op, out.stride(0), D, static_cast<float>(eps));
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> fused_q_quant_scale(
    torch::Tensor q, torch::Tensor weights, double weights_scale, double amax_floor) {
  const c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3 && q.stride(-1) == 1 && q.size(2) == IDX_DIM);
  const int64_t T = q.size(0);
  const int H = static_cast<int>(q.size(1));
  TORCH_CHECK(weights.is_cuda() && weights.dim() == 2 && weights.stride(-1) == 1 && weights.size(0) == T && weights.size(1) == H);
  auto q_fp8 = torch::empty({T, H, IDX_DIM}, q.options().dtype(torch::kFloat8_e4m3fn));
  auto w_out = torch::empty({T, H}, q.options().dtype(torch::kFloat32));
  if (T == 0) return {q_fp8, w_out};

  auto stream = c10::cuda::getCurrentCUDAStream(q.device().index());
  const int64_t blocks = (T * H + 3) / 4;
  dispatch_wb(weights, [&](auto w_dummy) {
    using W_T = decltype(w_dummy);
    fused_q_quant_scale_kernel<W_T><<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1),
        reinterpret_cast<const W_T*>(weights.data_ptr()), weights.stride(0),
        reinterpret_cast<uint8_t*>(q_fp8.data_ptr()), q_fp8.stride(0), q_fp8.stride(1),
        w_out.data_ptr<float>(), w_out.stride(0), T, H,
        static_cast<float>(weights_scale), static_cast<float>(amax_floor));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q_fp8, w_out};
}

void fused_k_norm_scatter(
    torch::Tensor k_raw, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor page_aux, torch::Tensor slots, double eps, double amax_floor) {
  const c10::cuda::CUDAGuard guard(k_raw.device());
  TORCH_CHECK(k_raw.is_cuda() && k_raw.dtype() == torch::kBFloat16 && k_raw.dim() == 2 && k_raw.stride(-1) == 1 && k_raw.size(1) == IDX_DIM);
  TORCH_CHECK(page_aux.is_cuda() && page_aux.dtype() == torch::kUInt8 && page_aux.stride(-1) == 1 && page_aux.size(-1) == AUX_ROW_BYTES && (page_aux.dim() == 2 || page_aux.dim() == 3));
  const int64_t T = k_raw.size(0);
  if (T == 0) return;

  int64_t page_size, aux_s0, aux_s1;
  unpack_page_aux(page_aux, page_size, aux_s0, aux_s1);
  auto stream = c10::cuda::getCurrentCUDAStream(k_raw.device().index());
  const int64_t blocks = (T + 3) / 4;
  dispatch_wb(weight, [&](auto wb_dummy) {
    using WB_T = decltype(wb_dummy);
    auto launch = [&](auto slot_dummy) {
      using SLOT_T = decltype(slot_dummy);
      fused_k_norm_scatter_kernel<WB_T, SLOT_T><<<blocks, 128, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(k_raw.data_ptr()), k_raw.stride(0),
          reinterpret_cast<const WB_T*>(weight.data_ptr()), reinterpret_cast<const WB_T*>(bias.data_ptr()),
          page_aux.data_ptr<uint8_t>(), page_size, aux_s0, aux_s1,
          slots.data_ptr<SLOT_T>(), T, static_cast<float>(eps), static_cast<float>(amax_floor));
    };
    if (slots.dtype() == torch::kInt32) launch(int32_t{});
    else launch(int64_t{});
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void score_mqa_warp(
    torch::Tensor q_fp8, torch::Tensor w_scaled, torch::Tensor page_aux,
    torch::Tensor kv_indices, torch::Tensor kv_indptr,
    torch::Tensor row_seq, torch::Tensor positions,
    torch::Tensor scores, int64_t row_offset, int64_t chunk_rows, int64_t max_len,
    bool write_masked_inf = true) {
  TORCH_CHECK(max_len >= 0 && chunk_rows >= 0, "score_mqa_warp: max_len and chunk_rows must be non-negative");
  if (chunk_rows == 0 || max_len == 0) return;
  const c10::cuda::CUDAGuard guard(q_fp8.device());
  int64_t page_size, aux_s0, aux_s1;
  unpack_page_aux(page_aux, page_size, aux_s0, aux_s1);
  auto stream = c10::cuda::getCurrentCUDAStream(q_fp8.device().index());
  dim3 grid(static_cast<unsigned int>(chunk_rows), static_cast<unsigned int>((max_len + 255) / 256));

  const bool use_tc = ((reinterpret_cast<uintptr_t>(q_fp8.data_ptr()) & 3) == 0) &&
                      ((q_fp8.stride(0) & 3) == 0) && ((q_fp8.stride(1) & 3) == 0);
  dispatch_row_pos(row_seq, positions, [&](auto row_dummy, auto pos_dummy) {
    using ROW_T = decltype(row_dummy);
    using POS_T = decltype(pos_dummy);
    auto launch = [&](auto page_tag, auto wi_tag) {
      if (use_tc) {
        auto kernel = dsa_score_verify_tc_kernel<decltype(page_tag)::value, decltype(wi_tag)::value, 1, ROW_T, POS_T>;
        kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()), q_fp8.stride(0), q_fp8.stride(1),
            w_scaled.data_ptr<float>(), w_scaled.stride(0), page_aux.data_ptr<uint8_t>(), page_size, aux_s0, aux_s1,
            kv_indices.data_ptr<int32_t>(), kv_indptr.data_ptr<int32_t>(),
            row_seq.data_ptr<ROW_T>(), positions.data_ptr<POS_T>(),
            scores.data_ptr<float>(), scores.stride(0), row_offset, static_cast<int>(max_len));
      } else {
        auto kernel = dsa_score_warp_kernel<decltype(page_tag)::value, decltype(wi_tag)::value, ROW_T, POS_T>;
        kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()), q_fp8.stride(0), q_fp8.stride(1),
            w_scaled.data_ptr<float>(), w_scaled.stride(0), page_aux.data_ptr<uint8_t>(), page_size, aux_s0, aux_s1,
            kv_indices.data_ptr<int32_t>(), kv_indptr.data_ptr<int32_t>(),
            row_seq.data_ptr<ROW_T>(), positions.data_ptr<POS_T>(),
            scores.data_ptr<float>(), scores.stride(0), row_offset, static_cast<int>(max_len));
      }
    };
    if (page_size == 1) {
      if (write_masked_inf) launch(std::true_type{}, std::true_type{});
      else launch(std::true_type{}, std::false_type{});
    } else {
      if (write_masked_inf) launch(std::false_type{}, std::true_type{});
      else launch(std::false_type{}, std::false_type{});
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void score_mqa_verify(
    torch::Tensor q_fp8, torch::Tensor w_scaled, torch::Tensor page_aux,
    torch::Tensor kv_indices, torch::Tensor kv_indptr,
    torch::Tensor row_seq, torch::Tensor positions,
    torch::Tensor scores, int64_t row_offset, int64_t chunk_rows, int64_t max_len,
    int64_t verify_steps, bool write_masked_inf = true) {
  TORCH_CHECK(max_len >= 0 && chunk_rows >= 0, "score_mqa_verify: max_len and chunk_rows must be non-negative");
  if (chunk_rows == 0 || max_len == 0) return;
  TORCH_CHECK(verify_steps >= 2 && verify_steps <= 8 && (chunk_rows % verify_steps == 0),
              "score_mqa_verify: verify_steps must be in [2, 8] and divide chunk_rows");
  TORCH_CHECK(row_offset % verify_steps == 0,
              "score_mqa_verify: row_offset must be a multiple of verify_steps");
  const auto dev = q_fp8.device();
  TORCH_CHECK(q_fp8.is_cuda() && q_fp8.dim() == 3 && q_fp8.size(1) == IDX_HEADS && q_fp8.size(2) == IDX_DIM &&
                  q_fp8.stride(2) == 1 && (q_fp8.stride(0) % 16 == 0) && (q_fp8.stride(1) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(q_fp8.data_ptr()) % 16 == 0),
              "score_mqa_verify: q_fp8 must be a 16B-aligned [T, 4, 128] CUDA tensor");
  TORCH_CHECK(row_offset >= 0 && chunk_rows > 0 && row_offset <= q_fp8.size(0) - chunk_rows,
              "score_mqa_verify: row range out of bounds");
  TORCH_CHECK(w_scaled.is_cuda() && w_scaled.device() == dev && w_scaled.dtype() == torch::kFloat32 &&
                  w_scaled.dim() == 2 && w_scaled.size(0) >= row_offset + chunk_rows && w_scaled.size(1) == IDX_HEADS &&
                  w_scaled.stride(1) == 1,
              "score_mqa_verify: w_scaled must be [>=T, 4] fp32 CUDA tensor");
  TORCH_CHECK(page_aux.is_cuda() && page_aux.device() == dev && page_aux.dtype() == torch::kUInt8 &&
                  (page_aux.dim() == 2 || page_aux.dim() == 3) &&
                  page_aux.stride(-1) == 1 && page_aux.size(-1) == AUX_ROW_BYTES,
              "score_mqa_verify: page_aux layout mismatch");
  TORCH_CHECK(kv_indices.is_cuda() && kv_indices.device() == dev && kv_indices.dtype() == torch::kInt32 && kv_indices.is_contiguous() &&
                  kv_indptr.is_cuda() && kv_indptr.device() == dev && kv_indptr.dtype() == torch::kInt32 && kv_indptr.is_contiguous() &&
                  row_seq.is_cuda() && row_seq.device() == dev && row_seq.is_contiguous() && row_seq.numel() >= row_offset + chunk_rows &&
                  positions.is_cuda() && positions.device() == dev && positions.is_contiguous() && positions.numel() >= row_offset + chunk_rows,
              "score_mqa_verify: index/row_seq/positions must be contiguous CUDA tensors on q_fp8's device");
  TORCH_CHECK(scores.is_cuda() && scores.device() == dev && scores.dtype() == torch::kFloat32 && scores.dim() == 2 &&
                  scores.stride(1) == 1 && scores.size(0) >= chunk_rows && scores.size(1) >= max_len,
              "score_mqa_verify: scores must be [>=chunk_rows, >=max_len] fp32 CUDA tensor on q_fp8's device");
  const c10::cuda::CUDAGuard guard(dev);
  int64_t page_size, aux_s0, aux_s1;
  unpack_page_aux(page_aux, page_size, aux_s0, aux_s1);
  auto stream = c10::cuda::getCurrentCUDAStream(q_fp8.device().index());
  const int64_t num_seqs = chunk_rows / verify_steps;
  dim3 grid(static_cast<unsigned int>(num_seqs), static_cast<unsigned int>((max_len + 255) / 256));

  dispatch_row_pos(row_seq, positions, [&](auto row_dummy, auto pos_dummy) {
    using ROW_T = decltype(row_dummy);
    using POS_T = decltype(pos_dummy);
    auto dispatch_steps = [&](auto page_tag, auto wi_tag, auto coal_tag) {
      auto launch = [&](auto steps_tag) {
        auto kernel = dsa_score_verify_tc_kernel<decltype(page_tag)::value, decltype(wi_tag)::value,
                                                 decltype(steps_tag)::value, ROW_T, POS_T, decltype(coal_tag)::value>;
        kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()), q_fp8.stride(0), q_fp8.stride(1),
            w_scaled.data_ptr<float>(), w_scaled.stride(0), page_aux.data_ptr<uint8_t>(), page_size, aux_s0, aux_s1,
            kv_indices.data_ptr<int32_t>(), kv_indptr.data_ptr<int32_t>(),
            row_seq.data_ptr<ROW_T>(), positions.data_ptr<POS_T>(),
            scores.data_ptr<float>(), scores.stride(0), row_offset, static_cast<int>(max_len));
      };
      switch (verify_steps) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
      }
    };
    const bool use_coal128 = (page_size == 1) && !write_masked_inf && (num_seqs * max_len >= 65536);
    if (page_size == 1) {
      if (write_masked_inf) dispatch_steps(std::true_type{}, std::true_type{}, std::false_type{});
      else if (use_coal128) dispatch_steps(std::true_type{}, std::false_type{}, std::true_type{});
      else dispatch_steps(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
      if (write_masked_inf) dispatch_steps(std::false_type{}, std::true_type{}, std::false_type{});
      else dispatch_steps(std::false_type{}, std::false_type{}, std::false_type{});
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void score_mqa_mma(
    torch::Tensor q_fp8, torch::Tensor w_scaled, torch::Tensor page_aux,
    torch::Tensor kv_indices, torch::Tensor kv_indptr,
    torch::Tensor row_seq, torch::Tensor positions,
    torch::Tensor scores, torch::Tensor tiles, torch::Tensor num_tiles_buf,
    int64_t row_offset, int64_t chunk_rows, int64_t max_len, bool write_masked_inf) {
  TORCH_CHECK(max_len >= 0 && chunk_rows >= 0, "score_mqa_mma: max_len and chunk_rows must be non-negative");
  if (chunk_rows == 0 || max_len == 0) return;
  const c10::cuda::CUDAGuard guard(q_fp8.device());
  const int dev_idx = q_fp8.device().index();
  int64_t page_size, aux_s0, aux_s1;
  unpack_page_aux(page_aux, page_size, aux_s0, aux_s1);
  auto stream = c10::cuda::getCurrentCUDAStream(dev_idx);
  // Up to chunk_rows tiles if row_seq is non-contiguous across sequences; excess CTAs exit immediately.
  dim3 grid(static_cast<unsigned int>(chunk_rows), static_cast<unsigned int>((max_len + MMA_K_GROUP - 1) / MMA_K_GROUP));
  const size_t smem_bytes =
      IDX_HEADS * MMA_BM * MMA_PITCH + 2 * MMA_BN * MMA_PITCH +
      2 * MMA_BN * sizeof(float) + MMA_BM * IDX_HEADS * sizeof(float) +
      MMA_BM * sizeof(int) + 64 + 2 * MMA_BN * sizeof(void*);

  dispatch_row_pos(row_seq, positions, [&](auto row_dummy, auto pos_dummy) {
    using ROW_T = decltype(row_dummy);
    using POS_T = decltype(pos_dummy);
    build_seq_tiles_kernel<ROW_T><<<1, 256, 0, stream>>>(
        row_seq.data_ptr<ROW_T>(), row_offset, static_cast<int>(chunk_rows),
        tiles.data_ptr<int32_t>(), num_tiles_buf.data_ptr<int32_t>());
    auto launch = [&](auto page_tag, auto wi_tag) {
      auto kernel = dsa_score_mma_kernel<decltype(page_tag)::value, decltype(wi_tag)::value, POS_T>;
      static uint64_t configured_mask = 0;
      const uint64_t dev_bit = (dev_idx >= 0 && dev_idx < 64) ? (1ull << dev_idx) : 0ull;
      if (!dev_bit || (configured_mask & dev_bit) == 0) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        configured_mask |= dev_bit;
      }
      kernel<<<grid, 256, smem_bytes, stream>>>(
          reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()), q_fp8.stride(0), q_fp8.stride(1),
          w_scaled.data_ptr<float>(), w_scaled.stride(0), page_aux.data_ptr<uint8_t>(), page_size, aux_s0, aux_s1,
          kv_indices.data_ptr<int32_t>(), kv_indptr.data_ptr<int32_t>(),
          tiles.data_ptr<int32_t>(), num_tiles_buf.data_ptr<int32_t>(), positions.data_ptr<POS_T>(),
          scores.data_ptr<float>(), scores.stride(0), row_offset, static_cast<int>(max_len));
    };
    auto dispatch_wi = [&](auto page_tag) {
      if (write_masked_inf) launch(page_tag, std::true_type{});
      else launch(page_tag, std::false_type{});
    };
    if (page_size == 1) dispatch_wi(std::true_type{});
    else dispatch_wi(std::false_type{});
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void topk_2048(
    torch::Tensor scores, torch::Tensor kv_indices, torch::Tensor kv_indptr,
    torch::Tensor row_seq, torch::Tensor positions, torch::Tensor out,
    int64_t row_offset, int64_t chunk_rows, int64_t topk, int64_t output_kind) {
  if (chunk_rows == 0) return;
  const c10::cuda::CUDAGuard guard(scores.device());
  TORCH_CHECK(topk > 0 && topk <= MAX_TOPK);
  auto stream = c10::cuda::getCurrentCUDAStream(scores.device().index());
  const int cols = static_cast<int>(scores.size(1));

  dispatch_row_pos(row_seq, positions, [&](auto row_dummy, auto pos_dummy) {
    using ROW_T = decltype(row_dummy);
    using POS_T = decltype(pos_dummy);
    dsa_topk_2048_kernel<ROW_T, POS_T><<<static_cast<unsigned int>(chunk_rows), TOPK_THREADS, 0, stream>>>(
        scores.data_ptr<float>(), scores.stride(0), cols,
        kv_indices.data_ptr<int32_t>(), kv_indptr.data_ptr<int32_t>(),
        row_seq.data_ptr<ROW_T>(), positions.data_ptr<POS_T>(),
        out.data_ptr<int32_t>(), out.stride(0), row_offset, static_cast<int>(topk), static_cast<int>(output_kind));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// -----------------------------------------------------------------------------
// Multi-CTA Split-K TopK for small batch (chunk_rows <= 8, cols >= 8192)
// -----------------------------------------------------------------------------
constexpr int SPLIT_TOPK_MAX_CAND = 4096;

template <typename ROW_T, typename POS_T>
__global__ void __launch_bounds__(256) split_topk_hist_kernel(
    const float* __restrict__ scores, int64_t sc_s0, int cols,
    const int32_t* __restrict__ kv_indptr,
    const ROW_T* __restrict__ row_seq, const POS_T* __restrict__ positions,
    int32_t* __restrict__ ws_hist, int splits, int64_t row_offset, int topk) {
  __shared__ uint32_t hist[TOPK_BINS];
  const int s = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  int64_t base;
  int causal_len, row_cols;
  compute_causal_bounds(kv_indptr, row_seq, positions, row_offset + r, cols, base, causal_len, row_cols);
  if (row_cols <= 0 || causal_len <= topk) return;

  for (int i = t; i < TOPK_BINS; i += 256) hist[i] = 0u;
  __syncthreads();

  const int slice = ((row_cols + splits - 1) / splits + 3) & ~3;
  const int g_start = s * slice, g_end = min(row_cols, g_start + slice);
  const float* srow = scores + static_cast<int64_t>(r) * sc_s0;
  for (int g = g_start + t; g < g_end; g += 256) {
    const uint32_t key = encode_score_key(srow[g]);
    if (key) atomicAdd(hist + (key >> 21), 1u);
  }
  __syncthreads();

  int32_t* dst = ws_hist + (static_cast<int64_t>(r) * splits + s) * TOPK_BINS;
  for (int i = t; i < TOPK_BINS; i += 256) dst[i] = static_cast<int32_t>(hist[i]);
}

template <typename ROW_T, typename POS_T>
__global__ void __launch_bounds__(TOPK_THREADS) split_topk_bin_kernel(
    int cols, const int32_t* __restrict__ kv_indptr,
    const ROW_T* __restrict__ row_seq, const POS_T* __restrict__ positions,
    const int32_t* __restrict__ ws_hist, int32_t* __restrict__ ws_meta,
    int splits, int64_t row_offset, int topk) {
  __shared__ uint32_t warp_sum[TOPK_THREADS / 32];
  __shared__ int s_valid;
  const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  int32_t* meta = ws_meta + r * 8;

  int64_t base;
  int causal_len, row_cols;
  compute_causal_bounds(kv_indptr, row_seq, positions, row_offset + r, cols, base, causal_len, row_cols);
  if (row_cols <= 0 || causal_len <= topk) { if (t == 0) meta[0] = -1; return; }

  uint32_t h[4] = {0u, 0u, 0u, 0u};
  const int32_t* row_hist = ws_hist + static_cast<int64_t>(r) * splits * TOPK_BINS;
  for (int s = 0; s < splits; ++s) {
    const int32_t* sh = row_hist + s * TOPK_BINS + 4 * t;
#pragma unroll
    for (int b = 0; b < 4; ++b) h[b] += static_cast<uint32_t>(sh[b]);
  }
  const uint32_t own = h[0] + h[1] + h[2] + h[3];
  uint32_t suffix = own;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    uint32_t v = __shfl_down_sync(0xffffffffu, suffix, d);
    if (lane + d < 32) suffix += v;
  }
  if (lane == 0) warp_sum[warp] = suffix;
  __syncthreads();
  if (t == 0) {
    uint32_t tot = 0u;
    for (int w = 0; w < TOPK_THREADS / 32; ++w) tot += warp_sum[w];
    s_valid = static_cast<int>(tot);
  }
  __syncthreads();

  const int valid = s_valid;
  if (valid <= 0 || valid <= topk) {
    if (t == 0) {
      meta[0] = valid; meta[1] = 0; meta[2] = 0; meta[3] = 0;
      meta[4] = 0; meta[5] = 0; meta[6] = min(max(valid, 0), topk); meta[7] = 0;
    }
    return;
  }

  uint32_t above = suffix - own;
  for (int w = warp + 1; w < TOPK_THREADS / 32; ++w) above += warp_sum[w];
  if (above < static_cast<uint32_t>(topk) && above + own >= static_cast<uint32_t>(topk)) {
    for (int b = 3; b >= 0; --b) {
      const uint32_t n = h[b];
      if (above + n >= static_cast<uint32_t>(topk)) {
        meta[0] = valid; meta[1] = 4 * t + b; meta[2] = static_cast<int>(above);
        meta[3] = topk - static_cast<int>(above); meta[4] = 0; meta[5] = 0;
        meta[6] = topk; meta[7] = (n <= static_cast<uint32_t>(SPLIT_TOPK_MAX_CAND)) ? 1 : 0;
        break;
      }
      above += n;
    }
  }
}

template <typename ROW_T, typename POS_T>
__global__ void __launch_bounds__(256) split_topk_gather_kernel(
    const float* __restrict__ scores, int64_t sc_s0, int cols,
    const int32_t* __restrict__ kv_indptr,
    const ROW_T* __restrict__ row_seq, const POS_T* __restrict__ positions,
    int32_t* __restrict__ ws_meta, int64_t* __restrict__ ws_win, int64_t* __restrict__ ws_cand,
    int splits, int64_t row_offset, int topk) {
  const int s = blockIdx.x, r = blockIdx.y, t = threadIdx.x, lane = t & 31;
  int32_t* meta = ws_meta + r * 8;
  const int valid = meta[0];
  if (valid <= 0) return;

  int64_t base;
  int causal_len, row_cols;
  compute_causal_bounds(kv_indptr, row_seq, positions, row_offset + r, cols, base, causal_len, row_cols);
  const int slice = ((row_cols + splits - 1) / splits + 3) & ~3;
  const int g_start = s * slice, g_end = min(row_cols, g_start + slice);

  const float* srow = scores + static_cast<int64_t>(r) * sc_s0;
  uint64_t* win_out = reinterpret_cast<uint64_t*>(ws_win + static_cast<int64_t>(r) * MAX_TOPK);
  uint64_t* cand_out = reinterpret_cast<uint64_t*>(ws_cand + static_cast<int64_t>(r) * SPLIT_TOPK_MAX_CAND);
  int32_t* win_cnt_ptr = meta + 4;
  int32_t* cand_cnt_ptr = meta + 5;
  const uint32_t bin = static_cast<uint32_t>(meta[1]);
  const bool staged = (valid > topk) && (meta[7] != 0), take_all = (valid <= topk);

  for (int base_g = g_start; base_g < g_end; base_g += 256) {
    const int g = base_g + t;
    const uint32_t key = (g < g_end) ? encode_score_key(srow[g]) : 0u;
    const uint64_t packed = (static_cast<uint64_t>(key) << 32) | (0xffffffffu - static_cast<uint32_t>(g));
    warp_push_u64((key != 0u) && (take_all || ((key >> 21) > bin)), packed, win_out, win_cnt_ptr, topk, lane);
    warp_push_u64(staged && (key != 0u) && ((key >> 21) == bin), packed, cand_out, cand_cnt_ptr, SPLIT_TOPK_MAX_CAND, lane);
  }
}

template <typename ROW_T, typename POS_T>
__global__ void __launch_bounds__(TOPK_THREADS) split_topk_finish_kernel(
    const float* __restrict__ scores, int64_t sc_s0, int cols,
    const int32_t* __restrict__ kv_indices, const int32_t* __restrict__ kv_indptr,
    const ROW_T* __restrict__ row_seq, const POS_T* __restrict__ positions,
    const int32_t* __restrict__ ws_meta, const int64_t* __restrict__ ws_win, const int64_t* __restrict__ ws_cand,
    int32_t* __restrict__ out, int64_t out_s0, int64_t row_offset, int topk, int output_kind) {
  __shared__ uint32_t hist[256];
  __shared__ uint64_t winners[MAX_TOPK];
  __shared__ int cursor, remaining, threshold_ties, ties_seen;
  __shared__ int warp_sum[TOPK_THREADS / 32];
  __shared__ uint32_t prefix, mask;

  const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int64_t global_row = row_offset + r;
  int64_t base;
  int causal_len, row_cols;
  compute_causal_bounds(kv_indptr, row_seq, positions, global_row, cols, base, causal_len, row_cols);

  const int32_t* meta = ws_meta + r * 8;
  const int valid = meta[0];
  if (valid < 0) {
    const int tgt = (row_cols <= 0) ? 0 : min(causal_len, topk);
    for (int i = t; i < topk; i += TOPK_THREADS) {
      out[global_row * out_s0 + i] = (i < tgt) ? map_topk_val(static_cast<uint32_t>(i), kv_indices, base, output_kind) : -1;
    }
    return;
  }
  if (valid == 0) {
    for (int i = t; i < topk; i += TOPK_THREADS) out[global_row * out_s0 + i] = -1;
    return;
  }

  const int win_cnt = min(meta[4], topk), target = meta[6];
  const uint64_t* win_in = reinterpret_cast<const uint64_t*>(ws_win + static_cast<int64_t>(r) * MAX_TOPK);
  for (int i = t; i < MAX_TOPK; i += TOPK_THREADS) winners[i] = (i < win_cnt) ? win_in[i] : 0ull;
  if (t == 0) {
    cursor = win_cnt; remaining = meta[3]; prefix = static_cast<uint32_t>(meta[1]) << 21;
    mask = 0xffe00000u; ties_seen = 0; threshold_ties = 0;
  }
  __syncthreads();

  if (valid > topk) {
    const uint32_t bin = static_cast<uint32_t>(meta[1]);
    const bool staged = (meta[7] != 0);
    const int n_cand = min(meta[5], SPLIT_TOPK_MAX_CAND);
    const uint64_t* cand_in = reinterpret_cast<const uint64_t*>(ws_cand + static_cast<int64_t>(r) * SPLIT_TOPK_MAX_CAND);
    const float* srow = scores + static_cast<int64_t>(r) * sc_s0;

    if (staged) {
      topk_hist8_radix_pass(hist, prefix, mask, remaining, threshold_ties, n_cand, t, [&](int i) {
        return static_cast<uint32_t>(cand_in[i] >> 32);
      });
    } else {
      topk_hist8_radix_pass(hist, prefix, mask, remaining, threshold_ties, row_cols, t, [&](int g) {
        return encode_score_key(srow[g]);
      });
    }

    const uint32_t threshold = prefix;
    const bool cut = threshold_ties > remaining;
    if (staged) {
      for (int base_i = 0; base_i < n_cand; base_i += TOPK_THREADS) {
        const int i = base_i + t;
        const uint64_t packed = (i < n_cand) ? cand_in[i] : 0ull;
        const uint32_t key = static_cast<uint32_t>(packed >> 32);
        warp_push_u64((i < n_cand) && (key > threshold || (!cut && key == threshold)), packed, winners, &cursor, topk, lane);
      }
    } else {
      for (int base_g = 0; base_g < row_cols; base_g += TOPK_THREADS) {
        const int g = base_g + t;
        const uint32_t key = (g < row_cols) ? encode_score_key(srow[g]) : 0u;
        const bool match = (key != 0u) && ((key >> 21) == bin) && (key > threshold || (!cut && key == threshold));
        warp_push_u64(match, (static_cast<uint64_t>(key) << 32) | (0xffffffffu - static_cast<uint32_t>(g)), winners, &cursor, topk, lane);
      }
    }
    if (cut) topk_emit_ties(srow, row_cols, threshold, topk, remaining, winners, warp_sum, ties_seen, t, lane, warp);
  }
  __syncthreads();
  topk_bitonic_sort_and_store(winners, target, topk, kv_indices, base, output_kind, out, out_s0, global_row, t, lane);
}

void topk_2048_split(
    torch::Tensor scores, torch::Tensor kv_indices, torch::Tensor kv_indptr,
    torch::Tensor row_seq, torch::Tensor positions, torch::Tensor out,
    torch::Tensor ws_hist, torch::Tensor ws_win, torch::Tensor ws_cand, torch::Tensor ws_meta,
    int64_t row_offset, int64_t chunk_rows, int64_t topk, int64_t output_kind) {
  if (chunk_rows == 0) return;
  const c10::cuda::CUDAGuard guard(scores.device());
  TORCH_CHECK(chunk_rows <= 8 && topk > 0 && topk <= MAX_TOPK);
  auto stream = c10::cuda::getCurrentCUDAStream(scores.device().index());
  const int cols = static_cast<int>(scores.size(1));
  const int splits = (chunk_rows <= 2) ? 32 : (chunk_rows <= 4) ? 16 : 8;
  dim3 sgrid(static_cast<unsigned int>(splits), static_cast<unsigned int>(chunk_rows));

  dispatch_row_pos(row_seq, positions, [&](auto row_dummy, auto pos_dummy) {
    using ROW_T = decltype(row_dummy);
    using POS_T = decltype(pos_dummy);
    split_topk_hist_kernel<ROW_T, POS_T><<<sgrid, 256, 0, stream>>>(
        scores.data_ptr<float>(), scores.stride(0), cols,
        kv_indptr.data_ptr<int32_t>(), row_seq.data_ptr<ROW_T>(), positions.data_ptr<POS_T>(),
        ws_hist.data_ptr<int32_t>(), splits, row_offset, static_cast<int>(topk));
    split_topk_bin_kernel<ROW_T, POS_T><<<static_cast<unsigned int>(chunk_rows), TOPK_THREADS, 0, stream>>>(
        cols, kv_indptr.data_ptr<int32_t>(), row_seq.data_ptr<ROW_T>(), positions.data_ptr<POS_T>(),
        ws_hist.data_ptr<int32_t>(), ws_meta.data_ptr<int32_t>(), splits, row_offset, static_cast<int>(topk));
    split_topk_gather_kernel<ROW_T, POS_T><<<sgrid, 256, 0, stream>>>(
        scores.data_ptr<float>(), scores.stride(0), cols,
        kv_indptr.data_ptr<int32_t>(), row_seq.data_ptr<ROW_T>(), positions.data_ptr<POS_T>(),
        ws_meta.data_ptr<int32_t>(), ws_win.data_ptr<int64_t>(), ws_cand.data_ptr<int64_t>(),
        splits, row_offset, static_cast<int>(topk));
    split_topk_finish_kernel<ROW_T, POS_T><<<static_cast<unsigned int>(chunk_rows), TOPK_THREADS, 0, stream>>>(
        scores.data_ptr<float>(), scores.stride(0), cols,
        kv_indices.data_ptr<int32_t>(), kv_indptr.data_ptr<int32_t>(),
        row_seq.data_ptr<ROW_T>(), positions.data_ptr<POS_T>(),
        ws_meta.data_ptr<int32_t>(), ws_win.data_ptr<int64_t>(), ws_cand.data_ptr<int64_t>(),
        out.data_ptr<int32_t>(), out.stride(0), row_offset, static_cast<int>(topk), static_cast<int>(output_kind));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("layernorm_bf16", &layernorm_bf16);
  m.def("fused_q_quant_scale", &fused_q_quant_scale);
  m.def("fused_k_norm_scatter", &fused_k_norm_scatter);
  m.def("score_mqa_warp", &score_mqa_warp,
        py::arg("q_fp8"), py::arg("w_scaled"), py::arg("page_aux"),
        py::arg("kv_indices"), py::arg("kv_indptr"), py::arg("row_seq"), py::arg("positions"),
        py::arg("scores"), py::arg("row_offset"), py::arg("chunk_rows"), py::arg("max_len"),
        py::arg("write_masked_inf") = true);
  m.def("score_mqa_verify", &score_mqa_verify,
        py::arg("q_fp8"), py::arg("w_scaled"), py::arg("page_aux"),
        py::arg("kv_indices"), py::arg("kv_indptr"), py::arg("row_seq"), py::arg("positions"),
        py::arg("scores"), py::arg("row_offset"), py::arg("chunk_rows"), py::arg("max_len"),
        py::arg("verify_steps"), py::arg("write_masked_inf") = true);
  m.def("score_mqa_mma", &score_mqa_mma);
  m.def("topk_2048", &topk_2048);
  m.def("topk_2048_split", &topk_2048_split);
}
