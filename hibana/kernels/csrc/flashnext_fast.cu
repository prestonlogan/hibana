#include <cstring>
// Fast SM120/121 CUDA kernels for Flash-Next small BF16 projections (router, in_ba),
// single-launch budgeted MoE routing (route_budget), and PDL inject_combine_norm.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Float8_e4m3fn.h>

#include <cstdint>
#include <cstdlib>

namespace {

__device__ __forceinline__ void mma_bf16_16x8x16(
    float d[4], const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// High-occupancy 128-bit vectorized Split-K BF16 small-N GEMM: X [M, K] x W [N, K]^T -> Out [M, N] BF16.
// Grid = (N / 16, SK), 4 warps (128 threads) per block -> 32 blocks for N=256 (SK=2) and 16 blocks for N=64 (SK=4).
// Each thread uses 128-bit uint4 streaming loads (__ldcs) covering 2 K-steps (k..k+31) per load.
template <int NT, int SK>
__global__ void __launch_bounds__(128) bf16_small_gemm_splitk_kernel(
    float* __restrict__ partial,      // [SK, M, N] when SK > 1
    __nv_bfloat16* __restrict__ out,  // [M, N] when SK == 1
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int M, int N, int K) {
  const int n0 = blockIdx.x * 16;
  const int sk = blockIdx.y;
  const int warp = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int k_per_sk = K / SK;
  const int k_begin = sk * k_per_sk;
  const int k_end = k_begin + k_per_sk;

  // Each warp processes 32 K-cols per iteration (2 x m16n8k16); 4 warps stride by 128 K-cols.
  // Lane (g, t) loads uint4 at offset 8*t? Wait: for m16n8k16, lane t needs cols (2t, 2t+1) and (2t+8, 2t+9).
  // With two consecutive K-steps [0..15] and [16..31], warp reads 16 rows x 32 bf16 = 1 KB via uint4 (8 bf16/lane).
  // Wait: simpler & zero shuffle: load 2 x uint2 (64-bit) or uint4 into 2xK=16 by loading (2t..2t+1, 2t+8..2t+9)?
  // Actually uint4 loads 8 contiguous bf16 = 4 uint32 = 4 t-values; keeping 2-step pipelined __ldcs uint32 gives
  // exact MMA layout with 2x unroll and 4-warp / Split-K occupancy!
  const uint32_t* wr0 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(n0 + g) * K);
  const uint32_t* wr1 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(n0 + g + 8) * K);

  const int k_start = k_begin + warp * 16;
  uint32_t a0_cur = __ldcs(wr0 + (k_start >> 1) + t);
  uint32_t a1_cur = __ldcs(wr1 + (k_start >> 1) + t);
  uint32_t a2_cur = __ldcs(wr0 + (k_start >> 1) + 4 + t);
  uint32_t a3_cur = __ldcs(wr1 + (k_start >> 1) + 4 + t);

  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  const uint32_t* xr[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m = nt * 8 + g;
    xr[nt] = (m < M) ? reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(m) * K) : nullptr;
  }

  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f;
  }

  for (int k = k_start; k < k_end; k += 64) {
    const int kh = k >> 1;
    uint32_t a0_nxt = 0u, a1_nxt = 0u, a2_nxt = 0u, a3_nxt = 0u;
    if (k + 64 < k_end) {
      const int kn = (k + 64) >> 1;
      a0_nxt = __ldcs(wr0 + kn + t);
      a1_nxt = __ldcs(wr1 + kn + t);
      a2_nxt = __ldcs(wr0 + kn + 4 + t);
      a3_nxt = __ldcs(wr1 + kn + 4 + t);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      uint32_t b0 = 0u, b1 = 0u;
      if (xr[nt] != nullptr) {
        b0 = xr[nt][kh + t];
        b1 = xr[nt][kh + 4 + t];
      }
      mma_bf16_16x8x16(acc[nt], a0_cur, a1_cur, a2_cur, a3_cur, b0, b1);
    }
    a0_cur = a0_nxt; a1_cur = a1_nxt; a2_cur = a2_nxt; a3_cur = a3_nxt;
  }

  __shared__ float smem[4][16][16];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m0 = nt * 8 + (t << 1);
    smem[warp][g][m0] = acc[nt][0];
    smem[warp][g][m0 + 1] = acc[nt][1];
    smem[warp][g + 8][m0] = acc[nt][2];
    smem[warp][g + 8][m0 + 1] = acc[nt][3];
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  for (int idx = threadIdx.x; idx < M * 16; idx += 128) {
    const int c = idx & 15;
    const int r = idx >> 4;
    const float sum = (smem[0][c][r] + smem[1][c][r]) + (smem[2][c][r] + smem[3][c][r]);
    if constexpr (SK == 1) {
      out[static_cast<size_t>(r) * N + n0 + c] = __float2bfloat16_rn(sum);
    } else {
      partial[(static_cast<size_t>(sk) * M + r) * N + n0 + c] = sum;
    }
  }
}

// 1-warp-per-block (32 threads, zero SMEM, zero __syncthreads) bit-exact BF16 small GEMM:
// Splits each original SK block's 4 warps into 4 independent blocks (64 blocks for in_ba N=32 vs 16;
// 256 blocks for router N=256 vs 64), reduced in the exact ((w0+w1)+(w2+w3)) tree for 0-ULP parity!
template <int NT, int SK>
__global__ void __launch_bounds__(32) bf16_small_gemm_1w_kernel(
    float* __restrict__ partial,  // [SK * 4, M, N]
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int M, int N, int K) {
  const int n0 = blockIdx.x * 16;
  const int wy = blockIdx.y;      // 0 .. SK*4 - 1
  const int sk = wy >> 2;         // 0 .. SK - 1
  const int warp = wy & 3;        // 0 .. 3
  const int lane = threadIdx.x;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int k_per_sk = K / SK;
  const int k_begin = sk * k_per_sk;
  const int k_end = k_begin + k_per_sk;

  const uint32_t* wr0 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(n0 + g) * K);
  const uint32_t* wr1 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(n0 + g + 8) * K);

  const int k_start = k_begin + warp * 16;
  uint32_t a0_cur = __ldcs(wr0 + (k_start >> 1) + t);
  uint32_t a1_cur = __ldcs(wr1 + (k_start >> 1) + t);
  uint32_t a2_cur = __ldcs(wr0 + (k_start >> 1) + 4 + t);
  uint32_t a3_cur = __ldcs(wr1 + (k_start >> 1) + 4 + t);

  asm volatile("griddepcontrol.wait;\n" ::: "memory");

  const uint32_t* xr[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m = nt * 8 + g;
    xr[nt] = (m < M) ? reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(m) * K) : nullptr;
  }

  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f;
  }

  for (int k = k_start; k < k_end; k += 64) {
    const int kh = k >> 1;
    uint32_t a0_nxt = 0u, a1_nxt = 0u, a2_nxt = 0u, a3_nxt = 0u;
    if (k + 64 < k_end) {
      const int kn = (k + 64) >> 1;
      a0_nxt = __ldcs(wr0 + kn + t);
      a1_nxt = __ldcs(wr1 + kn + t);
      a2_nxt = __ldcs(wr0 + kn + 4 + t);
      a3_nxt = __ldcs(wr1 + kn + 4 + t);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      uint32_t b0 = 0u, b1 = 0u;
      if (xr[nt] != nullptr) {
        b0 = xr[nt][kh + t];
        b1 = xr[nt][kh + 4 + t];
      }
      mma_bf16_16x8x16(acc[nt], a0_cur, a1_cur, a2_cur, a3_cur, b0, b1);
    }
    a0_cur = a0_nxt; a1_cur = a1_nxt; a2_cur = a2_nxt; a3_cur = a3_nxt;
  }

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const size_t pbase = static_cast<size_t>(wy) * M * N;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m0 = nt * 8 + (t << 1);
    if (m0 < M) {
      partial[pbase + static_cast<size_t>(m0) * N + n0 + g] = acc[nt][0];
      partial[pbase + static_cast<size_t>(m0) * N + n0 + g + 8] = acc[nt][2];
    }
    if (m0 + 1 < M) {
      partial[pbase + static_cast<size_t>(m0 + 1) * N + n0 + g] = acc[nt][1];
      partial[pbase + static_cast<size_t>(m0 + 1) * N + n0 + g + 8] = acc[nt][3];
    }
  }
}

// The same GEMM with all IT k-steps of a warp's weights loaded before the dependency wait (HIBANA_SMALL_GEMM_PF=1):
// the weight stream (router 1 MB, in_ba 256 KB) is in flight under the producer's tail instead of one step at a
// time after it. The MMAs and partial sums are the same, in the same order, so the output is bitwise the 1w kernel's.
template <int NT, int SK, int IT>
__global__ void __launch_bounds__(32) bf16_small_gemm_1w_pf_kernel(
    float* __restrict__ partial, const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int M, int N, int K) {
  const int n0 = blockIdx.x * 16;
  const int wy = blockIdx.y;
  const int sk = wy >> 2;
  const int warp = wy & 3;
  const int lane = threadIdx.x;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int k_start = sk * (K / SK) + warp * 16;
  const uint32_t* wr0 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(n0 + g) * K);
  const uint32_t* wr1 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(n0 + g + 8) * K);
  uint32_t a[IT][4];
#pragma unroll
  for (int i = 0; i < IT; ++i) {
    const int kh = (k_start + 64 * i) >> 1;
    a[i][0] = __ldcs(wr0 + kh + t);
    a[i][1] = __ldcs(wr1 + kh + t);
    a[i][2] = __ldcs(wr0 + kh + 4 + t);
    a[i][3] = __ldcs(wr1 + kh + 4 + t);
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const uint32_t* xr[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m = nt * 8 + g;
    xr[nt] = (m < M) ? reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(m) * K) : nullptr;
  }
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < IT; ++i) {
    const int kh = (k_start + 64 * i) >> 1;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      uint32_t b0 = 0u, b1 = 0u;
      if (xr[nt] != nullptr) {  // L2-coherent loads: the producer wrote x after this block launched (PDL)
        b0 = __ldcg(xr[nt] + kh + t);
        b1 = __ldcg(xr[nt] + kh + 4 + t);
      }
      mma_bf16_16x8x16(acc[nt], a[i][0], a[i][1], a[i][2], a[i][3], b0, b1);
    }
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const size_t pbase = static_cast<size_t>(wy) * M * N;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int m0 = nt * 8 + (t << 1);
    if (m0 < M) {
      partial[pbase + static_cast<size_t>(m0) * N + n0 + g] = acc[nt][0];
      partial[pbase + static_cast<size_t>(m0) * N + n0 + g + 8] = acc[nt][2];
    }
    if (m0 + 1 < M) {
      partial[pbase + static_cast<size_t>(m0 + 1) * N + n0 + g] = acc[nt][1];
      partial[pbase + static_cast<size_t>(m0 + 1) * N + n0 + g + 8] = acc[nt][3];
    }
  }
}

template <int SK>
__global__ void __launch_bounds__(256) bf16_splitk_reduce_1w_kernel(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ out,
    int total) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx < total) {
    float s = 0.0f;
#pragma unroll
    for (int sk = 0; sk < SK; ++sk) {
      const float w0 = partial[static_cast<size_t>(sk * 4 + 0) * total + idx];
      const float w1 = partial[static_cast<size_t>(sk * 4 + 1) * total + idx];
      const float w2 = partial[static_cast<size_t>(sk * 4 + 2) * total + idx];
      const float w3 = partial[static_cast<size_t>(sk * 4 + 3) * total + idx];
      s += (w0 + w1) + (w2 + w3);
    }
    out[idx] = __float2bfloat16_rn(s);
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

template <int SK>
__global__ void __launch_bounds__(256) bf16_splitk_reduce_kernel(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ out,
    int total) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < SK; ++k) s += partial[static_cast<size_t>(k) * total + idx];
  out[idx] = __float2bfloat16_rn(s);
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// Single-block parallel-warp CUDA route_budget for R <= 16, E = 256, K <= 8, C = 20.
// Launches R warps (1 warp per row, 8 experts per lane -> ZERO __syncthreads() in the 20-pass ranking loop!).
constexpr int kRouteC = 20;

// FROM_PARTIAL: read the router GEMM's 16 [R, 256] fp32 partials (bf16_small_gemm_1w_kernel<*, 4>) and sum them in
// bf16_splitk_reduce_1w_kernel<4>'s exact order, rounded to bf16: the logits the reduce would write, one launch fewer.
// COMPACT: stage 3 ranks each candidate against the list of positive-score experts (<= R*K) instead of all 256; only
// positive keys can outrank a positive key, ties still to the lower index, so the rank and the set are the same.
template <bool FROM_PARTIAL, bool COMPACT>
__global__ void __launch_bounds__(512) route_budget_256_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ partial,
    const int32_t* __restrict__ slots,
    int32_t* __restrict__ ids_out,
    float* __restrict__ w_out,
    int R, int K, int keep, int budget, int per_request, int min_cap,
    int steps, bool has_slots, bool repeat) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ int32_t s_cand[16][kRouteC];
  __shared__ float s_prob[16][kRouteC];
  __shared__ float s_score[256];
  __shared__ uint32_t s_core[8];
  __shared__ uint32_t s_sel[8];

  if (tid < 256) s_score[tid] = 0.0f;
  if (tid < 8) {
    s_core[tid] = 0u;
    s_sel[tid] = 0u;
  }
  __syncthreads();

  // Stage 1 + 2: warp r owns row r (all R rows run IN PARALLEL!). Each lane holds 8 experts: lane + 32*j.
  if (warp < R) {
    const int r = warp;
    const bool real = !has_slots || (slots[r / steps] != 0);
    float vals[8];
    int32_t keys[8];
    float mx = -1e38f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = j * 32 + lane;
      float v;
      if constexpr (FROM_PARTIAL) {
        const size_t T = static_cast<size_t>(R) * 256;
        const size_t pi = static_cast<size_t>(r) * 256 + e;
        float s = 0.0f;
#pragma unroll
        for (int sk = 0; sk < 4; ++sk) {
          const float w0 = partial[(sk * 4 + 0) * T + pi];
          const float w1 = partial[(sk * 4 + 1) * T + pi];
          const float w2 = partial[(sk * 4 + 2) * T + pi];
          const float w3 = partial[(sk * 4 + 3) * T + pi];
          s += (w0 + w1) + (w2 + w3);
        }
        v = __bfloat162float(__float2bfloat16_rn(s));
      } else {
        v = __bfloat162float(logits[r * 256 + e]);
      }
      vals[j] = v;
      mx = fmaxf(mx, v);
      uint32_t fbits = __float_as_uint(v);
      int32_t hi = static_cast<int32_t>(fbits) >> 16;
      if (hi == -32768) hi = 0;
      keys[j] = ((hi ^ ((hi >> 15) & 0x7FFF)) << 16) + (255 - e);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

    float ev[8];
    float sm = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      ev[j] = __expf(vals[j] - mx);
      sm += ev[j];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
    const float inv_sum = 1.0f / sm;

    for (int c = 0; c < kRouteC; ++c) {
      int32_t best = keys[0];
#pragma unroll
      for (int j = 1; j < 8; ++j) best = max(best, keys[j]);
      best = __reduce_max_sync(0xffffffffu, best);  // one redux.sync for the five dependent shuffles (integer max: exact)
      const int e = 255 - (best & 0xFFFF);
      const int ej = e >> 5;
      if ((e & 31) == lane) {
        float prob = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (j == ej) {
            prob = ev[j] * inv_sum;
            keys[j] = -2147483648;
          }
        }
        s_cand[r][c] = e;
        s_prob[r][c] = prob;
        if (real && c < keep) atomicOr(&s_core[ej], 1u << lane);
        if (real && c < K) atomicAdd(&s_score[e], prob);
      }
    }
  }
  __syncthreads();

  // Stage 3: select budget set across 256 experts (threads 0..255).
  float my_key = -1.0f;
  bool incore = false;
  int need = 0;
  if (tid < 256) {
    int cap = budget;
    if (per_request > 0) {
      int reqs = R / steps;
      if (has_slots) {
        reqs = 0;
        for (int q = 0; q < R / steps; ++q) {
          if (slots[q] != 0) ++reqs;
        }
      }
      cap = min(budget, max(min_cap, per_request * reqs));
    }
    incore = ((s_core[tid >> 5] >> (tid & 31)) & 1u) != 0;
    int core_cnt = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) core_cnt += __popc(s_core[w]);
    need = cap - core_cnt;
    my_key = (incore || s_score[tid] <= 0.0f) ? -1.0f : s_score[tid];
  }
  __syncthreads();  // every s_score read is done before it is overwritten / the list is built
  if constexpr (COMPACT) {
    __shared__ float s_lkey[256];
    __shared__ int s_lidx[256];
    __shared__ int s_wcnt[8];
    uint32_t pmask = 0u;
    if (tid < 256) {
      pmask = __ballot_sync(0xffffffffu, my_key > 0.0f);
      if (lane == 0) s_wcnt[warp] = __popc(pmask);
    }
    __syncthreads();
    int n = 0, off = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int c = s_wcnt[w];
      if (w < warp) off += c;
      n += c;
    }
    if (tid < 256 && my_key > 0.0f) {
      const int at = off + __popc(pmask & ((1u << lane) - 1u));
      s_lkey[at] = my_key;
      s_lidx[at] = tid;
    }
    __syncthreads();
    if (tid < 256) {
      int rank = 0;
      if (my_key > 0.0f) {
        for (int j = 0; j < n; ++j) {
          const float kj = s_lkey[j];
          if (kj > my_key || (kj == my_key && s_lidx[j] < tid)) ++rank;
        }
      }
      const bool sel = incore || (my_key > 0.0f && rank < need);
      const uint32_t mask = __ballot_sync(0xffffffffu, sel);
      if (lane == 0) s_sel[warp] = mask;
    }
  } else {
    if (tid < 256) s_score[tid] = my_key;
    __syncthreads();
    if (tid < 256) {
      int rank = 0;
      if (my_key > 0.0f) {
        for (int j = 0; j < 256; ++j) {
          const float kj = s_score[j];
          if (kj > my_key || (kj == my_key && j < tid)) ++rank;
        }
      }
      const bool sel = incore || (my_key > 0.0f && rank < need);
      const uint32_t mask = __ballot_sync(0xffffffffu, sel);
      if (lane == 0) s_sel[warp] = mask;
    }
  }
  __syncthreads();

  // Stage 4: threads 0..R-1 pick their row's top K candidates in s_sel.
  if (tid < R) {
    const int r = tid;
    const bool real = !has_slots || (slots[r / steps] != 0);
    int out_ids[8];
    float out_w[8];
    int got = 0;
    float wsum = 0.0f;
    if (real) {
      for (int c = 0; c < kRouteC && got < K; ++c) {
        const int e = s_cand[r][c];
        if ((s_sel[e >> 5] >> (e & 31)) & 1u) {
          out_ids[got] = e;
          out_w[got] = s_prob[r][c];
          wsum += s_prob[r][c];
          ++got;
        }
      }
    }
    const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
    for (int j = 0; j < K; ++j) {
      if (j < got) {
        ids_out[r * K + j] = out_ids[j];
        w_out[r * K + j] = out_w[j] * inv_w;
      } else {
        ids_out[r * K + j] = 256;
        w_out[r * K + j] = 0.0f;
      }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// Fast PDL CUDA inject_combine_norm: grid = (T, hc), 256 threads per block, H = 2048.
__global__ void __launch_bounds__(256) inject_norm_cuda_kernel(
    const __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ wi,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y_out,
    __nv_bfloat16* __restrict__ norm_out,
    float* __restrict__ amax_out,
    int H, int hc, int K, float eps, bool do_gemv) {
  const int t = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Overlap inj GEMV (x_in @ wi^T) and constant weight prefetch with producer tail before waiting for block_out/hyper/inj_logits!
  __shared__ float sw[8];
  __shared__ float s_inj;
  __shared__ float s_inv;
  const size_t wbase = static_cast<size_t>(s) * H;
  uint2 wv_pre[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = (i * 256 + tid) * 4;
    wv_pre[i] = *reinterpret_cast<const uint2*>(weight + wbase + col);
  }
  float inj;
  if (do_gemv) {
    float dot = 0.0f;
    const __nv_bfloat16* xp = x_in + static_cast<size_t>(t) * K;
    const __nv_bfloat16* wp = wi + static_cast<size_t>(s) * K;
    for (int k = tid * 4; k < K; k += 1024) {
      const uint2 xv = *reinterpret_cast<const uint2*>(xp + k);
      const uint2 wv = *reinterpret_cast<const uint2*>(wp + k);
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
      dot += __low2float(x2[0]) * __low2float(w2[0]) + __high2float(x2[0]) * __high2float(w2[0]);
      dot += __low2float(x2[1]) * __low2float(w2[1]) + __high2float(x2[1]) * __high2float(w2[1]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) sw[warp] = dot;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? sw[lane] : 0.0f;
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      if (lane == 0) s_inj = __bfloat162float(__float2bfloat16_rn(v));
    }
    __syncthreads();
    inj = s_inj;
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  } else {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    inj = __bfloat162float(inj_logits[t * hc + s]);
  }

  const float g = 2.0f / (1.0f + expf(-inj));
  const size_t base = static_cast<size_t>(t) * hc * H + static_cast<size_t>(s) * H;
  const size_t bbase = static_cast<size_t>(t) * H;

  // H = 2048 -> 8 elements (two uint2 = 4 bf16x2) per thread, held in registers!
  float vals[8];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = (i * 256 + tid) * 4;
    const uint2 rv = *reinterpret_cast<const uint2*>(hyper + base + col);
    const uint2 bv = *reinterpret_cast<const uint2*>(block_out + bbase + col);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    __nv_bfloat162 y2[2];
    const float f0 = __low2float(r2[0]) + __low2float(b2[0]) * g;
    const float f1 = __high2float(r2[0]) + __high2float(b2[0]) * g;
    const float f2 = __low2float(r2[1]) + __low2float(b2[1]) * g;
    const float f3 = __high2float(r2[1]) + __high2float(b2[1]) * g;
    y2[0] = __floats2bfloat162_rn(f0, f1);
    y2[1] = __floats2bfloat162_rn(f2, f3);
    *reinterpret_cast<uint2*>(y_out + base + col) = *reinterpret_cast<const uint2*>(y2);
    const float x0 = __low2float(y2[0]);
    const float x1 = __high2float(y2[0]);
    const float x2 = __low2float(y2[1]);
    const float x3 = __high2float(y2[1]);
    vals[i * 4 + 0] = x0; vals[i * 4 + 1] = x1; vals[i * 4 + 2] = x2; vals[i * 4 + 3] = x3;
    sum_sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  if (lane == 0) sw[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? sw[lane] : 0.0f;
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (lane == 0) s_inv = rsqrtf(v * (1.0f / static_cast<float>(H)) + eps);
  }
  __syncthreads();
  const float inv_rms = s_inv;

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = (i * 256 + tid) * 4;
    const uint2 wv = wv_pre[i];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    __nv_bfloat162 n2[2];
    n2[0] = __floats2bfloat162_rn(vals[i * 4 + 0] * inv_rms * (1.0f + __low2float(w2[0])),
                                  vals[i * 4 + 1] * inv_rms * (1.0f + __high2float(w2[0])));
    n2[1] = __floats2bfloat162_rn(vals[i * 4 + 2] * inv_rms * (1.0f + __low2float(w2[1])),
                                  vals[i * 4 + 3] * inv_rms * (1.0f + __high2float(w2[1])));
    *reinterpret_cast<uint2*>(norm_out + base + col) = *reinterpret_cast<const uint2*>(n2);
    if (amax_out != nullptr) {
      amax = fmaxf(amax, fabsf(__low2float(n2[0])));
      amax = fmaxf(amax, fabsf(__high2float(n2[0])));
      amax = fmaxf(amax, fabsf(__low2float(n2[1])));
      amax = fmaxf(amax, fabsf(__high2float(n2[1])));
    }
  }

  if (amax_out != nullptr) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) sw[warp] = amax;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? sw[lane] : 0.0f;
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
      if (lane == 0) amax_out[t * hc + s] = v;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// Fused PDL CUDA moe_combine_pairs for H=2048, topk<=8, M<=32 (accepts fp32 or bf16 gate_w and y).
__global__ void __launch_bounds__(256) moe_combine_pairs_2048_kernel(
    const float* __restrict__ y_fp32,
    const __nv_bfloat16* __restrict__ y_bf16,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ gate_w_fp32,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    __nv_bfloat16* __restrict__ out,
    int e_lo, int e_n, int topk, bool is_bf16, bool gate_fp32) {
  // Overlap gate dot (x @ gate_w) and all expert pair sums (already ready from w3_moe) under shared_down's tail!
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base = tid * 8;
  __shared__ float s_partial[8];
  __shared__ float s_gate;
  __shared__ float s_w[8];

  if (tid < topk) {
    const int e = ids[t * topk + tid];
    s_w[tid] = (e >= e_lo && e < e_lo + e_n) ? weights[t * topk + tid] : 0.0f;
  }

  const uint4 xv = *reinterpret_cast<const uint4*>(x + t * 2048 + base);
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
  float dot = 0.0f;
  if (gate_fp32) {
    const float4 g0 = *reinterpret_cast<const float4*>(gate_w_fp32 + base);
    const float4 g1 = *reinterpret_cast<const float4*>(gate_w_fp32 + base + 4);
    const float2 fx0 = __bfloat1622float2(x2[0]);
    const float2 fx1 = __bfloat1622float2(x2[1]);
    const float2 fx2 = __bfloat1622float2(x2[2]);
    const float2 fx3 = __bfloat1622float2(x2[3]);
    dot = fx0.x * g0.x + fx0.y * g0.y + fx1.x * g0.z + fx1.y * g0.w
        + fx2.x * g1.x + fx2.y * g1.y + fx3.x * g1.z + fx3.y * g1.w;
  } else {
    const uint4 gv = *reinterpret_cast<const uint4*>(gate_w_bf16 + base);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fx = __bfloat1622float2(x2[i]);
      const float2 fg = __bfloat1622float2(g2[i]);
      dot += fx.x * fg.x + fx.y * fg.y;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
  if (lane == 0) s_partial[warp] = dot;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += s_partial[w];
    s_gate = 1.0f / (1.0f + expf(-s));
  }
  __syncthreads();
  const float g_val = s_gate;

  // Wait for w3_moe fc2 (pairs) before reading y_fp32/y_bf16; gate dot (x @ gate_w) & ids/weights overlapped fc2's tail!
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < topk; ++k) {
    const float wk = s_w[k];
    if (wk == 0.0f) continue;
    const size_t row_off = static_cast<size_t>(t * topk + k) * 2048 + base;
    if (is_bf16) {
      const uint4 yv = *reinterpret_cast<const uint4*>(y_bf16 + row_off);
      const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fy = __bfloat1622float2(y2[i]);
        acc[2 * i] += fy.x * wk;
        acc[2 * i + 1] += fy.y * wk;
      }
    } else {
      const float4 y0 = *reinterpret_cast<const float4*>(y_fp32 + row_off);
      const float4 y1 = *reinterpret_cast<const float4*>(y_fp32 + row_off + 4);
      acc[0] += y0.x * wk; acc[1] += y0.y * wk; acc[2] += y0.z * wk; acc[3] += y0.w * wk;
      acc[4] += y1.x * wk; acc[5] += y1.y * wk; acc[6] += y1.z * wk; acc[7] += y1.w * wk;
    }
  }
  const uint4 sv = *reinterpret_cast<const uint4*>(shared + t * 2048 + base);
  const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
  uint4 ov;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fs = __bfloat1622float2(s2[i]);
    const float r0 = __bfloat162float(__float2bfloat16_rn(acc[2 * i]));
    const float r1 = __bfloat162float(__float2bfloat16_rn(acc[2 * i + 1]));
    o2[i] = __float22bfloat162_rn(make_float2(r0 + g_val * fs.x, r1 + g_val * fs.y));
  }
  *reinterpret_cast<uint4*>(out + t * 2048 + base) = ov;
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// Fast PDL CUDA silu_mul for [M, 2*I] BF16 -> [M, I] BF16 (I divisible by 8).
__global__ void __launch_bounds__(256) silu_mul_cuda_kernel(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int I) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int t = blockIdx.y;
  const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (col >= I) return;
  const uint4 gv = *reinterpret_cast<const uint4*>(gu + static_cast<size_t>(t) * (2 * I) + col);
  const uint4 uv = *reinterpret_cast<const uint4*>(gu + static_cast<size_t>(t) * (2 * I) + I + col);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
  uint4 ov;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fg = __bfloat1622float2(g2[i]);
    const float2 fu = __bfloat1622float2(u2[i]);
    const float a0 = (fg.x / (1.0f + expf(-fg.x))) * fu.x;
    const float a1 = (fg.y / (1.0f + expf(-fg.y))) * fu.y;
    o2[i] = __float22bfloat162_rn(make_float2(a0, a1));
  }
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * I + col) = ov;
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

static char g_pdl_tag = 0;  // the call site of the launch in flight (HIBANA_FF_PDL_OFF diagnostics)

template <typename Fn, typename... Args>
void launch_pdl(Fn kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  // diagnostic HIBANA_FF_PDL_OFF: '1' plain stream order for all of this file's launches, else the tagged sites named
  // (g small GEMM, r split-K reduce, b route_budget, i inject_norm, c moe_combine_pairs, s silu_mul)
  const char* off = std::getenv("HIBANA_FF_PDL_OFF");
  const bool plain = off && (off[0] == '1' || (g_pdl_tag && std::strchr(off, g_pdl_tag)));
  cfg.numAttrs = plain ? 0 : 1;
  cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <typename Fn, typename... Args>
void launch_pdl_t(char tag, Fn kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  g_pdl_tag = tag;
  launch_pdl(kernel, grid, block, stream, args...);
  g_pdl_tag = 0;
}

}  // namespace

torch::Tensor bf16_small_gemm(torch::Tensor x, torch::Tensor w) {
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(w.size(0));
  TORCH_CHECK(M >= 1 && M <= 16 && N % 16 == 0 && K % 256 == 0 && x.is_contiguous() && w.is_contiguous(),
              "bf16_small_gemm: shape/contiguity");
  auto out = torch::empty({M, N}, x.options());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  const int total = M * N;
  const int rblocks = (total + 255) / 256;
  const char* pf_env = std::getenv("HIBANA_SMALL_GEMM_PF");  // read per call; graphs capture it once
  // '1' both shapes, 'r' the router (N > 64) only, 'b' in_ba (N <= 64) only
  const bool pf = pf_env && (pf_env[0] == '1' || (pf_env[0] == 'r' && N > 64) || (pf_env[0] == 'b' && N <= 64));
  if (N <= 64 && K >= 1024) {
    auto partial = torch::empty({32, M, N}, x.options().dtype(torch::kFloat32));
    auto* pp = partial.data_ptr<float>();
    if (pf && K == 2048) {
      if (M <= 8) launch_pdl_t('g', bf16_small_gemm_1w_pf_kernel<1, 8, 4>, dim3(N / 16, 32), dim3(32), stream, pp, xp, wp, M, N, K);
      else launch_pdl_t('g', bf16_small_gemm_1w_pf_kernel<2, 8, 4>, dim3(N / 16, 32), dim3(32), stream, pp, xp, wp, M, N, K);
    } else if (M <= 8) launch_pdl_t('g', bf16_small_gemm_1w_kernel<1, 8>, dim3(N / 16, 32), dim3(32), stream, pp, xp, wp, M, N, K);
    else launch_pdl_t('g', bf16_small_gemm_1w_kernel<2, 8>, dim3(N / 16, 32), dim3(32), stream, pp, xp, wp, M, N, K);
    launch_pdl_t('r', bf16_splitk_reduce_1w_kernel<8>, dim3(rblocks), dim3(256), stream, pp, op, total);
  } else if (N <= 256 && K >= 1024) {
    auto partial = torch::empty({16, M, N}, x.options().dtype(torch::kFloat32));
    auto* pp = partial.data_ptr<float>();
    if (pf && K == 2048) {
      if (M <= 8) launch_pdl_t('g', bf16_small_gemm_1w_pf_kernel<1, 4, 8>, dim3(N / 16, 16), dim3(32), stream, pp, xp, wp, M, N, K);
      else launch_pdl_t('g', bf16_small_gemm_1w_pf_kernel<2, 4, 8>, dim3(N / 16, 16), dim3(32), stream, pp, xp, wp, M, N, K);
    } else if (M <= 8) launch_pdl_t('g', bf16_small_gemm_1w_kernel<1, 4>, dim3(N / 16, 16), dim3(32), stream, pp, xp, wp, M, N, K);
    else launch_pdl_t('g', bf16_small_gemm_1w_kernel<2, 4>, dim3(N / 16, 16), dim3(32), stream, pp, xp, wp, M, N, K);
    launch_pdl_t('r', bf16_splitk_reduce_1w_kernel<4>, dim3(rblocks), dim3(256), stream, pp, op, total);
  } else {
    if (M <= 8) launch_pdl(bf16_small_gemm_splitk_kernel<1, 1>, dim3(N / 16, 1), dim3(128), stream, nullptr, op, xp, wp, M, N, K);
    else launch_pdl(bf16_small_gemm_splitk_kernel<2, 1>, dim3(N / 16, 1), dim3(128), stream, nullptr, op, xp, wp, M, N, K);
  }
  return out;
}

std::vector<torch::Tensor> route_budget_256(
    torch::Tensor logits, int64_t k, int64_t keep, int64_t budget,
    c10::optional<torch::Tensor> slots, int64_t steps, bool repeat,
    int64_t per_request, int64_t min_cap) {
  const int R = static_cast<int>(logits.size(0));
  TORCH_CHECK(R >= 1 && R <= 16 && logits.size(1) == 256 && logits.is_contiguous() && k <= 8 && !repeat,
              "route_budget_256: constraints");
  auto ids = torch::empty({R, k}, logits.options().dtype(torch::kInt32));
  auto w = torch::empty({R, k}, logits.options().dtype(torch::kFloat32));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int nthreads = (R > 8) ? 512 : 256;
  const char* c_env = std::getenv("HIBANA_ROUTE_COMPACT");  // read per call; graphs capture it once
  auto kern = (c_env && c_env[0] == '1') ? route_budget_256_kernel<false, true> : route_budget_256_kernel<false, false>;
  launch_pdl_t('b', kern, dim3(1), dim3(nthreads), stream,
             reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()), static_cast<const float*>(nullptr),
             slots ? slots->data_ptr<int32_t>() : nullptr,
             ids.data_ptr<int32_t>(), w.data_ptr<float>(),
             R, static_cast<int>(k), static_cast<int>(keep), static_cast<int>(budget),
             static_cast<int>(per_request), static_cast<int>(min_cap),
             static_cast<int>(steps), slots.has_value(), repeat);
  return {ids, w};
}

// Router GEMM (x [R, 2048] @ w[256, 2048]^T, the 1w kernel's 16 partials) + route_budget reading the partials: the
// same ids and weights as bf16_small_gemm + route_budget_256, without the split-K reduce launch. HIBANA_SMALL_GEMM_PF
// picks the prefetching GEMM as bf16_small_gemm does.
std::vector<torch::Tensor> router_route_256(
    torch::Tensor x, torch::Tensor wt, int64_t k, int64_t keep, int64_t budget,
    c10::optional<torch::Tensor> slots, int64_t steps, int64_t per_request, int64_t min_cap) {
  const int R = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(wt.size(0));
  TORCH_CHECK(R >= 1 && R <= 16 && N == 256 && K == 2048 && wt.size(1) == K && x.is_contiguous() && wt.is_contiguous()
              && x.scalar_type() == torch::kBFloat16 && wt.scalar_type() == torch::kBFloat16 && k <= 8,
              "router_route_256: constraints");
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto partial = torch::empty({16, R, N}, x.options().dtype(torch::kFloat32));
  auto* pp = partial.data_ptr<float>();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __nv_bfloat16*>(wt.data_ptr());
  const char* pf_env = std::getenv("HIBANA_SMALL_GEMM_PF");
  const bool pf = pf_env && pf_env[0] == '1';
  if (pf) {
    if (R <= 8) launch_pdl_t('g', bf16_small_gemm_1w_pf_kernel<1, 4, 8>, dim3(N / 16, 16), dim3(32), stream, pp, xp, wp, R, N, K);
    else launch_pdl_t('g', bf16_small_gemm_1w_pf_kernel<2, 4, 8>, dim3(N / 16, 16), dim3(32), stream, pp, xp, wp, R, N, K);
  } else if (R <= 8) launch_pdl_t('g', bf16_small_gemm_1w_kernel<1, 4>, dim3(N / 16, 16), dim3(32), stream, pp, xp, wp, R, N, K);
  else launch_pdl_t('g', bf16_small_gemm_1w_kernel<2, 4>, dim3(N / 16, 16), dim3(32), stream, pp, xp, wp, R, N, K);
  auto ids = torch::empty({R, k}, x.options().dtype(torch::kInt32));
  auto w = torch::empty({R, k}, x.options().dtype(torch::kFloat32));
  const int nthreads = (R > 8) ? 512 : 256;
  launch_pdl_t('b', route_budget_256_kernel<true, true>, dim3(1), dim3(nthreads), stream,
             static_cast<const __nv_bfloat16*>(nullptr), static_cast<const float*>(pp),
             slots ? slots->data_ptr<int32_t>() : nullptr,
             ids.data_ptr<int32_t>(), w.data_ptr<float>(),
             R, static_cast<int>(k), static_cast<int>(keep), static_cast<int>(budget),
             static_cast<int>(per_request), static_cast<int>(min_cap),
             static_cast<int>(steps), slots.has_value(), false);
  return {ids, w};
}

std::vector<torch::Tensor> inject_combine_norm_cuda(
    torch::Tensor hyper, torch::Tensor block_out,
    c10::optional<torch::Tensor> inj_logits,
    c10::optional<torch::Tensor> x_in, c10::optional<torch::Tensor> wi,
    torch::Tensor weight, int64_t hc, int64_t hidden, double eps, bool need_amax) {
  const int T = static_cast<int>(hyper.size(0));
  TORCH_CHECK(hidden == 2048 && hyper.is_contiguous() && block_out.is_contiguous() && weight.is_contiguous(),
              "inject_combine_norm_cuda: H=2048 contiguous BF16");
  auto y = torch::empty_like(hyper);
  auto normed = torch::empty_like(hyper);
  auto amax = need_amax ? torch::empty({T * hc}, hyper.options().dtype(torch::kFloat32))
                        : torch::empty({0}, hyper.options().dtype(torch::kFloat32));
  const bool do_gemv = x_in.has_value() && wi.has_value();
  const int K = do_gemv ? static_cast<int>(x_in->size(1)) : 0;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  launch_pdl_t('i', inject_norm_cuda_kernel, dim3(T, static_cast<unsigned>(hc)), dim3(256), stream,
             reinterpret_cast<const __nv_bfloat16*>(hyper.data_ptr()),
             reinterpret_cast<const __nv_bfloat16*>(block_out.data_ptr()),
             inj_logits ? reinterpret_cast<const __nv_bfloat16*>(inj_logits->data_ptr()) : nullptr,
             do_gemv ? reinterpret_cast<const __nv_bfloat16*>(x_in->data_ptr()) : nullptr,
             do_gemv ? reinterpret_cast<const __nv_bfloat16*>(wi->data_ptr()) : nullptr,
             reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
             reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
             reinterpret_cast<__nv_bfloat16*>(normed.data_ptr()),
             need_amax ? amax.data_ptr<float>() : nullptr,
             static_cast<int>(hidden), static_cast<int>(hc), K, static_cast<float>(eps), do_gemv);
  return {y, normed, amax};
}

torch::Tensor moe_combine_pairs_2048(
    torch::Tensor y, torch::Tensor ids, torch::Tensor weights,
    torch::Tensor shared, torch::Tensor x, torch::Tensor gate_w,
    int64_t e_lo, int64_t e_n) {
  const int M = static_cast<int>(ids.size(0));
  const int topk = static_cast<int>(ids.size(1));
  const bool is_bf16 = (y.scalar_type() == torch::kBFloat16);
  const bool gate_fp32 = (gate_w.scalar_type() == torch::kFloat32);
  auto out = torch::empty({M, 2048}, shared.options().dtype(torch::kBFloat16));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  launch_pdl_t('c', moe_combine_pairs_2048_kernel, dim3(M), dim3(256), stream,
             is_bf16 ? nullptr : y.data_ptr<float>(),
             is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()) : nullptr,
             ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
             reinterpret_cast<const __nv_bfloat16*>(shared.data_ptr()),
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
             gate_fp32 ? gate_w.data_ptr<float>() : nullptr,
             gate_fp32 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(gate_w.data_ptr()),
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
             static_cast<int>(e_lo), static_cast<int>(e_n), topk, is_bf16, gate_fp32);
  return out;
}

torch::Tensor silu_mul_cuda(torch::Tensor gu) {
  const int M = static_cast<int>(gu.size(0));
  const int I = static_cast<int>(gu.size(1)) / 2;
  auto out = torch::empty({M, I}, gu.options().dtype(torch::kBFloat16));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int gx = (I / 8 + 255) / 256;
  launch_pdl_t('s', silu_mul_cuda_kernel, dim3(gx, M), dim3(256), stream,
             reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), I);
  return out;
}

// Fused 1-launch GPU 3-gram PLE hash + resident table gather directly into side.ple_rows[:B*(k+1)].
// Replaces 10 eager PyTorch ops per round with 1 launch (<5 us, 100% bit-exact with Python floor remainder).
__global__ void __launch_bounds__(128) ple_verify_gather_kernel(
    const int64_t* __restrict__ hp,        // [B, 3]: h0, h1, pending
    const int64_t* __restrict__ drafts,    // [B, k] (int64)
    const int64_t* __restrict__ mult,      // [3]
    const int64_t* __restrict__ sizes,     // [heads]
    const int64_t* __restrict__ offsets,   // [heads]
    const uint8_t* __restrict__ table,     // [n_rows, row_bytes]
    uint8_t* __restrict__ out,             // [B * (k + 1), heads, row_bytes]
    int B, int k, int heads, int hpn, int64_t eos, int64_t base, int row_bytes) {
  const int row = blockIdx.x;  // 0 .. B*(k+1)-1
  const int h = blockIdx.y;    // 0 .. heads-1
  const int s_len = k + 1;
  const int b = row / s_len;
  const int j = row % s_len;

  auto tok_at = [&](int idx) -> int64_t {
    return (idx < 3) ? hp[b * 3 + idx] : drafts[b * k + (idx - 3)];
  };
  const int64_t cur = tok_at(j + 2);
  const int64_t b1 = tok_at(j + 1);
  int64_t b2 = tok_at(j);
  if (b1 == eos || b2 == eos) b2 = eos;

  uint64_t umix = (static_cast<uint64_t>(cur) * static_cast<uint64_t>(mult[0]))
                ^ (static_cast<uint64_t>(b1) * static_cast<uint64_t>(mult[1]));
  if (h >= hpn) umix ^= (static_cast<uint64_t>(b2) * static_cast<uint64_t>(mult[2]));
  const int64_t mix = static_cast<int64_t>(umix);
  const int64_t mod = sizes[h];
  int64_t rem = mix % mod;
  if (rem < 0) rem += mod;
  const int64_t tidx = rem + offsets[h] - base;

  const uint8_t* src = table + static_cast<size_t>(tidx) * row_bytes;
  uint8_t* dst = out + (static_cast<size_t>(row) * heads + h) * row_bytes;
  const int vec = row_bytes >> 4;
  const uint4* src4 = reinterpret_cast<const uint4*>(src);
  uint4* dst4 = reinterpret_cast<uint4*>(dst);
  for (int i = threadIdx.x; i < vec; i += blockDim.x) dst4[i] = src4[i];
  for (int i = (vec << 4) + threadIdx.x; i < row_bytes; i += blockDim.x) dst[i] = src[i];
}

void ple_verify_gather(
    torch::Tensor hp, torch::Tensor drafts,
    torch::Tensor mult, torch::Tensor sizes, torch::Tensor offsets,
    torch::Tensor table, torch::Tensor out,
    int64_t hpn, int64_t eos, int64_t base) {
  const int B = static_cast<int>(drafts.size(0));
  const int k = static_cast<int>(drafts.size(1));
  const int heads = static_cast<int>(sizes.size(0));
  const int row_bytes = static_cast<int>(table.size(1));
  auto d64 = (drafts.scalar_type() == torch::kInt64) ? drafts.contiguous() : drafts.to(torch::kInt64).contiguous();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  ple_verify_gather_kernel<<<dim3(B * (k + 1), heads), dim3(128), 0, stream>>>(
      hp.data_ptr<int64_t>(), d64.data_ptr<int64_t>(),
      mult.data_ptr<int64_t>(), sizes.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
      table.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(),
      B, k, heads, static_cast<int>(hpn), eos, base, row_bytes);
}

__global__ void __launch_bounds__(128) ple_verify_gather_1seq_kernel(
    int64_t h0, int64_t h1, int64_t pending,
    const int64_t* __restrict__ drafts,    // [1, k]
    const int64_t* __restrict__ mult,      // [3]
    const int64_t* __restrict__ sizes,     // [heads]
    const int64_t* __restrict__ offsets,   // [heads]
    const uint8_t* __restrict__ table,     // [rows_in_shard, row_bytes]
    uint8_t* __restrict__ out,             // [k + 1, heads, row_bytes]
    int k, int heads, int hpn, int64_t eos, int64_t base, int row_bytes) {
  const int j = blockIdx.x;
  const int h = blockIdx.y;
  auto tok_at = [&](int idx) -> int64_t {
    if (idx == 0) return h0;
    if (idx == 1) return h1;
    if (idx == 2) return pending;
    return drafts[idx - 3];
  };
  const int64_t cur = tok_at(j + 2);
  const int64_t b1 = tok_at(j + 1);
  int64_t b2 = tok_at(j);
  if (b1 == eos || b2 == eos) b2 = eos;

  uint64_t umix = (static_cast<uint64_t>(cur) * static_cast<uint64_t>(mult[0]))
                ^ (static_cast<uint64_t>(b1) * static_cast<uint64_t>(mult[1]));
  if (h >= hpn) umix ^= (static_cast<uint64_t>(b2) * static_cast<uint64_t>(mult[2]));
  const int64_t mix = static_cast<int64_t>(umix);
  const int64_t mod = sizes[h];
  int64_t rem = mix % mod;
  if (rem < 0) rem += mod;
  const int64_t tidx = rem + offsets[h] - base;

  const uint4* src = reinterpret_cast<const uint4*>(table + tidx * static_cast<size_t>(row_bytes));
  uint4* dst = reinterpret_cast<uint4*>(out + (static_cast<size_t>(j) * heads + h) * row_bytes);
  const int n16 = row_bytes >> 4;
  for (int i = threadIdx.x; i < n16; i += 128) {
    dst[i] = src[i];
  }
}

void ple_verify_gather_1seq(
    int64_t h0, int64_t h1, int64_t pending,
    torch::Tensor drafts,
    torch::Tensor mult, torch::Tensor sizes, torch::Tensor offsets,
    torch::Tensor table, torch::Tensor out,
    int64_t hpn, int64_t eos, int64_t base) {
  const int k = static_cast<int>(drafts.size(1));
  const int heads = static_cast<int>(sizes.size(0));
  const int row_bytes = static_cast<int>(table.size(1));
  TORCH_CHECK(drafts.size(0) == 1 && drafts.is_contiguous() && drafts.scalar_type() == torch::kInt64 && (row_bytes & 15) == 0,
              "ple_verify_gather_1seq: constraints");
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  ple_verify_gather_1seq_kernel<<<dim3(k + 1, heads), dim3(128), 0, stream>>>(
      h0, h1, pending, drafts.data_ptr<int64_t>(),
      mult.data_ptr<int64_t>(), sizes.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
      table.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(),
      k, heads, static_cast<int>(hpn), eos, base, row_bytes);
}


__global__ void __launch_bounds__(128) ple_verify_gather_tree_1seq_kernel(
    int64_t h0, int64_t h1, int64_t pending,
    const int64_t* __restrict__ drafts,    // [k]
    const int64_t* __restrict__ alts,      // [leaves1 + leaves2]
    const int64_t* __restrict__ mult,      // [3]
    const int64_t* __restrict__ sizes,     // [heads]
    const int64_t* __restrict__ offsets,   // [heads]
    const uint8_t* __restrict__ table,     // [rows_in_shard, row_bytes]
    uint8_t* __restrict__ out,             // [k + 1 + leaves1 + leaves2, heads, row_bytes]
    int k, int leaves1, int leaves2, int heads, int hpn, int64_t eos, int64_t base, int row_bytes) {
  const int j = blockIdx.x;
  const int h = blockIdx.y;
  const int s = k + 1;
  auto tok_at = [&](int idx) -> int64_t {
    if (idx == 0) return h0;
    if (idx == 1) return h1;
    if (idx == 2) return pending;
    return drafts[idx - 3];
  };
  int64_t cur, b1, b2;
  if (j < s) {
    cur = tok_at(j + 2);
    b1 = tok_at(j + 1);
    b2 = tok_at(j);
  } else if (j < s + leaves1) {
    cur = alts[j - s];
    b1 = pending;
    b2 = h1;
  } else {
    cur = alts[j - s];
    b1 = drafts[0];
    b2 = pending;
  }
  if (b1 == eos || b2 == eos) b2 = eos;

  uint64_t umix = (static_cast<uint64_t>(cur) * static_cast<uint64_t>(mult[0]))
                ^ (static_cast<uint64_t>(b1) * static_cast<uint64_t>(mult[1]));
  if (h >= hpn) umix ^= (static_cast<uint64_t>(b2) * static_cast<uint64_t>(mult[2]));
  const int64_t mix = static_cast<int64_t>(umix);
  const int64_t mod = sizes[h];
  int64_t rem = mix % mod;
  if (rem < 0) rem += mod;
  const int64_t tidx = rem + offsets[h] - base;

  const uint4* src = reinterpret_cast<const uint4*>(table + tidx * static_cast<size_t>(row_bytes));
  uint4* dst = reinterpret_cast<uint4*>(out + (static_cast<size_t>(j) * heads + h) * row_bytes);
  const int n16 = row_bytes >> 4;
  for (int i = threadIdx.x; i < n16; i += 128) {
    dst[i] = src[i];
  }
}

void ple_verify_gather_tree_1seq(
    int64_t h0, int64_t h1, int64_t pending,
    torch::Tensor drafts, torch::Tensor alts,
    torch::Tensor mult, torch::Tensor sizes, torch::Tensor offsets,
    torch::Tensor table, torch::Tensor out,
    int64_t hpn, int64_t eos, int64_t base, int64_t leaves1, int64_t leaves2) {
  const int k = static_cast<int>(drafts.size(1));
  const int heads = static_cast<int>(sizes.size(0));
  const int row_bytes = static_cast<int>(table.size(1));
  TORCH_CHECK(drafts.size(0) == 1 && drafts.is_contiguous() && drafts.scalar_type() == torch::kInt64,
              "ple_verify_gather_tree_1seq: drafts constraints");
  TORCH_CHECK(alts.size(0) == 1 && alts.is_contiguous() && alts.scalar_type() == torch::kInt64
              && alts.size(1) == leaves1 + leaves2 && (row_bytes & 15) == 0,
              "ple_verify_gather_tree_1seq: alternatives constraints");
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  ple_verify_gather_tree_1seq_kernel<<<dim3(k + 1 + leaves1 + leaves2, heads), dim3(128), 0, stream>>>(
      h0, h1, pending, drafts.data_ptr<int64_t>(), alts.data_ptr<int64_t>(),
      mult.data_ptr<int64_t>(), sizes.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(),
      table.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(),
      k, static_cast<int>(leaves1), static_cast<int>(leaves2), heads, static_cast<int>(hpn), eos, base, row_bytes);
}

__global__ void __launch_bounds__(256) qsa_static_rows_1seq_kernel(
    const int32_t* __restrict__ pages,
    int32_t* __restrict__ members_out,  // [n, ratio]
    int32_t* __restrict__ writes_out,   // [n]
    int first, int n, int ratio) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = n * ratio;
  if (idx < total) {
    const int row = idx / ratio;
    const int c = idx % ratio;
    const int pos = first + row;
    const int m = pos - (ratio - 1 - c);
    members_out[idx] = pages[m > 0 ? m : 0];
  }
  if (idx < n) {
    const int pos = first + idx;
    writes_out[idx] = ((pos % ratio) == (ratio - 1)) ? pages[pos] : 0;
  }
}

void qsa_static_rows_1seq(
    torch::Tensor pages, int64_t first, int64_t n, int64_t ratio,
    torch::Tensor members_out, torch::Tensor writes_out) {
  TORCH_CHECK(pages.is_cuda() && pages.is_contiguous() && pages.scalar_type() == torch::kInt32,
              "qsa_static_rows_1seq: pages must be contiguous CUDA int32");
  TORCH_CHECK(members_out.is_cuda() && members_out.is_contiguous() && members_out.scalar_type() == torch::kInt32,
              "qsa_static_rows_1seq: members_out");
  TORCH_CHECK(writes_out.is_cuda() && writes_out.is_contiguous() && writes_out.scalar_type() == torch::kInt32,
              "qsa_static_rows_1seq: writes_out");
  const int total = static_cast<int>(n * ratio);
  const int blocks = (total + 255) / 256;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  qsa_static_rows_1seq_kernel<<<dim3(blocks > 0 ? blocks : 1), dim3(256), 0, stream>>>(
      pages.data_ptr<int32_t>(), members_out.data_ptr<int32_t>(), writes_out.data_ptr<int32_t>(),
      static_cast<int>(first), static_cast<int>(n), static_cast<int>(ratio));
}

__global__ void __launch_bounds__(32) fill_verify_1seq_kernel(
    const int64_t* __restrict__ drafts,    // [1, k]
    const int32_t* __restrict__ new_pages, // [s_len]
    int64_t pending_tok, int64_t pos0, int64_t rope_delta, int32_t slot, int s_len,
    int64_t* __restrict__ out_tokens,
    int64_t* __restrict__ out_pos,
    int64_t* __restrict__ out_rope,
    int32_t* __restrict__ out_pages,
    int32_t* __restrict__ out_slots) {
  const int j = threadIdx.x;
  if (j < s_len) {
    out_tokens[j] = (j == 0) ? pending_tok : drafts[j - 1];
    const int64_t p = pos0 + j;
    out_pos[j] = p;
    if (out_rope != nullptr) out_rope[j] = p + rope_delta;
    out_pages[j] = new_pages[j];
  }
  if (j == 0) out_slots[0] = slot;
}

void fill_verify_1seq(
    torch::Tensor drafts, torch::Tensor new_pages,
    int64_t pending_tok, int64_t pos0, int64_t rope_delta, int64_t slot, int64_t s_len,
    torch::Tensor out_tokens, torch::Tensor out_pos,
    c10::optional<torch::Tensor> out_rope, torch::Tensor out_pages, torch::Tensor out_slots) {
  TORCH_CHECK(s_len >= 1 && s_len <= 32 && drafts.is_contiguous() && drafts.scalar_type() == torch::kInt64
              && new_pages.is_contiguous() && new_pages.scalar_type() == torch::kInt32,
              "fill_verify_1seq: constraints");
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  fill_verify_1seq_kernel<<<dim3(1), dim3(32), 0, stream>>>(
      drafts.data_ptr<int64_t>(), new_pages.data_ptr<int32_t>(),
      pending_tok, pos0, rope_delta, static_cast<int32_t>(slot), static_cast<int>(s_len),
      out_tokens.data_ptr<int64_t>(), out_pos.data_ptr<int64_t>(),
      out_rope ? out_rope->data_ptr<int64_t>() : nullptr,
      out_pages.data_ptr<int32_t>(), out_slots.data_ptr<int32_t>());
}

// HIBANA_KV_WRITE_FUSED: a verify's K and V rows into an FP8 E4M3 page pool (page_size 1) in one launch, in place of
// `pool[pages, 0] = x.to(float8_e4m3fn)` twice (convert, copy, index_put each). The conversion is c10's
// Float8_e4m3fn(float(bf16)) with every NaN written as 0x7F: byte for byte torch's cast over all 65536 BF16 inputs.
__global__ void __launch_bounds__(128) fp8_kv_write_kernel(
    const __nv_bfloat16* __restrict__ k, int64_t k_row, const __nv_bfloat16* __restrict__ v, int64_t v_row,
    const int32_t* __restrict__ pages32, const int64_t* __restrict__ pages64, int row_elems,
    uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, int64_t page_bytes) {
  const int t = blockIdx.x;
  const int64_t page = pages32 ? static_cast<int64_t>(pages32[t]) : pages64[t];
  const bool isv = blockIdx.y == 1;
  const __nv_bfloat16* src = isv ? v + t * v_row : k + t * k_row;
  uint8_t* dst = (isv ? vc : kc) + page * page_bytes;
  for (int e = 8 * threadIdx.x; e < row_elems; e += 8 * blockDim.x) {
    const uint4 raw = *reinterpret_cast<const uint4*>(src + e);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(&raw);
    uint8_t out[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float f = __bfloat162float(x[i]);
      out[i] = f != f ? uint8_t{0x7F} : c10::Float8_e4m3fn(f).x;  // torch's cast writes every NaN as 0x7F
    }
    *reinterpret_cast<uint2*>(dst + e) = *reinterpret_cast<const uint2*>(out);
  }
}

void fp8_kv_write(torch::Tensor k, torch::Tensor v, torch::Tensor pages, torch::Tensor kc, torch::Tensor vc) {
  // k, v [T, H, D] BF16 with heads and dims contiguous (any token stride); pages [T] int32/int64; kc, vc [P, 1, H, D] FP8
  const int64_t t = k.size(0);
  const int row = static_cast<int>(k.size(1) * k.size(2));
  TORCH_CHECK(k.scalar_type() == torch::kBFloat16 && v.scalar_type() == torch::kBFloat16 && k.dim() == 3 && v.dim() == 3 &&
              v.size(0) == t && v.size(1) * v.size(2) == row && k.stride(2) == 1 && k.stride(1) == k.size(2) &&
              v.stride(2) == 1 && v.stride(1) == v.size(2) && row % 8 == 0 && k.stride(0) % 8 == 0 && v.stride(0) % 8 == 0 &&
              (reinterpret_cast<uintptr_t>(k.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(v.data_ptr()) & 15) == 0,
              "fp8_kv_write: BF16 [T, H, D] rows, 16-byte aligned");
  TORCH_CHECK(kc.scalar_type() == at::kFloat8_e4m3fn && vc.scalar_type() == at::kFloat8_e4m3fn && kc.is_contiguous() &&
              vc.is_contiguous() && kc.numel() / kc.size(0) == row && vc.numel() / vc.size(0) == row && pages.numel() == t &&
              pages.is_contiguous() && (pages.scalar_type() == torch::kInt || pages.scalar_type() == torch::kLong),
              "fp8_kv_write: FP8 [P, 1, H, D] pools, int pages");
  if (t == 0) return;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const bool p32 = pages.scalar_type() == torch::kInt;
  fp8_kv_write_kernel<<<dim3(static_cast<unsigned>(t), 2), dim3(128), 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), k.stride(0), reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
      v.stride(0), p32 ? pages.data_ptr<int32_t>() : nullptr, p32 ? nullptr : pages.data_ptr<int64_t>(), row,
      reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), static_cast<int64_t>(row));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// One sequence's parallel-draft inputs and FlashInfer plan in one launch (HIBANA_DRAFT_FAST): the block tokens
// [pending, mask...], positions pos0.., the noise rows base+window.., the history rows (the window of the newest `end`
// tokens, ring-indexed) then the noise rows as paged-KV indices, indptr [0, L], kv lens [L], qo [0, s], last page len 1,
// and the int workspace of the real FlashInfer plan for length L (a table row the planner wrote at capture).
__global__ void __launch_bounds__(256) draft_fill_1seq_kernel(
    int64_t* __restrict__ tokens, int64_t* __restrict__ positions, int64_t* __restrict__ pages,
    int32_t* __restrict__ indices, int32_t* __restrict__ kv, int32_t* __restrict__ qo, int32_t* __restrict__ last,
    int32_t* __restrict__ kv_lens, int32_t* __restrict__ intws, const int32_t* __restrict__ table_row, int words,
    int64_t last_tok, int64_t mask_tok, int64_t pos0, int64_t base, int64_t end, int64_t window, int s) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int64_t h = end < window ? end : window;
  const int64_t L = h + s;
  if (idx < s) {
    tokens[idx] = idx == 0 ? last_tok : mask_tok;
    positions[idx] = pos0 + idx;
    pages[idx] = base + window + idx;
  }
  if (idx < L) {
    const int64_t v = idx < h ? ((end - h + idx) % window) + base : base + window + (idx - h);
    indices[idx] = static_cast<int32_t>(v);
  }
  if (idx < words) intws[idx] = table_row[idx];
  if (idx == 0) {
    kv[0] = 0; kv[1] = static_cast<int32_t>(L);
    qo[0] = 0; qo[1] = s;
    last[0] = 1;
    kv_lens[0] = static_cast<int32_t>(L);
  }
}

void draft_fill_1seq(torch::Tensor tokens, torch::Tensor positions, torch::Tensor pages, torch::Tensor indices,
                     torch::Tensor kv, torch::Tensor qo, torch::Tensor last, torch::Tensor kv_lens, torch::Tensor intws,
                     torch::Tensor table, int64_t row, int64_t last_tok, int64_t mask_tok, int64_t pos0, int64_t base,
                     int64_t end, int64_t window, int64_t s) {
  TORCH_CHECK(table.is_cuda() && table.is_contiguous() && table.scalar_type() == torch::kInt32 && table.dim() == 2,
              "draft_fill_1seq: table");
  TORCH_CHECK(intws.is_cuda() && intws.numel() >= table.size(1) * 4, "draft_fill_1seq: int workspace");
  TORCH_CHECK(row >= 0 && row < table.size(0), "draft_fill_1seq: row");
  const int words = static_cast<int>(table.size(1));
  const int64_t h = end < window ? end : window;
  const int64_t L = h + s;
  TORCH_CHECK(indices.numel() >= L, "draft_fill_1seq: indices");
  int64_t n = L > words ? L : words;
  if (n < s) n = s;
  const int blocks = static_cast<int>((n + 255) / 256);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  draft_fill_1seq_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(
      tokens.data_ptr<int64_t>(), positions.data_ptr<int64_t>(), pages.data_ptr<int64_t>(),
      indices.data_ptr<int32_t>(), kv.data_ptr<int32_t>(), qo.data_ptr<int32_t>(), last.data_ptr<int32_t>(),
      kv_lens.data_ptr<int32_t>(), reinterpret_cast<int32_t*>(intws.data_ptr()),
      table.data_ptr<int32_t>() + row * words, words, last_tok, mask_tok, pos0, base, end, window, static_cast<int>(s));
}

// One warp per candidate row of a FP8 shortlist head: exact FP32 dot products without materializing [M, R, K].
__global__ void __launch_bounds__(128) fp8_shortlist_rescore_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    const int64_t* __restrict__ cand,
    int M, int R, int K) {
  const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int m = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (r >= R) return;
  const int64_t row = cand[static_cast<size_t>(m) * R + r];
  const uint8_t* wr = w + static_cast<size_t>(row) * K;
  const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
  float acc = 0.0f;
  for (int k = lane * 16; k < K; k += 512) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
    const uint4 xv0 = *reinterpret_cast<const uint4*>(xr + k);
    const uint4 xv1 = *reinterpret_cast<const uint4*>(xr + k + 8);
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
    const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float wf = __half2float(__half(__nv_cvt_fp8_to_halfraw(wb[i], __NV_E4M3)));
      acc += wf * __bfloat162float(xh[i]);
    }
    xh = reinterpret_cast<const __nv_bfloat16*>(&xv1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float wf = __half2float(__half(__nv_cvt_fp8_to_halfraw(wb[i + 8], __NV_E4M3)));
      acc += wf * __bfloat162float(xh[i]);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
  if (lane == 0) out[static_cast<size_t>(m) * R + r] = acc;
}

torch::Tensor fp8_shortlist_rescore(torch::Tensor x, torch::Tensor w_fp8, torch::Tensor cand) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2, "x must be contiguous BF16 [M, K]");
  TORCH_CHECK(w_fp8.is_cuda() && w_fp8.dtype() == at::kFloat8_e4m3fn && w_fp8.is_contiguous() && w_fp8.dim() == 2, "w must be contiguous FP8 [V, K]");
  TORCH_CHECK(cand.is_cuda() && cand.dtype() == at::kLong && cand.is_contiguous() && cand.dim() == 2, "cand must be contiguous int64 [M, R]");
  const int M = x.size(0), K = x.size(1), R = cand.size(1);
  TORCH_CHECK(K % 16 == 0 && w_fp8.size(1) == K && cand.size(0) == M, "shape mismatch");
  auto out = torch::empty({M, R}, x.options().dtype(at::kFloat));
  fp8_shortlist_rescore_kernel<<<dim3((R + 3) / 4, M), dim3(128), 0, c10::cuda::getCurrentCUDAStream()>>>(
      out.data_ptr<float>(), static_cast<const uint8_t*>(w_fp8.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), cand.data_ptr<int64_t>(), M, R, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// BF16 silu(gate) * up with the same rounding as the eager elementwise kernels, eight output values per thread.
__global__ void __launch_bounds__(256) silu_mul_split_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ gu,
    int64_t vectors, int I) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= vectors) return;
  const int per_row = I / 8;
  const int64_t row = idx / per_row;
  const int off = static_cast<int>(idx % per_row) * 8;
  const __nv_bfloat16* gate = gu + row * 2 * I + off;
  const __nv_bfloat16* up = gate + I;
  uint4 gv = *reinterpret_cast<const uint4*>(gate);
  uint4 uv = *reinterpret_cast<const uint4*>(up);
  const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&gv);
  const __nv_bfloat16* upp = reinterpret_cast<const __nv_bfloat16*>(&uv);
  __nv_bfloat16 ov[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float g = __bfloat162float(gp[i]);
    const float silu = __bfloat162float(__float2bfloat16_rn(g / (1.0f + __expf(-g))));
    ov[i] = __float2bfloat16_rn(silu * __bfloat162float(upp[i]));
  }
  *reinterpret_cast<uint4*>(out + row * I + off) = *reinterpret_cast<uint4*>(ov);
}

torch::Tensor silu_mul_split_bf16(torch::Tensor gate_up) {
  TORCH_CHECK(gate_up.is_cuda() && gate_up.dtype() == at::kBFloat16 && gate_up.is_contiguous(), "gate_up must be contiguous BF16");
  const int64_t width = gate_up.size(-1);
  TORCH_CHECK(width % 16 == 0, "gate_up width must be a multiple of 16");
  const int I = width / 2;
  auto sizes = gate_up.sizes().vec();
  sizes.back() = I;
  auto out = torch::empty(sizes, gate_up.options());
  const int64_t vectors = out.numel() / 8;
  const int threads = 256;
  const int64_t blocks = (vectors + threads - 1) / threads;
  silu_mul_split_bf16_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()), vectors, I);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bf16_small_gemm", &bf16_small_gemm);
  m.def("route_budget_256", &route_budget_256);
  m.def("router_route_256", &router_route_256);
  m.def("inject_combine_norm_cuda", &inject_combine_norm_cuda);
  m.def("moe_combine_pairs_2048", &moe_combine_pairs_2048);
  m.def("silu_mul_cuda", &silu_mul_cuda);
  m.def("ple_verify_gather", &ple_verify_gather);
  m.def("ple_verify_gather_1seq", &ple_verify_gather_1seq);
  m.def("ple_verify_gather_tree_1seq", &ple_verify_gather_tree_1seq);
  m.def("qsa_static_rows_1seq", &qsa_static_rows_1seq);
  m.def("fill_verify_1seq", &fill_verify_1seq);
  m.def("draft_fill_1seq", &draft_fill_1seq);
  m.def("fp8_kv_write", &fp8_kv_write);
  m.def("fp8_shortlist_rescore", &fp8_shortlist_rescore);
  m.def("silu_mul_split_bf16", &silu_mul_split_bf16);
}
