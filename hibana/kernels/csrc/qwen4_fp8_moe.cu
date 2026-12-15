// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 routed SwiGLU MoE for decode and verify calls (1..64 rows), SM120/SM121.
// Three dependent grids quantize activations and plan active experts, run the FP8 tensor-core
// up and gate projections and quantize the hidden products, then run the down projection and
// reduce each token's pairs in exact selection order.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int kE = 256;
constexpr int kH = 2048;
constexpr int kI = 512;
constexpr int kMaxRows = 16;
constexpr int kMaxTokenRows = 64;
constexpr int kMaxTopk = 8;
constexpr int kWarps = 4;
constexpr int kBlockRows = 64;
constexpr int kSmallWarps = 2;
constexpr int kSmallBlockRows = 32;
constexpr int kPlanExp = 1;
constexpr int kPlanStart = kPlanExp + kE;
constexpr int kPlanWords = kPlanStart + kE + 1;

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint8_t quant_e4m3(float x, float scale) {
  const float q = fminf(fmaxf(__fdiv_rn(x, scale), -448.0f), 448.0f);
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct WeightVec {
  uint4 lo0, hi0, lo1, hi1;
};

__device__ __forceinline__ uint4 ldcs16(const uint8_t* p) {
  return __ldcs(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ void prefetch_l2(const uint8_t* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

__device__ __forceinline__ WeightVec load_weight_vec(const uint8_t* w, size_t stride, int row0, int g, int t, int k0) {
  const int lane = g * 4 + t;
  const int rt = row0 >> 4;
  const int kb = k0 >> 7;
  const int nkb = static_cast<int>(stride) >> 7;
  const uint8_t* base = w + (static_cast<size_t>(rt) * nkb + kb) * 2048 + lane * 16;
  WeightVec v{};
  v.lo0 = ldcs16(base);
  v.hi0 = ldcs16(base + 512);
  v.lo1 = ldcs16(base + 1024);
  v.hi1 = ldcs16(base + 1536);
  return v;
}

__device__ __forceinline__ uint32_t select_word(uint4 v, int i) {
  switch (i) {
    case 0: return v.x;
    case 1: return v.y;
    case 2: return v.z;
    default: return v.w;
  }
}

__device__ __forceinline__ void weight_words(const WeightVec& v, int j, uint32_t (&a)[4]) {
  const int u0 = 2 * j;
  a[0] = select_word(u0 < 4 ? v.lo0 : v.hi0, u0 & 3);
  a[2] = select_word(u0 + 1 < 4 ? v.lo0 : v.hi0, (u0 + 1) & 3);
  a[1] = select_word(u0 < 4 ? v.lo1 : v.hi1, u0 & 3);
  a[3] = select_word(u0 + 1 < 4 ? v.lo1 : v.hi1, (u0 + 1) & 3);
}

__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void grid_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

__device__ __forceinline__ void cp_async16(void* shared_dst, const void* global_src) {
  const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(shared_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(global_src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

struct Params {
  const __nv_bfloat16* x;  // [M, kH]
  const int* ids;          // [M, topk]
  const float* wts;        // [M, topk]
  const uint8_t *w13;      // [E, 2*kI, kH]
  const float* s13;        // [E, 2*kI/128, kH/128]
  const uint8_t* w2;       // [E, kH, kI]
  const float* s2;         // [E, kH/128, kI/128]
  int* plan;
  int* order;     // [M * topk]
  int* counters;  // [kH / kBlockRows], zero between calls
  uint8_t* xq;    // [M, kH]
  float* xs;      // [M, kH/128]
  uint8_t* hq;    // [M * topk, kI]
  float* hs;      // [M * topk, kI/64]
  float* hraw;    // [M * topk, kI]
  float* y;       // [M * topk, kH]
  __nv_bfloat16* out;  // [M, kH]
  int M, topk;
};

__global__ void __launch_bounds__(kE) prep_and_quant_kernel(const Params p) {
  const int tid = threadIdx.x;
  const int n = blockDim.x;
  const int lane = tid & 31;

  const int total_blocks = p.M * (kH / 128);
  for (int i = tid; i < total_blocks; i += n) {
    const int m = i / (kH / 128);
    const int kb = i % (kH / 128);
    const __nv_bfloat16* src = p.x + static_cast<size_t>(m) * kH + kb * 128;
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint4 v = reinterpret_cast<const uint4*>(src)[j];
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
      for (int z = 0; z < 8; ++z) amax = fmaxf(amax, fabsf(__bfloat162float(h[z])));
    }
    const float scale = fmaxf(amax / 448.0f, 1e-12f);
    p.xs[static_cast<size_t>(m) * (kH / 128) + kb] = scale;
    uint8_t* dst = p.xq + static_cast<size_t>(m) * kH + kb * 128;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint4 v = reinterpret_cast<const uint4*>(src)[j];
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&v);
      uint2 packed;
      uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
      for (int z = 0; z < 8; ++z) pb[z] = quant_e4m3(__bfloat162float(h[z]), scale);
      *reinterpret_cast<uint2*>(dst + 8 * j) = packed;
    }
  }

  __shared__ int count[kE], slot[kE], start[kE + 1], fill[kE];
  const int P = p.M * p.topk;
  count[tid] = 0;
  fill[tid] = 0;
  __syncthreads();
  for (int i = tid; i < P; i += n) {
    const int e = p.ids[i];
    if (e >= 0 && e < kE && p.wts[i] != 0.f) atomicAdd(count + e, 1);
  }
  __syncthreads();
  if (tid < 32) {
    int base = 0, total = 0;
    for (int c = 0; c < kE / 32; ++c) {
      const int e = c * 32 + lane;
      const int m = count[e];
      const unsigned ballot = __ballot_sync(0xffffffffu, m > 0);
      const int d = base + __popc(ballot & ((1u << lane) - 1u));
      int inclusive = m;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inclusive, o);
        if (lane >= o) inclusive += v;
      }
      slot[e] = m > 0 ? d : -1;
      if (m > 0) {
        start[d] = total + inclusive - m;
        p.plan[kPlanExp + d] = e;
        p.plan[kPlanStart + d] = total + inclusive - m;
      }
      base += __popc(ballot);
      total += __shfl_sync(0xffffffffu, inclusive, 31);
    }
    if (lane == 0) {
      p.plan[0] = base;
      p.plan[kPlanStart + base] = total;
    }
  }
  __syncthreads();
  for (int i = tid; i < P; i += n) {
    const int e = p.ids[i];
    if (e >= 0 && e < kE && p.wts[i] != 0.f) p.order[start[slot[e]] + atomicAdd(fill + e, 1)] = i;
  }
  __syncthreads();
  grid_launch();
}

template <int NT>
__device__ __forceinline__ void project_x_tile(
    const uint8_t* w, const float* scales, int row0,
    const uint8_t* xq, const float* xs, const int* list, int topk, int cols,
    float (&acc)[NT][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int nb = row0 >> 7;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;

  int qb[NT], rb[NT], qd[NT][4], rd[NT][4];
  bool vb[NT], vd[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int cb = nt * 8 + g;
    qb[nt] = cb < cols ? list[cb] : -1;
    rb[nt] = qb[nt] >= 0 ? qb[nt] / topk : -1;
    vb[nt] = rb[nt] >= 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = nt * 8 + 2 * t + (i & 1);
      vd[nt][i] = c < cols;
      qd[nt][i] = vd[nt][i] ? list[c] : -1;
      rd[nt][i] = qd[nt][i] >= 0 ? qd[nt][i] / topk : -1;
    }
  }

  WeightVec cur = load_weight_vec(w, kH, row0, g, t, 0);
#pragma unroll 1
  for (int kb = 0; kb < kH / 128; ++kb) {
    WeightVec nxt{};
    if (kb + 1 < kH / 128) nxt = load_weight_vec(w, kH, row0, g, t, (kb + 1) * 128);
    float blk[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) blk[nt][i] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t a[4];
      weight_words(cur, j, a);
      const int k0 = kb * 128 + j * 32;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t b0 = 0u, b1 = 0u;
        if (vb[nt]) {
          const uint8_t* xr = xq + static_cast<size_t>(rb[nt]) * kH + k0;
          b0 = __ldg(reinterpret_cast<const uint32_t*>(xr + 4 * t));
          b1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t));
        }
        mma_e4m3(blk[nt], a, b0, b1);
      }
    }
    const float ws = __ldg(scales + nb * (kH / 128) + kb);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (vd[nt][i]) {
          const float scale = ws * __ldg(xs + static_cast<size_t>(rd[nt][i]) * (kH / 128) + kb);
          acc[nt][i] = fmaf(blk[nt][i], scale, acc[nt][i]);
        }
      }
    }
    cur = nxt;
  }
}

template <int NT>
__device__ __forceinline__ void project_h_tile(
    const uint8_t* w, const float* scales, int row0,
    const uint8_t* hq, const float* hs, const int* list, int cols,
    float (&acc)[NT][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int nb = row0 >> 7;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;

  int qb[NT], qd[NT][4];
  bool vb[NT], vd[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int cb = nt * 8 + g;
    qb[nt] = cb < cols ? list[cb] : -1;
    vb[nt] = qb[nt] >= 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = nt * 8 + 2 * t + (i & 1);
      vd[nt][i] = c < cols;
      qd[nt][i] = vd[nt][i] ? list[c] : -1;
    }
  }

  WeightVec cur = load_weight_vec(w, kI, row0, g, t, 0);
#pragma unroll 1
  for (int kb = 0; kb < kI / 128; ++kb) {
    WeightVec nxt{};
    if (kb + 1 < kI / 128) nxt = load_weight_vec(w, kI, row0, g, t, (kb + 1) * 128);
    float blk0[NT][4], blk1[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        blk0[nt][i] = 0.f;
        blk1[nt][i] = 0.f;
      }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t a[4];
      weight_words(cur, j, a);
      const int k0 = kb * 128 + j * 32;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t b0 = 0u, b1 = 0u;
        if (vb[nt]) {
          const uint8_t* xr = hq + static_cast<size_t>(qb[nt]) * kI + k0;
          b0 = __ldg(reinterpret_cast<const uint32_t*>(xr + 4 * t));
          b1 = __ldg(reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t));
        }
        if (j < 2) mma_e4m3(blk0[nt], a, b0, b1);
        else mma_e4m3(blk1[nt], a, b0, b1);
      }
    }
    const float ws = __ldg(scales + nb * (kI / 128) + kb);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (vd[nt][i]) {
          const float* hp = hs + static_cast<size_t>(qd[nt][i]) * (kI / 64) + 2 * kb;
          acc[nt][i] = fmaf(blk0[nt][i], ws * __ldg(hp), acc[nt][i]);
          acc[nt][i] = fmaf(blk1[nt][i], ws * __ldg(hp + 1), acc[nt][i]);
        }
      }
    }
    cur = nxt;
  }
}

template <int NT>
__device__ __forceinline__ void up_swiglu_warp(
    const uint8_t* w13, const float* s13, int R0,
    const uint8_t* xq, const float* xs, const int* list, int topk, int cols,
    uint8_t* hq, float* hs, float (*hsm)[kMaxRows]) {
  float acc_u[NT][4], acc_g[NT][4];
  project_x_tile<NT>(w13, s13, R0, xq, xs, list, topk, cols, acc_u);
  project_x_tile<NT>(w13 + static_cast<size_t>(kI) * kH, s13 + (kI / 128) * (kH / 128), R0,
                     xq, xs, list, topk, cols, acc_g);

  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = nt * 8 + 2 * t + (i & 1);
      if (c < cols) {
        const float gv = acc_g[nt][i];
        const float uv = acc_u[nt][i];
        const float sv = gv * __fdiv_rn(1.f, 1.f + expf(-gv));
        hsm[warp * 16 + g + 8 * (i >> 1)][c] = sv * uv;
      }
    }
  }
  __syncthreads();

  const int tid = threadIdx.x;
  const int base64 = (blockIdx.x % (kI / kBlockRows));
  __shared__ int redmax[kMaxRows];
  if (tid < kMaxRows) redmax[tid] = 0;
  __syncthreads();
  const int group = min(kBlockRows, max(1, (kWarps * 32) / cols));
  const int c = tid / group;
  const int part = tid - c * group;
  if (c < cols) {
    const int rows_per = (kBlockRows + group - 1) / group;
    const int r0 = part * rows_per;
    const int r1 = min(kBlockRows, r0 + rows_per);
    int amax_bits = 0;
    for (int r = r0; r < r1; ++r) {
      const float v = fabsf(hsm[r][c]);
      amax_bits = max(amax_bits, __float_as_int(v));
    }
    atomicMax(redmax + c, amax_bits);
  }
  __syncthreads();
  if (c < cols) {
    const int q = list[c];
    const float amax = __int_as_float(redmax[c]);
    const float scale = fmaxf(amax / 448.0f, 1e-12f);
    if (part == 0) hs[static_cast<size_t>(q) * (kI / 64) + base64] = scale;
    uint8_t* dst = hq + static_cast<size_t>(q) * kI + base64 * kBlockRows;
    const int rows_per = (kBlockRows + group - 1) / group;
    const int r0 = part * rows_per;
    const int r1 = min(kBlockRows, r0 + rows_per);
    int r = r0;
    if (r1 - r0 == 8) {
      uint2 packed;
      uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
      for (int z = 0; z < 8; ++z) pb[z] = quant_e4m3(hsm[r0 + z][c], scale);
      *reinterpret_cast<uint2*>(dst + r0) = packed;
    } else if (r1 - r0 == 4) {
      uint32_t packed;
      uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
      for (int z = 0; z < 4; ++z) pb[z] = quant_e4m3(hsm[r0 + z][c], scale);
      *reinterpret_cast<uint32_t*>(dst + r0) = packed;
    } else {
      for (; r < r1; ++r) dst[r] = quant_e4m3(hsm[r][c], scale);
    }
  }
  __syncthreads();
}

__global__ void __launch_bounds__(kWarps * 32, 7) up_swiglu_kernel(const Params p) {
  grid_wait();
  grid_launch();
  __shared__ float hsm[kBlockRows][kMaxRows];
  const int b = blockIdx.x;
  constexpr int kTilesI = kI / kBlockRows;
  const int d = b / kTilesI;
  if (d >= p.plan[0]) return;
  const int e = p.plan[kPlanExp + d];
  const int s0 = p.plan[kPlanStart + d];
  const int n = p.plan[kPlanStart + d + 1] - s0;
  const int R0 = (b % kTilesI) * kBlockRows + (threadIdx.x >> 5) * 16;
  const uint8_t* w13 = p.w13 + static_cast<size_t>(e) * (2 * kI) * kH;
  const float* s13 = p.s13 + static_cast<size_t>(e) * (2 * kI / 128) * (kH / 128);
  for (int base = 0; base < n; base += kMaxRows) {
    const int cols = min(kMaxRows, n - base);
    const int* list = p.order + s0 + base;
    if (cols <= 8) {
      up_swiglu_warp<1>(w13, s13, R0, p.xq, p.xs, list, p.topk, cols, p.hq, p.hs, hsm);
    } else {
      up_swiglu_warp<2>(w13, s13, R0, p.xq, p.xs, list, p.topk, cols, p.hq, p.hs, hsm);
    }
  }
}

template <int NT>
__device__ __forceinline__ void up_swiglu_small_warp(
    const Params& p, const uint8_t* w13, const float* s13, int R0,
    const uint8_t* xq, const float* xs, const int* list, int topk, int cols) {
  float acc_u[NT][4], acc_g[NT][4];
  project_x_tile<NT>(w13, s13, R0, xq, xs, list, topk, cols, acc_u);
  project_x_tile<NT>(w13 + static_cast<size_t>(kI) * kH, s13 + (kI / 128) * (kH / 128), R0,
                     xq, xs, list, topk, cols, acc_g);
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = nt * 8 + 2 * t + (i & 1);
      if (c < cols) {
        const int q = list[c];
        const float gv = acc_g[nt][i];
        const float uv = acc_u[nt][i];
        const float sv = gv * __fdiv_rn(1.f, 1.f + expf(-gv));
        p.hraw[static_cast<size_t>(q) * kI + R0 + g + 8 * (i >> 1)] = sv * uv;
      }
    }
  }
}

__global__ void __launch_bounds__(kSmallWarps * 32) up_swiglu_small_kernel(const Params p) {
  grid_wait();
  grid_launch();
  const int b = blockIdx.x;
  constexpr int kTilesI = kI / kSmallBlockRows;
  const int d = b / kTilesI;
  if (d >= p.plan[0]) return;
  const int e = p.plan[kPlanExp + d];
  const int s0 = p.plan[kPlanStart + d];
  const int n = p.plan[kPlanStart + d + 1] - s0;
  const int R0 = (b % kTilesI) * kSmallBlockRows + (threadIdx.x >> 5) * 16;
  const uint8_t* w13 = p.w13 + static_cast<size_t>(e) * (2 * kI) * kH;
  const float* s13 = p.s13 + static_cast<size_t>(e) * (2 * kI / 128) * (kH / 128);
  const int tile = b % kTilesI;
  const int pair = tile >> 1;
  const int max_chunks = (p.M * p.topk + kMaxRows - 1) / kMaxRows;
  for (int base = 0; base < n; base += kMaxRows) {
    const int cols = min(kMaxRows, n - base);
    const int* list = p.order + s0 + base;
    if (cols <= 8) {
      up_swiglu_small_warp<1>(p, w13, s13, R0, p.xq, p.xs, list, p.topk, cols);
    } else {
      up_swiglu_small_warp<2>(p, w13, s13, R0, p.xq, p.xs, list, p.topk, cols);
    }
    __threadfence();
    __syncthreads();
    const int chunk = base / kMaxRows;
    const int slot = 64 + (d * (kTilesI / 2) + pair) * max_chunks + chunk;
    __shared__ int second;
    if (threadIdx.x == 0) second = atomicAdd(p.counters + slot, 1) == 1;
    __syncthreads();
    if (!second) continue;
    __threadfence();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int c = warp; c < cols; c += kSmallWarps) {
      const int q = list[c];
      const float* src = p.hraw + static_cast<size_t>(q) * kI + pair * 64;
      const float v0 = src[lane];
      const float v1 = src[lane + 32];
      float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      const float scale = fmaxf(amax / 448.0f, 1e-12f);
      if (lane == 0) p.hs[static_cast<size_t>(q) * (kI / 64) + pair] = scale;
      uint8_t* dst = p.hq + static_cast<size_t>(q) * kI + pair * 64;
      dst[lane] = quant_e4m3(v0, scale);
      dst[lane + 32] = quant_e4m3(v1, scale);
    }
    __syncthreads();
    if (threadIdx.x == 0) p.counters[slot] = 0;
  }
}

// Quantize the raw hidden products in the same 64-value blocks as the stock kernel. Keeping this as a
// separate tiny grid lets the up projection use 32-row tiles without changing a single quantized byte.
__global__ void __launch_bounds__(256) hidden_quant_small_kernel(const Params p) {
  grid_launch();
  grid_wait();
  constexpr int kBlocks = kI / 64;
  const int task = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total = p.M * p.topk * kBlocks;
  if (task >= total) return;
  const int q = task / kBlocks;
  const int hb = task % kBlocks;
  const float* src = p.hraw + static_cast<size_t>(q) * kI + hb * 64;
  const float v0 = src[lane];
  const float v1 = src[lane + 32];
  float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float scale = fmaxf(amax / 448.0f, 1e-12f);
  if (lane == 0) p.hs[static_cast<size_t>(q) * kBlocks + hb] = scale;
  uint8_t* dst = p.hq + static_cast<size_t>(q) * kI + hb * 64;
  dst[lane] = quant_e4m3(v0, scale);
  dst[lane + 32] = quant_e4m3(v1, scale);
}

template <int NT>
__device__ __forceinline__ void down_warp(const Params& p, const uint8_t* w2, const float* s2, int R0,
                                          const int* list, int cols) {
  float acc[NT][4];
  project_h_tile<NT>(w2, s2, R0, p.hq, p.hs, list, cols, acc);
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = nt * 8 + 2 * t + (i & 1);
      if (c < cols) {
        const int q = list[c];
        p.y[static_cast<size_t>(q) * kH + R0 + g + 8 * (i >> 1)] = acc[nt][i] * p.wts[q];
      }
    }
  }
}

__global__ void __launch_bounds__(kWarps * 32) down_combine_kernel(const Params p) {
  const int d = blockIdx.y;
  const int D = p.plan[0];
  const int lane = threadIdx.x & 31;
  if (d < D) {
    const int e = p.plan[kPlanExp + d];
    const int R0 = blockIdx.x * kBlockRows + (threadIdx.x >> 5) * 16;
    const uint8_t* w2 = p.w2 + static_cast<size_t>(e) * kH * kI;
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int i = lane + z * 32;
      prefetch_l2(w2 + static_cast<size_t>(R0 + (i >> 2)) * kI + (i & 3) * 128);
    }
  }
  grid_wait();
  __shared__ int last;
  if (d < D) {
    const int e = p.plan[kPlanExp + d];
    const int s0 = p.plan[kPlanStart + d];
    const int n = p.plan[kPlanStart + d + 1] - s0;
    const int R0 = blockIdx.x * kBlockRows + (threadIdx.x >> 5) * 16;
    const uint8_t* w2 = p.w2 + static_cast<size_t>(e) * kH * kI;
    const float* s2 = p.s2 + static_cast<size_t>(e) * (kH / 128) * (kI / 128);
    for (int base = 0; base < n; base += kMaxRows) {
      const int cols = min(kMaxRows, n - base);
      const int* list = p.order + s0 + base;
      if (cols <= 8) down_warp<1>(p, w2, s2, R0, list, cols);
      else down_warp<2>(p, w2, s2, R0, list, cols);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(p.counters + blockIdx.x, 1) == D - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
  } else if (!(D == 0 && d == 0)) {
    return;
  }
  for (int i = threadIdx.x; i < p.M * kBlockRows; i += kWarps * 32) {
    const int r = i / kBlockRows;
    const int f = blockIdx.x * kBlockRows + i % kBlockRows;
    float v = 0.f;
    for (int k = 0; k < p.topk; ++k) {
      const int q = r * p.topk + k;
      if (p.wts[q] != 0.f) v += __ldcg(p.y + static_cast<size_t>(q) * kH + f);
    }
    p.out[static_cast<size_t>(r) * kH + f] = __float2bfloat16_rn(v);
  }
  if (threadIdx.x == 0 && D > 0) p.counters[blockIdx.x] = 0;
}

__global__ void __launch_bounds__(kSmallWarps * 32) down_combine_small_kernel(const Params p) {
  const int d = blockIdx.y;
  const int D = p.plan[0];
  const int lane = threadIdx.x & 31;
  if (d < D) {
    const int e = p.plan[kPlanExp + d];
    const int R0 = blockIdx.x * kSmallBlockRows + (threadIdx.x >> 5) * 16;
    const uint8_t* w2 = p.w2 + static_cast<size_t>(e) * kH * kI;
#pragma unroll
    for (int z = 0; z < 2; ++z) {
      const int i = lane + z * 32;
      prefetch_l2(w2 + static_cast<size_t>(R0 + (i >> 2)) * kI + (i & 3) * 128);
    }
  }
  grid_wait();
  __shared__ int last;
  if (d < D) {
    const int e = p.plan[kPlanExp + d];
    const int s0 = p.plan[kPlanStart + d];
    const int n = p.plan[kPlanStart + d + 1] - s0;
    const int R0 = blockIdx.x * kSmallBlockRows + (threadIdx.x >> 5) * 16;
    const uint8_t* w2 = p.w2 + static_cast<size_t>(e) * kH * kI;
    const float* s2 = p.s2 + static_cast<size_t>(e) * (kH / 128) * (kI / 128);
    for (int base = 0; base < n; base += kMaxRows) {
      const int cols = min(kMaxRows, n - base);
      const int* list = p.order + s0 + base;
      if (cols <= 8) down_warp<1>(p, w2, s2, R0, list, cols);
      else down_warp<2>(p, w2, s2, R0, list, cols);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(p.counters + blockIdx.x, 1) == D - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
  } else if (!(D == 0 && d == 0)) {
    return;
  }
  for (int i = threadIdx.x; i < p.M * kSmallBlockRows; i += kSmallWarps * 32) {
    const int r = i / kSmallBlockRows;
    const int f = blockIdx.x * kSmallBlockRows + i % kSmallBlockRows;
    float v = 0.f;
    for (int k = 0; k < p.topk; ++k) {
      const int q = r * p.topk + k;
      if (p.wts[q] != 0.f) v += __ldcg(p.y + static_cast<size_t>(q) * kH + f);
    }
    p.out[static_cast<size_t>(r) * kH + f] = __float2bfloat16_rn(v);
  }
  if (threadIdx.x == 0 && D > 0) p.counters[blockIdx.x] = 0;
}

void launch(void (*kernel)(const Params), dim3 grid, dim3 block, cudaStream_t stream, const Params& p, bool pdl) {
  if (!pdl) {
    kernel<<<grid, block, 0, stream>>>(p);
    C10_CUDA_CHECK(cudaGetLastError());
    return;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p));
}

struct ScratchLayout {
  size_t plan, order, xq, xs, hq, hs, hraw, y, total;
};

ScratchLayout compute_layout(int M) {
  const size_t P = static_cast<size_t>(M) * kMaxTopk;
  ScratchLayout l{};
  size_t at = 0;
  auto take = [&](size_t bytes) {
    const size_t here = at;
    at += (bytes + 255) / 256 * 256;
    return here;
  };
  l.plan = take(kPlanWords * sizeof(int));
  l.order = take(P * sizeof(int));
  l.xq = take(static_cast<size_t>(M) * kH);
  l.xs = take(static_cast<size_t>(M) * (kH / 128) * sizeof(float));
  l.hq = take(P * kI);
  l.hs = take(P * (kI / 64) * sizeof(float));
  l.hraw = take(P * kI * sizeof(float));
  l.y = take(P * kH * sizeof(float));
  l.total = at;
  return l;
}

}  // namespace

torch::Tensor qwen4_fp8_moe(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor wts,
    torch::Tensor w13,
    torch::Tensor s13,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor scratch,
    torch::Tensor counters) {
  const int M = static_cast<int>(x.size(0));
  const int topk = static_cast<int>(ids.size(1));
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == at::kBFloat16 && x.size(1) == kH, "x: bf16 [M, 2048]");
  TORCH_CHECK(M >= 1 && M <= kMaxTokenRows && topk >= 1 && topk <= kMaxTopk, "M in 1..64, topk in 1..8");
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dtype() == at::kInt, "ids: int32");
  TORCH_CHECK(wts.is_cuda() && wts.is_contiguous() && wts.dtype() == at::kFloat, "wts: fp32");
  TORCH_CHECK(w13.is_cuda() && w13.is_contiguous() && w13.dtype() == at::kFloat8_e4m3fn, "w13: e4m3");
  TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.dtype() == at::kFloat8_e4m3fn, "w2: e4m3");
  TORCH_CHECK(s13.is_cuda() && s13.is_contiguous() && s13.dtype() == at::kFloat, "s13: fp32");
  TORCH_CHECK(s2.is_cuda() && s2.is_contiguous() && s2.dtype() == at::kFloat, "s2: fp32");
  const auto lay = compute_layout(M);
  TORCH_CHECK(scratch.is_cuda() && scratch.nbytes() >= lay.total, "scratch too small");
  TORCH_CHECK(counters.is_cuda() && counters.dtype() == at::kInt && counters.numel() >= kH / kBlockRows, "counters");

  auto out = torch::empty({M, kH}, x.options());
  auto* base = static_cast<uint8_t*>(scratch.data_ptr());

  Params p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.wts = wts.data_ptr<float>();
  p.w13 = reinterpret_cast<const uint8_t*>(w13.data_ptr());
  p.s13 = s13.data_ptr<float>();
  p.w2 = reinterpret_cast<const uint8_t*>(w2.data_ptr());
  p.s2 = s2.data_ptr<float>();
  p.plan = reinterpret_cast<int*>(base + lay.plan);
  p.order = reinterpret_cast<int*>(base + lay.order);
  p.counters = counters.data_ptr<int>();
  p.xq = base + lay.xq;
  p.xs = reinterpret_cast<float*>(base + lay.xs);
  p.hq = base + lay.hq;
  p.hs = reinterpret_cast<float*>(base + lay.hs);
  p.hraw = reinterpret_cast<float*>(base + lay.hraw);
  p.y = reinterpret_cast<float*>(base + lay.y);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.M = M;
  p.topk = topk;

  const int d_max = std::min(kE, M * topk);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  launch(prep_and_quant_kernel, dim3(1), dim3(kE), stream, p, false);
  launch(up_swiglu_kernel, dim3(d_max * (kI / kBlockRows)), dim3(kWarps * 32), stream, p, true);
  launch(down_combine_kernel, dim3(kH / kBlockRows, d_max), dim3(kWarps * 32), stream, p, true);
  return out;
}

torch::Tensor qwen4_fp8_moe_smallm(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor wts,
    torch::Tensor w13,
    torch::Tensor s13,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor scratch,
    torch::Tensor counters) {
  const int M = static_cast<int>(x.size(0));
  const int topk = static_cast<int>(ids.size(1));
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == at::kBFloat16 && x.size(1) == kH, "x: bf16 [M, 2048]");
  TORCH_CHECK(M >= 1 && M <= kMaxRows && topk >= 1 && topk <= kMaxTopk, "M in 1..16, topk in 1..8");
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dtype() == at::kInt, "ids: int32");
  TORCH_CHECK(wts.is_cuda() && wts.is_contiguous() && wts.dtype() == at::kFloat, "wts: fp32");
  TORCH_CHECK(w13.is_cuda() && w13.is_contiguous() && w13.dtype() == at::kFloat8_e4m3fn, "w13: e4m3");
  TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.dtype() == at::kFloat8_e4m3fn, "w2: e4m3");
  TORCH_CHECK(s13.is_cuda() && s13.is_contiguous() && s13.dtype() == at::kFloat, "s13: fp32");
  TORCH_CHECK(s2.is_cuda() && s2.is_contiguous() && s2.dtype() == at::kFloat, "s2: fp32");
  const auto lay = compute_layout(M);
  TORCH_CHECK(scratch.is_cuda() && scratch.nbytes() >= lay.total, "scratch too small");
  TORCH_CHECK(counters.is_cuda() && counters.dtype() == at::kInt && counters.numel() >= kH / kSmallBlockRows, "counters");

  auto out = torch::empty({M, kH}, x.options());
  auto* base = static_cast<uint8_t*>(scratch.data_ptr());
  Params p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.wts = wts.data_ptr<float>();
  p.w13 = reinterpret_cast<const uint8_t*>(w13.data_ptr());
  p.s13 = s13.data_ptr<float>();
  p.w2 = reinterpret_cast<const uint8_t*>(w2.data_ptr());
  p.s2 = s2.data_ptr<float>();
  p.plan = reinterpret_cast<int*>(base + lay.plan);
  p.order = reinterpret_cast<int*>(base + lay.order);
  p.counters = counters.data_ptr<int>();
  p.xq = base + lay.xq;
  p.xs = reinterpret_cast<float*>(base + lay.xs);
  p.hq = base + lay.hq;
  p.hs = reinterpret_cast<float*>(base + lay.hs);
  p.hraw = reinterpret_cast<float*>(base + lay.hraw);
  p.y = reinterpret_cast<float*>(base + lay.y);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.M = M;
  p.topk = topk;

  const int d_max = std::min(kE, M * topk);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  launch(prep_and_quant_kernel, dim3(1), dim3(kE), stream, p, false);
  launch(up_swiglu_small_kernel, dim3(d_max * (kI / kSmallBlockRows)), dim3(kSmallWarps * 32), stream, p, true);
  launch(down_combine_small_kernel, dim3(kH / kSmallBlockRows, d_max), dim3(kSmallWarps * 32), stream, p, true);
  return out;
}

int64_t qwen4_fp8_moe_scratch_bytes(int64_t max_rows) {
  return static_cast<int64_t>(compute_layout(static_cast<int>(max_rows)).total);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qwen4_fp8_moe", &qwen4_fp8_moe, "SM120/121 Qwen4 FP8 block routed MoE (1..64 rows)");
  m.def("qwen4_fp8_moe_smallm", &qwen4_fp8_moe_smallm, "small-M SM120/121 Qwen4 FP8 block routed MoE");
  m.def("qwen4_fp8_moe_scratch_bytes", &qwen4_fp8_moe_scratch_bytes, "Scratch buffer bytes for qwen4_fp8_moe");
}
