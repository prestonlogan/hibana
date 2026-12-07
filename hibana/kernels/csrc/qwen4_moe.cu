// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B routed SwiGLU NVFP4 MoE for decode and verify calls (1..16 rows), SM120/SM121.
// Modeled on nemotron_moe.cu: reads the checkpoint's w13/s13/w2/s2 tensors directly (no weight repacking),
// skips weight-0 filler slots, streams each distinct active expert once via mma.sync m16n8k64 NVFP4 tensor
// cores with programmatic dependent launch, and reduces outputs per row in exact selection order.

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
constexpr int kMaxTopk = 8;
constexpr int kWarps = 4;
constexpr int kBlockRows = kWarps * 16;  // 64 rows per block
constexpr int kPF = 4;
constexpr int kPlanExp = 1;
constexpr int kPlanStart = kPlanExp + kE;
constexpr int kPlanWords = kPlanStart + kE + 1;

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
  uint32_t r;
  asm("{ .reg .b8 e; cvt.rn.satfinite.e2m1x2.f32 e, %2, %1; cvt.u32.u8 %0, e; }" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

__device__ __forceinline__ void mma_fp4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1, uint32_t sfa, uint32_t sfb) {
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void grid_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

__device__ __forceinline__ int code_word(int G, int h) { return 8 * (G >> 2) + 4 * h + (G & 3); }
__device__ __forceinline__ int scale_byte(int G) { return 2 * (G & 3) + (G >> 2); }

__device__ __forceinline__ uint8_t quant16(const float (&v)[16], float gs, uint32_t& lo, uint32_t& hi) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const __nv_fp8_storage_t sf = __nv_cvt_float_to_fp8(gs * (amax * rcp_approx(6.f)), __NV_SATFINITE, __NV_E4M3);
  const float sff = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf, __NV_E4M3)));
  const float inv = sff != 0.f ? rcp_approx(sff * rcp_approx(gs)) : 0.f;
  lo = hi = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    lo |= e2m1x2(v[2 * i] * inv, v[2 * i + 1] * inv) << (8 * i);
    hi |= e2m1x2(v[8 + 2 * i] * inv, v[8 + 2 * i + 1] * inv) << (8 * i);
  }
  return sf;
}

__device__ __forceinline__ void store_group(uint8_t* q, uint8_t* s, int j, const float (&v)[16], float gs) {
  uint32_t lo, hi;
  const uint8_t sf = quant16(v, gs, lo, hi);
  const int st = j >> 3, G = j & 7;
  uint32_t* w = reinterpret_cast<uint32_t*>(q + 64 * st);
  w[code_word(G, 0)] = lo;
  w[code_word(G, 1)] = hi;
  s[8 * st + scale_byte(G)] = sf;
}

__device__ __forceinline__ void quant_group_bf16(const __nv_bfloat16* src, int j, float gs, uint8_t* q, uint8_t* s) {
  const uint4* p = reinterpret_cast<const uint4*>(src + 16 * j);
  const uint4 u0 = p[0], u1 = p[1];
  const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
  const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
  float v[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = __bfloat162float(b0[i]);
    v[8 + i] = __bfloat162float(b1[i]);
  }
  store_group(q, s, j, v, gs);
}

__device__ __forceinline__ size_t swz_row(int r, int KG) {
  return static_cast<size_t>(r >> 7) * (128 * KG) + (r & 31) * 16 + ((r >> 5) & 3) * 4;
}

__device__ __forceinline__ uint4 exchange(uint4 v, bool odd) {
  const uint32_t s0 = odd ? v.x : v.y, s1 = odd ? v.z : v.w;
  const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
  return odd ? make_uint4(r0, r1, v.y, v.w) : make_uint4(v.x, v.z, r0, r1);
}

template <int NT>
struct Fp4Op {
  const uint8_t *rg, *rg8, *sr;
  const uint8_t* xq[NT];
  const uint8_t* xs[NT];
};

template <int NT>
struct Fp4Step {
  uint4 a, b;
  uint32_t slo, shi;
  uint4 x[NT];
  uint2 xs[NT];
};

template <int NT>
__device__ __forceinline__ void load_w(Fp4Step<NT>& w, const Fp4Op<NT>& op, int s) {
  w.a = __ldcs(reinterpret_cast<const uint4*>(op.rg + 64 * s));
  w.b = __ldcs(reinterpret_cast<const uint4*>(op.rg8 + 64 * s));
  w.slo = __ldcs(reinterpret_cast<const unsigned int*>(op.sr + (2 * s) * 512));
  w.shi = __ldcs(reinterpret_cast<const unsigned int*>(op.sr + (2 * s + 1) * 512));
}

template <int NT>
__device__ __forceinline__ void load_x(Fp4Step<NT>& w, const Fp4Op<NT>& op, int s) {
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    w.x[nt] = op.xq[nt] ? *reinterpret_cast<const uint4*>(op.xq[nt] + 64 * s) : make_uint4(0u, 0u, 0u, 0u);
    w.xs[nt] = op.xs[nt] ? *reinterpret_cast<const uint2*>(op.xs[nt] + 8 * s) : make_uint2(0u, 0u);
  }
}

template <int NT>
__device__ __forceinline__ void compute(float (&acc)[NT][4], const Fp4Step<NT>& w, bool odd) {
  const uint4 a = exchange(w.a, odd), b = exchange(w.b, odd);
  const uint32_t sfa0 = prmt(w.slo, w.shi, 0x5140), sfa1 = prmt(w.slo, w.shi, 0x7362);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mma_fp4(acc[nt], a.x, b.x, a.y, b.y, w.x[nt].x, w.x[nt].y, sfa0, w.xs[nt].x);
    mma_fp4(acc[nt], a.z, b.z, a.w, b.w, w.x[nt].z, w.x[nt].w, sfa1, w.xs[nt].y);
  }
}

template <int NT>
__device__ __forceinline__ void run_fp4(float (&acc)[NT][4], const Fp4Op<NT>& op, int s0, int s1, bool wait,
                                        bool do_launch = false) {
  const bool odd = threadIdx.x & 1;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;
  Fp4Step<NT> ring[kPF];
#pragma unroll
  for (int j = 0; j < kPF; ++j)
    if (s0 + j < s1) load_w(ring[j], op, s0 + j);
  if (wait) {
    grid_wait();
    if (do_launch) grid_launch();
  }
#pragma unroll
  for (int j = 0; j < kPF; ++j)
    if (s0 + j < s1) load_x(ring[j], op, s0 + j);
  for (int s = s0; s < s1; s += kPF) {
#pragma unroll
    for (int j = 0; j < kPF; ++j) {
      if (s + j < s1) {
        const Fp4Step<NT> w = ring[j];
        if (s + j + kPF < s1) {
          load_w(ring[j], op, s + j + kPF);
          load_x(ring[j], op, s + j + kPF);
        }
        compute(acc, w, odd);
      }
    }
  }
}

struct Params {
  const __nv_bfloat16* x;        // [M, kH]
  const int* ids;                // [M, topk]
  const float* wts;              // [M, topk]
  const uint8_t *w13, *s13;      // [E, 2*kI, kH/2] ([up; gate]), swizzled [E, 2*kI, kH/16]
  const uint8_t *w2, *s2;        // [E, kH, kI/2], swizzled [E, kH, kI/16]
  const float *alpha1, *alpha2;  // [E]
  const float *gs1, *gs2;        // [1]
  int* plan;
  int* order;     // [P]
  int* counters;  // [32] zeroed between calls
  uint8_t *xq, *xs;  // [M, kH/2], [M, kH/16]
  uint8_t *hq, *hs;  // [P, kI/2], [P, kI/16]
  float* y;          // [P, kH]
  __nv_bfloat16* out;  // [M, kH]
  int M, topk;
};

__global__ void __launch_bounds__(kE) prep_and_quant_kernel(const Params p) {
  const int tid = threadIdx.x;
  const int n = blockDim.x;
  const int lane = tid & 31;

  // Quantize x [M, kH] -> (xq, xs) in parallel across all 256 threads.
  const float gs1 = __ldg(p.gs1);
  const int total_groups = p.M * (kH / 16);
  for (int i = tid; i < total_groups; i += n) {
    const int m = i / (kH / 16);
    quant_group_bf16(p.x + static_cast<size_t>(m) * kH, i % (kH / 16), gs1,
                     p.xq + static_cast<size_t>(m) * (kH / 2),
                     p.xs + static_cast<size_t>(m) * (kH / 16));
  }

  // Build active-expert plan, skipping any pair with wt == 0.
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
__device__ __forceinline__ void up_swiglu_warp(
    const uint8_t* w13, const uint8_t* s13, int R0,
    const uint8_t* xq, const uint8_t* xs, const int* list, int topk, int cols,
    float alpha, float gs2, uint8_t* hq, uint8_t* hs,
    float (*hsm_u)[kMaxRows + 1], float (*hsm_g)[kMaxRows + 1]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  Fp4Op<NT> op;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int c = nt * 8 + g;
    const int r = c < cols ? (list[c] / topk) : -1;
    op.xq[nt] = r >= 0 ? xq + static_cast<size_t>(r) * (kH / 2) + 16 * t : nullptr;
    op.xs[nt] = r >= 0 ? xs + static_cast<size_t>(r) * (kH / 16) : nullptr;
  }

  // Up projection: rows [0, kI)
  op.rg = w13 + static_cast<size_t>(R0 + g) * (kH / 2) + 16 * t;
  op.rg8 = op.rg + 8 * (kH / 2);
  op.sr = s13 + swz_row(R0 + g + 8 * (t & 1), kH / 16);
  float acc_u[NT][4];
  run_fp4<NT>(acc_u, op, 0, kH / 128, false);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) hsm_u[g + 8 * (i >> 1)][nt * 8 + 2 * t + (i & 1)] = acc_u[nt][i];

  // Gate projection: rows [kI, 2*kI)
  const int Rg = R0 + kI;
  op.rg = w13 + static_cast<size_t>(Rg + g) * (kH / 2) + 16 * t;
  op.rg8 = op.rg + 8 * (kH / 2);
  op.sr = s13 + swz_row(Rg + g + 8 * (t & 1), kH / 16);
  float acc_g[NT][4];
  run_fp4<NT>(acc_g, op, 0, kH / 128, false);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) hsm_g[g + 8 * (i >> 1)][nt * 8 + 2 * t + (i & 1)] = acc_g[nt][i];

  __syncwarp();
  const int c = lane >> 1, h = lane & 1;
  if (c < cols) {
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float gv = hsm_g[i][c] * alpha;
      const float uv = hsm_u[i][c] * alpha;
      const float sv = gv * __fdiv_rn(1.f, 1.f + expf(-gv));
      v[i] = bf16r(sv * uv);
    }
    uint32_t lo, hi;
    const uint8_t sf = quant16(v, gs2, lo, hi);
    const int q = list[c];
    const int st = R0 / 128, G = (R0 % 128) / 16;
    reinterpret_cast<uint32_t*>(hq + static_cast<size_t>(q) * (kI / 2) + 64 * st)[code_word(G, h)] = h ? hi : lo;
    if (h == 0) hs[static_cast<size_t>(q) * (kI / 16) + 8 * st + scale_byte(G)] = sf;
  }
  __syncwarp();
}

__global__ void __launch_bounds__(kWarps * 32) up_swiglu_kernel(const Params p) {
  grid_wait();
  __shared__ float hsm_u[kWarps][16][kMaxRows + 1];
  __shared__ float hsm_g[kWarps][16][kMaxRows + 1];
  const int warp = threadIdx.x >> 5;
  const int b = blockIdx.x;
  constexpr int kTilesI = kI / kBlockRows;  // 8 blocks per distinct expert
  const int d = b / kTilesI;
  if (d >= p.plan[0]) return;
  const int e = p.plan[kPlanExp + d];
  const int s0 = p.plan[kPlanStart + d];
  const int n = p.plan[kPlanStart + d + 1] - s0;
  const int R0 = (b % kTilesI) * kBlockRows + warp * 16;
  const uint8_t* w13 = p.w13 + static_cast<size_t>(e) * (2 * kI) * (kH / 2);
  const uint8_t* s13 = p.s13 + static_cast<size_t>(e) * (2 * kI) * (kH / 16);
  const float alpha = __ldg(p.alpha1 + e);
  const float gs2 = __ldg(p.gs2);
  for (int base = 0; base < n; base += kMaxRows) {
    const int cols = min(kMaxRows, n - base);
    const int* list = p.order + s0 + base;
    if (cols <= 8) {
      up_swiglu_warp<1>(w13, s13, R0, p.xq, p.xs, list, p.topk, cols, alpha, gs2, p.hq, p.hs, hsm_u[warp], hsm_g[warp]);
    } else {
      up_swiglu_warp<2>(w13, s13, R0, p.xq, p.xs, list, p.topk, cols, alpha, gs2, p.hq, p.hs, hsm_u[warp], hsm_g[warp]);
    }
  }
}

template <int NT>
__device__ __forceinline__ void down_warp(const Params& p, const uint8_t* w2, const uint8_t* s2, int R0,
                                          const int* list, int cols, float alpha) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  Fp4Op<NT> op;
  op.rg = w2 + static_cast<size_t>(R0 + g) * (kI / 2) + 16 * t;
  op.rg8 = op.rg + 8 * (kI / 2);
  op.sr = s2 + swz_row(R0 + g + 8 * (t & 1), kI / 16);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int c = nt * 8 + g;
    const int q = c < cols ? list[c] : -1;
    op.xq[nt] = q >= 0 ? p.hq + static_cast<size_t>(q) * (kI / 2) + 16 * t : nullptr;
    op.xs[nt] = q >= 0 ? p.hs + static_cast<size_t>(q) * (kI / 16) : nullptr;
  }
  float acc[NT][4];
  run_fp4<NT>(acc, op, 0, kI / 128, false);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = nt * 8 + 2 * t + (i & 1);
      if (c < cols) {
        const int q = list[c];
        p.y[static_cast<size_t>(q) * kH + R0 + g + 8 * (i >> 1)] = acc[nt][i] * alpha * p.wts[q];
      }
    }
}

__global__ void __launch_bounds__(kWarps * 32) down_combine_kernel(const Params p) {
  grid_wait();
  const int d = blockIdx.y;
  const int D = p.plan[0];
  __shared__ int last;
  if (d < D) {
    const int e = p.plan[kPlanExp + d];
    const int s0 = p.plan[kPlanStart + d];
    const int n = p.plan[kPlanStart + d + 1] - s0;
    const int R0 = blockIdx.x * kBlockRows + (threadIdx.x >> 5) * 16;
    const uint8_t* w2 = p.w2 + static_cast<size_t>(e) * kH * (kI / 2);
    const uint8_t* s2 = p.s2 + static_cast<size_t>(e) * kH * (kI / 16);
    const float alpha = __ldg(p.alpha2 + e);
    for (int base = 0; base < n; base += kMaxRows) {
      const int cols = min(kMaxRows, n - base);
      const int* list = p.order + s0 + base;
      if (cols <= 8) down_warp<1>(p, w2, s2, R0, list, cols, alpha);
      else down_warp<2>(p, w2, s2, R0, list, cols, alpha);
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
  size_t plan, order, xq, xs, hq, hs, y, total;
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
  l.xq = take(static_cast<size_t>(M) * (kH / 2));
  l.xs = take(static_cast<size_t>(M) * (kH / 16));
  l.hq = take(P * (kI / 2));
  l.hs = take(P * (kI / 16));
  l.y = take(P * kH * sizeof(float));
  l.total = at;
  return l;
}

}  // namespace

torch::Tensor qwen4_routed_moe(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor wts,
    torch::Tensor w13,
    torch::Tensor s13,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor alpha1,
    torch::Tensor alpha2,
    torch::Tensor gs1,
    torch::Tensor gs2,
    torch::Tensor scratch,
    torch::Tensor counters) {
  const int M = static_cast<int>(x.size(0));
  const int topk = static_cast<int>(ids.size(1));
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == at::kBFloat16 && x.size(1) == kH, "x: bf16 [M, 2048]");
  TORCH_CHECK(M >= 1 && M <= kMaxRows && topk >= 1 && topk <= kMaxTopk, "M in 1..16, topk in 1..8");
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dtype() == at::kInt, "ids: int32");
  TORCH_CHECK(wts.is_cuda() && wts.is_contiguous() && wts.dtype() == at::kFloat, "wts: fp32");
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
  p.s13 = reinterpret_cast<const uint8_t*>(s13.data_ptr());
  p.w2 = reinterpret_cast<const uint8_t*>(w2.data_ptr());
  p.s2 = reinterpret_cast<const uint8_t*>(s2.data_ptr());
  p.alpha1 = alpha1.data_ptr<float>();
  p.alpha2 = alpha2.data_ptr<float>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.plan = reinterpret_cast<int*>(base + lay.plan);
  p.order = reinterpret_cast<int*>(base + lay.order);
  p.counters = counters.data_ptr<int>();
  p.xq = base + lay.xq;
  p.xs = base + lay.xs;
  p.hq = base + lay.hq;
  p.hs = base + lay.hs;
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

int64_t qwen4_moe_scratch_bytes(int64_t max_rows) {
  return static_cast<int64_t>(compute_layout(static_cast<int>(max_rows)).total);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qwen4_routed_moe", &qwen4_routed_moe, "SM120/121 Qwen4 SwiGLU NVFP4 routed MoE (1..16 rows)");
  m.def("qwen4_moe_scratch_bytes", &qwen4_moe_scratch_bytes, "Scratch buffer bytes for qwen4_routed_moe");
}
