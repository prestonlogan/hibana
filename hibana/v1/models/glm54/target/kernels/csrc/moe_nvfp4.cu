// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hibana Authors
// Adapted from abdelfattah-lab/sharar, Hibana, e082556915e040cdd301af64d8b68b3165254f55.
// Original: hibana/kernels/csrc/nvfp4_moe.cu. See moe_LICENSE.txt.

// GLM-5.4 decoded and verified rows on GB10, E=256, H=6144, I=2048 or 512.
// Differences from Hibana: 8-column passes for the wide activations, a ring
// of down weights to bound live registers at I=2048, once-per-row input
// quantization, and an ordered FP32 top-8 reduction. The shared expert
// remains outside this extension.
//
// One (row, slot) pair computes NVFP4(x) -> BF16 [up, gate] -> BF16
// SiLU(gate) * up -> NVFP4(h) -> BF16 down. Accumulate K in increasing
// 64-element chunks and use the same fast-math reciprocal as CUTLASS.
// Each block finds the distinct experts with a bitmap. All of an expert's
// pairs reuse its streamed weight tiles. Both grids are graph-capturable.
// Dependent launch lets the down kernel prefetch its first weights before
// the up kernel finishes writing h. The final reduction waits for all pairs.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

#include "moe_nvfp4.cuh"

namespace {

using namespace nvfp4;

constexpr int kStepK = 128;              // K one 16-byte load of a weight row covers: two m16n8k64 MMAs
constexpr int kPass = 8;
constexpr int kMaxRows = 8;

template <int Width, int WarpsPerBlock, int UpRingSteps = 6>
struct Glm {
  static constexpr int Warps = WarpsPerBlock, BlockRows = Warps * 16;
  static constexpr int UpRing = UpRingSteps;
  static constexpr int DownRing = Width == 2048 ? 8 : 4;
  static constexpr int E = 256, H = 6144, I = Width, TOPK = 8;
};

// The call's plan, in every block's shared memory: the bitmap of the experts the ids name, and D, how many.
template <class S>
struct Plan {
  unsigned used[S::E / 32];
  int D;
};

// up's static shared memory
template <class S>
struct UpShared {
  float h[S::Warps][16][kPass + 1];  // the epilogue's tile, per warp: its 16 features x a pass's pairs
  Plan<S> plan;
  int count;
};

// What a shape sets: step counts, grids, and up's shared-memory layout.
template <class S>
struct Tiles {
  static constexpr int kUpSteps = S::H / kStepK, kDownSteps = S::I / kStepK;
  static constexpr int kUpBlocks = S::I / S::BlockRows, kDownBlocks = S::H / S::BlockRows;
  // a quantized x row's codes: a stride of 16 banks puts the two rows a quarter-warp reads in disjoint bank halves
  static constexpr int kPacked = S::H / 2 + S::H / 16;
  static constexpr int kXRow = kPacked + 64;
  static constexpr int kMaxPairs = kMaxRows * S::TOPK;
  // One pass of packed input rows plus the pair list.
  static constexpr int kUpDynamicMax = kPass * kXRow + 4 * kMaxPairs;
  static_assert(S::H % S::BlockRows == 0 && S::I % S::BlockRows == 0, "whole CTA tiles");
  static_assert(S::H % kStepK == 0 && S::I % kStepK == 0, "K of both GEMMs in whole 128-k steps");
  static_assert(S::E % 32 == 0, "the plan bitmap in whole words");
  static_assert(kUpSteps % S::UpRing == 0, "up's ring refills in whole rounds");
  static_assert(kDownSteps % S::DownRing == 0, "down's ring refills in whole rounds");
  static_assert((kXRow / 4) % 32 == 16 && kXRow % 16 == 0, "x rows: 16-byte reads, two rows per bank half");
  static_assert(kUpDynamicMax + sizeof(UpShared<S>) <= 48 * 1024, "up at kMaxRows fits the default per-block shared memory");
};

struct Params {
  const __nv_bfloat16* x;              // [M, H]
  uint8_t* packed;                     // [M, H * 9/16], codes followed by scales
  const int* ids;                      // [P] = [M, k]
  const uint8_t *w13, *s13, *w2, *s2;  // [E, 2I, H/2], swizzled [E, 2I, H/16]; [E, H, I/2], swizzled [E, H, I/16]
  const float *g1, *g2;                // [E] dequantization scales
  const float *a13, *a2;               // [1] activation global scales (1 / input_scale)
  uint8_t *hq, *hs;                    // h: [P, I/2] codes, [P, I/16] scales
  __nv_bfloat16* y;                    // [P, H]
  int P, pass_pairs;                   // pairs and pairs per pass
};

// ---------------------------------------------------------------- fragments

// A weight row's 128-k step to the MMA's A fragments. Lane (g, t) loads 16 contiguous bytes of the row, words
// v[j] = k 32t + 8j ..; a 4x4 word transpose among the quad's lanes leaves word i of lane t = word t of lane i:
// (k 8t, k 32 + 8t) of the step's first MMA, then the same of its second.
__device__ __forceinline__ uint4 quad_transpose(uint4 v, int t) {
  const bool hb = t & 2, lb = t & 1;
  // lanes t, t ^ 2 swap blocks: keep words 2 hb, 2 hb + 1, take the partner's
  uint32_t k0 = hb ? v.z : v.x, k1 = hb ? v.w : v.y;
  uint32_t r0 = __shfl_xor_sync(0xffffffffu, hb ? v.x : v.z, 2);
  uint32_t r1 = __shfl_xor_sync(0xffffffffu, hb ? v.y : v.w, 2);
  // now u[b][w] = word 2 hb + w of lane 2 b + lb: b == hb is k, else r
  const uint32_t u00 = hb ? r0 : k0, u01 = hb ? r1 : k1, u10 = hb ? k0 : r0, u11 = hb ? k1 : r1;
  // lanes t, t ^ 1: send u[b][!lb], take the partner's u[b][lb]
  const uint32_t s0 = __shfl_xor_sync(0xffffffffu, lb ? u00 : u01, 1);
  const uint32_t s1 = __shfl_xor_sync(0xffffffffu, lb ? u10 : u11, 1);
  const uint32_t m0 = lb ? u01 : u00, m1 = lb ? u11 : u10;  // rows lb, 2 + lb
  return lb ? make_uint4(s0, m0, s1, m1) : make_uint4(m0, s0, m1, s1);
}

// Activation rows in fragment order: per 128-k step 64 bytes of codes, lane t's B fragments of the step's two MMAs at
// 16 t (the codes of k 8t.., 32 + 8t.., 64 + 8t.., 96 + 8t.., eight each), and 8 bytes of scales per step in group
// order, so a lane reads a step's B operand as one 16-byte word and its scales as one 8-byte word. code_word(q): the
// word of a step holding k 8q .. 8q + 7.
__device__ __forceinline__ int code_word(int q) { return 4 * (q & 3) + 2 * (q >> 3) + ((q >> 2) & 1); }

// Quantizes 16 values, group G of an activation row (codes, scales), into that order. The one writer of x's quantized
// rows and of h.
__device__ __forceinline__ void store_group(uint8_t* codes, uint8_t* scales, int G, const float (&v)[16], float gs) {
  uint32_t lo, hi;
  scales[G] = quant16(v, gs, lo, hi);
  uint32_t* step = reinterpret_cast<uint32_t*>(codes + 64 * (G >> 3));
  step[code_word(2 * (G & 7))] = lo;
  step[code_word(2 * (G & 7) + 1)] = hi;
}

// ---------------------------------------------------------------- programmatic dependent launch

// Both are no-ops in a kernel launched without the attribute.
__device__ __forceinline__ void grid_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void grid_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

template <class S, class F>
void launch_pdl(F kernel, dim3 grid, int smem, cudaStream_t stream, const Params& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(S::Warps * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2] = {};
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if constexpr (S::UpRing == 8) {
    // Prefer the largest L1 split for the one-warp TP4 up projection.
    // The launch still reserves enough shared memory for all packed rows.
    attr[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    attr[1].val.sharedMemCarveout = 0;
    cfg.numAttrs = 2;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p));
}

// ---------------------------------------------------------------- the plan

// The bitmap of the experts the ids name, and D. The OR is the only atomic: it sets bits, so the plan is the same on
// every run.
template <class S>
__device__ __forceinline__ void plan_build(const Params& p, Plan<S>& pl) {
  if (threadIdx.x < S::E / 32) pl.used[threadIdx.x] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < p.P; i += blockDim.x) {
    const int e = __ldg(p.ids + i);
    if (e >= 0 && e < S::E) atomicOr(pl.used + (e >> 5), 1u << (e & 31));
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int d = 0;
#pragma unroll
    for (int w = 0; w < S::E / 32; ++w) d += __popc(pl.used[w]);
    pl.D = d;
  }
  __syncthreads();
}

// The expert of distinct slot d: the d-th set bit, in ascending id.
template <class S>
__device__ __forceinline__ int plan_expert(const Plan<S>& pl, int d) {
  int w = 0;
  for (; w < S::E / 32; ++w) {
    const int c = __popc(pl.used[w]);
    if (d < c) break;
    d -= c;
  }
  return 32 * w + __fns(pl.used[w], 0, d + 1);
}

// The pairs naming e, ascending, into list; their count. Warp 0 compacts by ballot; the block syncs.
__device__ __forceinline__ int plan_pairs(const Params& p, int e, int* list, int* count) {
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    int n = 0;
    for (int i0 = 0; i0 < p.P; i0 += 32) {
      const int i = i0 + lane;
      const bool hit = i < p.P && __ldg(p.ids + i) == e;
      const unsigned b = __ballot_sync(0xffffffffu, hit);
      if (hit) list[n + __popc(b & ((1u << lane) - 1u))] = i;
      n += __popc(b);
    }
    if (lane == 0) *count = n;
  }
  __syncthreads();
  return *count;
}

// ---------------------------------------------------------------- the warp tile: 16 weight rows of one expert

// A lane's view of its warp's 16 rows: rows g and g + 8 at byte 16 t, and the scales of row g + 8 (t % 2), the
// layout of the MMA's A scale operand.
struct WeightRows {
  const uint8_t *row, *row8, *scale;
};

// Lane (g, t)'s view of rows r and r + 8 (r = R0 + g of some expert) of a layer's experts stacked as one matrix
// [E * rows, K]: codes w, K / 2 bytes a row, and scales s. An expert's rows are whole 128-row scale tiles.
__device__ __forceinline__ WeightRows weight_rows(const uint8_t* w, const uint8_t* s, int r, int t, int K) {
  return {w + static_cast<size_t>(r) * (K / 2) + 16 * t, w + static_cast<size_t>(r + 8) * (K / 2) + 16 * t,
          s + swz_row(r + 8 * (t & 1), K / 16)};
}

// One 128-k step of those rows: 16 bytes of each, and the scale word of each of the step's two 64-k chunks.
struct WeightStep {
  uint4 a, b;
  uint32_t s0, s1;
};

// Weights are read once a call: streamed past the caches (`ld.global.cs`).
__device__ __forceinline__ void load_step(WeightStep& w, const WeightRows& rows, int s) {
  w.a = __ldcs(reinterpret_cast<const uint4*>(rows.row + 64 * s));
  w.b = __ldcs(reinterpret_cast<const uint4*>(rows.row8 + 64 * s));
  w.s0 = __ldcs(reinterpret_cast<const unsigned int*>(rows.scale + (2 * s) * 512));
  w.s1 = __ldcs(reinterpret_cast<const unsigned int*>(rows.scale + (2 * s + 1) * 512));
}

// One step of 16 weight rows against NT n8 tiles of activations (b: a lane's codes of the step, bs: their scales),
// the two 64-k chunks in ascending order.
template <int NT>
__device__ __forceinline__ void mma_step(float (&acc)[NT][4], const WeightStep& w, const uint4 (&b)[NT],
                                         const uint2 (&bs)[NT], int t) {
  const uint4 a = quad_transpose(w.a, t), a8 = quad_transpose(w.b, t);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mma_fp4(acc[nt], a.x, a8.x, a.y, a8.y, b[nt].x, b[nt].y, w.s0, bs[nt].x);
    mma_fp4(acc[nt], a.z, a8.z, a.w, a8.w, b[nt].z, b[nt].w, w.s1, bs[nt].y);
  }
}

// Quantize x once. All weight tiles reuse its small, cache-resident fragments.
template <class S>
__global__ void quant_kernel(const Params p) {
  const int row = blockIdx.y;
  const int group = blockIdx.x * blockDim.x + threadIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(p.x + row * S::H + 16 * group);
  const uint4 v0 = __ldg(src), v1 = __ldg(src + 1);
  const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
  const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
  float v[16];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] = __bfloat162float(b0[k]);
    v[8 + k] = __bfloat162float(b1[k]);
  }
  uint8_t* packed = p.packed + row * Tiles<S>::kPacked;
  store_group(packed, packed + S::H / 2, group, v, __ldg(p.a13));
}

// ---------------------------------------------------------------- up

// One warp's 16 features R0 .. R0 + 15 of expert e for a pass of `cols` pairs (`list`), their x rows quantized in
// xq / xs by column. ring[j] = {up, gate} of step j, already requested.
template <class S, int NT>
__device__ __forceinline__ void up_warp(const Params& p, int e, int R0, const WeightRows& up, const WeightRows& gate,
                                        WeightStep (&ring)[S::UpRing][2], const uint8_t* xq, const uint8_t* xs,
                                        const int* list, int cols, float (*tile)[kPass + 1]) {
  using T = Tiles<S>;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int col[NT];  // the pass column of this lane's B fragment; past the pass's pairs, column 0 (computed, not stored)
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) col[nt] = nt * 8 + g < cols ? nt * 8 + g : 0;
  float au[NT][4] = {}, ag[NT][4] = {};
  for (int s = 0; s < T::kUpSteps; s += S::UpRing) {
#pragma unroll
    for (int j = 0; j < S::UpRing; ++j) {
      const WeightStep u = ring[j][0], gt = ring[j][1];
      if (s + j + S::UpRing < T::kUpSteps) {
        load_step(ring[j][0], up, s + j + S::UpRing);
        load_step(ring[j][1], gate, s + j + S::UpRing);
      }
      uint4 b[NT];
      uint2 bs[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        b[nt] = *reinterpret_cast<const uint4*>(xq + col[nt] * T::kXRow + 64 * (s + j) + 16 * t);
        bs[nt] = *reinterpret_cast<const uint2*>(xs + col[nt] * T::kXRow + 8 * (s + j));
      }
      mma_step<NT>(au, u, b, bs, t);
      mma_step<NT>(ag, gt, b, bs, t);
    }
  }
  // TRT's doActivation: bf16(g1 acc) for up and gate (the GEMM's output), then bf16(SiLU(gate) * up), CUTLASS's SiLu
  const float alpha = __ldg(p.g1 + e);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float u = bf16r(alpha * au[nt][i]), z = bf16r(alpha * ag[nt][i]);
      tile[g + 8 * (i >> 1)][nt * 8 + 2 * t + (i & 1)] = bf16r(z * (1.f / (1.f + expf(-z))) * u);
    }
  __syncwarp();
  // a lane a pair: its 16 features here are group R0 / 16 of its h
  if (lane < cols) {
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = tile[i][lane];
    const size_t q = list[lane];
    store_group(p.hq + q * (S::I / 2), p.hs + q * (S::I / 16), R0 / 16, v, __ldg(p.a2));
  }
  __syncwarp();
}

template <class S>
__global__ void __launch_bounds__(S::Warps * 32) up_kernel(const Params p) {
  using T = Tiles<S>;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* xq = smem;
  uint8_t* xs = xq + S::H / 2;
  int* list = reinterpret_cast<int*>(xq + p.pass_pairs * T::kXRow);
  __shared__ UpShared<S> sh;
  Plan<S>& pl = sh.plan;
  grid_wait();  // the ids
  grid_launch();
  plan_build(p, pl);
  const int warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const int R0 = S::BlockRows * blockIdx.x + 16 * warp;
  for (int d = blockIdx.y; d < pl.D; d += gridDim.y) {
    const int e = plan_expert(pl, d);
    const int r = e * (2 * S::I) + R0 + g;  // this lane's up row; its gate row is I further
    const WeightRows up = weight_rows(p.w13, p.s13, r, t, S::H), gate = weight_rows(p.w13, p.s13, r + S::I, t, S::H);
    WeightStep ring[S::UpRing][2];
    auto fill_ring = [&] {
#pragma unroll
      for (int j = 0; j < S::UpRing; ++j) {
        load_step(ring[j][0], up, j);
        load_step(ring[j][1], gate, j);
      }
    };
    // The eight-step TP4 ring fits in registers if filled after finding
    // the pairs. Keep the shorter ring in flight during that search.
    if constexpr (S::UpRing == 6) fill_ring();
    const int n = plan_pairs(p, e, list, &sh.count);
    for (int base = 0; base < n; base += p.pass_pairs) {
      if (S::UpRing == 8 || base > 0) fill_ring();
      const int cols = min(p.pass_pairs, n - base);
      for (int i = threadIdx.x; i < cols * (T::kPacked / 16); i += blockDim.x) {
        const int c = i / (T::kPacked / 16), off = i % (T::kPacked / 16);
        const int row = list[base + c] / S::TOPK;
        const uint4* src = reinterpret_cast<const uint4*>(p.packed + row * T::kPacked) + off;
        uint4* dst = reinterpret_cast<uint4*>(xq + c * T::kXRow) + off;
        *dst = __ldg(src);
      }
      __syncthreads();
      up_warp<S, 1>(p, e, R0, up, gate, ring, xq, xs, list + base, cols, sh.h[warp]);
      __syncthreads();  // xq, list reused
    }
  }
}

// ---------------------------------------------------------------- down

template <class S>
__device__ __forceinline__ void down_warp(const Params& p, int e, int R0, const WeightRows& rows,
                                          WeightStep (&ring)[S::DownRing], const int* list, int cols) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const size_t q = list[g < cols ? g : 0];
  const uint8_t* hq = p.hq + q * (S::I / 2) + 16 * t;
  const uint8_t* hs = p.hs + q * (S::I / 16);
  float acc[1][4] = {};
  for (int base = 0; base < Tiles<S>::kDownSteps; base += S::DownRing) {
#pragma unroll
    for (int j = 0; j < S::DownRing; ++j) {
      const int s = base + j;
      const WeightStep w = ring[j];
      if (s + S::DownRing < Tiles<S>::kDownSteps) load_step(ring[j], rows, s + S::DownRing);
      const uint4 b[1] = {__ldcg(reinterpret_cast<const uint4*>(hq + 64 * s))};
      const uint2 bs[1] = {__ldcg(reinterpret_cast<const uint2*>(hs + 8 * s))};
      mma_step<1>(acc, w, b, bs, t);
    }
  }
  const float alpha = __ldg(p.g2 + e);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = 2 * t + (i & 1);
    if (c < cols)
      p.y[static_cast<size_t>(list[c]) * S::H + R0 + g + 8 * (i >> 1)] = __float2bfloat16_rn(alpha * acc[0][i]);
  }
}

template <class S>
__global__ void __launch_bounds__(S::Warps * 32) down_kernel(const Params p) {
  extern __shared__ __align__(16) int dlist[];  // [P]
  __shared__ Plan<S> pl;
  __shared__ int count;
  plan_build(p, pl);
  const int warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const int R0 = S::BlockRows * blockIdx.x + 16 * warp;
  bool waited = false;
  for (int d = blockIdx.y; d < pl.D; d += gridDim.y) {
    const int e = plan_expert(pl, d);
    const WeightRows rows = weight_rows(p.w2, p.s2, e * S::H + R0 + g, t, S::I);
    WeightStep ring[S::DownRing];
    auto fill_ring = [&] {
#pragma unroll
      for (int s = 0; s < S::DownRing; ++s) load_step(ring[s], rows, s);
    };
    fill_ring();
    const int n = plan_pairs(p, e, dlist, &count);
    if (!waited) {
      grid_wait();  // up's h
      grid_launch();
      waited = true;
    }
    for (int base = 0; base < n; base += kPass) {
      const int cols = min(kPass, n - base);
      if (base) fill_ring();
      down_warp<S>(p, e, R0, rows, ring, dlist + base, cols);
    }
    __syncthreads();  // dlist reused
  }
}

// Reduce in ascending slot order, rounding only the final result to BF16.
// The caller adds the shared expert outside this kernel.
template <class S>
__global__ void finish_kernel(const __nv_bfloat16* pairs, const int* ids,
                              const float* weights, __nv_bfloat16* out) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  float total = 0.f;
#pragma unroll
  for (int slot = 0; slot < S::TOPK; ++slot) {
    const int q = row * S::TOPK + slot;
    if (static_cast<unsigned>(ids[q]) < S::E)
      total = fmaf(weights[q], __bfloat162float(pairs[q * S::H + col]), total);
  }
  out[row * S::H + col] = __float2bfloat16_rn(total);
}

// ---------------------------------------------------------------- host

void check(const torch::Tensor& t, at::ScalarType dt, int64_t bytes, const char* what, int alignment = 16) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt && t.nbytes() == static_cast<size_t>(bytes) &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0,
              "nvfp4_moe: ", what);
}

void check_scalar(const torch::Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.numel() == 1, "nvfp4_moe: ", what, " is one fp32");
}

template <class T>
const T* ptr(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }

template <class S>
torch::Tensor run(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& w13, const torch::Tensor& s13,
                  const torch::Tensor& w2, const torch::Tensor& s2, const torch::Tensor& g1, const torch::Tensor& g2,
                  const torch::Tensor& a13, const torch::Tensor& a2, const torch::Tensor& weights) {
  using T = Tiles<S>;
  constexpr int64_t E = S::E, H = S::H, I = S::I;
  const int64_t M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= kMaxRows, "nvfp4_moe: 1 to ", kMaxRows, " rows, not ", M);
  check(x, at::kBFloat16, M * H * 2, "x is contiguous bf16 [M, H]");
  TORCH_CHECK(ids.dim() == 2 && ids.size(0) == M && ids.size(1) == S::TOPK,
              "nvfp4_moe: ids [M, 8]");
  const int64_t P = M * S::TOPK;
  check(ids, at::kInt, P * 4, "ids is contiguous int32 [M, k]", alignof(int));
  check(weights, at::kFloat, P * 4, "weights is contiguous fp32 [M, 8]", alignof(float));
  check(w13, at::kByte, E * 2 * I * H / 2, "w13 is [E, 2I, H/2] bytes");
  check(s13, at::kInt, E * 2 * I * H / 16, "s13 is [E, 2I, H/16] bytes");
  check(w2, at::kByte, E * H * I / 2, "w2 is [E, H, I/2] bytes");
  check(s2, at::kInt, E * H * I / 16, "s2 is [E, H, I/16] bytes");
  // TP4 calibration rows have 514 floats. Odd rows are offset by eight bytes.
  check(g1, at::kFloat, E * 4, "g1 is fp32 [E]", alignof(float));
  check(g2, at::kFloat, E * 4, "g2 is fp32 [E]", alignof(float));
  check_scalar(a13, "a13");
  check_scalar(a2, "a2");
  const int max_experts = static_cast<int>(P);
  const auto bytes = x.options().dtype(at::kByte);
  auto packed = torch::empty({M, T::kPacked}, bytes);
  auto hq = torch::empty({P, I / 2}, bytes);
  auto hs = torch::empty({P, I / 16}, bytes);
  auto y = torch::empty({P, H}, x.options());
  Params p{};
  p.x = ptr<__nv_bfloat16>(x);
  p.packed = packed.data_ptr<uint8_t>();
  p.ids = ptr<int>(ids);
  p.w13 = ptr<uint8_t>(w13);
  p.s13 = ptr<uint8_t>(s13);
  p.w2 = ptr<uint8_t>(w2);
  p.s2 = ptr<uint8_t>(s2);
  p.g1 = ptr<float>(g1);
  p.g2 = ptr<float>(g2);
  p.a13 = ptr<float>(a13);
  p.a2 = ptr<float>(a2);
  p.hq = hq.data_ptr<uint8_t>();
  p.hs = hs.data_ptr<uint8_t>();
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.P = static_cast<int>(P);
  // GLM routes to distinct experts within a row.
  p.pass_pairs = static_cast<int>(std::min<int64_t>(kPass, M));
  const int up_smem = p.pass_pairs * T::kXRow + p.P * 4;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  quant_kernel<S><<<dim3(H / (16 * 128), M), 128, 0, stream>>>(p);
  launch_pdl<S>(up_kernel<S>, dim3(T::kUpBlocks, max_experts), up_smem, stream, p);
  using Down = Glm<I, 4>;
  launch_pdl<Down>(down_kernel<Down>, dim3(Tiles<Down>::kDownBlocks, max_experts), p.P * 4, stream, p);
  auto out = torch::empty_like(x);
  finish_kernel<S><<<dim3(H / 128, M), 128, 0, stream>>>(
      p.y, p.ids, ptr<float>(weights), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

template <bool Prefetch8>
torch::Tensor moe(torch::Tensor x, torch::Tensor ids, torch::Tensor w13, torch::Tensor s13, torch::Tensor w2,
                  torch::Tensor s2, torch::Tensor g1, torch::Tensor g2, torch::Tensor a13, torch::Tensor a2,
                  torch::Tensor weights) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 6144 && x.is_cuda(), "Expected CUDA x [M, 6144]");
  TORCH_CHECK(w2.dim() == 3 && w2.size(0) == 256 && w2.size(1) == 6144, "Expected w2 [256, 6144, I/2]");
  TORCH_CHECK(ids.sizes() == weights.sizes(), "Expected matching routing ids and weights");
  for (const auto* t : {&ids, &weights, &w13, &s13, &w2, &s2, &g1, &g2, &a13, &a2})
    TORCH_CHECK(t->device() == x.device(), "Expected all tensors on the same CUDA device");
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t inter = w2.size(2) * 2;
  // Use a four-warp block for single-row decode. Verification stages more
  // packed rows per block and benefits from independent single-warp tiles.
  if (inter == 2048) {
    if (x.size(0) == 1)
      return run<Glm<2048, 4>>(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, weights);
    return run<Glm<2048, 1>>(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, weights);
  }
  if (inter == 512) {
    if (x.size(0) == 1)
      return run<Glm<512, 4>>(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, weights);
    if (Prefetch8 && x.size(0) >= 4)
      return run<Glm<512, 1, 8>>(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, weights);
    return run<Glm<512, 1>>(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, weights);
  }
  TORCH_CHECK(false, "Expected intermediate size 2048 or 512, got ", inter);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe", &moe<false>, "GLM-5.4 NVFP4 top-8 routed sum for up to 8 rows (SM120/121)");
  m.def("moe8", &moe<true>, "TP4 eight-step prefetch for GLM-5.4 NVFP4 (SM120/121)");
}
