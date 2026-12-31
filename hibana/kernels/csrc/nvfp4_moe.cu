// The routed NVFP4 experts of one MoE layer, for decode and verify calls of at most kMaxRows rows, SM120/SM121.
// Built once per expert shape (`Qwen4Shape`, `FlashNextShape`). `moe` picks the shape from x's hidden size and the
// expert count.
//
// WHAT IT COMPUTES
// Inputs:
//   x [M, H] BF16.
//   ids [M, k] int32: the router's choice, k <= Shape::TOPK.
//   The layer's experts as `MoeLayer` packs the checkpoint:
//     w13 [E, 2I, H/2]: per expert I up rows, then I gate rows.
//     w2 [E, H, I/2].
//     Two E2M1 codes a byte, low nibble first.
//     Block scales s13 / s2: E4M3, one per 16 codes along K, in CUTLASS's SM120 128x4 interleave.
//     Per-expert dequantization scales g1 / g2 [E] and the layer's activation scales a13 / a2.
// For every pair q = r * k + j whose expert e = ids[r, j] lies in [0, E):
//   xq   = NVFP4(x[r]; a13)                    16-value groups, an E4M3 scale each, global scale a13
//   up   = bf16(g1[e] * (Up_e   . xq))         FP32 accumulation on the tensor core
//   gate = bf16(g1[e] * (Gate_e . xq))
//   h    = NVFP4(bf16(SiLU(gate) * up); a2)    I values
//   y[q] = bf16(g2[e] * (Down_e . h))          H values, BF16
// A pair whose id is outside [0, E) is a slot the routing left empty. It names no expert, and its row of y is not
// written.
// The layer's output is formed after this file, by `flashnext_fused.moe_combine_pairs`:
//   out[r] = bf16(bf16(sum_j w[r, j] * y[r * k + j]) + sigmoid(x[r] . g) * shared[r])
// The sum runs over the named pairs in ascending j. So the layer computes
//   y_r = sum_j w_j Down_e(SiLU(Gate_e x) * Up_e x) + the gated shared expert.
// Every rounding step is the one FlashInfer's CUTLASS fused MoE takes (TensorRT-LLM's expandInputRows, the two grouped
// GEMMs, doActivation, and the finalize without the fused atomic scatter). The result is that path's bit for bit, per
// pair and per layer (tests/gpu/test_flashnext_fused.py).
//
// THREE STAGES, TWO LAUNCHES
//   plan  Runs in every block of both launches. The call's distinct experts are a bitmap of the ids in shared memory,
//         read in ascending expert id. Block row blockIdx.y takes distinct experts blockIdx.y, blockIdx.y + gridDim.y,
//         ... An expert's pairs are the ascending q with ids[q] == e. There is no plan buffer and no extra launch.
//         Every block derives the same plan from the ids, so how the work splits never depends on timing.
//   up    grid (I / kBlockRows, max_experts). A block owns kBlockRows intermediate features of one distinct expert at
//         a time, 16 for each of its kWarps warps. It reads those up rows and the matching gate rows of w13 once for
//         all of the expert's pairs. Each pass takes up to kPass pairs and first quantizes their x rows into shared
//         memory. The epilogue applies g1, SiLU-mul and the a2 quantization in registers. A warp's 16 features of one
//         pair are exactly one block-scale group of h, so no step crosses warps.
//         Reads ids, x, w13, s13, g1, a13, a2. Writes hq [P, I/2] and hs [P, I/16] for the named pairs (P = M * k), in
//         the activation fragment order (`code_word`).
//   down  grid (H / kBlockRows, max_experts). A block owns kBlockRows output features of one distinct expert. It loads
//         those rows of w2, all of K, into registers. Then, pass by pass (kPass pairs a pass), it reads the pairs' h
//         and writes their rows of y. Reads ids, w2, s2, g2, hq, hs. Writes y [P, H] BF16 for the named pairs.
// blockIdx.y strides over the distinct experts, so any `max_experts` >= 1 gives the same bits. The caller sets it to
// the most distinct experts the call can name, so that each expert gets its own block row.
//
// LAUNCH PROPERTIES
// - Programmatic dependent launch:
//   - up waits (griddepcontrol.wait) before it reads the ids. The routing kernel launched before it writes them. up
//     then lets down launch.
//   - down plans and loads its first expert's weights before it waits for up's h, so its weight reads overlap up's
//     tail.
//   - down may read the ids before its wait. They are the routing kernel's output, not up's. down starts only after
//     every up block has passed its own wait, so the ids are complete and visible. This holds while the kernel
//     launched right before up is the routing kernel, or a later kernel launched without the attribute.
// - Graph-capturable:
//   - The grids depend only on M, k and `max_experts`, which are host values.
//   - There is no host synchronization.
//   - hq, hs and y come from the caching allocator: a graph's pool when the call is captured.
// - Deterministic: one thread writes each output element, and every sum runs in a fixed order. The only atomic is the
//   bitwise OR that builds the plan bitmap.
// - Row limit kMaxRows:
//   - up's shared memory holds the call's pair list and one pass's quantized x rows. Their sizes are fixed at compile
//     time for kMaxRows rows at the shape's TOPK, within the default per-block limit (static_assert in Tiles).
//   - Which calls take this kernel is the caller's choice (`nvfp4_moe.SHAPES[...].max_rows`). Prefill and larger calls
//     go to CUTLASS.
//
// BITS
// The tensor core takes K in CUTLASS's order: one m16n8k64 MMA (kind::mxf4nvf4, scale_vec::4X, UE4M3 scales) per
// contiguous 64-k chunk, the chunks in ascending order into one FP32 accumulator, so the sums round where CUTLASS's do.
// SM120 has no larger MMA, so CUTLASS issues this same instruction. csrc/nemotron_moe.cu permutes the 16-k groups
// inside a 128-k step instead, which saves shuffles but sums K in another order: it could not match CUTLASS.
//
// Built with --use_fast_math, like FlashInfer's JIT, so the epilogue's exp, division, flush to zero and contractions
// compile as TensorRT-LLM's do.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

#include "nvfp4.cuh"

namespace {

using namespace nvfp4;

constexpr int kWarps = 4;                // warps a block; each owns 16 weight rows (the MMA's M)
constexpr int kBlockRows = kWarps * 16;  // weight rows a block owns: up's features or down's outputs
constexpr int kStepK = 128;              // K one 16-byte load of a weight row covers: two m16n8k64 MMAs
constexpr int kPass = 16;                // pairs of one expert per pass: the B operand's two n8 tiles
constexpr int kUpRing = 4;               // up: weight steps each warp keeps in flight
// The largest call the shared memory is sized for: four requests verifying ten rows each
constexpr int kMaxRows = 40;

// ---------------------------------------------------------------- shapes

// A layer's routed experts: E experts, H the width up reads and down writes, I the intermediate, TOPK the most experts
// a row names. Both shapes are gated: w13 holds [up; gate], and h = SiLU(gate) * up.
// Qwen4-35B-A3B (whole, TP=2, TP=4).
struct Qwen4Shape { static constexpr int E = 256, H = 2048, I = 512, TOPK = 8; };
struct Qwen4Tp2Shape { static constexpr int E = 256, H = 2048, I = 256, TOPK = 8; };
struct Qwen4Tp4Shape { static constexpr int E = 256, H = 2048, I = 128, TOPK = 8; };
// Qwen3.8-Flash-Next: the same expert structure at E 512, H 2560, I 640, top 10.
struct FlashNextShape { static constexpr int E = 512, H = 2560, I = 640, TOPK = 10; };

// The call's plan, in every block's shared memory: the bitmap of the experts the ids name, and D, how many.
template <class S>
struct Plan {
  unsigned used[S::E / 32];
  int D;
};

// up's static shared memory
template <class S>
struct UpShared {
  float h[kWarps][16][kPass + 1];  // the epilogue's tile, per warp: its 16 features x a pass's pairs
  Plan<S> plan;
  int count;
};

// What a shape sets: step counts, grids, and up's shared-memory layout.
template <class S>
struct Tiles {
  static constexpr int kUpSteps = S::H / kStepK, kDownSteps = S::I / kStepK;
  static constexpr int kUpBlocks = S::I / kBlockRows, kDownBlocks = S::H / kBlockRows;
  // a quantized x row's codes: a stride of 16 banks puts the two rows a quarter-warp reads in disjoint bank halves
  static constexpr int kXRow = S::H / 2 + 64;
  static constexpr int kXScale = S::H / 16 + 8;  // its scales: 8-byte reads stay aligned, rows off a 32-word stride
  static constexpr int kMaxPairs = kMaxRows * S::TOPK;
  // up's dynamic shared memory at its largest: a pass's x rows, their scales, the call's pair list
  static constexpr int kUpDynamicMax = kPass * kXRow + (kPass * kXScale + 15) / 16 * 16 + 4 * kMaxPairs;
  // whole 128-k steps; then also whole 64-row blocks, whole 128-row scale tiles and 4-group scale columns (no padding)
  static_assert(S::H % kStepK == 0 && S::I % kStepK == 0, "K of both GEMMs in whole 128-k steps");
  static_assert(S::E % 32 == 0, "the plan bitmap in whole words");
  static_assert(kUpSteps % kUpRing == 0, "up's ring refills in whole rounds");
  static_assert(kDownSteps <= 8,
                "down holds all of K's WeightSteps in registers (10 per step per lane); a wider I needs a ring like "
                "up's");
  static_assert((kXRow / 4) % 32 == 16 && kXRow % 16 == 0, "x rows: 16-byte reads, two rows per bank half");
  static_assert(kXScale % 8 == 0, "x scales: 8-byte reads");
  static_assert(kUpDynamicMax + sizeof(UpShared<S>) <= 48 * 1024, "up at kMaxRows fits the default per-block shared memory");
};

struct Params {
  const __nv_bfloat16* x;              // [M, H]
  const int* ids;                      // [P] = [M, k]
  const uint8_t *w13, *s13, *w2, *s2;  // [E, 2I, H/2], swizzled [E, 2I, H/16]; [E, H, I/2], swizzled [E, H, I/16]
  const float *g1, *g2;                // [E] dequantization scales
  const float *a13, *a2;               // [1] activation global scales (1 / input_scale)
  uint8_t *hq, *hs;                    // h: [P, I/2] codes, [P, I/16] scales
  __nv_bfloat16* y;                    // [P, H]
  int P, k, pass_pairs;                // pairs, ids' columns, pairs a pass (<= kPass)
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

template <class F>
void launch_pdl(F kernel, dim3 grid, int smem, cudaStream_t stream, const Params& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(kWarps * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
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

// ---------------------------------------------------------------- up

// One warp's 16 features R0 .. R0 + 15 of expert e for a pass of `cols` pairs (`list`), their x rows quantized in
// xq / xs by column. ring[j] = {up, gate} of step j, already requested.
template <class S, int NT>
__device__ __forceinline__ void up_warp(const Params& p, int e, int R0, const WeightRows& up, const WeightRows& gate,
                                        WeightStep (&ring)[kUpRing][2], const uint8_t* xq, const uint8_t* xs,
                                        const int* list, int cols, float (*tile)[kPass + 1]) {
  using T = Tiles<S>;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int col[NT];  // the pass column of this lane's B fragment; past the pass's pairs, column 0 (computed, not stored)
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) col[nt] = nt * 8 + g < cols ? nt * 8 + g : 0;
  float au[NT][4] = {}, ag[NT][4] = {};
  for (int s = 0; s < T::kUpSteps; s += kUpRing) {
#pragma unroll
    for (int j = 0; j < kUpRing; ++j) {
      const WeightStep u = ring[j][0], gt = ring[j][1];
      if (s + j + kUpRing < T::kUpSteps) {
        load_step(ring[j][0], up, s + j + kUpRing);
        load_step(ring[j][1], gate, s + j + kUpRing);
      }
      uint4 b[NT];
      uint2 bs[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        b[nt] = *reinterpret_cast<const uint4*>(xq + col[nt] * T::kXRow + 64 * (s + j) + 16 * t);
        bs[nt] = *reinterpret_cast<const uint2*>(xs + col[nt] * T::kXScale + 8 * (s + j));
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
__global__ void __launch_bounds__(kWarps * 32) up_kernel(const Params p) {
  using T = Tiles<S>;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* xq = smem;                                                                 // [pass_pairs][kXRow]
  uint8_t* xs = xq + p.pass_pairs * T::kXRow;                                         // [pass_pairs][kXScale]
  int* list = reinterpret_cast<int*>(xs + ((p.pass_pairs * T::kXScale + 15) & ~15));  // [P]
  __shared__ UpShared<S> sh;
  Plan<S>& pl = sh.plan;
  grid_wait();  // the ids
  grid_launch();
  plan_build(p, pl);
  const int warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const int R0 = kBlockRows * blockIdx.x + 16 * warp;
  const float gs = __ldg(p.a13);
  for (int d = blockIdx.y; d < pl.D; d += gridDim.y) {
    const int e = plan_expert(pl, d);
    const int r = e * (2 * S::I) + R0 + g;  // this lane's up row; its gate row is I further
    const WeightRows up = weight_rows(p.w13, p.s13, r, t, S::H), gate = weight_rows(p.w13, p.s13, r + S::I, t, S::H);
    WeightStep ring[kUpRing][2];
    auto fill_ring = [&] {
#pragma unroll
      for (int j = 0; j < kUpRing; ++j) {
        load_step(ring[j][0], up, j);
        load_step(ring[j][1], gate, j);
      }
    };
    fill_ring();  // in flight while the block finds e's pairs
    const int n = plan_pairs(p, e, list, &sh.count);
    for (int base = 0; base < n; base += p.pass_pairs) {
      if (base > 0) fill_ring();  // another pass over the same rows
      // the pass's x rows to NVFP4 (TRT's expandInputRows), one 16-group a thread at a time
      const int cols = min(p.pass_pairs, n - base);
      for (int i = threadIdx.x; i < cols * (S::H / 16); i += blockDim.x) {
        const int c = i / (S::H / 16), G = i % (S::H / 16);
        const int row = list[base + c] / p.k;
        const uint4* src = reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(row) * S::H + 16 * G);
        const uint4 v0 = __ldg(src), v1 = __ldg(src + 1);
        const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
        float v[16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          v[k] = __bfloat162float(b0[k]);
          v[8 + k] = __bfloat162float(b1[k]);
        }
        store_group(xq + c * T::kXRow, xs + c * T::kXScale, G, v, gs);
      }
      __syncthreads();
      if (cols <= 8) up_warp<S, 1>(p, e, R0, up, gate, ring, xq, xs, list + base, cols, sh.h[warp]);
      else up_warp<S, 2>(p, e, R0, up, gate, ring, xq, xs, list + base, cols, sh.h[warp]);
      __syncthreads();  // xq, list reused
    }
  }
}

// ---------------------------------------------------------------- down

// One warp's 16 outputs R0 .. R0 + 15 of expert e for a pass of `cols` pairs (`list`); w: the rows' whole K.
template <class S, int NT>
__device__ __forceinline__ void down_warp(const Params& p, int e, int R0, const WeightStep (&w)[Tiles<S>::kDownSteps],
                                          const int* list, int cols) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint8_t* hq[NT];
  const uint8_t* hs[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const size_t q = list[nt * 8 + g < cols ? nt * 8 + g : 0];
    hq[nt] = p.hq + q * (S::I / 2) + 16 * t;
    hs[nt] = p.hs + q * (S::I / 16);
  }
  float acc[NT][4] = {};
#pragma unroll
  for (int s = 0; s < Tiles<S>::kDownSteps; ++s) {
    uint4 b[NT];
    uint2 bs[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      b[nt] = __ldcg(reinterpret_cast<const uint4*>(hq[nt] + 64 * s));
      bs[nt] = __ldcg(reinterpret_cast<const uint2*>(hs[nt] + 8 * s));
    }
    mma_step<NT>(acc, w[s], b, bs, t);
  }
  const float alpha = __ldg(p.g2 + e);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = nt * 8 + 2 * t + (i & 1);
      if (c < cols)
        p.y[static_cast<size_t>(list[c]) * S::H + R0 + g + 8 * (i >> 1)] = __float2bfloat16_rn(alpha * acc[nt][i]);
    }
}

template <class S>
__global__ void __launch_bounds__(kWarps * 32) down_kernel(const Params p) {
  using T = Tiles<S>;
  extern __shared__ __align__(16) int dlist[];  // [P]
  __shared__ Plan<S> pl;
  __shared__ int count;
  plan_build(p, pl);
  const int warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const int R0 = kBlockRows * blockIdx.x + 16 * warp;
  bool waited = false;
  for (int d = blockIdx.y; d < pl.D; d += gridDim.y) {
    const int e = plan_expert(pl, d);
    const WeightRows rows = weight_rows(p.w2, p.s2, e * S::H + R0 + g, t, S::I);
    WeightStep w[T::kDownSteps];
#pragma unroll
    for (int s = 0; s < T::kDownSteps; ++s) load_step(w[s], rows, s);
    const int n = plan_pairs(p, e, dlist, &count);
    if (!waited) {
      grid_wait();  // up's h
      grid_launch();
      waited = true;
    }
    for (int base = 0; base < n; base += kPass) {
      const int cols = min(kPass, n - base);
      if (cols <= 8) down_warp<S, 1>(p, e, R0, w, dlist + base, cols);
      else down_warp<S, 2>(p, e, R0, w, dlist + base, cols);
    }
    __syncthreads();  // dlist reused
  }
}

// ---------------------------------------------------------------- host

void check(const torch::Tensor& t, at::ScalarType dt, int64_t bytes, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt && t.nbytes() == static_cast<size_t>(bytes) &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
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
                  const torch::Tensor& a13, const torch::Tensor& a2, int64_t max_experts) {
  using T = Tiles<S>;
  constexpr int64_t E = S::E, H = S::H, I = S::I;
  const int64_t M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= kMaxRows, "nvfp4_moe: 1 to ", kMaxRows, " rows, not ", M);
  check(x, at::kBFloat16, M * H * 2, "x is contiguous bf16 [M, H]");
  TORCH_CHECK(ids.dim() == 2 && ids.size(0) == M && ids.size(1) >= 1 && ids.size(1) <= S::TOPK,
              "nvfp4_moe: ids [M, k], k from 1 to ", S::TOPK);
  const int64_t k = ids.size(1), P = M * k;
  check(ids, at::kInt, P * 4, "ids is contiguous int32 [M, k]");
  // byte sizes: whole experts of this shape (a tensor-parallel half fails here)
  check(w13, w13.scalar_type(), E * 2 * I * H / 2, "w13 is [E, 2I, H/2] bytes");
  check(s13, s13.scalar_type(), E * 2 * I * H / 16, "s13 is [E, 2I, H/16] bytes");
  check(w2, w2.scalar_type(), E * H * I / 2, "w2 is [E, H, I/2] bytes");
  check(s2, s2.scalar_type(), E * H * I / 16, "s2 is [E, H, I/16] bytes");
  check(g1, at::kFloat, E * 4, "g1 is fp32 [E]");
  check(g2, at::kFloat, E * 4, "g2 is fp32 [E]");
  check_scalar(a13, "a13");
  check_scalar(a2, "a2");
  TORCH_CHECK(max_experts >= 1 && max_experts <= 65535, "nvfp4_moe: max_experts from 1 to 65535");
  const auto bytes = x.options().dtype(at::kByte);
  auto hq = torch::empty({P, I / 2}, bytes);
  auto hs = torch::empty({P, I / 16}, bytes);
  auto y = torch::empty({P, H}, x.options());
  Params p{};
  p.x = ptr<__nv_bfloat16>(x);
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
  p.k = static_cast<int>(k);
  // an expert's pairs are distinct rows unless a row names it twice
  p.pass_pairs = static_cast<int>(std::min<int64_t>(kPass, M));
  const int up_smem = p.pass_pairs * T::kXRow + ((p.pass_pairs * T::kXScale + 15) & ~15) + p.P * 4;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  launch_pdl(up_kernel<S>, dim3(T::kUpBlocks, max_experts), up_smem, stream, p);
  launch_pdl(down_kernel<S>, dim3(T::kDownBlocks, max_experts), p.P * 4, stream, p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

}  // namespace

// x bf16 [M, H], ids int32 [M, k] -> y bf16 [M * k, H]: row r * k + j is pair (r, j)'s expert output, unwritten where
// ids[r, j] is outside [0, E). The shape follows from H, E (g1's length) and I (w2's last dim * 2). `max_experts`:
// blockIdx.y's extent.
torch::Tensor moe(torch::Tensor x, torch::Tensor ids, torch::Tensor w13, torch::Tensor s13, torch::Tensor w2,
                  torch::Tensor s2, torch::Tensor g1, torch::Tensor g2, torch::Tensor a13, torch::Tensor a2,
                  int64_t max_experts) {
  TORCH_CHECK(x.dim() == 2, "nvfp4_moe: x is [M, H]");
  TORCH_CHECK(w2.dim() == 3, "nvfp4_moe: w2 is [E, H, I/2]");
  const c10::cuda::CUDAGuard guard(x.device());
  const int64_t hidden = x.size(1), experts = g1.numel(), inter = w2.size(2) * 2;
  if (hidden == Qwen4Shape::H && experts == Qwen4Shape::E) {
    if (inter == Qwen4Shape::I) return run<Qwen4Shape>(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, max_experts);
    if (inter == Qwen4Tp2Shape::I) return run<Qwen4Tp2Shape>(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, max_experts);
    if (inter == Qwen4Tp4Shape::I) return run<Qwen4Tp4Shape>(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, max_experts);
  }
  if (hidden == FlashNextShape::H && experts == FlashNextShape::E && inter == FlashNextShape::I)
    return run<FlashNextShape>(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, max_experts);
  TORCH_CHECK(false, "nvfp4_moe: no expert shape with hidden ", hidden, ", ", experts, " experts and inter ", inter);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe", &moe, "A MoE layer's routed NVFP4 experts for decode and verify calls: per-pair outputs (SM120/121)");
}
