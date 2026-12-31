// SPDX-License-Identifier: Apache-2.0
// GLM-5.4 TP4 paired NVFP4 up and gate projection for GB10. Gather each
// token directly from the compact packed input. Finish the activation and
// down quantization in the same CTA without storing a BF16 projection.
#include <cuda.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "moe_prefill_tma.cuh"
#include "moe_prefill_up.cuh"

namespace glm54_prefill {
namespace {
using B = __nv_bfloat16;
constexpr int kRows = 64, kColumns = 128, kStageK = 256;
constexpr int kSteps = kHidden / kStageK, kStrips = kIntermediate / kColumns;
constexpr int kWarps = (kRows / 32) * (kColumns / 32);
constexpr int kConsumers = kWarps * 32, kThreads = kConsumers + 32;
constexpr int kCodeBytes = (kRows + 2 * kColumns) * (kStageK / 2);
constexpr int kScaleBytes = 128 * (kStageK / 16);
constexpr int kStageBytes = kCodeBytes + 3 * kScaleBytes;
// Two alternating stages, each with one ready and one retired barrier.
constexpr int kSharedBytes = 2 * kStageBytes + 4 * sizeof(uint64_t);
constexpr int kMaxTokens = 16384, kMaxTiles = kExperts + kMaxTokens * kTopK / kRows;
static_assert(kExperts == 256 && kTopK == 8 && kIntermediate == 512 && kHidden == 6144);
static_assert(kStageBytes % 1024 == 0 && kSharedBytes == 94240);

struct alignas(16) Tile {
  int expert, row, scale, valid;
};
struct Plan {
  int count;
  Tile tiles[kMaxTiles];
};
static_assert(sizeof(Plan) <= kTmaBytes);

__device__ __forceinline__ int inclusive_sum(int value) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int left = __shfl_up_sync(0xffffffffu, value, d);
    if ((threadIdx.x & 31) >= d) value += left;
  }
  return value;
}

__global__ void describe_up(Plan* p, const int* offsets) {
  __shared__ int sums[kExperts / 32];
  int e = threadIdx.x;
  int first = offsets[e], rows = offsets[e + 1] - first;
  // Each interval includes up to three padding rows. Rounding those
  // intervals to 64 gives the same tile count as rounding the true counts.
  int count = (rows + kRows - 1) / kRows;
  int end = inclusive_sum(count);
  if ((e & 31) == 31) sums[e / 32] = end;
  __syncthreads();
  if (e < 32) {
    int n = e < kExperts / 32 ? sums[e] : 0;
    int start = inclusive_sum(n) - n;
    if (e < kExperts / 32) sums[e] = start;
  }
  __syncthreads();
  int start = sums[e / 32] + end - count;
  if (e == kExperts - 1) p->count = start + count;
  int scale = (first + 127 * e) & ~127;
  for (int j = 0; j < count; ++j) {
    int r = j * kRows;
    p->tiles[start + j] = {e, first + r, scale + r, min(kRows, rows - r)};
  }
}

__device__ __forceinline__ unsigned shared_address(const void* ptr) {
  return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void gather(void* dest, const CUtensorMap* map, int column,
                                        int4 rows, unsigned bar) {
  // Each issuer contributes four packed rows. Retain these codes in L2
  // across the up/gate strips and repeated assignments of the same token.
  constexpr uint64_t hint = 0x14f0000000000000ull;
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes"
      ".L2::cache_hint [%0], [%1, {%3,%4,%5,%6,%7}], [%2], %8;"
      :: "r"(shared_address(dest)), "l"(map), "r"(bar), "r"(column), "r"(rows.x), "r"(rows.y),
         "r"(rows.z), "r"(rows.w), "l"(hint)
      : "memory");
}

__device__ __forceinline__ void weight_tile(void* dest, const CUtensorMap* map, int column,
                                             int row, unsigned bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];"
      :: "r"(shared_address(dest)), "l"(map), "r"(bar), "r"(column), "r"(row) : "memory");
}

__device__ __forceinline__ void scale_tile(void* dest, const void* src, unsigned bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
               "[%0], [%1], %2, [%3];"
               :: "r"(shared_address(dest)), "l"(src), "r"(kScaleBytes), "r"(bar)
               : "memory");
}

__device__ __forceinline__ void wait(unsigned bar, int phase) {
  int ready;
  do {
    asm volatile(
        "{ .reg .pred ok; mbarrier.try_wait.parity.shared::cta.b64 ok, [%1], %2, 100000; "
        "selp.u32 %0, 1, 0, ok; }"
        : "=r"(ready) : "r"(bar), "r"(phase) : "memory");
  } while (!ready);
}

__device__ __forceinline__ uint4 matrix(const uint4* ptr) {
  uint4 out;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "r"(shared_address(ptr)));
  return out;
}

__device__ __forceinline__ int location(int row, int col) {
  return row * 8 + ((row & 7) ^ col);
}

// Offset in 32-bit words within one 128-row by 64-channel scale slab.
__device__ __forceinline__ int scale_index(int row) {
  return (row & 31) * 4 + (row >> 5);
}

__global__ __launch_bounds__(kThreads) void paired_up(
    const Plan* p, const __grid_constant__ CUtensorMap x, const __grid_constant__ CUtensorMap w,
    UpProjection f) {
  extern __shared__ __align__(1024) unsigned char area[];
  unsigned ready = shared_address(area + 2 * kStageBytes);
  unsigned retired = ready + 2 * sizeof(uint64_t);
  int tile = blockIdx.x / kStrips;
  if (tile >= p->count) return;
  Tile t = p->tiles[tile];
  int col = (blockIdx.x % kStrips) * kColumns;
  int wr = t.expert * (2 * kIntermediate) + col;
  int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  int m = (warp / 4) * 32, n = (warp % 4) * 32;
  if (tid == kConsumers) {
#pragma unroll
    for (int slot = 0; slot < 2; ++slot) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                   :: "r"(ready + slot * 8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                   :: "r"(retired + slot * 8), "r"(kWarps) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();

  float acc[2][2][4][4] = {};
  if (warp == kWarps) {
    // The producer warp keeps both stages in flight. Every group of four
    // row indices is in bounds by the original four-row padding. A -1
    // padding entry gathers row zero and is discarded at the final store.
    int4 ids{};
    if (lane * 4 < t.valid) {
      const int* r = f.pairs + t.row + lane * 4;
      ids = {__ldg(r) / kTopK, __ldg(r + 1) / kTopK, __ldg(r + 2) / kTopK,
             __ldg(r + 3) / kTopK};
    }
    const auto* sx = f.scales + (t.scale & ~127) * (kHidden / 16);
    const auto* sw = f.weight_scales + wr * (kHidden / 16);
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
      int slot = step & 1;
      if (step >= 2 && lane == 0) wait(retired + slot * 8, ((step / 2) - 1) & 1);
      __syncwarp();
      unsigned bar = ready + slot * 8;
      auto* data = area + slot * kStageBytes;
      int c = step * (kStageK / 2);
      if (lane < kRows / 4) gather(data + lane * 512, &x, c, ids, bar);
      if (lane == 0) {
        weight_tile(data + kRows * 128, &w, c, wr, bar);
        weight_tile(data + (kRows + kColumns) * 128, &w, c, wr + kIntermediate, bar);
        auto* scales = data + kCodeBytes;
        int offset = step * kScaleBytes;
        scale_tile(scales, sx + offset, bar);
        scale_tile(scales + kScaleBytes, sw + offset, bar);
        scale_tile(scales + 2 * kScaleBytes, sw + kIntermediate * (kHidden / 16) + offset, bar);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(bar), "r"(kStageBytes) : "memory");
      }
    }
  } else {
    // Each consumer owns 32 x 32 adjacent output columns for both matrices.
    // The four MMA K steps per stage preserve the original 96-step order.
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
      int slot = step & 1;
      auto* stage = area + slot * kStageBytes;
      auto* data = reinterpret_cast<uint4*>(stage);
      auto* sa = reinterpret_cast<unsigned*>(stage + kCodeBytes);
      auto* sb = sa + kScaleBytes / 4;
      wait(ready + slot * 8, (step / 2) & 1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint4 a[2];
        unsigned as[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          a[i] = matrix(data + location(m + i * 16 + (lane & 15), 2 * k + lane / 16));
          int row = (t.scale & 127) + m + i * 16 + lane / 4 + 8 * (lane & 1);
          as[i] = sa[k * 128 + scale_index(row)];
        }
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          uint4 b[2];
          unsigned bs[4];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            int r = n + j * 16 + (lane & 15);
            b[j] = matrix(data + (kRows + side * kColumns) * 8 + location(r, 2 * k + lane / 16));
          }
#pragma unroll
          for (int j = 0; j < 4; ++j)
            bs[j] = sb[side * 512 + k * 128 + scale_index(n + j * 8 + lane / 4)];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const auto& v = b[j / 2];
              nvfp4::mma_fp4(acc[side][i][j], a[i].x, a[i].y, a[i].z, a[i].w,
                              (j & 1) ? v.y : v.x, (j & 1) ? v.w : v.z, as[i], bs[j]);
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                     :: "r"(retired + slot * 8) : "memory");
    }
  }

  // alpha varies per expert. Preserve both BF16 projection roundings and
  // the subsequent BF16 SiLU product before quantization for down.
  __syncthreads();
  auto* scratch = reinterpret_cast<uint4*>(area);
  if (warp < kWarps) {
    float alpha = __ldg(f.alpha + t.expert);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      uint4 value;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float act[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          int offset = (r & 1) * 2 + i;
          float a = nvfp4::bf16r(alpha * acc[0][r / 2][j][offset]);
          float g = nvfp4::bf16r(alpha * acc[1][r / 2][j][offset]);
          act[i] = g * (1.f / (1.f + expf(-g))) * a;
        }
        reinterpret_cast<__nv_bfloat162*>(&value)[j] = __floats2bfloat162_rn(act[0], act[1]);
      }
      int c = n / 8 + lane / 8;
      auto* dest = scratch + kRows * 8 * (c / 8) + location(m + r * 8 + (lane & 7), c & 7);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                   :: "r"(shared_address(dest)), "r"(value.x), "r"(value.y), "r"(value.z),
                      "r"(value.w)
                   : "memory");
    }
  }
  __syncthreads();
  if (warp == kWarps) return;

  // The down activation multiplier is one scalar per layer. Adjacent
  // lanes share the E4M3 scale across sixteen values before skipping any
  // padding rows. The original pair identifies its bank and sorted slot.
  float gs = __ldg(f.activation_scale);
#pragma unroll
  for (int i = tid; i < kRows * 16; i += kConsumers) {
    int row = i / 16, c = i % 16;
    uint4 q = scratch[kRows * 8 * (c / 8) + location(row, c & 7)];
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(reinterpret_cast<B*>(&q)[j]);
    uint8_t sf;
    uint32_t pack = quant8(v, gs, sf);
    if (row >= t.valid) continue;
    int pair = __ldg(f.pairs + t.row + row);
    if (pair < 0) continue;
    int bank = pair / (kTopK * f.bank_tokens);
    int2 s = __ldg(f.slots + pair);
    s.x += bank * f.bank_rows;
    s.y += bank * f.bank_scales;
    f.hidden[s.x * (kIntermediate / 8) + col / 8 + c] = pack;
    int g = col / 16 + c / 2;
    if (!(c & 1))
      f.hidden_scales[nvfp4::swz_row(s.y, kIntermediate / 16) + 512 * (g / 4) + g % 4] = sf;
  }
}

CUtensorMap encode(const void* ptr, int rows, int height) {
  CUtensorMap result{};
  cuuint64_t dims[] = {kHidden / 2, static_cast<cuuint64_t>(rows)}, stride[] = {kHidden / 2};
  cuuint32_t box[] = {128, static_cast<cuuint32_t>(height)}, step[] = {1, 1};
  auto status = cuTensorMapEncodeTiled(
      &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, stride, box,
      step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS)
    throw std::runtime_error("GLM-5.4 prefill up TMA map error " + std::to_string(status));
  return result;
}

void check(cudaError_t status, const char* stage) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("GLM-5.4 prefill up TMA ") + stage + ": " +
                             cudaGetErrorString(status));
}
}  // namespace

void prebuild_up() {
  static thread_local int configured = -1;
  int device;
  check(cudaGetDevice(&device), "device");
  if (configured == device) return;
  check(cudaFuncSetAttribute(paired_up, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes),
        "shared memory");
  configured = device;
}

void project_up(UpProjection f, void* scratch, cudaStream_t stream) {
  prebuild_up();
  auto x = encode(f.codes, f.tokens, 1);
  auto w = encode(f.weight, kExperts * 2 * kIntermediate, kColumns);
  auto* plan = static_cast<Plan*>(scratch);
  describe_up<<<1, kExperts, 0, stream>>>(plan, f.offsets);
  check(cudaGetLastError(), "descriptors");
  int blocks = (kExperts + (f.tokens * kTopK + kRows - 1) / kRows) * kStrips;
  paired_up<<<blocks, kThreads, kSharedBytes, stream>>>(plan, x, w, f);
  check(cudaGetLastError(), "projection");
}
}  // namespace glm54_prefill
