// SPDX-License-Identifier: Apache-2.0
// GLM-5.4 TP4 NVFP4 down projection for GB10. Use fixed TMA tiles over the
// original expert storage. No transposed or repacked weights are required.
#include <cuda.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "moe_nvfp4.cuh"
#include "moe_prefill_tma.cuh"

namespace glm54_prefill {
namespace {
using B = __nv_bfloat16;
constexpr int kRows = 64, kThreads = 128;
constexpr int kBytes = kIntermediate / 2;
constexpr int kCodeBytes = (kRows + kTmaStrip) * kBytes;
constexpr int kScaleBytes = (kRows + kTmaStrip) * (kIntermediate / 16);
constexpr int kSharedBytes = kCodeBytes + kScaleBytes + sizeof(uint64_t);
constexpr int kMaxTiles = kExperts + kTmaTokens * kTopK / kRows;
static_assert(kExperts == 256 && kIntermediate == 512 && kTmaStrip == 64 && kHidden == 6144);

struct alignas(16) Tile {
  int expert, row, scale, valid;
};

// Only this descriptor allocation is persistent. A new bank replaces the
// maps, input/output pointers, expert calibration and row list before launch.
struct alignas(128) Plan {
  alignas(128) CUtensorMap inputs, weights;
  const uint8_t *input_scales, *weight_scales;
  const float* alpha;
  Reduction state;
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

__global__ void describe_tma(Plan* p, const __grid_constant__ CUtensorMap x,
                             const __grid_constant__ CUtensorMap w, const uint8_t* sx,
                             const uint8_t* sw, const float* alpha, const int* offsets,
                             Reduction state) {
  __shared__ int sums[kExperts / 32];
  int e = threadIdx.x;
  if (e == 0) {
    p->inputs = x;
    p->weights = w;
    asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
    p->input_scales = sx;
    p->weight_scales = sw;
    p->alpha = alpha;
    p->state = state;
  }

  // Four-row code padding cannot increase ceil(actual_rows / 64). Summing
  // over experts fits kMaxTiles even for a fully skewed or masked route.
  int first = offsets[e], rows = offsets[e + 1] - first;
  int count = (rows + kRows - 1) / kRows;
  int end = inclusive_sum(count);
  if ((e & 31) == 31) sums[e / 32] = end;
  __syncthreads();
  if (e < 32) {
    int n = e < kExperts / 32 ? sums[e] : 0;
    int base = inclusive_sum(n) - n;
    if (e < kExperts / 32) sums[e] = base;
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

__device__ __forceinline__ void load_half(void* dest, const CUtensorMap* map, int column,
                                          int row, unsigned bar, bool weight) {
  // Both halves of the packed 512-element row use the hardware 128-byte
  // swizzle. Keep repeatedly used inputs and stream the weight channels.
  uint64_t hint = weight ? 0x12f0000000000000ull : 0x14f0000000000000ull;
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], %5;"
      :: "r"(shared_address(dest)), "l"(map), "r"(bar), "r"(column), "r"(row), "l"(hint)
      : "memory");
}

__device__ __forceinline__ uint4 matrix(const uint4* ptr) {
  uint4 out;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "r"(shared_address(ptr)));
  return out;
}

__device__ __forceinline__ int location(int r, int c) {
  return (c / 8) * (kRows * 8) + r * 8 + ((r & 7) ^ (c & 7));
}

__global__ __launch_bounds__(kThreads) void project_tma(const Plan* p, int start) {
  // The map swizzle repeats after 1024 bytes. Align the base so the same
  // location formula applies to both operands, both halves and all CTAs.
  extern __shared__ __align__(1024) unsigned char storage[];
  auto* data = reinterpret_cast<uint4*>(storage);
  auto* sa = reinterpret_cast<unsigned*>(storage + kCodeBytes);
  auto* sb = sa + 8 * kRows;
  unsigned bar = shared_address(storage + kCodeBytes + kScaleBytes);
  int tile = blockIdx.x;
  if (tile >= p->count) return;
  // Each strip rereads the same activation rows. Adjacent strips start with
  // the rows most recently visited by the preceding strip.
  if ((start / kTmaStrip) & 1) tile = p->count - 1 - tile;
  Tile t = p->tiles[tile];
  int row = t.expert * kHidden + start;
  int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  int m = (warp / 2) * 32, n = (warp % 2) * 32;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;"
                 :: "l"(&p->inputs) : "memory");
    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;"
                 :: "l"(&p->weights) : "memory");
    load_half(data, &p->inputs, 0, t.row, bar, false);
    load_half(data + 512, &p->inputs, 128, t.row, bar, false);
    load_half(data + 1024, &p->weights, 0, row, bar, true);
    load_half(data + 1536, &p->weights, 128, row, bar, true);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(kCodeBytes) : "memory");
  }

  // Both the lower and the upper 64-row scale half start at least eight-byte
  // aligned. Each uint2 joins rows 32 apart in the 128-row E4M3 interleave.
  const auto* sx = reinterpret_cast<const unsigned*>(p->input_scales) +
                   (t.scale & ~127) * 8 + ((t.scale >> 5) & 3);
  const auto* sw = reinterpret_cast<const unsigned*>(p->weight_scales) +
                   (row & ~127) * 8 + ((row >> 5) & 3);
#pragma unroll
  for (int i = tid; i < 256; i += kThreads) {
    int src = (i / 32) * 128 + (i % 32) * 4;
    int dst = (i / 32) * 64 + (i % 32);
    uint2 a = __ldg(reinterpret_cast<const uint2*>(sx + src));
    uint2 b = __ldcs(reinterpret_cast<const uint2*>(sw + src));
    sa[dst] = a.x;
    sa[dst + 32] = a.y;
    sb[dst] = b.x;
    sb[dst + 32] = b.y;
  }
  // The FP32 bank multiplier is per expert. Calibration rows may start
  // eight bytes inside a sixteen-byte word. Scalar loads suffice.
  float alpha = __ldg(p->alpha + t.expert);
  __syncthreads();
  asm volatile(
      "{ .reg .pred done;\n"
      "TMA_WAIT: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], 0, 1000000;\n"
      "@!done bra TMA_WAIT;\n}"
      :: "r"(bar) : "memory");

  // Four warps each compute a 32x32 tile. Keep the same K accumulation
  // order and alpha multiplication as the 128-wide CUTLASS projection.
  float acc[2][4][4] = {};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    uint4 a[2], b[2];
    unsigned as[2], bs[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      a[i] = matrix(data + location(m + i * 16 + (lane & 15), 2 * k + lane / 16));
      b[i] = matrix(data + 1024 + location(n + i * 16 + (lane & 15), 2 * k + lane / 16));
      as[i] = sa[k * kRows + m + i * 16 + lane / 4 + 8 * (lane & 1)];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) bs[j] = sb[k * kTmaStrip + n + j * 8 + lane / 4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto& v = b[j / 2];
        nvfp4::mma_fp4(acc[i][j], a[i].x, a[i].y, a[i].z, a[i].w, (j & 1) ? v.y : v.x,
                       (j & 1) ? v.w : v.z, as[i], bs[j]);
      }
    }
  }

  // Reuse the retired input tile to transpose warp fragments into contiguous
  // BF16 rows. Ignore unowned rows in the final tile of each expert.
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint4 out;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float* v = &acc[r / 2][j][(r & 1) * 2];
      reinterpret_cast<__nv_bfloat162*>(&out)[j] =
          __floats2bfloat162_rn(alpha * v[0], alpha * v[1]);
    }
    auto* ptr = data + location(m + r * 8 + (lane & 7), n / 8 + lane / 8);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(shared_address(ptr)), "r"(out.x), "r"(out.y), "r"(out.z), "r"(out.w)
                 : "memory");
  }
  __syncthreads();
  auto* pairs = static_cast<uint4*>(p->state.pairs);
#pragma unroll
  for (int i = tid; i < kRows * kTmaStrip / 8; i += kThreads) {
    int r = i / 8, j = i & 7;
    if (r < t.valid) pairs[(t.row + r) * 8 + j] = data[location(r, j)];
  }
}

CUtensorMap encode(const void* ptr, int rows) {
  CUtensorMap result{};
  cuuint64_t dims[] = {kBytes, static_cast<cuuint64_t>(rows)}, stride[] = {kBytes};
  cuuint32_t box[] = {128, kRows}, step[] = {1, 1};
  auto status = cuTensorMapEncodeTiled(
      &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, stride, box,
      step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS)
    throw std::runtime_error("GLM-5.4 prefill TMA map error " + std::to_string(status));
  return result;
}

void check(const char* stage) {
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("GLM-5.4 prefill TMA ") + stage + ": " +
                             cudaGetErrorString(status));
}
}  // namespace

void prepare_tma_bank(const void* x, const void* scales, const void* w, const void* ws,
                      const float* alpha, const int* offsets, Reduction state, void* scratch,
                      cudaStream_t stream) {
  if (state.rows < 1 || state.rows > kTmaTokens)
    throw std::runtime_error("Invalid GLM-5.4 TMA bank height");
  auto a = encode(x, state.rows * kTopK + 3 * kExperts);
  auto b = encode(w, kExperts * kHidden);
  describe_tma<<<1, kExperts, 0, stream>>>(
      static_cast<Plan*>(scratch), a, b, static_cast<const uint8_t*>(scales),
      static_cast<const uint8_t*>(ws), alpha, offsets, state);
  check("descriptors");
}

const Reduction* tma_bank_reduction(void* scratch) {
  return &static_cast<Plan*>(scratch)->state;
}

void tma_strip(int start, void* scratch, cudaStream_t stream) {
  project_tma<<<kMaxTiles, kThreads, kSharedBytes, stream>>>(static_cast<Plan*>(scratch), start);
  check("projection");
}
}  // namespace glm54_prefill
