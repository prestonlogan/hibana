// SPDX-License-Identifier: Apache-2.0
// Fixed 512-token GLM-5.4 router for GB10. Match the complete-tile FP32
// projection and the vectorized BF16 RMSNorm in the pinned PyTorch build.
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <utility>

namespace {
using Tensor = torch::Tensor;
using BF = __nv_bfloat16;
constexpr int H = 6144, Rows = 512, Experts = 256;
constexpr int Chunk = 512, Splits = H / Chunk;

struct alignas(8) Four {
  __nv_bfloat162 lo, hi;
};

__device__ __forceinline__ float4 unpack(Four group) {
  float2 lo = __bfloat1622float2(group.lo);
  float2 hi = __bfloat1622float2(group.hi);
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// The residual addition rounds to BF16 before the FP32 sum of squares.
// Each lane walks twelve groups of four elements, 512 channels apart.
__global__ void add_rms(const Four* __restrict__ x, const Four* __restrict__ attn,
                        const Four* __restrict__ gamma, Four* __restrict__ residual,
                        Four* __restrict__ normalized) {
  constexpr int Threads = 128, Count = H / (4 * Threads);
  const int tid = threadIdx.x;
  const int start = blockIdx.x * (H / 4) + tid;
  __shared__ float warp[4];
  Four values[Count];
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < Count; ++i) {
    const int p = start + i * Threads;
    Four a = x[p], b = attn[p];
    Four z{__hadd2(a.lo, b.lo), __hadd2(a.hi, b.hi)};
    values[i] = z;
    // The residual will only be read after both expert branches finish.
    __stcs(reinterpret_cast<uint2*>(residual) + p, *reinterpret_cast<uint2*>(&z));
    float4 v = unpack(z);
    sum = __fmaf_rn(v.x, v.x, sum);
    sum = __fmaf_rn(v.y, v.y, sum);
    sum = __fmaf_rn(v.z, v.z, sum);
    sum = __fmaf_rn(v.w, v.w, sum);
  }
#pragma unroll
  for (int step = 16; step > 0; step /= 2) sum += __shfl_down_sync(0xffffffffu, sum, step);
  if ((tid & 31) == 0) warp[tid / 32] = sum;
  __syncthreads();
  if (tid == 0) {
    const float total = (warp[0] + warp[2]) + (warp[1] + warp[3]);
    // A rounded division and a separate epsilon addition are both required.
    warp[0] = rsqrtf(__fadd_rn(__fdiv_rn(total, float(H)), 1.e-5f));
  }
  __syncthreads();
  const float inv = warp[0];
#pragma unroll
  for (int i = 0; i < Count; ++i) {
    float4 v = unpack(values[i]), g = unpack(gamma[tid + i * Threads]);
    normalized[start + i * Threads] = {
        __floats2bfloat162_rn((v.x * inv) * g.x, (v.y * inv) * g.y),
        __floats2bfloat162_rn((v.z * inv) * g.z, (v.w * inv) * g.w)};
  }
}

// Each block computes one 128 x 128 output tile for one 512-channel
// contribution. The operands enter shared memory in FP32. Two stages
// overlap reads of the next 16 channels with the current products.
constexpr int Tile = 128, Step = 16;
struct alignas(16) Cache {
  float data[2][Step][2 * Tile + 4];
};
struct Load {
  float4 x[2], w[2];
};

__device__ __forceinline__ Load read(const BF* x, const float* w) {
  const int offset = (threadIdx.x / 4) * H + (threadIdx.x % 4) * 4;
  Load next;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int p = offset + i * 64 * H;
    next.x[i] = unpack(*reinterpret_cast<const Four*>(x + p));
    next.w[i] = *reinterpret_cast<const float4*>(w + p);
  }
  return next;
}

__device__ __forceinline__ void stage(Cache& sm, int slot, const Load& input) {
  const int row = threadIdx.x / 4;
  const int pos = (threadIdx.x % 4) * 4;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      float* s = sm.data[slot][pos + t];
      s[row + i * 64] = reinterpret_cast<const float*>(&input.x[i])[t];
      s[row + i * 64 + Tile] = reinterpret_cast<const float*>(&input.w[i])[t];
    }
  }
}

// Each warp covers 32 tokens and 64 experts. Each thread accumulates
// eight tokens by eight experts in increasing channel order, with FP32 FMA.
__device__ __forceinline__ void multiply(float (&acc)[8][8], const Cache& sm, int slot, int i,
                                        int j) {
#pragma unroll
  for (int k = 0; k < Step; ++k) {
    const float* row = sm.data[slot][k];
    float4 a[2] = {*reinterpret_cast<const float4*>(row + i),
                   *reinterpret_cast<const float4*>(row + i + 16)};
    float4 b[2] = {*reinterpret_cast<const float4*>(row + Tile + j),
                   *reinterpret_cast<const float4*>(row + Tile + j + 32)};
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
      for (int c = 0; c < 8; ++c)
        acc[r][c] = __fmaf_rn(reinterpret_cast<float*>(a)[r], reinterpret_cast<float*>(b)[c],
                              acc[r][c]);
    }
  }
}

constexpr int Blocks = (Rows / Tile) * (Experts / Tile);

__global__ __launch_bounds__(256, 2)
void partials(const BF* __restrict__ x, const float* __restrict__ w, float4* __restrict__ out) {
  __shared__ Cache sm;
  const int tile = blockIdx.x % Blocks, split = blockIdx.x / Blocks;
  const int token = (tile / (Experts / Tile)) * Tile;
  const int expert = (tile % (Experts / Tile)) * Tile;
  x += token * H + split * Chunk;
  w += expert * H + split * Chunk;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int i = (warp / 2) * 32 + (lane / 8) * 4;
  const int j = (warp % 2) * 64 + (lane % 8) * 4;
  float acc[8][8] = {};
  stage(sm, 0, read(x, w));
  __syncthreads();
#pragma unroll 2
  for (int k = 0; k < Chunk / Step - 1; ++k) {
    Load next = read(x + (k + 1) * Step, w + (k + 1) * Step);
    multiply(acc, sm, k & 1, i, j);
    stage(sm, (k & 1) ^ 1, next);
    __syncthreads();
  }
  multiply(acc, sm, 1, i, j);
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    int y = token + i + r % 4 + (r / 4) * 16;
    int p = (split * Rows + y) * (Experts / 4) + (expert + j) / 4;
    out[p] = *reinterpret_cast<const float4*>(&acc[r][0]);
    out[p + 8] = *reinterpret_cast<const float4*>(&acc[r][4]);
  }
}

// Reproduce the FP32 split-K reduction. Changing the chunk width or
// reassociating these twelve partial sums can change the top eight experts.
__global__ void combine(const float4* __restrict__ acc, float4* __restrict__ scores) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  float4 sum = acc[j];
#pragma unroll
  for (int p = 1; p < Splits; ++p) {
    float4 v = acc[j + p * Rows * (Experts / 4)];
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }
  scores[j] = sum;
}

void check(const Tensor& t, const Tensor& ref, at::ScalarType type, int rows, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.scalar_type() == type &&
                  t.is_contiguous() && t.dim() == (rows ? 2 : 1) && t.size(-1) == H &&
                  (!rows || t.size(0) == rows) && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "Bad GLM-5.4 prefill router tensor ", name);
}

Tensor project_unchecked(const Tensor& h, const Tensor& weight) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto fp = weight.options();
  auto temp = torch::empty({Splits, Rows, Experts}, fp);
  auto out = torch::empty({Rows, Experts}, fp);
  partials<<<Blocks * Splits, 256, 0, stream>>>(static_cast<const BF*>(h.data_ptr()),
      weight.data_ptr<float>(), static_cast<float4*>(temp.data_ptr()));
  combine<<<Rows * Experts / (4 * 128), 128, 0, stream>>>(
      static_cast<const float4*>(temp.data_ptr()), static_cast<float4*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

Tensor project(const Tensor& h, const Tensor& weight) {
  check(h, h, at::kBFloat16, Rows, "input");
  check(weight, h, at::kFloat, Experts, "router weight");
  const c10::cuda::CUDAGuard guard(h.device());
  return project_unchecked(h, weight);
}

Tensor add_norm(const Tensor& x, const Tensor& update, const Tensor& gamma, Tensor h) {
  check(x, x, at::kBFloat16, Rows, "residual input");
  check(update, x, at::kBFloat16, Rows, "residual update");
  check(gamma, x, at::kBFloat16, 0, "normalization weight");
  check(h, x, at::kBFloat16, Rows, "normalized output");
  TORCH_CHECK(!h.is_alias_of(x) && !h.is_alias_of(update) && !h.is_alias_of(gamma),
              "GLM-5.4 prefill normalized output overlaps an input");
  const c10::cuda::CUDAGuard guard(x.device());
  auto residual = torch::empty_like(x);
  auto stream = c10::cuda::getCurrentCUDAStream();
  add_rms<<<Rows, 128, 0, stream>>>(static_cast<const Four*>(x.data_ptr()),
      static_cast<const Four*>(update.data_ptr()), static_cast<const Four*>(gamma.data_ptr()),
      static_cast<Four*>(residual.data_ptr()), static_cast<Four*>(h.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return residual;
}

std::pair<Tensor, Tensor> prepare(const Tensor& x, const Tensor& attn, const Tensor& post,
                                 const Tensor& weight, Tensor h) {
  check(weight, x, at::kFloat, Experts, "router weight");
  TORCH_CHECK(!h.is_alias_of(weight), "GLM-5.4 prefill normalized output overlaps the router weight");
  auto residual = add_norm(x, attn, post, h);
  const c10::cuda::CUDAGuard guard(x.device());
  return {residual, project_unchecked(h, weight)};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add_norm", &add_norm, "Add a BF16 update and normalize one complete GLM-5.4 tile");
  m.def("scores", &project, "GB10 512-token GLM-5.4 FP32 gate projection");
  m.def("prepare", &prepare, "Add attention, normalize and project one complete GLM-5.4 tile");
}
