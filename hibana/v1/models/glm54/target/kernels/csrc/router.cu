// SPDX-License-Identifier: Apache-2.0
// FP32 router scores for the aligned 8 x 6144 by 256 x 6144 GB10 gate.
// Keep the checkpoint and the residual in BF16 until a value reaches
// a register. Only FP32 operations participate in the reduction.
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {
using bf16 = __nv_bfloat16;
constexpr int kHidden = 6144;
constexpr int kExperts = 256;
constexpr int kGroups = 24;
constexpr int kLanes = 16;
constexpr int kThreads = kGroups * kLanes;
static_assert(kThreads * 16 == kHidden);

// Each thread accumulates one strided 16-element dot product per row
// and expert. Adjacent threads read adjacent weights in the packed layout.
// The exact addition order matters when a route is close to the cutoff.
template<int Rows, int Experts, int Unroll>
__global__ __launch_bounds__(kThreads)
void gate_scores(const bf16* __restrict__ x, const bf16* __restrict__ w, float* __restrict__ out) {
  const int tid = threadIdx.x;
  const int expert = blockIdx.x * Experts;
  const int group = tid / kLanes;
  const int lane = tid % kLanes;
  __shared__ float partial[Experts * Rows][kThreads];
  float acc[Experts][Rows] = {};

  #pragma unroll Unroll
  for (int i = 0; i < 16; ++i) {
    const int col = group * 256 + i * kLanes + lane;
    float weight[Experts];
    #pragma unroll
    for (int e = 0; e < Experts; ++e) {
      weight[e] = __bfloat162float(w[(expert + e) * kHidden + i * kThreads + tid]);
    }
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
      float value = __bfloat162float(x[row * kHidden + col]);
      #pragma unroll
      for (int e = 0; e < Experts; ++e) {
        acc[e][row] = __fmaf_rn(value, weight[e], acc[e][row]);
      }
    }
  }
  #pragma unroll
  for (int e = 0; e < Experts; ++e) {
    #pragma unroll
    for (int row = 0; row < Rows; ++row) partial[e * Rows + row][tid] = acc[e][row];
  }
  __syncthreads();

  // One half warp owns a row and expert. First add the 24 groups in
  // ascending order. Each lane can reuse its own first shared slot.
  // Keep the branch warp-uniform for odd numbers of rows.
  if (tid < ((Experts * Rows + 1) / 2) * 32) {
    if (group < Experts * Rows) {
      float sum = partial[group][lane];
      #pragma unroll
      for (int i = 1; i < kGroups; ++i) sum = __fadd_rn(sum, partial[group][i * kLanes + lane]);
      partial[group][lane] = sum;
    }
    __syncwarp();
    // Finally add the 16 lanes from left to right, without a tree reduction.
    if (group < Experts * Rows && lane == 0) {
      float sum = partial[group][0];
      #pragma unroll
      for (int i = 1; i < kLanes; ++i) sum = __fadd_rn(sum, partial[group][i]);
      out[(group % Rows) * kExperts + expert + group / Rows] = sum;
    }
  }
}

template<int Rows>
void launch(const bf16* x, const bf16* w, float* out, cudaStream_t stream) {
  constexpr int experts = Rows <= 4 ? 1 : 2;
  constexpr int unroll = Rows == 7 ? 2 : (Rows == 5 || Rows == 6 ? 4 : 8);
  gate_scores<Rows, experts, unroll><<<kExperts / experts, kThreads, 0, stream>>>(x, w, out);
}

torch::Tensor scores(const torch::Tensor& x, const torch::Tensor& w) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16 &&
              x.dim() == 2 && x.size(1) == kHidden && x.size(0) >= 1 && x.size(0) <= 8,
              "Expected 1..8 contiguous CUDA BF16 rows of width 6144");
  TORCH_CHECK(w.device() == x.device() && w.is_contiguous() && w.scalar_type() == at::kBFloat16 &&
              w.dim() == 4 && w.size(0) == kExperts && w.size(1) == 16 &&
              w.size(2) == kGroups && w.size(3) == kLanes,
              "Expected packed BF16 router weights [256,16,24,16] on the activation device");
  c10::cuda::CUDAGuard guard(x.device());
  auto out = torch::empty({x.size(0), kExperts}, x.options().dtype(at::kFloat));
  auto stream = c10::cuda::getCurrentCUDAStream();
  const auto* a = reinterpret_cast<const bf16*>(x.data_ptr());
  const auto* b = reinterpret_cast<const bf16*>(w.data_ptr());
  switch (x.size(0)) {
    case 1: launch<1>(a, b, out.data_ptr<float>(), stream); break;
    case 2: launch<2>(a, b, out.data_ptr<float>(), stream); break;
    case 3: launch<3>(a, b, out.data_ptr<float>(), stream); break;
    case 4: launch<4>(a, b, out.data_ptr<float>(), stream); break;
    case 5: launch<5>(a, b, out.data_ptr<float>(), stream); break;
    case 6: launch<6>(a, b, out.data_ptr<float>(), stream); break;
    case 7: launch<7>(a, b, out.data_ptr<float>(), stream); break;
    case 8: launch<8>(a, b, out.data_ptr<float>(), stream); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scores", &scores, "Ordered FP32 GLM router scores using packed BF16 weights on GB10");
}
