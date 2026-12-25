// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace glm54_prefill {
constexpr int kExperts = 256, kHidden = 6144, kIntermediate = 512, kTopK = 8;
constexpr size_t kGemmBytes = 2 << 20;

// x, weights and scales contain packed NVFP4 codes, in the same layout as
// FlashInfer's SM120 group_gemm_nvfp4_nt_groupwise. For down GEMM, weights
// and their scales point to one channel strip of the full (E,6144,512) bank.
void gemm(const void* x, const void* scales, const void* w, const void* ws, void* y,
          const float* alpha, const int* offsets, int n, int k, void* scratch,
          cudaStream_t stream, int device, int sms);

// The 48-strip graph owns its descriptor buffer, never a layer weight or
// a request tensor. Each replay starts by publishing the next bank.
constexpr int kStrip = 128;
struct Reduction {
  const int2* slots;
  const float* weights;
  void* pairs;
  void* out;
  int rows;
};
void prepare_bank(const void* x, const void* scales, const void* w, const void* ws,
                  const float* alpha, const int* offsets, Reduction state, void* scratch,
                  cudaStream_t stream);
const Reduction* bank_reduction(void* scratch);
void bank_gemm(int strip, void* scratch, cudaStream_t stream, int device, int sms);
}  // namespace glm54_prefill
