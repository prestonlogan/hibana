// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "moe_prefill_gemm.cuh"

namespace glm54_prefill {
// 64 activation rows by 64 output channels, one full 512-channel K per CTA.
// Accumulators use the same sequence of eight NVFP4 MMA instructions as CUTLASS.
constexpr int kTmaStrip = 64, kTmaTokens = 4096;
constexpr size_t kTmaBytes = 64 << 10;

void prepare_tma_bank(const void* x, const void* scales, const void* w, const void* ws,
                      const float* alpha, const int* offsets, Reduction state, void* scratch,
                      cudaStream_t stream);
const Reduction* tma_bank_reduction(void* scratch);
void tma_strip(int start, void* scratch, cudaStream_t stream);
}  // namespace glm54_prefill
