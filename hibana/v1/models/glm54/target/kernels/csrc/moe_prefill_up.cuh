// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "moe_nvfp4.cuh"
#include "moe_prefill_gemm.cuh"

namespace glm54_prefill {
// These pointers are regular kernel arguments. No input, weight or scale
// pointer survives the current invocation.
struct UpProjection {
  const uint32_t* codes;
  const uint8_t *scales, *weight, *weight_scales;
  const float *alpha, *activation_scale;
  const int *offsets, *pairs;
  const int2* slots;
  uint32_t* hidden;
  uint8_t* hidden_scales;
  int bank_rows, bank_tokens, bank_scales, tokens;
};

void prebuild_up();
void project_up(UpProjection input, void* scratch, cudaStream_t stream);

// Neighboring lanes share one E4M3 scale across sixteen values. Use the
// same approximate reciprocals as quant16() in moe_nvfp4.cuh. a13 and a2
// are per-layer activation quantization multipliers, never per expert.
// Per-expert g1 and g2 instead multiply the FP32 GEMM accumulators.
__device__ __forceinline__ uint32_t quant8(float (&v)[8], float gs, uint8_t& sf) {
  float a = 0.f;
#pragma unroll
  for (int t = 0; t < 8; ++t) a = fmaxf(a, fabsf(v[t]));
  a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
  sf = __nv_cvt_float_to_fp8(gs * (a * nvfp4::rcp_approx(6.f)), __NV_SATFINITE, __NV_E4M3);
  float fs = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf, __NV_E4M3)));
  float inv = a != 0 ? nvfp4::rcp_approx(fs * nvfp4::rcp_approx(gs)) : 0.f;
  uint32_t q = 0;
#pragma unroll
  for (int t = 0; t < 4; ++t)
    q |= nvfp4::e2m1x2(v[2 * t] * inv, v[2 * t + 1] * inv) << (8 * t);
  return q;
}

}  // namespace glm54_prefill
