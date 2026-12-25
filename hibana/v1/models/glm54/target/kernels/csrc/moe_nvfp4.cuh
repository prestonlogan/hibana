// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hibana Authors
// Adapted from abdelfattah-lab/sharar, Hibana, e082556915e040cdd301af64d8b68b3165254f55.
// Original: hibana/kernels/csrc/nvfp4.cuh. See moe_LICENSE.txt.
// NVFP4 primitives of the SM120/SM121 kernels that quantize their own activations and multiply on the tensor core
// (csrc/nemotron_moe.cu, csrc/nvfp4_moe.cu). Codes are E2M1, two a byte, low nibble first; block scales are E4M3, one
// per 16 values along K, in CUTLASS's SM120 128x4 interleave.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace nvfp4 {

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// two FP32 -> E2M1 codes in one byte (lo in the low nibble), round to nearest even, saturating
__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
  uint32_t r;
  asm("{ .reg .b8 e; cvt.rn.satfinite.e2m1x2.f32 e, %2, %1; cvt.u32.u8 %0, e; }" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

// d += A (16 x 64, rows' scales sfa) . B (64 x 8, scales sfb), the scales applied per 16 k (scale_vec::4X, UE4M3)
__device__ __forceinline__ void mma_fp4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1, uint32_t sfa, uint32_t sfb) {
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

// NVFP4 of 16 values with global scale gs: two code words (lo: values 0..7) and the E4M3 scale. The arithmetic of
// `kernels/nvfp4_quant.py`, which is TensorRT-LLM's cvt_warp_fp16_to_fp4 with fast math (approximate reciprocals).
__device__ __forceinline__ uint8_t quant16(const float (&v)[16], float gs, uint32_t& lo, uint32_t& hi) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const __nv_fp8_storage_t sf = __nv_cvt_float_to_fp8(gs * (amax * rcp_approx(6.f)), __NV_SATFINITE, __NV_E4M3);
  const float sff = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf, __NV_E4M3)));
  const float inv = amax != 0.f ? rcp_approx(sff * rcp_approx(gs)) : 0.f;
  lo = hi = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    lo |= e2m1x2(v[2 * i] * inv, v[2 * i + 1] * inv) << (8 * i);
    hi |= e2m1x2(v[8 + 2 * i] * inv, v[8 + 2 * i + 1] * inv) << (8 * i);
  }
  return sf;
}

// Byte offset of row r's scales in the 128x4 interleave (KG groups a row, a multiple of 4); group kg adds
// (kg / 4) * 512 + kg % 4, so a 64-k chunk's four scales of a row are one word.
__device__ __forceinline__ size_t swz_row(int r, int KG) {
  return static_cast<size_t>(r >> 7) * (128 * KG) + (r & 31) * 16 + ((r >> 5) & 3) * 4;
}

}  // namespace nvfp4
