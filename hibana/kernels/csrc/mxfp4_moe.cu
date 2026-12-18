// Native SM121 MXFP4 (E2M1 + UE8M0/32) distinct-expert MoE kernel for NemoChonk-Nano.
// Exact published MXFP4 weights, fused clamped_relu2(16.0), CUDA-graph safe for M <= 16.
// Reads each distinct active expert ONCE across all tokens in the batch using streaming uint4 loads
// and hardware PTX cvt.rn.f16x2.e2m1x2, multiplying each 32-element block dot by its UE8M0 scale once.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int MAX_PAIRS_PER_EXPERT = 16;  // M <= 16 (at most 1 pair per token per expert)

__device__ __forceinline__ float dot8_e2m1_bf16(
    uint32_t word, const __nv_bfloat162* __restrict__ x2) {
  uint32_t r0, r1, r2, r3;
  asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
      " cvt.rn.f16x2.e2m1x2 %0, b0;\n cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      " cvt.rn.f16x2.e2m1x2 %2, b2;\n cvt.rn.f16x2.e2m1x2 %3, b3;\n}\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(word));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&r0));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&r1));
  const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&r2));
  const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&r3));
  const float2 x0 = __bfloat1622float2(x2[0]);
  const float2 x1 = __bfloat1622float2(x2[1]);
  const float2 x2v = __bfloat1622float2(x2[2]);
  const float2 x3 = __bfloat1622float2(x2[3]);
  float a0 = fmaf(w0.x, x0.x, w0.y * x0.y);
  float a1 = fmaf(w1.x, x1.x, w1.y * x1.y);
  a0 = fmaf(w2.x, x2v.x, fmaf(w2.y, x2v.y, a0));
  a1 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a1));
  return a0 + a1;
}

// Dot product of 32 packed E2M1 weights (one uint4 = 16 bytes) against 32 BF16 activations.
__device__ __forceinline__ float dot32_mxfp4_bf16(
    const uint4 w4, uint8_t sf_u8, const __nv_bfloat162* __restrict__ x2_ptr) {
  float s = dot8_e2m1_bf16(w4.x, x2_ptr + 0)
          + dot8_e2m1_bf16(w4.y, x2_ptr + 4)
          + dot8_e2m1_bf16(w4.z, x2_ptr + 8)
          + dot8_e2m1_bf16(w4.w, x2_ptr + 12);
  const float scale = __int_as_float(static_cast<int32_t>(sf_u8) << 23);
  return s * scale;
}

// Build distinct-expert table for small-M batches (pairs <= 256) in a single thread.
__global__ void group_experts_kernel(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ uniq_experts,
    int32_t* __restrict__ uniq_counts,
    int32_t* __restrict__ uniq_pairs,  // [max_uniq, MAX_PAIRS_PER_EXPERT]
    int pairs) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int n_uniq = 0;
  for (int p = 0; p < pairs; ++p) {
    const int e = flat_ids[p];
    if (e < 0) continue;
    int found = -1;
    for (int u = 0; u < n_uniq; ++u) {
      if (uniq_experts[u] == e) {
        found = u;
        break;
      }
    }
    if (found < 0) {
      found = n_uniq++;
      uniq_experts[found] = e;
      uniq_counts[found] = 0;
    }
    const int c = uniq_counts[found];
    if (c < MAX_PAIRS_PER_EXPERT) {
      uniq_pairs[found * MAX_PAIRS_PER_EXPERT + c] = p;
      uniq_counts[found] = c + 1;
    }
  }
  for (int u = n_uniq; u < pairs; ++u) {
    uniq_experts[u] = -1;
    uniq_counts[u] = 0;
  }
}

// Up projection: K=768 (24 uint4 blocks/row), N=4096.
// 8 lanes/row (each reads 3 uint4 blocks = 96 elements), 4 rows/warp, 4 warps/block = 16 rows/block.
__global__ void mxfp4_up_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, 768]
    const int32_t* __restrict__ uniq_experts,     // [pairs]
    const int32_t* __restrict__ uniq_counts,      // [pairs]
    const int32_t* __restrict__ uniq_pairs,       // [pairs, MAX_PAIRS_PER_EXPERT]
    const uint8_t* __restrict__ w1,               // [E, N, 384]
    const uint8_t* __restrict__ s1,               // [E, N, 24]
    __nv_bfloat16* __restrict__ inter,            // [pairs, N]
    int N, int topk, float clamp_scale, float inv_clamp) {
  const int u = blockIdx.x;
  const int e = uniq_experts[u];
  if (e < 0) return;
  const int cnt = uniq_counts[u];
  if (cnt <= 0) return;

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int sub_row = tid >> 3; // 0..15
  const int sub_lane = tid & 7; // 0..7
  const int row = blockIdx.y * 16 + sub_row;
  if (row >= N) return;

  int pair_idx[MAX_PAIRS_PER_EXPERT];
  int src_row[MAX_PAIRS_PER_EXPERT];
  float acc[MAX_PAIRS_PER_EXPERT];
#pragma unroll
  for (int c = 0; c < MAX_PAIRS_PER_EXPERT; ++c) {
    if (c < cnt) {
      const int p = uniq_pairs[u * MAX_PAIRS_PER_EXPERT + c];
      pair_idx[c] = p;
      src_row[c] = p / topk;
      acc[c] = 0.f;
    }
  }

  const uint4* w_row = reinterpret_cast<const uint4*>(w1 + ((int64_t)e * N + row) * 384);
  const uint8_t* s_row = s1 + ((int64_t)e * N + row) * 24;

#pragma unroll
  for (int step = 0; step < 3; ++step) {
    const int blk = sub_lane + step * 8;  // 0..23
    const uint4 w4 = __ldcs(w_row + blk);
    const uint8_t sf = __ldg(s_row + blk);
    const int x_off = blk * 16;  // in __nv_bfloat162 units (32 bf16 = 16 bf162)
    for (int c = 0; c < cnt; ++c) {
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + (int64_t)src_row[c] * 768) + x_off;
      acc[c] += dot32_mxfp4_bf16(w4, sf, x2);
    }
  }

  // Reduce across 8 sub-lanes
  for (int c = 0; c < cnt; ++c) {
    float v = acc[c];
    v += __shfl_down_sync(0xffffffffu, v, 4, 8);
    v += __shfl_down_sync(0xffffffffu, v, 2, 8);
    v += __shfl_down_sync(0xffffffffu, v, 1, 8);
    if (sub_lane == 0) {
      // Exact clamped_relu2(16.0): round clamp to BF16 before relu^2
      const float clamped_f = clamp_scale * tanhf(v * inv_clamp);
      const float rounded = __bfloat162float(__float2bfloat16(clamped_f));
      const float r = rounded > 0.f ? rounded : 0.f;
      inter[(int64_t)pair_idx[c] * N + row] = __float2bfloat16(r * r);
    }
  }
}

// Down projection: K=4096 (128 uint4 blocks/row), N=768.
// 32 lanes/row (each reads 4 uint4 blocks = 128 elements), 4 warps/block = 4 rows/block.
__global__ void mxfp4_down_kernel(
    const __nv_bfloat16* __restrict__ inter,      // [pairs, 4096]
    const float* __restrict__ flat_w,             // [pairs]
    const int32_t* __restrict__ uniq_experts,     // [pairs]
    const int32_t* __restrict__ uniq_counts,      // [pairs]
    const int32_t* __restrict__ uniq_pairs,       // [pairs, MAX_PAIRS_PER_EXPERT]
    const uint8_t* __restrict__ w2,               // [E, N, 2048]
    const uint8_t* __restrict__ s2,               // [E, N, 128]
    float* __restrict__ pair_out,                 // [pairs, N]
    int N) {
  const int u = blockIdx.x;
  const int e = uniq_experts[u];
  if (e < 0) return;
  const int cnt = uniq_counts[u];
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.y * 4 + warp;
  if (row >= N) return;

  int pair_idx[MAX_PAIRS_PER_EXPERT];
  float acc[MAX_PAIRS_PER_EXPERT];
#pragma unroll
  for (int c = 0; c < MAX_PAIRS_PER_EXPERT; ++c) {
    if (c < cnt) {
      pair_idx[c] = uniq_pairs[u * MAX_PAIRS_PER_EXPERT + c];
      acc[c] = 0.f;
    }
  }

  const uint4* w_row = reinterpret_cast<const uint4*>(w2 + ((int64_t)e * N + row) * 2048);
  const uint8_t* s_row = s2 + ((int64_t)e * N + row) * 128;

#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int blk = lane + step * 32;  // 0..127
    const uint4 w4 = __ldcs(w_row + blk);
    const uint8_t sf = __ldg(s_row + blk);
    const int x_off = blk * 16;
    for (int c = 0; c < cnt; ++c) {
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(inter + (int64_t)pair_idx[c] * 4096) + x_off;
      acc[c] += dot32_mxfp4_bf16(w4, sf, x2);
    }
  }

  for (int c = 0; c < cnt; ++c) {
    float v = acc[c];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) {
      const int p = pair_idx[c];
      pair_out[(int64_t)p * N + row] = v * flat_w[p];
    }
  }
}

__global__ void reduce_pairs_kernel(
    const float* __restrict__ pair_out,  // [M, K, N]
    const int32_t* __restrict__ ids,     // [M, K]
    __nv_bfloat16* __restrict__ out,     // [M, N]
    int K, int N) {
  const int m = blockIdx.x;
  const int col = blockIdx.y * blockDim.x + threadIdx.x;
  if (col >= N) return;
  float sum = 0.f;
  for (int k = 0; k < K; ++k) {
    if (ids[m * K + k] >= 0) {
      sum += pair_out[((int64_t)m * K + k) * N + col];
    }
  }
  out[(int64_t)m * N + col] = __float2bfloat16(sum);
}

torch::Tensor mxfp4_moe_small(
    torch::Tensor x,            // [M, 768] bf16
    torch::Tensor topk_ids,     // [M, K] int32
    torch::Tensor topk_weights, // [M, K] fp32
    torch::Tensor w1,           // [E, 4096, 384] uint8
    torch::Tensor s1,           // [E, 4096, 24] uint8
    torch::Tensor w2,           // [E, 768, 2048] uint8
    torch::Tensor s2,           // [E, 768, 128] uint8
    double clamp_scale) {
  const int M = x.size(0);
  const int L = x.size(1);
  const int K = topk_ids.size(1);
  const int I = w1.size(1);
  auto out = torch::empty({M, L}, x.options());
  if (M == 0) return out;

  const int pairs = M * K;
  auto i32_opts = topk_ids.options();
  auto uniq_experts = torch::empty({pairs}, i32_opts);
  auto uniq_counts = torch::empty({pairs}, i32_opts);
  auto uniq_pairs = torch::empty({pairs, MAX_PAIRS_PER_EXPERT}, i32_opts);
  auto inter = torch::empty({pairs, I}, x.options());
  auto pair_out = torch::empty({pairs, L}, x.options().dtype(torch::kFloat32));

  auto stream = at::cuda::getCurrentCUDAStream();
  group_experts_kernel<<<1, 1, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      uniq_experts.data_ptr<int32_t>(),
      uniq_counts.data_ptr<int32_t>(),
      uniq_pairs.data_ptr<int32_t>(),
      pairs);

  dim3 grid1(pairs, (I + 15) / 16);
  mxfp4_up_kernel<<<grid1, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      uniq_experts.data_ptr<int32_t>(),
      uniq_counts.data_ptr<int32_t>(),
      uniq_pairs.data_ptr<int32_t>(),
      w1.data_ptr<uint8_t>(),
      s1.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>()),
      I, K, static_cast<float>(clamp_scale), static_cast<float>(1.0 / clamp_scale));

  dim3 grid2(pairs, (L + 3) / 4);
  mxfp4_down_kernel<<<grid2, 128, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>()),
      topk_weights.data_ptr<float>(),
      uniq_experts.data_ptr<int32_t>(),
      uniq_counts.data_ptr<int32_t>(),
      uniq_pairs.data_ptr<int32_t>(),
      w2.data_ptr<uint8_t>(),
      s2.data_ptr<uint8_t>(),
      pair_out.data_ptr<float>(),
      L);

  dim3 grid3(M, (L + 255) / 256);
  reduce_pairs_kernel<<<grid3, 256, 0, stream>>>(
      pair_out.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      K, L);

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mxfp4_moe_small", &mxfp4_moe_small, "Native SM121 MXFP4 distinct-expert MoE for small M");
}
