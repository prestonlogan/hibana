// Flash-Next's HyperConnection.mix for 1-4 rows in two streaming launches, in place of the fused chain's six
// (quantize, down GEMV, silu, quantize, up GEMV, gate_mean):
//   hyper_down_silu:    [M, 10240] BF16 x [320, 10240]^T FP8 -> silu -> [M, 320] FP32
//   hyper_up_gate_mean: [M, 320] FP32 x [10240, 320]^T FP8 -> sigmoid * normed -> mean over hc = 4 -> [M, 2560] BF16
// Activations stay BF16/FP32 (no FP8 activation rounding); each weight vector's 16 FP8 values are unpacked once, outside
// the loop over rows.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace {

__device__ __forceinline__ void unpack16_fp8(const float4 wv, float wf[16]) {
  const __nv_fp8x2_e4m3* w2 = reinterpret_cast<const __nv_fp8x2_e4m3*>(&wv);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 f = static_cast<float2>(w2[i]);
    wf[2 * i] = f.x;
    wf[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ float dot16_unpacked_bf16(const float wf[16], const uint4 x0, const uint4 x1) {
  const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
  const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(b0[i]);
    acc = fmaf(wf[2 * i], xf.x, acc);
    acc = fmaf(wf[2 * i + 1], xf.y, acc);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(b1[i]);
    acc = fmaf(wf[8 + 2 * i], xf.x, acc);
    acc = fmaf(wf[8 + 2 * i + 1], xf.y, acc);
  }
  return acc;
}

__device__ __forceinline__ float dot16_unpacked_f32(const float wf[16], const float* __restrict__ xp) {
  const float4* xf4 = reinterpret_cast<const float4*>(xp);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 xv = xf4[i];
    acc = fmaf(wf[4 * i + 0], xv.x, acc);
    acc = fmaf(wf[4 * i + 1], xv.y, acc);
    acc = fmaf(wf[4 * i + 2], xv.z, acc);
    acc = fmaf(wf[4 * i + 3], xv.w, acc);
  }
  return acc;
}

template <int M>
__global__ void __launch_bounds__(128) hyper_down_silu_kernel(
    float* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scale,
    const int N_down,
    const int K,
    const int rowwise_scale) {
  const int r = blockIdx.x;
  if (r >= N_down) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint8_t* w_row = w + static_cast<size_t>(r) * K;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.0f;

  for (int k = (warp * 32 + lane) * 16; k < K; k += 128 * 16) {
    const float4 wv = __ldcs(reinterpret_cast<const float4*>(w_row + k));
    float wf[16];
    unpack16_fp8(wv, wf);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K + k;
      const uint4 x0 = *reinterpret_cast<const uint4*>(xm);
      const uint4 x1 = *reinterpret_cast<const uint4*>(xm + 8);
      acc[m] += dot16_unpacked_bf16(wf, x0, x1);
    }
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
    }
  }

  __shared__ float smem[4][M];
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) smem[warp][m] = acc[m];
  }
  __syncthreads();

  if (threadIdx.x < M) {
    const int m = threadIdx.x;
    const float s = (smem[0][m] + smem[1][m] + smem[2][m] + smem[3][m]) * w_scale[rowwise_scale ? r : 0];
    d_out[m * N_down + r] = s / (1.0f + __expf(-s));
  }
}

template <int M, int K_RANK>
__global__ void __launch_bounds__(128) hyper_up_gate_mean_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ d_silu,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ normed,
    const int H,
    const int rowwise_scale) {
  __shared__ __align__(16) float sd[M * K_RANK];

  const int tid = threadIdx.x;
  const int total_f4 = (M * K_RANK) >> 2;
  const float4* src4 = reinterpret_cast<const float4*>(d_silu);
  float4* dst4 = reinterpret_cast<float4*>(sd);
  for (int i = tid; i < total_f4; i += 128) {
    dst4[i] = src4[i];
  }
  __syncthreads();

  const int group_in_block = tid >> 2;
  const int sub_lane = tid & 3;
  const int c = blockIdx.x * 32 + group_in_block;
  if (c >= H) return;

  float sum_m[M];
#pragma unroll
  for (int m = 0; m < M; ++m) sum_m[m] = 0.0f;

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint8_t* w_row = w_up + static_cast<size_t>(s * H + c) * K_RANK;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

#pragma unroll
    for (int k = sub_lane * 16; k < K_RANK; k += 64) {
      const float4 wv = __ldcs(reinterpret_cast<const float4*>(w_row + k));
      float wf[16];
      unpack16_fp8(wv, wf);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        acc[m] += dot16_unpacked_f32(wf, sd + m * K_RANK + k);
      }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
      acc[m] += __shfl_xor_sync(0xffffffff, acc[m], 2);
      acc[m] += __shfl_xor_sync(0xffffffff, acc[m], 1);
    }

    if (sub_lane == 0) {
      const int col_idx = s * H + c;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float sc = w_scale[rowwise_scale ? col_idx : 0];
        const float g = 1.0f / (1.0f + __expf(-(acc[m] * sc)));
        const float nv = __bfloat162float(normed[static_cast<size_t>(m) * (4 * H) + col_idx]);
        sum_m[m] = fmaf(g, nv, sum_m[m]);
      }
    }
  }

  if (sub_lane == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      out[static_cast<size_t>(m) * H + c] = __float2bfloat16(sum_m[m] * 0.25f);
    }
  }
}

template <int M>
torch::Tensor dispatch_mix(
    torch::Tensor normed,
    torch::Tensor w_down,
    torch::Tensor s_down,
    torch::Tensor w_up,
    torch::Tensor s_up,
    int H) {
  const int N_down = w_down.size(0);
  const int K = normed.size(1);
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto d_silu = torch::empty({M, N_down}, normed.options().dtype(at::kFloat));
  auto out = torch::empty({M, H}, normed.options().dtype(at::kBFloat16));

  hyper_down_silu_kernel<M><<<N_down, 128, 0, stream>>>(
      d_silu.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
      static_cast<const uint8_t*>(w_down.data_ptr()),
      s_down.data_ptr<float>(),
      N_down,
      K,
      static_cast<int>(s_down.numel() > 1));

  const int blocks_up = (H + 31) / 32;
  if (N_down == 256) {
    hyper_up_gate_mean_kernel<M, 256><<<blocks_up, 128, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        d_silu.data_ptr<float>(),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        s_up.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
        H,
        static_cast<int>(s_up.numel() > 1));
  } else {
    hyper_up_gate_mean_kernel<M, 320><<<blocks_up, 128, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        d_silu.data_ptr<float>(),
        static_cast<const uint8_t*>(w_up.data_ptr()),
        s_up.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(normed.data_ptr()),
        H,
        static_cast<int>(s_up.numel() > 1));
  }
  return out;
}

}  // namespace

torch::Tensor hyper_mix_fp8(
    torch::Tensor normed,
    torch::Tensor w_down,
    torch::Tensor s_down,
    torch::Tensor w_up,
    torch::Tensor s_up,
    int64_t hidden) {
  const int M = static_cast<int>(normed.size(0));
  TORCH_CHECK((w_down.size(0) == 256 || w_down.size(0) == 320) && normed.size(1) % 2048 == 0, "hyper_mix_fp8 supports rank 256 or 320");
  switch (M) {
    case 1: return dispatch_mix<1>(normed, w_down, s_down, w_up, s_up, static_cast<int>(hidden));
    case 2: return dispatch_mix<2>(normed, w_down, s_down, w_up, s_up, static_cast<int>(hidden));
    case 3: return dispatch_mix<3>(normed, w_down, s_down, w_up, s_up, static_cast<int>(hidden));
    case 4: return dispatch_mix<4>(normed, w_down, s_down, w_up, s_up, static_cast<int>(hidden));
    case 5: return dispatch_mix<5>(normed, w_down, s_down, w_up, s_up, static_cast<int>(hidden));
    case 6: return dispatch_mix<6>(normed, w_down, s_down, w_up, s_up, static_cast<int>(hidden));
    case 7: return dispatch_mix<7>(normed, w_down, s_down, w_up, s_up, static_cast<int>(hidden));
    case 8: return dispatch_mix<8>(normed, w_down, s_down, w_up, s_up, static_cast<int>(hidden));
    case 9: return dispatch_mix<9>(normed, w_down, s_down, w_up, s_up, static_cast<int>(hidden));
    default:
      TORCH_CHECK(false, "hyper_mix_fp8 supports M in 1..9, got ", M);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hyper_mix_fp8", &hyper_mix_fp8, "Fused small-M HyperConnection.mix (SM121 v2 hoisted FP8)");
}
