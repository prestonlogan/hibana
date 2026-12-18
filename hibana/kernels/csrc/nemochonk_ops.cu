// Native vectorized CUDA elementwise/residual kernels for NemoChonk-Nano:
// - wide_write_read_rms: 3-stream wide residual write + 1-or-2 readouts + RMSNorm (384 thr x uint4 = exact H=3072!)
// - gated_rms_norm_after_gate: 1 warp per 64-dim value head (ZERO __syncthreads()!)
// - clamped_relu2: 128-bit vectorized with exact branch-skip of tanhf() on x <= 0!

#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float fast_sigmoid_rn(float x) {
  return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

// Each block handles 1 token row (H=3072 -> 384 threads x 8 BF16 = 3072 exact, 128-bit vectorized!)
template <int NUM_STREAMS, bool DO_WRITE, bool HAS_EXTRA, bool HAS_READ2>
__global__ __launch_bounds__(384) void wide_write_read_rms_3072_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    __nv_bfloat16* __restrict__ new_streams,
    const float* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    int64_t streams_stride, int64_t update_stride, int64_t extra_stride,
    int64_t out1_stride, int64_t out2_stride,
    float eps, float max_forget) {
  constexpr int H = 3072;
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;  // 0..383
  const int col = tid << 3;     // 0..3064 step 8

  __shared__ float s_w[NUM_STREAMS];
  __shared__ float s_ret[NUM_STREAMS];
  __shared__ float s_f1[NUM_STREAMS];
  __shared__ float s_f2[NUM_STREAMS];
  __shared__ float sm_red1[12];
  __shared__ float sm_red2[12];

  if (tid < NUM_STREAMS) {
    if constexpr (DO_WRITE) {
      s_w[tid] = fast_sigmoid_rn(write_logit[tid]) * 2.0f;
      s_ret[tid] = fmaf(fast_sigmoid_rn(-retention_logit[tid]), -max_forget, 1.0f);
    }
    const float f1 = fast_sigmoid_rn(read_logit1[tid]);
    s_f1[tid] = __bfloat162float(__float2bfloat16(f1));
    if constexpr (HAS_READ2) {
      const float f2 = fast_sigmoid_rn(read_logit2[tid]);
      s_f2[tid] = __bfloat162float(__float2bfloat16(f2));
    }
  }
  __syncthreads();

  float upd[8];
  if constexpr (DO_WRITE) {
    const uint4 u4 = *reinterpret_cast<const uint4*>(update + row * update_stride + col);
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&u4);
#pragma unroll
    for (int i = 0; i < 8; ++i) upd[i] = __bfloat162float(ub[i]);
    if constexpr (HAS_EXTRA) {
      const uint4 e4 = *reinterpret_cast<const uint4*>(extra_update + row * extra_stride + col);
      const __nv_bfloat16* eb = reinterpret_cast<const __nv_bfloat16*>(&e4);
#pragma unroll
      for (int i = 0; i < 8; ++i) upd[i] += __bfloat162float(eb[i]);
    }
  }

  float mix1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float mix2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const __nv_bfloat16* row_ptr = streams + row * streams_stride;
  __nv_bfloat16* dst_row = new_streams + row * (NUM_STREAMS * H);

#pragma unroll
  for (int s = 0; s < NUM_STREAMS; ++s) {
    const uint4 x4 = *reinterpret_cast<const uint4*>(row_ptr + s * H + col);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&x4);
    __nv_bfloat16 out_s[8];
    const float f1 = s_f1[s];
    const float f2 = HAS_READ2 ? s_f2[s] : 0.f;
    const float ws = DO_WRITE ? s_w[s] : 0.f;
    const float rs = DO_WRITE ? s_ret[s] : 1.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float xf = __bfloat162float(xb[i]);
      if constexpr (DO_WRITE) {
        const __nv_bfloat16 nx = __float2bfloat16(fmaf(upd[i], ws, xf * rs));
        out_s[i] = nx;
        xf = __bfloat162float(nx);
      }
      mix1[i] = fmaf(f1, xf, mix1[i]);
      if constexpr (HAS_READ2) mix2[i] = fmaf(f2, xf, mix2[i]);
    }
    if constexpr (DO_WRITE) {
      *reinterpret_cast<uint4*>(dst_row + s * H + col) = *reinterpret_cast<const uint4*>(out_s);
    }
  }

  // Round mix1/mix2 to BF16 before variance (exact match to Triton _rms_norm_store!)
  float ss1 = 0.f, ss2 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    mix1[i] = __bfloat162float(__float2bfloat16(mix1[i]));
    ss1 += mix1[i] * mix1[i];
    if constexpr (HAS_READ2) {
      mix2[i] = __bfloat162float(__float2bfloat16(mix2[i]));
      ss2 += mix2[i] * mix2[i];
    }
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ss1 += __shfl_down_sync(0xffffffffu, ss1, off);
    if constexpr (HAS_READ2) ss2 += __shfl_down_sync(0xffffffffu, ss2, off);
  }
  if (lane == 0) {
    sm_red1[warp] = ss1;
    if constexpr (HAS_READ2) sm_red2[warp] = ss2;
  }
  __syncthreads();

  if (warp == 0) {
    float v1 = (lane < 12) ? sm_red1[lane] : 0.f;
    float v2 = (HAS_READ2 && lane < 12) ? sm_red2[lane] : 0.f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      v1 += __shfl_down_sync(0xffffffffu, v1, off);
      if constexpr (HAS_READ2) v2 += __shfl_down_sync(0xffffffffu, v2, off);
    }
    if (lane == 0) {
      sm_red1[0] = rsqrtf(__fdiv_rn(v1, static_cast<float>(H)) + eps);
      if constexpr (HAS_READ2) sm_red2[0] = rsqrtf(__fdiv_rn(v2, static_cast<float>(H)) + eps);
    }
  }
  __syncthreads();

  const float rstd1 = sm_red1[0];
  const uint4 w1_4 = *reinterpret_cast<const uint4*>(norm_w1 + col);
  const __nv_bfloat16* w1b = reinterpret_cast<const __nv_bfloat16*>(&w1_4);
  __nv_bfloat16 o1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o1[i] = __float2bfloat16(mix1[i] * rstd1 * __bfloat162float(w1b[i]));
  *reinterpret_cast<uint4*>(out1 + row * out1_stride + col) = *reinterpret_cast<const uint4*>(o1);

  if constexpr (HAS_READ2) {
    const float rstd2 = sm_red2[0];
    const uint4 w2_4 = *reinterpret_cast<const uint4*>(norm_w2 + col);
    const __nv_bfloat16* w2b = reinterpret_cast<const __nv_bfloat16*>(&w2_4);
    __nv_bfloat16 o2[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o2[i] = __float2bfloat16(mix2[i] * rstd2 * __bfloat162float(w2b[i]));
    *reinterpret_cast<uint4*>(out2 + row * out2_stride + col) = *reinterpret_cast<const uint4*>(o2);
  }
}

// 1 warp per (tok, grp) for group_size=64 (2 elements/lane, ZERO __syncthreads()!)
__global__ __launch_bounds__(32) void gated_rms_norm_64_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int64_t sx_t, int64_t sz_t, int64_t so_t, float eps) {
  const int64_t tok = blockIdx.x;
  const int grp = blockIdx.y;
  const int lane = threadIdx.x;
  const int off = grp * 64 + lane * 2;

  const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x + tok * sx_t + off);
  const __nv_bfloat162 z2 = *reinterpret_cast<const __nv_bfloat162*>(z + tok * sz_t + off);
  const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(w + off);
  const float2 xf = __bfloat1622float2(x2);
  const float2 zf = __bfloat1622float2(z2);
  const float2 wf = __bfloat1622float2(w2);

  const float y0 = xf.x * (zf.x * fast_sigmoid_rn(zf.x));
  const float y1 = xf.y * (zf.y * fast_sigmoid_rn(zf.y));
  float ss = y0 * y0 + y1 * y1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
  const __nv_bfloat162 res = __floats2bfloat162_rn(y0 * rstd * wf.x, y1 * rstd * wf.y);
  *reinterpret_cast<__nv_bfloat162*>(out + tok * so_t + off) = res;
}

// Vectorized 8x BF16 clamped_relu2 skipping tanhf() whenever x <= 0!
__global__ __launch_bounds__(256) void clamped_relu2_vec8_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int64_t n_vec8, float scale, float inv_scale) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec8) return;
  const uint4 v4 = reinterpret_cast<const uint4*>(in)[idx];
  const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&v4);
  __nv_bfloat16 ob[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float xf = __bfloat162float(vb[i]);
    if (xf <= 0.f) {
      ob[i] = __float2bfloat16(0.f);
    } else {
      const float c = __bfloat162float(__float2bfloat16(scale * tanhf(xf * inv_scale)));
      ob[i] = __float2bfloat16(c * c);
    }
  }
  reinterpret_cast<uint4*>(out)[idx] = *reinterpret_cast<const uint4*>(ob);
}

void wide_write_read_rms_cuda(
    torch::Tensor streams, torch::Tensor update, torch::Tensor extra_update,
    torch::Tensor write_logit, torch::Tensor retention_logit, torch::Tensor new_streams,
    torch::Tensor read_logit1, torch::Tensor norm_w1, torch::Tensor out1,
    torch::Tensor read_logit2, torch::Tensor norm_w2, torch::Tensor out2,
    double eps, double max_forget, bool do_write, bool has_extra, bool has_read2) {
  const int T = streams.size(0);
  if (T == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* sp = reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr<at::BFloat16>());
  auto* up = reinterpret_cast<const __nv_bfloat16*>(update.data_ptr<at::BFloat16>());
  auto* ep = reinterpret_cast<const __nv_bfloat16*>(extra_update.data_ptr<at::BFloat16>());
  auto* nsp = reinterpret_cast<__nv_bfloat16*>(new_streams.data_ptr<at::BFloat16>());
  auto* nw1 = reinterpret_cast<const __nv_bfloat16*>(norm_w1.data_ptr<at::BFloat16>());
  auto* o1 = reinterpret_cast<__nv_bfloat16*>(out1.data_ptr<at::BFloat16>());
  auto* nw2 = reinterpret_cast<const __nv_bfloat16*>(norm_w2.data_ptr<at::BFloat16>());
  auto* o2 = reinterpret_cast<__nv_bfloat16*>(out2.data_ptr<at::BFloat16>());
  const int64_t ss = streams.stride(0), us = do_write ? update.stride(0) : 0;
  const int64_t es = has_extra ? extra_update.stride(0) : 0;
  const int64_t o1s = out1.stride(0), o2s = has_read2 ? out2.stride(0) : 0;
  const float feps = static_cast<float>(eps), fmf = static_cast<float>(max_forget);
  const float* wl = write_logit.data_ptr<float>();
  const float* rl = retention_logit.data_ptr<float>();
  const float* r1 = read_logit1.data_ptr<float>();
  const float* r2 = read_logit2.data_ptr<float>();

#define LAUNCH_WR(DW, HE, HR) \
  wide_write_read_rms_3072_kernel<3, DW, HE, HR><<<T, 384, 0, stream>>>( \
      sp, up, ep, wl, rl, nsp, r1, nw1, o1, r2, nw2, o2, ss, us, es, o1s, o2s, feps, fmf)
  if (!do_write) {
    if (!has_read2) LAUNCH_WR(false, false, false);
    else LAUNCH_WR(false, false, true);
  } else if (!has_extra) {
    if (!has_read2) LAUNCH_WR(true, false, false);
    else LAUNCH_WR(true, false, true);
  } else {
    if (!has_read2) LAUNCH_WR(true, true, false);
    else LAUNCH_WR(true, true, true);
  }
#undef LAUNCH_WR
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor gated_rms_norm_64_cuda(torch::Tensor x, torch::Tensor z, torch::Tensor w, double eps) {
  const int T = x.size(0);
  const int D = w.size(0);
  auto out = torch::empty({T, D}, x.options());
  if (T == 0) return out;
  const int groups = D / 64;
  auto stream = at::cuda::getCurrentCUDAStream();
  gated_rms_norm_64_kernel<<<dim3(T, groups), 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      x.stride(0), z.stride(0), out.stride(0), static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor clamped_relu2_cuda(torch::Tensor x, double scale) {
  auto out = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return out;
  const int64_t n_vec8 = n / 8;
  auto stream = at::cuda::getCurrentCUDAStream();
  clamped_relu2_vec8_kernel<<<(n_vec8 + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      n_vec8, static_cast<float>(scale), static_cast<float>(1.0 / scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


__global__ __launch_bounds__(32) void bf16_gather_dot_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const int64_t* __restrict__ ids,
    float* __restrict__ out,
    int K, int R) {
  const int r = blockIdx.x;
  const int b = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t row = ids[(int64_t)b * R + r];
  const uint4* xp = reinterpret_cast<const uint4*>(x + (int64_t)b * K);
  const uint4* wp = reinterpret_cast<const uint4*>(w + row * K);
  const int n_vec8 = K >> 3;
  float acc = 0.f;
  for (int i = lane; i < n_vec8; i += 32) {
    const uint4 xv = __ldg(xp + i);
    const uint4 wv = __ldcs(wp + i);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      const float2 wf = __bfloat1622float2(w2[j]);
      acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if (lane == 0) out[(int64_t)b * R + r] = acc;
}

torch::Tensor bf16_gather_dot(torch::Tensor x, torch::Tensor w, torch::Tensor ids) {
  const int B = x.size(0), K = x.size(1), R = ids.size(1);
  TORCH_CHECK((K % 8) == 0, "bf16_gather_dot requires K % 8 == 0");
  auto out = torch::empty({B, R}, x.options().dtype(torch::kFloat32));
  auto st = at::cuda::getCurrentCUDAStream();
  bf16_gather_dot_kernel<<<dim3(R, B), 32, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>()),
      ids.data_ptr<int64_t>(), out.data_ptr<float>(), K, R);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bf16_gather_dot", &bf16_gather_dot);
  m.def("wide_write_read_rms", &wide_write_read_rms_cuda);
  m.def("gated_rms_norm_64", &gated_rms_norm_64_cuda);
  m.def("clamped_relu2", &clamped_relu2_cuda);
}
