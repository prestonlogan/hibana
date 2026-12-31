// Native vectorized CUDA elementwise/residual kernels for NemoChonk-Nano:
// - wide_write_read_rms: 3-stream wide residual write + 1-or-2 readouts + RMSNorm (384 thr x uint4 = exact H=3072!)
// - gated_rms_norm_after_gate: 1 warp per 64-dim value head (ZERO __syncthreads()!)
// - clamped_relu2: 128-bit vectorized with exact branch-skip of tanhf() on x <= 0!

#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <type_traits>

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


constexpr int MINP_CHUNKS = 32;
constexpr int MINP_CAP = 128;

__device__ __forceinline__ float atomicMaxFloat(float* addr, float val) {
  int* addr_i = reinterpret_cast<int*>(addr);
  int old = *addr_i, assumed;
  do {
    assumed = old;
    if (__int_as_float(assumed) >= val) break;
    old = atomicCAS(addr_i, assumed, __float_as_int(val));
  } while (assumed != old);
  return __int_as_float(old);
}

__global__ __launch_bounds__(256) void minp_row_max_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ row_max,
    int V) {
  const int row = blockIdx.y;
  const int chunk = blockIdx.x;
  const int tid = threadIdx.x;
  const int n_vec8 = V >> 3;
  const int per = (n_vec8 + MINP_CHUNKS - 1) / MINP_CHUNKS;
  const int s0 = chunk * per;
  const int s1 = min(s0 + per, n_vec8);
  const uint4* lp = reinterpret_cast<const uint4*>(logits + (int64_t)row * V);

  float m = -1e30f;
  for (int i = s0 + tid; i < s1; i += 256) {
    const uint4 v = __ldcs(lp + i);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(b2[j]);
      m = fmaxf(m, fmaxf(f.x, f.y));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = m;
  __syncthreads();
  if (tid < 8) {
    m = sm[tid];
    m = fmaxf(m, __shfl_down_sync(0xffu, m, 4));
    m = fmaxf(m, __shfl_down_sync(0xffu, m, 2));
    m = fmaxf(m, __shfl_down_sync(0xffu, m, 1));
    if (tid == 0) atomicMaxFloat(row_max + row, m);
  }
}

__global__ __launch_bounds__(256) void minp_collect_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ row_max,
    const float* __restrict__ row_delta,
    float* __restrict__ out_vals,
    int64_t* __restrict__ out_ids,
    int32_t* __restrict__ counts,
    int V) {
  const int row = blockIdx.y;
  const int chunk = blockIdx.x;
  const int tid = threadIdx.x;
  const float thr = row_max[row] + row_delta[row];
  const int n_vec8 = V >> 3;
  const int per = (n_vec8 + MINP_CHUNKS - 1) / MINP_CHUNKS;
  const int s0 = chunk * per;
  const int s1 = min(s0 + per, n_vec8);
  const uint4* lp = reinterpret_cast<const uint4*>(logits + (int64_t)row * V);

  for (int i = s0 + tid; i < s1; i += 256) {
    const uint4 v = __ldcs(lp + i);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    const int base_col = i << 3;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(b2[j]);
      if (f.x >= thr) {
        const int pos = atomicAdd(counts + row, 1);
        if (pos < MINP_CAP) {
          out_vals[(int64_t)row * MINP_CAP + pos] = f.x;
          out_ids[(int64_t)row * MINP_CAP + pos] = base_col + (j << 1);
        }
      }
      if (f.y >= thr) {
        const int pos = atomicAdd(counts + row, 1);
        if (pos < MINP_CAP) {
          out_vals[(int64_t)row * MINP_CAP + pos] = f.y;
          out_ids[(int64_t)row * MINP_CAP + pos] = base_col + (j << 1) + 1;
        }
      }
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> minp_candidates(
    torch::Tensor logits, torch::Tensor row_delta) {
  const int R = logits.size(0), V = logits.size(1);
  TORCH_CHECK((V % 8) == 0, "minp_candidates requires V % 8 == 0");
  auto opts_f = logits.options().dtype(torch::kFloat32);
  auto row_max = torch::full({R}, -1e30f, opts_f);
  auto out_vals = torch::full({R, MINP_CAP}, -INFINITY, opts_f);
  auto out_ids = torch::zeros({R, MINP_CAP}, logits.options().dtype(torch::kInt64));
  auto counts = torch::zeros({R}, logits.options().dtype(torch::kInt32));
  auto st = at::cuda::getCurrentCUDAStream();
  auto* lp = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
  dim3 g(MINP_CHUNKS, R);
  minp_row_max_kernel<<<g, 256, 0, st>>>(lp, row_max.data_ptr<float>(), V);
  minp_collect_kernel<<<g, 256, 0, st>>>(lp, row_max.data_ptr<float>(), row_delta.data_ptr<float>(),
      out_vals.data_ptr<float>(), out_ids.data_ptr<int64_t>(), counts.data_ptr<int32_t>(), V);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_vals, out_ids, counts};
}


// Fused rejection sampling over minp_candidates [B, k+1, MINP_CAP=128] -> (accepted [B], correction [B], overflow [1]).
// 1 block per batch item b, 128 threads (1 thread per candidate slot).
// Exact mathematical equivalence to rejection.verify_batch (point-mass or sparse draft law q on support):
//   - computes exact softmax(vals / temp) per step j = 0..k
//   - accepts draft y_j iff u[b, j] < min(1, p_j(y_j) / q_j(y_j))
//   - at first rejection a < k: draws from max(p_a - q_a, 0) normalized (or p_a if residual mass == 0) via inverse CDF
//   - at a == k (all accepted): draws bonus from p_k via inverse CDF
//   - sets overflow[0] = 1 if any (b, j) had counts > MINP_CAP so caller falls back to full topk path!
__global__ __launch_bounds__(128) void minp_reject_kernel(
    const float* __restrict__ vals,        // [B * (k+1), 128]
    const int64_t* __restrict__ ids,       // [B * (k+1), 128]
    const int32_t* __restrict__ counts,    // [B * (k+1)]
    const int64_t* __restrict__ tokens,    // [B, k]
    const float* __restrict__ q,           // [B, k, W] or nullptr (point-mass)
    const int64_t* __restrict__ support,   // [B, k, W] or nullptr
    const float* __restrict__ u_rand,      // [B, k+1]
    const float* __restrict__ temps,       // [B]
    int64_t* __restrict__ out_acc,         // [B]
    int64_t* __restrict__ out_corr,        // [B]
    int32_t* __restrict__ out_ovf,         // [1]
    int k, int W) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;  // 0..127
  const int s_len = k + 1;
  const int row0 = b * s_len;

  // Check overflow across all s_len rows of batch b
  __shared__ int ovf_s;
  if (tid == 0) ovf_s = 0;
  __syncthreads();
  if (tid < s_len && counts[row0 + tid] > MINP_CAP) {
    atomicOr(&ovf_s, 1);
  }
  __syncthreads();
  if (ovf_s) {
    if (tid == 0) {
      atomicOr(out_ovf, 1);
      out_acc[b] = 0;
      out_corr[b] = 0;
    }
    return;
  }

  const float inv_t = 1.0f / temps[b];
  __shared__ float sm_red[4];
  __shared__ int sm_acc;

  auto block_max = [&](float v) -> float {
    float x = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, o));
    if ((tid & 31) == 0) sm_red[tid >> 5] = x;
    __syncthreads();
    if (tid == 0) sm_red[0] = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
    __syncthreads();
    return sm_red[0];
  };

  auto block_sum = [&](float v) -> float {
    float x = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o);
    if ((tid & 31) == 0) sm_red[tid >> 5] = x;
    __syncthreads();
    if (tid == 0) sm_red[0] = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
    __syncthreads();
    return sm_red[0];
  };

  if (tid == 0) sm_acc = k;
  __syncthreads();

  // Check draft acceptance j = 0 .. k-1 sequentially until first rejection
  for (int j = 0; j < k; ++j) {
    const int r = row0 + j;
    const float v = vals[(int64_t)r * MINP_CAP + tid] * inv_t;
    const int64_t cid = ids[(int64_t)r * MINP_CAP + tid];
    const float m = block_max(v);
    const float ex = isfinite(v) ? expf(v - m) : 0.f;
    const float Z = block_sum(ex);
    const float p = (Z > 0.f) ? (ex / Z) : 0.f;

    const int64_t tok = tokens[(int64_t)b * k + j];
    const float py_part = (cid == tok && isfinite(v)) ? p : 0.f;
    const float py = block_sum(py_part);

    float qy = 1.0f;
    if (q != nullptr) {
      float qy_part = 0.f;
      if (tid < W) {
        if (support[((int64_t)b * k + j) * W + tid] == tok) qy_part = q[((int64_t)b * k + j) * W + tid];
      }
      qy = block_sum(qy_part);
    }

    if (tid == 0) {
      const float thr = (qy > 0.f) ? fminf(1.0f, py / fmaxf(qy, 1e-30f)) : 0.0f;
      if (!(u_rand[(int64_t)b * s_len + j] < thr)) {
        sm_acc = j;
      }
    }
    __syncthreads();
    if (sm_acc == j) break;
  }

  const int a = sm_acc;
  const int r = row0 + a;
  const float v = vals[(int64_t)r * MINP_CAP + tid] * inv_t;
  const int64_t cid = ids[(int64_t)r * MINP_CAP + tid];
  const float m = block_max(v);
  const float ex = isfinite(v) ? expf(v - m) : 0.f;
  const float Z = block_sum(ex);
  const float p_sel = (Z > 0.f) ? (ex / Z) : 0.f;

  float sel = p_sel;
  if (a < k) {
    if (q == nullptr) {
      const int64_t drafted = tokens[(int64_t)b * k + a];
      if (cid == drafted && isfinite(v)) sel = 0.f;
    } else {
      float q_at = 0.f;
      if (isfinite(v)) {
        const int64_t base_q = ((int64_t)b * k + a) * W;
        for (int w = 0; w < W; ++w) {
          if (support[base_q + w] == cid) q_at += q[base_q + w];
        }
      }
      sel = fmaxf(p_sel - q_at, 0.f);
    }
  }
  const float mass = block_sum(sel);
  if (mass <= 0.f) sel = p_sel;

  // Exact inclusive scan across 128 threads -> inverse CDF draw with u_rand[b, k]
  __shared__ float sm_cdf[128];
  __shared__ int64_t sm_ids[128];
  sm_cdf[tid] = sel;
  sm_ids[tid] = cid;
  __syncthreads();
  if (tid == 0) {
    float run = 0.f;
    for (int i = 0; i < 128; ++i) {
      run += sm_cdf[i];
      sm_cdf[i] = run;
    }
    const float target = u_rand[(int64_t)b * s_len + k] * run;
    int pick = 127;
    for (int i = 0; i < 128; ++i) {
      if (sm_cdf[i] > target) { pick = i; break; }
    }
    out_acc[b] = a;
    out_corr[b] = sm_ids[pick];
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> minp_verify(
    torch::Tensor logits, torch::Tensor row_delta, torch::Tensor tokens,
    c10::optional<torch::Tensor> q_opt, c10::optional<torch::Tensor> sup_opt,
    torch::Tensor u_rand, torch::Tensor temps) {
  const int B = logits.size(0), s_len = logits.size(1), V = logits.size(2);
  const int k = s_len - 1, R = B * s_len;
  TORCH_CHECK((V % 8) == 0, "minp_verify requires V % 8 == 0");
  auto opts_f = logits.options().dtype(torch::kFloat32);
  auto opts_i64 = logits.options().dtype(torch::kInt64);
  auto opts_i32 = logits.options().dtype(torch::kInt32);
  auto row_max = torch::full({R}, -1e30f, opts_f);
  auto out_vals = torch::full({R, MINP_CAP}, -INFINITY, opts_f);
  auto out_ids = torch::zeros({R, MINP_CAP}, opts_i64);
  auto counts = torch::zeros({R}, opts_i32);
  auto out_acc = torch::empty({B}, opts_i64);
  auto out_corr = torch::empty({B}, opts_i64);
  auto out_ovf = torch::zeros({1}, opts_i32);
  auto st = at::cuda::getCurrentCUDAStream();
  auto* lp = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
  dim3 g(MINP_CHUNKS, R);
  minp_row_max_kernel<<<g, 256, 0, st>>>(lp, row_max.data_ptr<float>(), V);
  minp_collect_kernel<<<g, 256, 0, st>>>(lp, row_max.data_ptr<float>(), row_delta.data_ptr<float>(),
      out_vals.data_ptr<float>(), out_ids.data_ptr<int64_t>(), counts.data_ptr<int32_t>(), V);
  const float* qp = q_opt.has_value() ? q_opt->data_ptr<float>() : nullptr;
  const int64_t* sp = sup_opt.has_value() ? sup_opt->data_ptr<int64_t>() : nullptr;
  const int W = q_opt.has_value() ? q_opt->size(2) : 0;
  minp_reject_kernel<<<B, 128, 0, st>>>(
      out_vals.data_ptr<float>(), out_ids.data_ptr<int64_t>(), counts.data_ptr<int32_t>(),
      tokens.data_ptr<int64_t>(), qp, sp, u_rand.data_ptr<float>(), temps.data_ptr<float>(),
      out_acc.data_ptr<int64_t>(), out_corr.data_ptr<int64_t>(), out_ovf.data_ptr<int32_t>(), k, W);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_acc, out_corr, out_ovf};
}


// Reduce one value per candidate. Synchronize before reusing warp scratch, including when
// consecutive reductions (such as max and sum) use the same shared memory.
template <int THREADS, bool MAX>
__device__ __forceinline__ float compact_reduce(float v, float* scratch) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float other = __shfl_down_sync(0xffffffffu, v, o);
    v = MAX ? fmaxf(v, other) : v + other;
  }
  __syncthreads();
  if (lane == 0) scratch[threadIdx.x >> 5] = v;
  __syncthreads();
  float result = scratch[0];
#pragma unroll
  for (int w = 1; w < THREADS / 32; ++w) {
    result = MAX ? fmaxf(result, scratch[w]) : result + scratch[w];
  }
  return result;
}

template <int THREADS>
__global__ __launch_bounds__(THREADS) void minp_verify_compact_kernel(
    const __nv_bfloat16* __restrict__ vals, const int64_t* __restrict__ ids,
    const float* __restrict__ row_delta, const int64_t* __restrict__ tokens,
    const float* __restrict__ q, const int64_t* __restrict__ support,
    const float* __restrict__ u_rand, const float* __restrict__ temps,
    int64_t* __restrict__ out_acc, int64_t* __restrict__ out_corr,
    int k, int R, int W) {
  const int b = blockIdx.x, tid = threadIdx.x;
  const int row0 = b * (k + 1);
  const float inv_t = 1.0f / temps[b];
  __shared__ float scratch[THREADS / 32];
  __shared__ bool accepted;

  int a = 0;
  int64_t cid = -1;
  float p = 0.f;
  for (; a <= k; ++a) {
    const int r = row0 + a;
    const int64_t i = (int64_t)r * R + tid;
    const float v = tid < R ? __bfloat162float(vals[i]) : -INFINITY;
    cid = tid < R ? ids[i] : -1;
    const float max_logit = compact_reduce<THREADS, true>(v, scratch);
    const float thr = fmaxf(max_logit, -1e30f) + row_delta[r];
    const float x = __fmul_rn(v, inv_t);
    const float m = __fmul_rn(max_logit, inv_t);
    const float ex = isfinite(x) && v >= thr ? expf(x - m) : 0.f;
    const float z = compact_reduce<THREADS, false>(ex, scratch);
    p = z > 0.f ? ex / z : 0.f;
    if (a == k) break;

    const int64_t tok = tokens[(int64_t)b * k + a];
    const float py = compact_reduce<THREADS, false>(cid == tok ? p : 0.f, scratch);
    float qy = 1.f;
    if (q != nullptr) {
      const int64_t base = ((int64_t)b * k + a) * W;
      float qy_part = 0.f;
      for (int w = tid; w < W; w += THREADS) {
        if (support[base + w] == tok) qy_part += q[base + w];
      }
      qy = compact_reduce<THREADS, false>(qy_part, scratch);
    }
    if (tid == 0) {
      const float accept_p = qy > 0.f ? fminf(1.f, py / fmaxf(qy, 1e-30f)) : 0.f;
      accepted = u_rand[r] < accept_p;
    }
    __syncthreads();
    if (!accepted) break;
  }

  float sel = p;
  if (a < k && p > 0.f) {
    if (q == nullptr) {
      if (cid == tokens[(int64_t)b * k + a]) sel = 0.f;
    } else {
      const int64_t base = ((int64_t)b * k + a) * W;
      float q_at = 0.f;
      for (int w = 0; w < W; ++w) {
        if (support[base + w] == cid) q_at += q[base + w];
      }
      sel = fmaxf(p - q_at, 0.f);
    }
  }
  const float mass = compact_reduce<THREADS, false>(sel, scratch);
  __shared__ float cdf[THREADS];
  __shared__ int64_t candidates[THREADS];
  cdf[tid] = mass > 0.f ? sel : p;
  candidates[tid] = cid;
  __syncthreads();
  if (tid == 0) {
    float run = 0.f;
    int pick = 0;
    for (int i = 0; i < R; ++i) {
      if (cdf[i] > 0.f) pick = i;
      run += cdf[i];
      cdf[i] = run;
    }
    const float target = u_rand[row0 + k] * run;
    for (int i = 0; i < R; ++i) {
      if (cdf[i] > target) { pick = i; break; }
    }
    out_acc[b] = a;
    out_corr[b] = run > 0.f ? candidates[pick] : 0;
  }
}

std::tuple<torch::Tensor, torch::Tensor> minp_verify_compact(
    torch::Tensor vals, torch::Tensor ids, torch::Tensor row_delta, torch::Tensor tokens,
    c10::optional<torch::Tensor> q_opt, c10::optional<torch::Tensor> sup_opt,
    torch::Tensor u_rand, torch::Tensor temps) {
  TORCH_CHECK(vals.dim() == 3 && vals.sizes() == ids.sizes(), "expected matching [B, s_len, R] candidates");
  const int B = vals.size(0), s_len = vals.size(1), R = vals.size(2);
  const int k = s_len - 1;
  TORCH_CHECK(B > 0 && s_len > 0 && R > 0 && R <= 512, "invalid compact candidate dimensions");
  TORCH_CHECK(tokens.dim() == 2 && tokens.size(0) == B && tokens.size(1) == k &&
              row_delta.numel() == B * s_len && u_rand.numel() == B * s_len && temps.numel() == B,
              "invalid compact verification inputs");
  TORCH_CHECK(q_opt.has_value() == sup_opt.has_value(), "q and support must be supplied together");
  if (q_opt) {
    TORCH_CHECK(q_opt->dim() == 3 && q_opt->size(0) == B && q_opt->size(1) == k &&
                q_opt->sizes() == sup_opt->sizes(), "expected matching [B, k, W] draft laws");
  }
  auto opts = vals.options().dtype(torch::kInt64);
  auto out_acc = torch::empty({B}, opts);
  auto out_corr = torch::empty({B}, opts);
  const auto* vp = reinterpret_cast<const __nv_bfloat16*>(vals.data_ptr<at::BFloat16>());
  const auto* ip = ids.data_ptr<int64_t>();
  const auto* delta = row_delta.data_ptr<float>();
  const auto* tok = tokens.data_ptr<int64_t>();
  const auto* qp = q_opt ? q_opt->data_ptr<float>() : nullptr;
  const auto* sp = sup_opt ? sup_opt->data_ptr<int64_t>() : nullptr;
  const auto* u = u_rand.data_ptr<float>();
  const auto* t = temps.data_ptr<float>();
  auto* acc = out_acc.data_ptr<int64_t>();
  auto* corr = out_corr.data_ptr<int64_t>();
  const int W = q_opt ? q_opt->size(2) : 0;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (R <= 256) {
    minp_verify_compact_kernel<256><<<B, 256, 0, stream>>>(vp, ip, delta, tok, qp, sp, u, t, acc, corr, k, R, W);
  } else {
    minp_verify_compact_kernel<512><<<B, 512, 0, stream>>>(vp, ip, delta, tok, qp, sp, u, t, acc, corr, k, R, W);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_acc, out_corr};
}

constexpr int MQA_SK = 8;

__global__ __launch_bounds__(256) void mqa_splitkv_p1_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ kv_pages,
    const int32_t* __restrict__ kv_lens,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int H, int stride_p, float scale) {
  const int h = blockIdx.x;
  const int sk = blockIdx.y;
  const int b = blockIdx.z;
  const int d = threadIdx.x;
  const int len = kv_lens[b];
  const int per = (len + MQA_SK - 1) / MQA_SK;
  const int t0 = sk * per;
  const int t1 = min(t0 + per, len);
  const int64_t out_idx = ((int64_t)b * H + h) * MQA_SK + sk;
  if (t0 >= t1) {
    part_o[out_idx * 256 + d] = 0.f;
    if (d == 0) { part_m[out_idx] = -1e30f; part_l[out_idx] = 0.f; }
    return;
  }
  const float qv = __bfloat162float(q[((int64_t)b * H + h) * 256 + d]) * scale;
  const int32_t* pages = kv_pages + (int64_t)b * stride_p;
  float m_max = -1e30f, l_sum = 0.f, o_acc = 0.f;
  __shared__ float warp_red[8];
  const int warp = d >> 5, lane = d & 31;
  for (int t = t0; t < t1; ++t) {
    const int64_t pg = pages[t];
    const float kv = __bfloat162float(__ldg(k_cache + pg * 256 + d));
    float prod = qv * kv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, o);
    if (lane == 0) warp_red[warp] = prod;
    __syncthreads();
    if (d < 8) {
      float s = warp_red[d];
      s += __shfl_down_sync(0xffu, s, 4);
      s += __shfl_down_sync(0xffu, s, 2);
      s += __shfl_down_sync(0xffu, s, 1);
      if (d == 0) warp_red[0] = s;
    }
    __syncthreads();
    const float score = warp_red[0];
    const float new_max = fmaxf(m_max, score);
    const float exp_old = expf(m_max - new_max);
    const float exp_cur = expf(score - new_max);
    const float vv = __bfloat162float(__ldg(v_cache + pg * 256 + d));
    o_acc = o_acc * exp_old + exp_cur * vv;
    l_sum = l_sum * exp_old + exp_cur;
    m_max = new_max;
  }
  part_o[out_idx * 256 + d] = o_acc;
  if (d == 0) { part_m[out_idx] = m_max; part_l[out_idx] = l_sum; }
}

__global__ __launch_bounds__(256) void mqa_splitkv_p2_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
    __nv_bfloat16* __restrict__ out, int H) {
  const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
  const int64_t base = ((int64_t)b * H + h) * MQA_SK;
  float gmax = -1e30f;
#pragma unroll
  for (int sk = 0; sk < MQA_SK; ++sk) gmax = fmaxf(gmax, part_m[base + sk]);
  float l_tot = 0.f, o_tot = 0.f;
#pragma unroll
  for (int sk = 0; sk < MQA_SK; ++sk) {
    const float lk = part_l[base + sk];
    if (lk > 0.f) {
      const float w = expf(part_m[base + sk] - gmax);
      l_tot += lk * w;
      o_tot += part_o[(base + sk) * 256 + d] * w;
    }
  }
  out[((int64_t)b * H + h) * 256 + d] = __float2bfloat16(l_tot > 0.f ? (o_tot / l_tot) : 0.f);
}

torch::Tensor mqa_decode_sk8(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                             torch::Tensor kv_pages, torch::Tensor kv_lens,
                             torch::Tensor part_o, torch::Tensor part_m, torch::Tensor part_l, double scale) {
  const int B = q.size(0), H = q.size(1);
  auto out = torch::empty_like(q);
  auto st = at::cuda::getCurrentCUDAStream();
  mqa_splitkv_p1_kernel<<<dim3(H, MQA_SK, B), 256, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr<at::BFloat16>()),
      kv_pages.data_ptr<int32_t>(), kv_lens.data_ptr<int32_t>(),
      part_o.data_ptr<float>(), part_m.data_ptr<float>(), part_l.data_ptr<float>(),
      H, kv_pages.size(1), static_cast<float>(scale));
  mqa_splitkv_p2_kernel<<<dim3(H, B), 256, 0, st>>>(
      part_o.data_ptr<float>(), part_m.data_ptr<float>(), part_l.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


// Batched 128-bit coalesced copy of GDP ssm_all & conv_all from verify snapshots for all requests in one launch!
// ssm_dst and ssm_src share one dtype (FP32 or FP16). Copy their raw 128-bit vectors.
// conv_dst: [L, num_slots, C_elems] bf16,   conv_src: [L, max_b, steps, C_elems] bf16
// meta: [B, 4] int32 = (req_row_i, dst_slot, step_idx, do_ssm)
__global__ __launch_bounds__(256) void gdp_commit_ssm_kernel(
    uint4* __restrict__ ssm_dst, const uint4* __restrict__ ssm_src,
    const int32_t* __restrict__ meta, int L, int num_slots, int max_b, int steps, int64_t s_vec) {
  const int l = blockIdx.y;
  const int bi = blockIdx.z;
  const int do_ssm = meta[bi * 4 + 3];
  if (!do_ssm) return;
  const int row_i = meta[bi * 4 + 0];
  const int slot = meta[bi * 4 + 1];
  const int step = meta[bi * 4 + 2];
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= s_vec) return;
  const auto* src = ssm_src + (((int64_t)l * max_b + row_i) * steps + step) * s_vec;
  auto* dst = ssm_dst + ((int64_t)l * num_slots + slot) * s_vec;
  dst[idx] = src[idx];
}

__global__ __launch_bounds__(256) void gdp_commit_conv_kernel(
    __nv_bfloat16* __restrict__ conv_dst, const __nv_bfloat16* __restrict__ conv_src,
    const int32_t* __restrict__ meta, int L, int num_slots, int max_b, int steps, int64_t c_vec8) {
  const int l = blockIdx.y;
  const int bi = blockIdx.z;
  const int row_i = meta[bi * 4 + 0];
  const int slot = meta[bi * 4 + 1];
  const int step = meta[bi * 4 + 2];
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= c_vec8) return;
  const uint4* src = reinterpret_cast<const uint4*>(conv_src + ((((int64_t)l * max_b + row_i) * steps + step) * (c_vec8 * 8)));
  uint4* dst = reinterpret_cast<uint4*>(conv_dst + (((int64_t)l * num_slots + slot) * (c_vec8 * 8)));
  dst[idx] = src[idx];
}

void gdp_commit_states(torch::Tensor ssm_dst, torch::Tensor ssm_src,
                       torch::Tensor conv_dst, torch::Tensor conv_src,
                       torch::Tensor meta, bool any_ssm) {
  const int B = meta.size(0);
  if (B == 0) return;
  const int L = ssm_dst.size(0), num_slots = ssm_dst.size(1);
  const int max_b = ssm_src.size(1), steps = ssm_src.size(2);
  const int64_t s_elems = ssm_dst.numel() / ((int64_t)L * num_slots);
  const int64_t c_elems = conv_dst.numel() / ((int64_t)L * num_slots);
  const int64_t s_bytes = s_elems * ssm_dst.element_size();
  TORCH_CHECK(s_bytes % sizeof(uint4) == 0 && c_elems % 8 == 0, "gdp_commit_states alignment");
  const int64_t s_vec = s_bytes / sizeof(uint4), c_vec8 = c_elems / 8;
  auto st = at::cuda::getCurrentCUDAStream();
  if (any_ssm) {
    TORCH_CHECK(ssm_dst.scalar_type() == ssm_src.scalar_type()
                && (ssm_dst.scalar_type() == at::kFloat || ssm_dst.scalar_type() == at::kHalf),
                "GDP commit snapshots must match the FP32 or FP16 state dtype");
    gdp_commit_ssm_kernel<<<dim3((s_vec + 255) / 256, L, B), 256, 0, st>>>(
        static_cast<uint4*>(ssm_dst.data_ptr()), static_cast<const uint4*>(ssm_src.data_ptr()),
        meta.data_ptr<int32_t>(), L, num_slots, max_b, steps, s_vec);
  }
  gdp_commit_conv_kernel<<<dim3((c_vec8 + 255) / 256, L, B), 256, 0, st>>>(
      reinterpret_cast<__nv_bfloat16*>(conv_dst.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(conv_src.data_ptr<at::BFloat16>()),
      meta.data_ptr<int32_t>(), L, num_slots, max_b, steps, c_vec8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ float verify_conv_silu(float x) {
  // Match Triton's tl.exp and FP32 division before the BF16 store.
  const float exponent = __fmul_rn(x, -0x1.715476p+0f);
  float exp_neg, result;
  asm("ex2.approx.f32 %0, %1;" : "=f"(exp_neg) : "f"(exponent));
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(__fadd_rn(1.f, exp_neg)));
  return result;
}

template<int STEPS, bool SILU>
__global__ void verify_convolve_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ state,
    const __nv_bfloat162* __restrict__ weight, const int32_t* __restrict__ slots,
    __nv_bfloat16* __restrict__ windows, __nv_bfloat16* __restrict__ out,
    int dim, int64_t xs, int64_t cs, int64_t wb, int64_t wt) {
  const int batch = blockIdx.y;
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= dim) return;
  const auto* history = state + slots[batch] * cs + ch * 3;
  __nv_bfloat16 h0 = history[0], h1 = history[1], h2 = history[2];
  const auto w01 = weight[2 * ch], w23 = weight[2 * ch + 1];
#pragma unroll
  for (int step = 0; step < STEPS; ++step) {
    const int row = batch * STEPS + step;
    const auto cur = x[row * xs + ch];
    const auto p01 = __hmul2(__halves2bfloat162(h0, h1), w01);
    const auto p23 = __hmul2(__halves2bfloat162(h2, cur), w23);
    float acc = __fadd_rn(__low2float(p01), __high2float(p01));
    acc = __fadd_rn(acc, __low2float(p23));
    acc = __fadd_rn(acc, __high2float(p23));
    out[static_cast<int64_t>(row) * dim + ch] = __float2bfloat16(SILU ? verify_conv_silu(acc) : acc);
    auto* win = windows + batch * wb + step * wt + ch * 3;
    win[0] = h1;
    win[1] = h2;
    win[2] = cur;
    h0 = h1;
    h1 = h2;
    h2 = cur;
  }
}

torch::Tensor verify_convolve_cuda(
    torch::Tensor x, torch::Tensor state, torch::Tensor weight, torch::Tensor slots,
    torch::Tensor windows, int steps, bool activation) {
  const int dim = x.size(1), batch = slots.size(0);
  auto out = torch::empty(x.sizes(), x.options());
  if (!out.numel()) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((dim + 127) / 128, batch);
  auto launch = [&](auto step_tag, auto silu_tag) {
    verify_convolve_kernel<decltype(step_tag)::value, decltype(silu_tag)::value><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(state.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat162*>(weight.data_ptr<at::BFloat16>()),
        slots.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(windows.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        dim, x.stride(0), state.stride(0), windows.stride(0), windows.stride(1));
  };
  auto dispatch_steps = [&](auto silu_tag) {
    switch (steps) {
      case 1: launch(std::integral_constant<int, 1>{}, silu_tag); break;
      case 2: launch(std::integral_constant<int, 2>{}, silu_tag); break;
      case 3: launch(std::integral_constant<int, 3>{}, silu_tag); break;
      case 4: launch(std::integral_constant<int, 4>{}, silu_tag); break;
      default: TORCH_CHECK(false, "unsupported verification convolution depth");
    }
  };
  if (activation) dispatch_steps(std::true_type{});
  else dispatch_steps(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bf16_gather_dot", &bf16_gather_dot);
  m.def("minp_candidates", &minp_candidates);
  m.def("minp_verify", &minp_verify);
  m.def("minp_verify_compact", &minp_verify_compact);
  m.def("mqa_decode_sk8", &mqa_decode_sk8);
  m.def("gdp_commit_states", &gdp_commit_states);
  m.def("verify_convolve", &verify_convolve_cuda);
  m.def("wide_write_read_rms", &wide_write_read_rms_cuda);
  m.def("gated_rms_norm_64", &gated_rms_norm_64_cuda);
  m.def("clamped_relu2", &clamped_relu2_cuda);
}
