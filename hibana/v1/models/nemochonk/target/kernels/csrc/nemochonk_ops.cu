// The writing step's small kernels: the residual streams, norms, the activation, candidate scores, the drafter's attention
// over a page table, the verified rows' convolution and the commit of its windows.

#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float fast_sigmoid_rn(float x) {
  return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

// One row of the residual a block: write the update to the three streams, mix them for the next one or two reads and
// normalize those. 384 threads of 8 columns are the 3,072.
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

  // the mixes are BF16 before their norm, as the prompt path stores them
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

// The recurrent layers' output norm over groups of 64, one warp a group, times the SiLU gate.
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

// The clamped squared ReLU, 8 values a thread; the tanh runs only where the input is positive.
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

torch::Tensor mqa_decode(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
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


// The convolution window after each request's last kept row, copied for all layers in one launch.
// dst [L, slots, C] BF16, src [L, max batch, steps, C] BF16, slots and counts (rows kept) [B]
__global__ __launch_bounds__(256) void gdp_commit_conv_kernel(
    uint4* __restrict__ dst, const uint4* __restrict__ src, const int32_t* __restrict__ slots, const int32_t* __restrict__ counts,
    int num_slots, int max_batch, int steps, int64_t vectors) {
  const int layer = blockIdx.y, seq = blockIdx.z;
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= vectors) return;
  dst[((int64_t)layer * num_slots + slots[seq]) * vectors + i] =
      src[(((int64_t)layer * max_batch + seq) * steps + counts[seq] - 1) * vectors + i];
}

void gdp_commit_conv(torch::Tensor dst, torch::Tensor src, torch::Tensor slots, torch::Tensor counts) {
  const int layers = dst.size(0), num_slots = dst.size(1), batch = slots.numel();
  const int64_t bytes = dst.numel() / ((int64_t)layers * num_slots) * 2;
  TORCH_CHECK(dst.is_contiguous() && src.is_contiguous() && bytes % sizeof(uint4) == 0 && counts.numel() == batch, "commit geometry");
  const int64_t vectors = bytes / sizeof(uint4);
  gdp_commit_conv_kernel<<<dim3((vectors + 255) / 256, layers, batch), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint4*>(dst.data_ptr<at::BFloat16>()), reinterpret_cast<const uint4*>(src.data_ptr<at::BFloat16>()),
      slots.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), num_slots, src.size(1), src.size(2), vectors);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// SiLU with the approximations Triton's exp and division compile to: a verified row equals a decoded one.
__device__ __forceinline__ float conv_silu(float x) {
  float exp_neg, result;
  asm("ex2.approx.f32 %0, %1;" : "=f"(exp_neg) : "f"(__fmul_rn(x, -0x1.715476p+0f)));
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(__fadd_rn(1.f, exp_neg)));
  return result;
}

// The 4-tap depthwise convolution and SiLU of `steps` rows a sequence. A thread walks one channel down the rows with its last
// three inputs in registers and leaves them in `windows` after each row. BF16 products, FP32 sums.
__global__ void verify_convolve_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ state, const __nv_bfloat162* __restrict__ weight,
    const int32_t* __restrict__ slots, __nv_bfloat16* __restrict__ windows, __nv_bfloat16* __restrict__ out,
    int dim, int steps, int capacity) {
  const int seq = blockIdx.y, ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= dim) return;
  const auto* history = state + ((int64_t)slots[seq] * dim + ch) * 3;
  __nv_bfloat16 h0 = history[0], h1 = history[1], h2 = history[2];
  const auto w01 = weight[2 * ch], w23 = weight[2 * ch + 1];
  for (int step = 0; step < steps; ++step) {
    const int64_t at = ((int64_t)seq * steps + step) * dim + ch;
    const auto cur = x[at];
    const auto p01 = __hmul2(__halves2bfloat162(h0, h1), w01);
    const auto p23 = __hmul2(__halves2bfloat162(h2, cur), w23);
    float acc = __fadd_rn(__low2float(p01), __high2float(p01));
    acc = __fadd_rn(acc, __low2float(p23));
    acc = __fadd_rn(acc, __high2float(p23));
    out[at] = __float2bfloat16(conv_silu(acc));
    h0 = h1; h1 = h2; h2 = cur;
    auto* win = windows + (((int64_t)seq * capacity + step) * dim + ch) * 3;
    win[0] = h0; win[1] = h1; win[2] = h2;
  }
}

torch::Tensor verify_convolve(torch::Tensor x, torch::Tensor state, torch::Tensor weight, torch::Tensor slots, torch::Tensor windows) {
  const int dim = x.size(1), batch = slots.size(0), steps = x.size(0) / batch;
  TORCH_CHECK(x.is_contiguous() && state.is_contiguous() && weight.is_contiguous() && windows.is_contiguous() && x.size(0) == steps * batch
              && state.size(1) == dim && state.size(2) == 3 && weight.size(0) == dim && weight.size(1) == 4
              && windows.size(0) >= batch && windows.size(1) >= steps && windows.size(2) == dim && windows.size(3) == 3, "convolution geometry");
  auto out = torch::empty(x.sizes(), x.options());
  verify_convolve_kernel<<<dim3((dim + 127) / 128, batch), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(state.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat162*>(weight.data_ptr<at::BFloat16>()), slots.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(windows.data_ptr<at::BFloat16>()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      dim, steps, windows.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bf16_gather_dot", &bf16_gather_dot);
  m.def("mqa_decode", &mqa_decode);
  m.def("gdp_commit_conv", &gdp_commit_conv);
  m.def("verify_convolve", &verify_convolve);
  m.def("wide_write_read_rms", &wide_write_read_rms_cuda);
  m.def("gated_rms_norm_64", &gated_rms_norm_64_cuda);
  m.def("clamped_relu2", &clamped_relu2_cuda);
}
