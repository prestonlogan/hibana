// Fused 3-stream wide residual write + dual read + RMSNorm (+ optional MXFP8 quant) for GB10 (SM120/SM121).
//
// Performs write(streams, update, extra_update, max_forget) + read1(+RMSNorm+MXFP8) + read2(+RMSNorm+MXFP8)
// in a single DRAM pass over streams [T, S * D], matching the exact BF16/FP32 cast points of the PyTorch reference.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float bf16_round_f32(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
  return val;
}

__device__ __forceinline__ float quad_max(float val) {
  const uint32_t mask = 0xfu << ((threadIdx.x & 31) & ~3);
  val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
  val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
  return val;
}

__device__ __forceinline__ uint8_t e8m0_from_amax(float amax) {
  const float raw = amax * (1.0f / 448.0f);
  const int bits = __float_as_int(raw);
  const int exp = (bits >> 23) & 0xFF;
  const int mant = bits & 0x7FFFFF;
  const int round_up = (mant != 0) && ((exp != 0) || (mant > 0x400000));
  const int e8m0 = min(exp + round_up, 254);
  return static_cast<uint8_t>(e8m0);
}

__device__ __forceinline__ size_t swizzle_sf_offset(int64_t row, int grp, int n_groups) {
  return static_cast<size_t>((grp & 3) + (grp >> 2) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4) +
         static_cast<size_t>(row >> 7) * (128 * static_cast<size_t>(n_groups));
}

template <int THREADS>
__device__ __forceinline__ float block_sum(float val) {
  constexpr int WARPS = THREADS / 32;
  __shared__ float smem[WARPS];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  val = warp_sum(val);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  if (warp == 0) {
    float v = lane < WARPS ? smem[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float total = smem[0];
  __syncthreads();
  return total;
}

struct ReadTarget {
  const void* logit = nullptr;
  const __nv_bfloat16* weight = nullptr;
  __nv_bfloat16* out = nullptr;
  uint8_t* q = nullptr;
  uint8_t* s = nullptr;
  float* s_f32 = nullptr;
  float eps = 1e-5f;
  int64_t stride_out = 0;
  bool store = false, quant = false, quant_w3 = false, logit_f32 = false;
};

struct Params {
  const __nv_bfloat16 *streams, *update, *extra_update;
  __nv_bfloat16* new_streams;
  const void *write_logit, *retention_logit;
  float max_forget;
  ReadTarget r1, r2;
  int64_t T, stride_streams, stride_update, stride_extra;
  int D, S;
  bool has_write, has_extra, has_read2, swizzle_scales, wl_f32, rl_f32;
};

__device__ __forceinline__ float load_logit(const void* ptr, int idx, bool is_f32) {
  return is_f32 ? __ldg(static_cast<const float*>(ptr) + idx)
                : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(ptr) + idx));
}

__device__ __forceinline__ void zero_pad_read_scales(
    const ReadTarget& rt, int64_t row, int col, int D) {
  if (rt.quant && !rt.quant_w3 && (threadIdx.x & 3) == 0 && col < D) {
    rt.s[swizzle_sf_offset(row, col >> 5, D >> 5)] = 0;
  }
}

__device__ __forceinline__ void rms_norm_quant_vec8(
    const float (&mix)[8], const ReadTarget& rt, int64_t row, int col, int D, bool swizzle_scales, float rstd) {
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(rt.weight + col));
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
  uint4 ov;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
  float vals[8], local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat16 yb = f32_to_bf16(bf16_round_f32(mix[i]) * rstd * bf16_to_f32(wb[i]));
    ob[i] = yb;
    const float yf = bf16_to_f32(yb);
    vals[i] = yf;
    local_max = fmaxf(local_max, fabsf(yf));
  }
  if (rt.store) *reinterpret_cast<uint4*>(rt.out + row * rt.stride_out + col) = ov;
  if (rt.quant_w3) {
    const float sc = fmaxf(quad_max(local_max) * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / sc;
    uint2 qv;
    uint8_t* qb = reinterpret_cast<uint8_t*>(&qv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_fp8x2_storage_t two = __nv_cvt_float2_to_fp8x2(
          make_float2(vals[2 * i] * inv_scale, vals[2 * i + 1] * inv_scale), __NV_SATFINITE, __NV_E4M3);
      qb[2 * i] = two & 0xFF;
      qb[2 * i + 1] = two >> 8;
    }
    *reinterpret_cast<uint2*>(rt.q + row * D + col) = qv;
    if ((threadIdx.x & 3) == 0) {
      rt.s_f32[static_cast<size_t>(row) * (D >> 5) + (col >> 5)] = sc;
    }
  } else if (rt.quant) {
    const uint8_t e8m0 = e8m0_from_amax(quad_max(local_max));
    const float inv_scale = e8m0 == 0 ? 0.0f : __int_as_float((254 - static_cast<int>(e8m0)) << 23);
    uint2 qv;
    uint8_t* qb = reinterpret_cast<uint8_t*>(&qv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      qb[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(vals[i] * inv_scale, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
    }
    *reinterpret_cast<uint2*>(rt.q + row * D + col) = qv;
    if ((threadIdx.x & 3) == 0) {
      const int grp = col >> 5, n_groups = D >> 5;
      rt.s[swizzle_scales ? swizzle_sf_offset(row, grp, n_groups) : static_cast<size_t>(row) * n_groups + grp] = e8m0;
    }
  }
}

template <bool kWrite, bool kRead2>
__device__ __forceinline__ void wr_accum_col(
    const Params& p, const __nv_bfloat16* src_row, __nv_bfloat16* dst_row, int col, int D, int S,
    const float (&upd)[8], float (&mix1)[8], float (&mix2)[8]) {
  for (int s = 0; s < S; ++s) {
    uint4 xv = __ldcs(reinterpret_cast<const uint4*>(src_row + s * D));
    __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xv);
    if constexpr (kWrite) {
      const float w = 2.0f / (1.0f + __expf(-load_logit(p.write_logit, s, p.wl_f32)));
      const float ret = fmaf(1.0f / (1.0f + __expf(load_logit(p.retention_logit, s, p.rl_f32))), -p.max_forget, 1.0f);
#pragma unroll
      for (int i = 0; i < 8; ++i) xb[i] = f32_to_bf16(fmaf(upd[i], w, bf16_to_f32(xb[i]) * ret));
      *reinterpret_cast<uint4*>(dst_row + s * D) = xv;
    }
    const float f1 = bf16_round_f32(1.0f / (1.0f + __expf(-load_logit(p.r1.logit, s, p.r1.logit_f32))));
#pragma unroll
    for (int i = 0; i < 8; ++i) mix1[i] = fmaf(f1, bf16_to_f32(xb[i]), mix1[i]);
    if constexpr (kRead2) {
      const float f2 = bf16_round_f32(1.0f / (1.0f + __expf(-load_logit(p.r2.logit, s, p.r2.logit_f32))));
#pragma unroll
      for (int i = 0; i < 8; ++i) mix2[i] = fmaf(f2, bf16_to_f32(xb[i]), mix2[i]);
    }
  }
}

__device__ __forceinline__ float wr_sum_sq(const float (&mix)[8]) {
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x = bf16_round_f32(mix[i]);
    ss += x * x;
  }
  return ss;
}

// Fast path for D == 3072, S == 3: 384 threads (12 warps), 8 contiguous columns per thread, 100% in registers!
constexpr int kFastThreads = 384;

template <bool kWrite, bool kExtra, bool kRead2>
__global__ void __launch_bounds__(kFastThreads) wide_residual_fast_3072_kernel(const Params p) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int64_t row = blockIdx.x;
  const int col = threadIdx.x * 8;
  constexpr int D = 3072;

  if (row >= p.T) {
    zero_pad_read_scales(p.r1, row, col, D);
    if constexpr (kRead2) zero_pad_read_scales(p.r2, row, col, D);
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    return;
  }

  float upd[8];
  if constexpr (kWrite) {
    const uint4 uv = __ldcs(reinterpret_cast<const uint4*>(p.update + row * p.stride_update + col));
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uv);
    if constexpr (kExtra) {
      const uint4 ev = __ldcs(reinterpret_cast<const uint4*>(p.extra_update + row * p.stride_extra + col));
      const __nv_bfloat16* eb = reinterpret_cast<const __nv_bfloat16*>(&ev);
#pragma unroll
      for (int i = 0; i < 8; ++i) upd[i] = bf16_to_f32(ub[i]) + bf16_to_f32(eb[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) upd[i] = bf16_to_f32(ub[i]);
    }
  }

  float mix1[8] = {}, mix2[8] = {};
  const __nv_bfloat16* src_row = p.streams + row * p.stride_streams + col;
  __nv_bfloat16* dst_row = kWrite ? (p.new_streams + row * (3 * D) + col) : nullptr;
  wr_accum_col<kWrite, kRead2>(p, src_row, dst_row, col, D, 3, upd, mix1, mix2);

  const float rstd1 = rsqrtf(block_sum<kFastThreads>(wr_sum_sq(mix1)) * (1.0f / D) + p.r1.eps);
  rms_norm_quant_vec8(mix1, p.r1, row, col, D, p.swizzle_scales, rstd1);
  if constexpr (kRead2) {
    const float rstd2 = rsqrtf(block_sum<kFastThreads>(wr_sum_sq(mix2)) * (1.0f / D) + p.r2.eps);
    rms_norm_quant_vec8(mix2, p.r2, row, col, D, p.swizzle_scales, rstd2);
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// General path for arbitrary D % 32 == 0 and any S >= 1
__global__ void __launch_bounds__(kFastThreads) wide_residual_general_kernel(const Params p) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int64_t row = blockIdx.x;
  const int D = p.D;

  if (row >= p.T) {
    for (int col = threadIdx.x * 8; col < D; col += kFastThreads * 8) {
      zero_pad_read_scales(p.r1, row, col, D);
      if (p.has_read2) zero_pad_read_scales(p.r2, row, col, D);
    }
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    return;
  }

  float ss1 = 0.0f, ss2 = 0.0f;
  for (int col = threadIdx.x * 8; col < D; col += kFastThreads * 8) {
    float upd[8];
    if (p.has_write) {
      const uint4 uv = *reinterpret_cast<const uint4*>(p.update + row * p.stride_update + col);
      const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uv);
      if (p.has_extra) {
        const uint4 ev = *reinterpret_cast<const uint4*>(p.extra_update + row * p.stride_extra + col);
        const __nv_bfloat16* eb = reinterpret_cast<const __nv_bfloat16*>(&ev);
#pragma unroll
        for (int i = 0; i < 8; ++i) upd[i] = bf16_to_f32(ub[i]) + bf16_to_f32(eb[i]);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) upd[i] = bf16_to_f32(ub[i]);
      }
    }
    float mix1[8] = {}, mix2[8] = {};
    const __nv_bfloat16* src_row = p.streams + row * p.stride_streams + col;
    __nv_bfloat16* dst_row = p.has_write ? (p.new_streams + row * (p.S * D) + col) : nullptr;
    if (p.has_write) {
      if (p.has_read2) wr_accum_col<true, true>(p, src_row, dst_row, col, D, p.S, upd, mix1, mix2);
      else wr_accum_col<true, false>(p, src_row, dst_row, col, D, p.S, upd, mix1, mix2);
    } else {
      if (p.has_read2) wr_accum_col<false, true>(p, src_row, dst_row, col, D, p.S, upd, mix1, mix2);
      else wr_accum_col<false, false>(p, src_row, dst_row, col, D, p.S, upd, mix1, mix2);
    }
    ss1 += wr_sum_sq(mix1);
    if (p.has_read2) ss2 += wr_sum_sq(mix2);
  }

  const float rstd1 = rsqrtf(block_sum<kFastThreads>(ss1) * (1.0f / static_cast<float>(D)) + p.r1.eps);
  const float rstd2 = p.has_read2 ? rsqrtf(block_sum<kFastThreads>(ss2) * (1.0f / static_cast<float>(D)) + p.r2.eps) : 0.0f;

  const __nv_bfloat16* read_base = p.has_write ? (p.new_streams + row * (p.S * D)) : (p.streams + row * p.stride_streams);
  for (int col = threadIdx.x * 8; col < D; col += kFastThreads * 8) {
    float mix1[8] = {}, mix2[8] = {}, unused[8];
    if (p.has_read2) wr_accum_col<false, true>(p, read_base + col, nullptr, col, D, p.S, unused, mix1, mix2);
    else wr_accum_col<false, false>(p, read_base + col, nullptr, col, D, p.S, unused, mix1, mix2);
    rms_norm_quant_vec8(mix1, p.r1, row, col, D, p.swizzle_scales, rstd1);
    if (p.has_read2) rms_norm_quant_vec8(mix2, p.r2, row, col, D, p.swizzle_scales, rstd2);
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

template <typename F, typename Arg>
void launch_pdl(F kernel, unsigned grid_x, unsigned block_x, cudaStream_t stream, const Arg& p) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(grid_x);
  cfg.blockDim = dim3(block_x);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p));
}

struct RmsNormParams {
  const __nv_bfloat16* x;
  const __nv_bfloat16* weight;
  __nv_bfloat16* out;
  int64_t T;
  int64_t stride_x;
  int64_t stride_out;
  int D;
  float eps;
};

template <int THREADS>
__global__ void __launch_bounds__(THREADS) rms_norm_reg_kernel(const RmsNormParams p) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int64_t row = blockIdx.x;
  if (row >= p.T) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    return;
  }
  const int col = threadIdx.x * 8;
  const bool active = col < p.D;
  float xf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float ss = 0.0f;
  if (active) {
    const uint4 xv = __ldcs(reinterpret_cast<const uint4*>(p.x + row * p.stride_x + col));
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = bf16_to_f32(xb[i]);
      xf[i] = v;
      ss += v * v;
    }
  }
  const float sum_sq = (THREADS == 32) ? warp_sum(ss) : block_sum<THREADS>(ss);
  const float rstd = rsqrtf(sum_sq * (1.0f / static_cast<float>(p.D)) + p.eps);
  if (active) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(p.weight + col));
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint4 ov;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ob[i] = f32_to_bf16(xf[i] * rstd * bf16_to_f32(wb[i]));
    }
    *reinterpret_cast<uint4*>(p.out + row * p.stride_out + col) = ov;
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

__global__ void __launch_bounds__(kFastThreads) rms_norm_general_vec8_kernel(const RmsNormParams p) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int64_t row = blockIdx.x;
  if (row >= p.T) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    return;
  }
  const __nv_bfloat16* x_row = p.x + row * p.stride_x;
  __nv_bfloat16* out_row = p.out + row * p.stride_out;
  float ss = 0.0f;
  for (int col = threadIdx.x * 8; col < p.D; col += kFastThreads * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x_row + col);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = bf16_to_f32(xb[i]);
      ss += v * v;
    }
  }
  const float rstd = rsqrtf(block_sum<kFastThreads>(ss) * (1.0f / static_cast<float>(p.D)) + p.eps);
  for (int col = threadIdx.x * 8; col < p.D; col += kFastThreads * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x_row + col);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(p.weight + col));
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint4 ov;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ob[i] = f32_to_bf16(bf16_to_f32(xb[i]) * rstd * bf16_to_f32(wb[i]));
    }
    *reinterpret_cast<uint4*>(out_row + col) = ov;
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

__global__ void __launch_bounds__(256) rms_norm_scalar_kernel(const RmsNormParams p) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int64_t row = blockIdx.x;
  if (row >= p.T) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    return;
  }
  const __nv_bfloat16* x_row = p.x + row * p.stride_x;
  __nv_bfloat16* out_row = p.out + row * p.stride_out;
  float ss = 0.0f;
  for (int col = threadIdx.x; col < p.D; col += 256) {
    const float v = bf16_to_f32(x_row[col]);
    ss += v * v;
  }
  const float rstd = rsqrtf(block_sum<256>(ss) * (1.0f / static_cast<float>(p.D)) + p.eps);
  for (int col = threadIdx.x; col < p.D; col += 256) {
    out_row[col] = f32_to_bf16(bf16_to_f32(x_row[col]) * rstd * bf16_to_f32(__ldg(p.weight + col)));
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

}  // namespace

inline void setup_read_target(
    ReadTarget& rt, const torch::Tensor& logit, const torch::Tensor& weight, double eps,
    const c10::optional<torch::Tensor>& out, const c10::optional<torch::Tensor>& q,
    const c10::optional<torch::Tensor>& s, int64_t T, int D, int S) {
  TORCH_CHECK((logit.dtype() == torch::kFloat || logit.dtype() == torch::kBFloat16) && logit.is_contiguous() && logit.numel() == S);
  TORCH_CHECK(weight.dtype() == torch::kBFloat16 && weight.is_contiguous() && weight.numel() == D);
  rt.logit = logit.data_ptr();
  rt.logit_f32 = logit.dtype() == torch::kFloat;
  rt.weight = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
  rt.eps = static_cast<float>(eps);
  rt.store = out.has_value();
  if (rt.store) {
    TORCH_CHECK(out->dtype() == torch::kBFloat16 && out->stride(1) == 1 && out->size(0) == T && out->size(1) == D);
    rt.out = reinterpret_cast<__nv_bfloat16*>(out->data_ptr());
    rt.stride_out = out->stride(0);
  }
  rt.quant = q.has_value();
  if (rt.quant) {
    TORCH_CHECK(s.has_value() && q->dtype() == torch::kFloat8_e4m3fn && q->is_contiguous());
    rt.q = reinterpret_cast<uint8_t*>(q->data_ptr());
    if (s->dtype() == torch::kFloat) {
      TORCH_CHECK(s->is_contiguous() && s->size(0) == T && s->size(1) == D / 32);
      rt.quant_w3 = true;
      rt.s_f32 = s->data_ptr<float>();
    } else {
      TORCH_CHECK(s->dtype() == torch::kUInt8 && s->is_contiguous());
      rt.s = s->data_ptr<uint8_t>();
    }
  }
}

void wide_residual_fused(
    torch::Tensor streams, c10::optional<torch::Tensor> new_streams, c10::optional<torch::Tensor> update,
    c10::optional<torch::Tensor> extra_update, c10::optional<torch::Tensor> write_logit,
    c10::optional<torch::Tensor> retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1,
    c10::optional<torch::Tensor> s1, c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2,
    double eps2, c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2,
    c10::optional<torch::Tensor> s2, bool swizzle_scales) {
  const c10::cuda::CUDAGuard guard(streams.device());
  const int64_t T = streams.size(0);
  if (T == 0) return;
  const int D = static_cast<int>(weight1.size(0)), S = static_cast<int>(streams.size(1) / D);
  TORCH_CHECK(streams.dtype() == torch::kBFloat16 && streams.stride(1) == 1 && streams.size(1) == S * D && D % 32 == 0);

  Params p{};
  p.streams = reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr());
  p.T = T; p.stride_streams = streams.stride(0); p.D = D; p.S = S; p.swizzle_scales = swizzle_scales;
  p.has_write = update.has_value();
  if (p.has_write) {
    TORCH_CHECK(new_streams && write_logit && retention_logit);
    TORCH_CHECK(update->dtype() == torch::kBFloat16 && update->stride(1) == 1 && update->size(0) == T && update->size(1) == D);
    TORCH_CHECK(new_streams->dtype() == torch::kBFloat16 && new_streams->is_contiguous() && new_streams->size(0) == T && new_streams->size(1) == S * D);
    TORCH_CHECK((write_logit->dtype() == torch::kFloat || write_logit->dtype() == torch::kBFloat16) && write_logit->is_contiguous() && write_logit->numel() == S);
    TORCH_CHECK((retention_logit->dtype() == torch::kFloat || retention_logit->dtype() == torch::kBFloat16) && retention_logit->is_contiguous() && retention_logit->numel() == S);
    p.new_streams = reinterpret_cast<__nv_bfloat16*>(new_streams->data_ptr());
    p.update = reinterpret_cast<const __nv_bfloat16*>(update->data_ptr());
    p.stride_update = update->stride(0);
    p.write_logit = write_logit->data_ptr(); p.wl_f32 = write_logit->dtype() == torch::kFloat;
    p.retention_logit = retention_logit->data_ptr(); p.rl_f32 = retention_logit->dtype() == torch::kFloat;
    p.max_forget = static_cast<float>(max_forget);
    p.has_extra = extra_update.has_value();
    if (p.has_extra) {
      TORCH_CHECK(extra_update->dtype() == torch::kBFloat16 && extra_update->stride(1) == 1 && extra_update->size(0) == T && extra_update->size(1) == D);
      p.extra_update = reinterpret_cast<const __nv_bfloat16*>(extra_update->data_ptr());
      p.stride_extra = extra_update->stride(0);
    }
  }

  setup_read_target(p.r1, read_logit1, weight1, eps1, out1, q1, s1, T, D, S);
  p.has_read2 = read_logit2.has_value();
  if (p.has_read2) {
    TORCH_CHECK(weight2.has_value());
    setup_read_target(p.r2, *read_logit2, *weight2, eps2, out2, q2, s2, T, D, S);
  }

  const bool need_swizzle_pad = swizzle_scales && ((p.r1.quant && !p.r1.quant_w3) || (p.r2.quant && !p.r2.quant_w3));
  TORCH_CHECK(!need_swizzle_pad || (D / 32) % 4 == 0);
  const int64_t grid_x = need_swizzle_pad ? ((T + 127) / 128) * 128 : T;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (D == 3072 && S == 3) {
    if (p.has_write) {
      if (p.has_extra) (p.has_read2 ? launch_pdl(wide_residual_fast_3072_kernel<true, true, true>, grid_x, kFastThreads, stream, p) : launch_pdl(wide_residual_fast_3072_kernel<true, true, false>, grid_x, kFastThreads, stream, p));
      else             (p.has_read2 ? launch_pdl(wide_residual_fast_3072_kernel<true, false, true>, grid_x, kFastThreads, stream, p) : launch_pdl(wide_residual_fast_3072_kernel<true, false, false>, grid_x, kFastThreads, stream, p));
    } else {
      (p.has_read2 ? launch_pdl(wide_residual_fast_3072_kernel<false, false, true>, grid_x, kFastThreads, stream, p) : launch_pdl(wide_residual_fast_3072_kernel<false, false, false>, grid_x, kFastThreads, stream, p));
    }
  } else {
    launch_pdl(wide_residual_general_kernel, grid_x, kFastThreads, stream, p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor rms_norm_cuda(torch::Tensor x, torch::Tensor weight, double eps) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.dim() == 2 && x.dtype() == torch::kBFloat16 && x.stride(1) == 1,
              "rms_norm_cuda: x must be 2D BF16 with contiguous last dim");
  const int64_t T = x.size(0);
  const int D = static_cast<int>(x.size(1));
  TORCH_CHECK(D > 0 && D % 8 == 0, "rms_norm_cuda: D must be positive and divisible by 8");
  TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kBFloat16 && weight.is_contiguous() && weight.numel() == D,
              "rms_norm_cuda: weight must be contiguous BF16 [D] on CUDA");

  auto out = torch::empty({T, D}, x.options());
  if (T == 0) return out;

  RmsNormParams p{};
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.weight = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.T = T;
  p.stride_x = x.stride(0);
  p.stride_out = out.stride(0);
  p.D = D;
  p.eps = static_cast<float>(eps);

  const bool aligned = (reinterpret_cast<uintptr_t>(p.x) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(p.weight) % 16 == 0) &&
                       (reinterpret_cast<uintptr_t>(p.out) % 16 == 0) &&
                       (p.stride_x % 8 == 0) &&
                       (p.stride_out % 8 == 0);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const unsigned grid_x = static_cast<unsigned>(T);

  if (!aligned)           launch_pdl(rms_norm_scalar_kernel, grid_x, 256, stream, p);
  else if (D <= 256)      launch_pdl(rms_norm_reg_kernel<32>, grid_x, 32, stream, p);
  else if (D <= 768)      launch_pdl(rms_norm_reg_kernel<96>, grid_x, 96, stream, p);
  else if (D <= 2048)     launch_pdl(rms_norm_reg_kernel<256>, grid_x, 256, stream, p);
  else if (D <= 3072)     launch_pdl(rms_norm_reg_kernel<384>, grid_x, 384, stream, p);
  else                    launch_pdl(rms_norm_general_vec8_kernel, grid_x, kFastThreads, stream, p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wide_residual_fused", &wide_residual_fused,
        "Fused 3-stream wide residual write + dual read + RMSNorm (+ MXFP8 quant) on SM120/121");
  m.def("rms_norm", &rms_norm_cuda,
        "Vectorized BF16 RMSNorm (FP32 reduction) for D % 8 == 0 on SM120/121");
}
