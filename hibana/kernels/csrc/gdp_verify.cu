// Gated DeltaProduct (GDP) decode & verify recurrence for NemoChonk-Nano: K=128, V=64, H=3 Householder updates/token.
// One block per (sequence, head): 2 warps (64 threads), thread v owns state row [v, 0..127] in registers.
// All 3 Householder updates per token and all tokens of a verify window keep the state in registers.

#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int K = 128;
constexpr int V = 64;
constexpr int H = 3;
constexpr int THREADS = V;

__device__ __forceinline__ void l2norm4(float (&x)[4]) {
  float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = 1.f / sqrtf(ss + 1e-6f);
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] *= inv;
}

__device__ __forceinline__ void step_decay(float (&h)[K], const float* __restrict__ kn, float eg, float v, float beta) {
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int i = 0; i < K / 4; ++i) {
    const float4 kv = reinterpret_cast<const float4*>(kn)[i];
    h[4 * i] *= eg;
    h[4 * i + 1] *= eg;
    h[4 * i + 2] *= eg;
    h[4 * i + 3] *= eg;
    a0 = fmaf(h[4 * i], kv.x, a0);
    a1 = fmaf(h[4 * i + 1], kv.y, a1);
    a2 = fmaf(h[4 * i + 2], kv.z, a2);
    a3 = fmaf(h[4 * i + 3], kv.w, a3);
  }
  const float vp = (v - ((a0 + a1) + (a2 + a3))) * beta;
#pragma unroll
  for (int i = 0; i < K / 4; ++i) {
    const float4 kv = reinterpret_cast<const float4*>(kn)[i];
    h[4 * i] = fmaf(kv.x, vp, h[4 * i]);
    h[4 * i + 1] = fmaf(kv.y, vp, h[4 * i + 1]);
    h[4 * i + 2] = fmaf(kv.z, vp, h[4 * i + 2]);
    h[4 * i + 3] = fmaf(kv.w, vp, h[4 * i + 3]);
  }
}

__device__ __forceinline__ void step_unit(float (&h)[K], const float* __restrict__ kn, float v, float beta) {
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int i = 0; i < K / 4; ++i) {
    const float4 kv = reinterpret_cast<const float4*>(kn)[i];
    a0 = fmaf(h[4 * i], kv.x, a0);
    a1 = fmaf(h[4 * i + 1], kv.y, a1);
    a2 = fmaf(h[4 * i + 2], kv.z, a2);
    a3 = fmaf(h[4 * i + 3], kv.w, a3);
  }
  const float vp = (v - ((a0 + a1) + (a2 + a3))) * beta;
#pragma unroll
  for (int i = 0; i < K / 4; ++i) {
    const float4 kv = reinterpret_cast<const float4*>(kn)[i];
    h[4 * i] = fmaf(kv.x, vp, h[4 * i]);
    h[4 * i + 1] = fmaf(kv.y, vp, h[4 * i + 1]);
    h[4 * i + 2] = fmaf(kv.z, vp, h[4 * i + 2]);
    h[4 * i + 3] = fmaf(kv.w, vp, h[4 * i + 3]);
  }
}

__device__ __forceinline__ float dot(const float (&h)[K], const float* __restrict__ x) {
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int i = 0; i < K / 4; ++i) {
    const float4 xv = reinterpret_cast<const float4*>(x)[i];
    a0 = fmaf(h[4 * i], xv.x, a0);
    a1 = fmaf(h[4 * i + 1], xv.y, a1);
    a2 = fmaf(h[4 * i + 2], xv.z, a2);
    a3 = fmaf(h[4 * i + 3], xv.w, a3);
  }
  return (a0 + a1) + (a2 + a3);
}

__device__ __forceinline__ void load_row(float (&h)[K], const float* __restrict__ src) {
#pragma unroll
  for (int i = 0; i < K / 4; ++i) {
    const float4 x = reinterpret_cast<const float4*>(src)[i];
    h[4 * i] = x.x; h[4 * i + 1] = x.y; h[4 * i + 2] = x.z; h[4 * i + 3] = x.w;
  }
}

__device__ __forceinline__ void store_row(float* __restrict__ dst, const float (&h)[K]) {
#pragma unroll
  for (int i = 0; i < K / 4; ++i) {
    reinterpret_cast<float4*>(dst)[i] = make_float4(h[4 * i], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3]);
  }
}

__device__ __forceinline__ void load_norm_vec(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int lane, float scale) {
  float x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = __bfloat162float(src[4 * lane + i]);
  l2norm4(x);
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[4 * lane + i] = x[i] * scale;
}

__global__ void gdp_recurrent_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, heads, 128]
    const __nv_bfloat16* __restrict__ k,       // [T, heads, 3, 128]
    const __nv_bfloat16* __restrict__ v,       // [T, heads, 3, 64]
    const __nv_bfloat16* __restrict__ decay,   // [T, heads]
    const __nv_bfloat16* __restrict__ beta,    // [T, heads, 3]
    const float* __restrict__ A_log,           // [heads]
    const float* __restrict__ dt_bias,         // [heads]
    float* __restrict__ state,                 // [slots, heads, 64, 128]
    const int32_t* __restrict__ state_indices, // [N]
    const int32_t* __restrict__ cu_seqlens,    // [N + 1] or nullptr (1 tok/seq)
    float* __restrict__ inter_ssm,             // [scratch, steps, heads, 64, 128] or nullptr
    const int32_t* __restrict__ inter_indices, // [N] or nullptr
    __nv_bfloat16* __restrict__ out,           // [T, heads, 64]
    int heads, int inter_steps, float q_scale, bool inplace_state,
    int64_t sq_t, int64_t sk_t, int64_t sv_t, int64_t sd_t, int64_t sb_t) {
  const int seq = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;  // 0..63 (value row)
  const int warp = tid >> 5;    // 0 or 1
  const int lane = tid & 31;

  const int slot = state_indices[seq];
  if (slot < 0) return;

  const int t0 = cu_seqlens ? cu_seqlens[seq] : seq;
  const int t1 = cu_seqlens ? cu_seqlens[seq + 1] : (seq + 1);

  float h[K];
  const int64_t state_row = ((int64_t)slot * heads + head) * V + tid;
  load_row(h, state + state_row * K);

  __shared__ float sq[K];
  __shared__ float sk[H][K];
  __shared__ float s_eg;
  __shared__ float s_beta[H];

  const float neg_exp_a = -expf(A_log[head]);
  const float bias_h = dt_bias[head];
  const int scratch = (inter_ssm && inter_indices) ? inter_indices[seq] : -1;

  for (int t = t0; t < t1; ++t) {
    // Normalize q and k[0..2] across the 2 warps
    const __nv_bfloat16* qt = q + t * sq_t + head * K;
    const __nv_bfloat16* kt = k + t * sk_t + head * (H * K);
    if (warp == 0) {
      load_norm_vec(sq, qt, lane, q_scale);
      load_norm_vec(sk[1], kt + K, lane, 1.f);
    } else {
      load_norm_vec(sk[0], kt, lane, 1.f);
      load_norm_vec(sk[2], kt + 2 * K, lane, 1.f);
    }
    if (tid == 0) {
      const float x = __bfloat162float(decay[t * sd_t + head]) + bias_h;
      const float sp = (x <= 20.f) ? log1pf(expf(x)) : x;
      s_eg = expf(neg_exp_a * sp);
      const __nv_bfloat16* bt = beta + t * sb_t + head * H;
#pragma unroll
      for (int u = 0; u < H; ++u) {
        const float bval = __bfloat162float(bt[u]);
        s_beta[u] = 1.f / (1.f + expf(-bval));
      }
    }
    __syncthreads();

    const __nv_bfloat16* vt = v + t * sv_t + head * (H * V);
    const float v0 = __bfloat162float(vt[tid]);
    const float v1 = __bfloat162float(vt[V + tid]);
    const float v2 = __bfloat162float(vt[2 * V + tid]);

    step_decay(h, sk[0], s_eg, v0, s_beta[0]);
    step_unit(h, sk[1], v1, s_beta[1]);
    step_unit(h, sk[2], v2, s_beta[2]);

    const float o = dot(h, sq);
    out[(t * (int64_t)heads + head) * V + tid] = __float2bfloat16(o);

    if (inter_ssm && scratch >= 0) {
      const int step_idx = t - t0;
      const int64_t irow = ((((int64_t)scratch * inter_steps + step_idx) * heads) + head) * V + tid;
      store_row(inter_ssm + irow * K, h);
    }
    __syncthreads();
  }

  if (inplace_state) {
    store_row(state + state_row * K, h);
  }
}

torch::Tensor gdp_recurrent(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor decay, torch::Tensor beta,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor state, torch::Tensor state_indices,
    c10::optional<torch::Tensor> cu_seqlens,
    c10::optional<torch::Tensor> inter_ssm,
    c10::optional<torch::Tensor> inter_indices,
    bool inplace_state) {
  const int T = q.size(0);
  const int heads = q.size(1);
  const int N = cu_seqlens.has_value() ? (cu_seqlens->size(0) - 1) : state_indices.size(0);
  auto out = torch::empty({T, heads, V}, q.options());
  if (T == 0 || N == 0) return out;
  const int inter_steps = inter_ssm.has_value() ? inter_ssm->size(1) : 0;
  dim3 grid(N, heads);
  dim3 block(THREADS);
  auto stream = at::cuda::getCurrentCUDAStream();
  gdp_recurrent_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(decay.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(beta.data_ptr<at::BFloat16>()),
      A_log.data_ptr<float>(),
      dt_bias.data_ptr<float>(),
      state.data_ptr<float>(),
      state_indices.data_ptr<int32_t>(),
      cu_seqlens.has_value() ? cu_seqlens->data_ptr<int32_t>() : nullptr,
      inter_ssm.has_value() ? inter_ssm->data_ptr<float>() : nullptr,
      inter_indices.has_value() ? inter_indices->data_ptr<int32_t>() : nullptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      heads, inter_steps, 1.f / sqrtf((float)K), inplace_state,
      q.stride(0), k.stride(0), v.stride(0), decay.stride(0), beta.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_recurrent", &gdp_recurrent, "GDP decode/verify recurrence (K=128, V=64, H=3)");
}
