// The gated delta product for a few rows a sequence: three Householder updates a token on the state [heads, 64, 128].
// A block has 16 of a head's 64 value rows, 8 threads each, and keeps its part of the state in registers between tokens.
//
// The state is FP16 in memory and FP32 in registers. Each store rounds up or down at random, in proportion to how near
// the two FP16 values are, so an update smaller than a rounding step survives on average.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int K = 128;
constexpr int V = 64;
constexpr int H = 3;
constexpr int V_SPLITS = 4;
constexpr int V_PER_BLK = V / V_SPLITS;
constexpr int LANES_PER_ROW = 8;  // 8 lanes * 16 floats = 128 = K
constexpr int THREADS = V_PER_BLK * LANES_PER_ROW;  // 128

__device__ __forceinline__ void l2norm4(float (&x)[4]) {
  float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = rsqrtf(ss + 1e-6f);
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] *= inv;
}

__device__ __forceinline__ void load_norm_vec(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int lane, float scale) {
  float x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = __bfloat162float(src[4 * lane + i]);
  l2norm4(x);
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[4 * lane + i] = x[i] * scale;
}

__device__ __forceinline__ float reduce8(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 4, 8);
  x += __shfl_xor_sync(0xffffffffu, x, 2, 8);
  x += __shfl_xor_sync(0xffffffffu, x, 1, 8);
  return x;
}

// A thread's 16 columns are four runs of four, 32 apart, so its row's 8 threads read 32 adjacent values at a time.
__device__ __forceinline__ void load_state(float (&h)[16], const __half* src, int sl) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint2 packed = __ldcs(reinterpret_cast<const uint2*>(src) + c * 8 + sl);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
    h[4 * c] = a.x; h[4 * c + 1] = a.y;
    h[4 * c + 2] = b.x; h[4 * c + 3] = b.y;
  }
}

__device__ __forceinline__ uint4 philox4x32_5(uint4 c, uint2 key) {
#pragma unroll
  for (int r = 0; r < 5; ++r) {
    c = make_uint4(__umulhi(0xCD9E8D57u, c.z) ^ c.y ^ key.x, 0xCD9E8D57u * c.z,
                   __umulhi(0xD2511F53u, c.x) ^ c.w ^ key.y, 0xD2511F53u * c.x);
    key.x += 0x9E3779B9u;
    key.y += 0xBB67AE85u;
  }
  return c;
}

// The FP16 value above or below x, by the low 13 bits of r; x itself outside FP16's normal range.
__device__ __forceinline__ float round_at_random(float x, uint32_t r) {
  const uint32_t bits = __float_as_uint(x), magnitude = bits & 0x7fffffffu;
  return magnitude >= 0x38800000u && magnitude < 0x477fe000u
      ? __uint_as_float((bits + (r & 0x1fffu)) & ~0x1fffu) : x;
}

__device__ __forceinline__ uint32_t pack_state(float a, float b, uint32_t r) {
  const __half2 packed = __floats2half2_rn(round_at_random(a, r), round_at_random(b, r >> 16));
  return *reinterpret_cast<const uint32_t*>(&packed);
}

// `row`: of the state's heads * 64. The values stored are part of the random counter, so a captured graph draws new numbers
// at every replay without a counter of its own, and equal states round alike in every slot.
__device__ __forceinline__ void store_state(__half* dst, const float (&h)[16], int sl, int layer, int row) {
  const uint2 key = make_uint2(row, layer);
  auto* packed = reinterpret_cast<uint2*>(dst);
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
    const uint4 r = philox4x32_5(make_uint4(i + sl, __float_as_uint(h[i + 4]), __float_as_uint(h[i]), __float_as_uint(h[i + 1])), key);
    __stcs(packed + 2 * i + sl, make_uint2(pack_state(h[i], h[i + 1], r.x), pack_state(h[i + 2], h[i + 3], r.y)));
    __stcs(packed + 2 * i + 8 + sl, make_uint2(pack_state(h[i + 4], h[i + 5], r.z), pack_state(h[i + 6], h[i + 7], r.w)));
  }
}

__device__ __forceinline__ void step_decay_coal(float (&h)[16], const float* __restrict__ kn, int sl, float eg, float v, float beta) {
  float a = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 kv = reinterpret_cast<const float4*>(kn)[c * 8 + sl];
    h[4 * c] *= eg; h[4 * c + 1] *= eg; h[4 * c + 2] *= eg; h[4 * c + 3] *= eg;
    a = fmaf(h[4 * c], kv.x, fmaf(h[4 * c + 1], kv.y, fmaf(h[4 * c + 2], kv.z, fmaf(h[4 * c + 3], kv.w, a))));
  }
  const float vp = (v - reduce8(a)) * beta;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 kv = reinterpret_cast<const float4*>(kn)[c * 8 + sl];
    h[4 * c] = fmaf(kv.x, vp, h[4 * c]);
    h[4 * c + 1] = fmaf(kv.y, vp, h[4 * c + 1]);
    h[4 * c + 2] = fmaf(kv.z, vp, h[4 * c + 2]);
    h[4 * c + 3] = fmaf(kv.w, vp, h[4 * c + 3]);
  }
}

__device__ __forceinline__ void step_unit_coal(float (&h)[16], const float* __restrict__ kn, int sl, float v, float beta) {
  float a = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 kv = reinterpret_cast<const float4*>(kn)[c * 8 + sl];
    a = fmaf(h[4 * c], kv.x, fmaf(h[4 * c + 1], kv.y, fmaf(h[4 * c + 2], kv.z, fmaf(h[4 * c + 3], kv.w, a))));
  }
  const float vp = (v - reduce8(a)) * beta;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 kv = reinterpret_cast<const float4*>(kn)[c * 8 + sl];
    h[4 * c] = fmaf(kv.x, vp, h[4 * c]);
    h[4 * c + 1] = fmaf(kv.y, vp, h[4 * c + 1]);
    h[4 * c + 2] = fmaf(kv.z, vp, h[4 * c + 2]);
    h[4 * c + 3] = fmaf(kv.w, vp, h[4 * c + 3]);
  }
}

__device__ __forceinline__ float dot_coal(const float (&h)[16], const float* __restrict__ x, int sl) {
  float a = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 xv = reinterpret_cast<const float4*>(x)[c * 8 + sl];
    a = fmaf(h[4 * c], xv.x, fmaf(h[4 * c + 1], xv.y, fmaf(h[4 * c + 2], xv.z, fmaf(h[4 * c + 3], xv.w, a))));
  }
  return reduce8(a);
}

__device__ __forceinline__ void load_gates(const __nv_bfloat16* decay, const __nv_bfloat16* beta, float A_log, float bias,
                                           float& s_eg, float (&s_beta)[H]) {
  const float x = __bfloat162float(*decay) + bias;
  s_eg = expf(-expf(A_log) * (x <= 20.f ? log1pf(expf(x)) : x));
#pragma unroll
  for (int u = 0; u < H; ++u) s_beta[u] = 1.f / (1.f + expf(-__bfloat162float(beta[u])));
}

__device__ __forceinline__ void update_state(float (&h)[16], const float (&sk)[H][K], int sl, float eg, const float (&beta)[H],
                                             const __nv_bfloat16* v) {
  step_decay_coal(h, sk[0], sl, eg, __bfloat162float(v[0]), beta[0]);
  step_unit_coal(h, sk[1], sl, __bfloat162float(v[V]), beta[1]);
  step_unit_coal(h, sk[2], sl, __bfloat162float(v[2 * V]), beta[2]);
}

// A verified row's inputs, as the commit replays them: k [heads, H, K] | v [heads, H, V] | decay [heads] | beta [heads, H].
constexpr int WIDTH = H * (K + V) + 1 + H;  // values a head

struct Rows {  // row strides of the inputs
  int64_t q, k, v, decay, beta;
};

// DECODE: one row a sequence, its state updated in place. Otherwise `steps` rows a sequence, whose state stays as it is
// and whose inputs go to `saved` [sequence, step].
template <bool DECODE>
__global__ __launch_bounds__(THREADS) void gdp_recurrent_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay, const __nv_bfloat16* __restrict__ beta,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    __half* __restrict__ state, const int32_t* __restrict__ slots, __nv_bfloat16* __restrict__ saved,
    __nv_bfloat16* __restrict__ out, int heads, int steps, int capacity, int layer, float q_scale, Rows stride) {
  const int seq = blockIdx.x, head = blockIdx.y, v_blk = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;  // one warp each normalizes q and the three keys
  const int v_idx = v_blk * V_PER_BLK + (tid >> 3), sl = tid & 7;
  if (slots[seq] < 0) return;

  float h[16];
  const int64_t state_row = ((int64_t)slots[seq] * heads + head) * V + v_idx;
  load_state(h, state + state_row * K, sl);

  __shared__ float sq[K];
  __shared__ float sk[H][K];
  __shared__ float s_eg;
  __shared__ float s_beta[H];

  for (int step = 0; step < steps; ++step) {
    const int t = seq * steps + step;
    const __nv_bfloat16* kt = k + t * stride.k + head * (H * K);
    if (warp == 0) load_norm_vec(sq, q + t * stride.q + head * K, lane, q_scale);
    else load_norm_vec(sk[warp - 1], kt + (warp - 1) * K, lane, 1.f);
    const __nv_bfloat16* dt = decay + t * stride.decay + head;
    const __nv_bfloat16* bt = beta + t * stride.beta + head * H;
    if (tid == 0) load_gates(dt, bt, A_log[head], dt_bias[head], s_eg, s_beta);
    __syncthreads();

    const __nv_bfloat16* vt = v + t * stride.v + head * (H * V);
    update_state(h, sk, sl, s_eg, s_beta, vt + v_idx);
    if (!DECODE && v_blk == 0) {
      __nv_bfloat16* keep = saved + ((int64_t)seq * capacity + step) * heads * WIDTH;
      for (int i = tid; i < H * K; i += THREADS) keep[head * H * K + i] = kt[i];
      keep += heads * H * K;
      for (int i = tid; i < H * V; i += THREADS) keep[head * H * V + i] = vt[i];
      keep += heads * H * V;
      if (tid == 0) keep[head] = *dt;
      if (tid < H) keep[heads + head * H + tid] = bt[tid];
    }
    const float o = dot_coal(h, sq, sl);
    if (sl == 0) out[(t * (int64_t)heads + head) * V + v_idx] = __float2bfloat16(o);
    __syncthreads();
  }
  if (DECODE) store_state(state + state_row * K, h, sl, layer, head * V + v_idx);
}

// Every layer's state after each sequence's first counts[seq] verified rows, from their saved inputs.
__global__ __launch_bounds__(THREADS) void gdp_commit_kernel(
    const __nv_bfloat16* __restrict__ saved, const float* __restrict__ gates, __half* __restrict__ state,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ counts, int batch, int max_batch, int capacity,
    int num_slots, int heads) {
  const int layer = blockIdx.x / batch, seq = blockIdx.x % batch, head = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int v_idx = blockIdx.z * V_PER_BLK + (tid >> 3), sl = tid & 7;
  const int64_t state_row = ((int64_t)slots[seq] * heads + head) * V + v_idx;
  __half* dst = state + ((int64_t)layer * num_slots * heads * V + state_row) * K;
  float h[16];
  load_state(h, dst, sl);

  __shared__ float sk[H][K];
  __shared__ float s_eg;
  __shared__ float s_beta[H];
  const float A_log = gates[layer * 2 * heads + head], bias = gates[(layer * 2 + 1) * heads + head];
  const __nv_bfloat16* k = saved + ((int64_t)layer * max_batch + seq) * capacity * heads * WIDTH;
  for (int step = 0; step < counts[seq]; ++step, k += heads * WIDTH) {
    const __nv_bfloat16* v = k + heads * H * K;
    const __nv_bfloat16* decay = v + heads * H * V;
    if (warp > 0) load_norm_vec(sk[warp - 1], k + (head * H + warp - 1) * K, lane, 1.f);
    if (tid == 0) load_gates(decay + head, decay + heads + head * H, A_log, bias, s_eg, s_beta);
    __syncthreads();
    update_state(h, sk, sl, s_eg, s_beta, v + head * H * V + v_idx);
    __syncthreads();
  }
  store_state(dst, h, sl, layer, head * V + v_idx);
}

__global__ __launch_bounds__(THREADS) void gdp_store_kernel(
    const float* __restrict__ src, __half* __restrict__ state, const int32_t* __restrict__ slots, int heads, int layer) {
  const int v_idx = blockIdx.z * V_PER_BLK + (threadIdx.x >> 3), sl = threadIdx.x & 7;
  const int row = blockIdx.y * V + v_idx;
  const int64_t state_row = (int64_t)slots[blockIdx.x] * heads * V + row;
  const float4* from = reinterpret_cast<const float4*>(src + ((int64_t)blockIdx.x * heads * V + row) * K);
  float h[16];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 f = from[c * 8 + sl];
    h[4 * c] = f.x; h[4 * c + 1] = f.y; h[4 * c + 2] = f.z; h[4 * c + 3] = f.w;
  }
  store_state(state + state_row * K, h, sl, layer, row);
}

const __nv_bfloat16* bf16(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }

__half* states(torch::Tensor& t, int heads) {
  TORCH_CHECK(t.scalar_type() == at::kHalf && t.is_contiguous() && t.size(-3) == heads && t.size(-2) == V && t.size(-1) == K,
              "the recurrent state is contiguous FP16 [..., heads, 64, 128]");
  return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}

// `saved` [batch, capacity, heads * WIDTH]: verify `steps` rows a sequence; none: decode one row each, in place.
torch::Tensor gdp_recurrent(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor decay, torch::Tensor beta,
                            torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor state, torch::Tensor slots, int layer,
                            c10::optional<torch::Tensor> saved) {
  const int rows = q.size(0), heads = q.size(1), batch = slots.size(0);
  auto out = torch::empty({rows, heads, V}, q.options());
  if (rows == 0) return out;
  const int steps = rows / batch;
  TORCH_CHECK(rows == steps * batch && (saved || steps == 1), "the recurrence takes the same number of rows for every sequence");
  if (saved) {
    TORCH_CHECK(saved->is_contiguous() && saved->size(0) >= batch && saved->size(1) >= steps && saved->size(2) == heads * WIDTH,
                "the saved inputs are [batch, steps, heads * values]");
  }
  const auto launch = [&](auto decode, __nv_bfloat16* keep, int capacity) {
    gdp_recurrent_kernel<decltype(decode)::value><<<dim3(batch, heads, V_SPLITS), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        bf16(q), bf16(k), bf16(v), bf16(decay), bf16(beta), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        states(state, heads), slots.data_ptr<int32_t>(), keep, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        heads, steps, capacity, layer, 1.f / sqrtf((float)K),
        Rows{q.stride(0), k.stride(0), v.stride(0), decay.stride(0), beta.stride(0)});
  };
  if (saved) launch(std::false_type{}, reinterpret_cast<__nv_bfloat16*>(saved->data_ptr<at::BFloat16>()), saved->size(1));
  else launch(std::true_type{}, nullptr, 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// saved [layers, max batch, capacity, heads * WIDTH], gates [layers, (A_log, dt_bias), heads], state [layers, slots, ...].
void gdp_commit(torch::Tensor saved, torch::Tensor gates, torch::Tensor state, torch::Tensor slots, torch::Tensor counts) {
  const int layers = state.size(0), heads = state.size(2), batch = slots.numel();
  TORCH_CHECK(saved.is_contiguous() && saved.size(0) == layers && saved.size(1) >= batch && saved.size(3) == heads * WIDTH
              && gates.is_contiguous() && gates.numel() == layers * 2 * heads && counts.numel() == batch, "commit geometry");
  gdp_commit_kernel<<<dim3(batch * layers, heads, V_SPLITS), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf16(saved), gates.data_ptr<float>(), states(state, heads), slots.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), batch,
      saved.size(1), saved.size(2), state.size(1), heads);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// FP32 states [N, heads, 64, 128] to N slots of one layer's pool.
void gdp_store(torch::Tensor src, torch::Tensor state, torch::Tensor slots, int layer) {
  const int heads = src.size(1);
  TORCH_CHECK(src.is_contiguous() && src.size(0) == slots.numel(), "one slot a state");
  gdp_store_kernel<<<dim3(src.size(0), heads, V_SPLITS), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      src.data_ptr<float>(), states(state, heads), slots.data_ptr<int32_t>(), heads, layer);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_recurrent", &gdp_recurrent);
  m.def("gdp_commit", &gdp_commit);
  m.def("gdp_store", &gdp_store);
}
