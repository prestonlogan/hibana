// Gated DeltaProduct (GDP) decode & verify recurrence for NemoChonk-Nano: K=128, V=64, H=3 Householder updates/token.
// Coalesced zero-spill layout: grid(N, heads, 4), 128 threads = 16 v-rows x 8 lanes/row (16 floats/thread in registers).
// 100% coalesced 128-byte float4 state loads/stores + 100% SM saturation on GB10 (96 blocks at N=1, 384 at N=4).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int K = 128;
constexpr int V = 64;
constexpr int H = 3;
constexpr int V_SPLITS = 4;       // 64 / 4 = 16 v-rows per block
constexpr int V_PER_BLK = V / V_SPLITS;  // 16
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

// Each lane owns 16 floats of h: k = sub_lane*4 + 0..3, sub_lane*4 + 32..35, sub_lane*4 + 64..67, sub_lane*4 + 96..99
// -> 8 adjacent lanes read 32 consecutive floats = 128 bytes = 100% COALESCED float4 per chunk!!
__device__ __forceinline__ void load_row_coal(float (&h)[16], const float* __restrict__ src, int sl) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 f = reinterpret_cast<const float4*>(src)[c * 8 + sl];
    h[4 * c] = f.x; h[4 * c + 1] = f.y; h[4 * c + 2] = f.z; h[4 * c + 3] = f.w;
  }
}

__device__ __forceinline__ void store_row_coal(float* __restrict__ dst, const float (&h)[16], int sl) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    reinterpret_cast<float4*>(dst)[c * 8 + sl] = make_float4(h[4 * c], h[4 * c + 1], h[4 * c + 2], h[4 * c + 3]);
  }
}

__device__ __forceinline__ void load_row_coal_fp16(float (&h)[16], const __half* src, int sl) {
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
  constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
#pragma unroll
  for (int r = 0; r < 5; ++r) {
    c = make_uint4(__umulhi(M1, c.z) ^ c.y ^ key.x, M1 * c.z,
                   __umulhi(M0, c.x) ^ c.w ^ key.y, M0 * c.x);
    key.x += 0x9E3779B9u;
    key.y += 0xBB67AE85u;
  }
  return c;
}

__device__ __forceinline__ float f32_to_fp16_sr(float x, uint32_t r) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t magnitude = bits & 0x7fffffffu;
  // Clear the discarded bits before round-to-nearest conversion of each pair.
  const uint32_t rounded = (bits + (r & 0x1fffu)) & ~0x1fffu;
  return magnitude >= 0x38800000u && magnitude < 0x477fe000u
      ? __uint_as_float(rounded) : x;
}

__device__ __forceinline__ uint32_t pack_fp16_sr(float a, float b, uint32_t r) {
  const __half2 packed = __floats2half2_rn(f32_to_fp16_sr(a, r), f32_to_fp16_sr(b, r >> 16));
  return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ void store_row_coal_fp16_sr(
    __half* dst, const float (&h)[16], int sl, uint64_t seed) {
  const uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
  auto* packed = reinterpret_cast<uint2*>(dst);
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int i = 8 * pair;
    // Two independent 13-bit draws fit in each Philox word. Mix the updated
    // values into the counter so graph replay needs no mutable RNG state.
    const uint4 rnd = philox4x32_5(make_uint4(pair * 8 + sl, __float_as_uint(h[i + 4]),
                                             __float_as_uint(h[i]), __float_as_uint(h[i + 1])), key);
    __stcs(packed + (2 * pair) * 8 + sl,
           make_uint2(pack_fp16_sr(h[i], h[i + 1], rnd.x), pack_fp16_sr(h[i + 2], h[i + 3], rnd.y)));
    __stcs(packed + (2 * pair + 1) * 8 + sl,
           make_uint2(pack_fp16_sr(h[i + 4], h[i + 5], rnd.z), pack_fp16_sr(h[i + 6], h[i + 7], rnd.w)));
  }
}

template<bool STATE_FP16>
using State = std::conditional_t<STATE_FP16, __half, float>;

template<bool STATE_FP16>
__device__ __forceinline__ void load_state(float (&h)[16], const State<STATE_FP16>* src, int sl) {
  if constexpr (STATE_FP16) load_row_coal_fp16(h, src, sl);
  else load_row_coal(h, src, sl);
}

template<bool STATE_FP16>
__device__ __forceinline__ void store_state(State<STATE_FP16>* dst, const float (&h)[16], int sl,
                                           int layer, int64_t row) {
  if constexpr (STATE_FP16)
    store_row_coal_fp16_sr(dst, h, sl, (static_cast<uint64_t>(layer) << 32) ^ row);
  else
    store_row_coal(dst, h, sl);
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

__device__ __forceinline__ void load_gates(
    const __nv_bfloat16* decay, const __nv_bfloat16* beta,
    float neg_exp_a, float bias_h, float& s_eg, float (&s_beta)[H]) {
  const float x = __bfloat162float(*decay) + bias_h;
  const float sp = (x <= 20.f) ? log1pf(expf(x)) : x;
  s_eg = expf(neg_exp_a * sp);
#pragma unroll
  for (int u = 0; u < H; ++u) {
    const float bval = __bfloat162float(beta[u]);
    s_beta[u] = 1.f / (1.f + expf(-bval));
  }
}

__device__ __forceinline__ void update_state(
    float (&h)[16], const float (&sk)[H][K], int sl, float eg,
    const float (&beta)[H], const __nv_bfloat16* values) {
  const float v0 = __bfloat162float(values[0]);
  const float v1 = __bfloat162float(values[V]);
  const float v2 = __bfloat162float(values[2 * V]);

  step_decay_coal(h, sk[0], sl, eg, v0, beta[0]);
  step_unit_coal(h, sk[1], sl, v1, beta[1]);
  step_unit_coal(h, sk[2], sl, v2, beta[2]);
}

template<bool SAVE_INPUTS, bool STATE_FP16>
__global__ __launch_bounds__(THREADS) void gdp_recurrent_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay,
    const __nv_bfloat16* __restrict__ beta,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    State<STATE_FP16>* __restrict__ state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    State<STATE_FP16>* __restrict__ inter_ssm,
    const int32_t* __restrict__ inter_indices,
    __nv_bfloat16* __restrict__ out,
    int heads, int inter_steps, float q_scale, bool inplace_state,
    int64_t sq_t, int64_t sk_t, int64_t sv_t, int64_t sd_t, int64_t sb_t,
    __nv_bfloat16* replay_inputs, float* replay_params, int replay_steps, int replay_width, int layer) {
  const int seq = blockIdx.x;
  const int head = blockIdx.y;
  const int v_blk = blockIdx.z;  // 0..3
  const int tid = threadIdx.x;   // 0..127
  const int warp = tid >> 5;     // 0..3 (4 warps -> 1 warp each for q, k0, k1, k2!)
  const int lane = tid & 31;
  const int v_idx = v_blk * V_PER_BLK + (tid >> 3);  // 0..63
  const int sl = tid & 7;                            // 0..7

  const int slot = state_indices[seq];
  if (slot < 0) return;

  const int t0 = cu_seqlens ? cu_seqlens[seq] : seq;
  const int t1 = cu_seqlens ? cu_seqlens[seq + 1] : (seq + 1);

  float h[16];
  const int64_t state_row = ((int64_t)slot * heads + head) * V + v_idx;
  load_state<STATE_FP16>(h, state + state_row * K, sl);

  __shared__ float sq[K];
  __shared__ float sk[H][K];
  __shared__ float s_eg;
  __shared__ float s_beta[H];

  const float neg_exp_a = -expf(A_log[head]);
  const float bias_h = dt_bias[head];
  const int scratch = ((SAVE_INPUTS || inter_ssm) && inter_indices) ? inter_indices[seq] : -1;
  if constexpr (SAVE_INPUTS) {
    if (seq == 0 && v_blk == 0 && tid == 0) {
      replay_params[head] = A_log[head];
      replay_params[heads + head] = bias_h;
    }
  }

  for (int t = t0; t < t1; ++t) {
    // 4 warps normalize q, k[0], k[1], k[2] ALL IN PARALLEL!
    const __nv_bfloat16* qt = q + t * sq_t + head * K;
    const __nv_bfloat16* kt = k + t * sk_t + head * (H * K);
    if (warp == 0) load_norm_vec(sq, qt, lane, q_scale);
    else if (warp == 1) load_norm_vec(sk[0], kt, lane, 1.f);
    else if (warp == 2) load_norm_vec(sk[1], kt + K, lane, 1.f);
    else load_norm_vec(sk[2], kt + 2 * K, lane, 1.f);

    if (tid == 0)
      load_gates(decay + t * sd_t + head, beta + t * sb_t + head * H,
                 neg_exp_a, bias_h, s_eg, s_beta);
    __syncthreads();

    const auto* vt = v + t * sv_t + head * (H * V);
    update_state(h, sk, sl, s_eg, s_beta, vt + v_idx);
    if constexpr (SAVE_INPUTS) {
      if (v_blk == 0 && scratch >= 0) {
        auto* saved = replay_inputs + ((int64_t)scratch * replay_steps + t - t0) * replay_width;
        for (int i = tid; i < H * K; i += THREADS) saved[head * H * K + i] = kt[i];
        auto* values = saved + heads * H * K;
        for (int i = tid; i < H * V; i += THREADS) values[head * H * V + i] = vt[i];
        auto* gates = values + heads * H * V;
        if (tid == 0) gates[head] = decay[t * sd_t + head];
        if (tid < H) gates[heads + head * H + tid] = beta[t * sb_t + head * H + tid];
      }
    }

    const float o = dot_coal(h, sq, sl);
    if (sl == 0) {
      out[(t * (int64_t)heads + head) * V + v_idx] = __float2bfloat16(o);
    }

    if (!SAVE_INPUTS && inter_ssm && scratch >= 0) {
      if (t + 1 < t1) {
        const int step_idx = t - t0;
        const int64_t irow = ((((int64_t)scratch * inter_steps + step_idx) * heads) + head) * V + v_idx;
        store_state<STATE_FP16>(inter_ssm + irow * K, h, sl, layer, state_row);
      } else {
        // Final verify step (count == s_len) written directly into committed state_pool[slot] -> zero-copy commit!
        store_state<STATE_FP16>(state + state_row * K, h, sl, layer, state_row);
      }
    }
    __syncthreads();
  }

  if ((!SAVE_INPUTS || !STATE_FP16) && inplace_state) {
    store_state<STATE_FP16>(state + state_row * K, h, sl, layer, state_row);
  }
}

template<bool STATE_FP16>
__global__ __launch_bounds__(THREADS) void gdp_commit_recompute_kernel(
    const __nv_bfloat16* __restrict__ inputs, const float* __restrict__ params,
    State<STATE_FP16>* __restrict__ state, const int32_t* __restrict__ slots,
    const int32_t* __restrict__ counts, int batch, int capacity, int steps, int width,
    int num_slots, int heads) {
  const int layer = blockIdx.x / batch;
  const int seq = blockIdx.x % batch;
  const int slot = slots[seq], count = counts[seq];
  if (count <= 0 || count > steps || slot < 0 || slot >= num_slots) return;  // padded graph rows may share the dummy slot

  const int head = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sl = tid & 7;
  const int v_idx = blockIdx.z * V_PER_BLK + (tid >> 3);
  const int64_t state_row = (((int64_t)layer * num_slots + slot) * heads + head) * V + v_idx;
  auto* dst = state + state_row * K;
  float h[16];
  load_state<STATE_FP16>(h, dst, sl);

  __shared__ float sk[H][K];
  __shared__ float s_eg;
  __shared__ float s_beta[H];
  const auto* layer_params = params + (int64_t)layer * 2 * heads;
  const float neg_exp_a = -expf(layer_params[head]);
  const float bias_h = layer_params[heads + head];
  const auto* first = inputs + ((int64_t)layer * capacity + seq) * steps * width;
  for (int t = 0; t < count; ++t) {
    const auto* saved = first + t * width;
    const auto* kt = saved + head * H * K;
    if (warp == 1) load_norm_vec(sk[0], kt, lane, 1.f);
    else if (warp == 2) load_norm_vec(sk[1], kt + K, lane, 1.f);
    else if (warp == 3) load_norm_vec(sk[2], kt + 2 * K, lane, 1.f);

    const auto* values = saved + heads * H * K;
    const auto* gates = values + heads * H * V;
    if (tid == 0)
      load_gates(gates + head, gates + heads + head * H, neg_exp_a, bias_h, s_eg, s_beta);
    __syncthreads();
    update_state(h, sk, sl, s_eg, s_beta, values + head * H * V + v_idx);
    __syncthreads();
  }
  const int64_t slot_row = ((int64_t)slot * heads + head) * V + v_idx;
  store_state<STATE_FP16>(dst, h, sl, layer, slot_row);
}

void gdp_commit_recompute(torch::Tensor inputs, torch::Tensor params, torch::Tensor state,
                          torch::Tensor slots, torch::Tensor counts) {
  const int batch = slots.numel(), layers = state.size(0), heads = state.size(2);
  if (!batch || !layers) return;
  TORCH_CHECK(inputs.is_contiguous() && params.is_contiguous() && state.is_contiguous()
              && slots.is_contiguous() && counts.is_contiguous() && counts.numel() == batch
              && inputs.size(0) == layers && inputs.size(1) >= batch
              && inputs.size(3) == heads * (H * (K + V) + 1 + H)
              && params.size(0) == layers && params.size(1) == 2 && params.size(2) == heads
              && state.size(3) == V && state.size(4) == K, "invalid GDP recompute geometry");
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(state.scalar_type() == at::kHalf || state.scalar_type() == at::kFloat,
              "GDP state must be FP16 or FP32");
  const auto launch = [&](auto fp16) {
    constexpr bool STATE_FP16 = decltype(fp16)::value;
    gdp_commit_recompute_kernel<STATE_FP16><<<dim3(batch * layers, heads, V_SPLITS), THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inputs.data_ptr<at::BFloat16>()), params.data_ptr<float>(),
        static_cast<State<STATE_FP16>*>(state.data_ptr()), slots.data_ptr<int32_t>(),
        counts.data_ptr<int32_t>(), batch, inputs.size(1), inputs.size(2), inputs.size(3), state.size(1), heads);
  };
  if (state.scalar_type() == at::kHalf) launch(std::true_type{});
  else launch(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<bool SAVE_INPUTS>
torch::Tensor gdp_recurrent(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor decay, torch::Tensor beta,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor state, torch::Tensor state_indices,
    c10::optional<torch::Tensor> cu_seqlens,
    c10::optional<torch::Tensor> inter_ssm,
    c10::optional<torch::Tensor> inter_indices,
    bool inplace_state, int layer, c10::optional<torch::Tensor> replay_inputs = std::nullopt,
    c10::optional<torch::Tensor> replay_params = std::nullopt) {
  const int T = q.size(0);
  const int heads = q.size(1);
  const int N = cu_seqlens.has_value() ? (cu_seqlens->size(0) - 1) : state_indices.size(0);
  auto out = torch::empty({T, heads, V}, q.options());
  if (T == 0 || N == 0) return out;
  const int inter_steps = inter_ssm.has_value() ? inter_ssm->size(1) : 0;
  dim3 grid(N, heads, V_SPLITS);
  dim3 block(THREADS);
  auto stream = at::cuda::getCurrentCUDAStream();
  if constexpr (SAVE_INPUTS) {
    TORCH_CHECK(replay_inputs && replay_params && inter_indices && cu_seqlens && !inplace_state
                && replay_inputs->is_contiguous() && replay_inputs->size(0) >= N
                && replay_inputs->size(2) == heads * (H * (K + V) + 1 + H)
                && replay_params->is_contiguous() && replay_params->numel() == 2 * heads,
                "invalid GDP verify replay buffers");
  }
  TORCH_CHECK(state.scalar_type() == at::kHalf || state.scalar_type() == at::kFloat,
              "GDP state must be FP16 or FP32");
  TORCH_CHECK(!inter_ssm || inter_ssm->scalar_type() == state.scalar_type(),
              "GDP verify snapshots must match the state dtype");
  const auto launch = [&](auto fp16) {
    constexpr bool STATE_FP16 = decltype(fp16)::value;
    gdp_recurrent_kernel<SAVE_INPUTS, STATE_FP16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(decay.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(beta.data_ptr<at::BFloat16>()),
        A_log.data_ptr<float>(),
        dt_bias.data_ptr<float>(),
        static_cast<State<STATE_FP16>*>(state.data_ptr()),
        state_indices.data_ptr<int32_t>(),
        cu_seqlens.has_value() ? cu_seqlens->data_ptr<int32_t>() : nullptr,
        inter_ssm.has_value() ? static_cast<State<STATE_FP16>*>(inter_ssm->data_ptr()) : nullptr,
        inter_indices.has_value() ? inter_indices->data_ptr<int32_t>() : nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        heads, inter_steps, 1.f / sqrtf((float)K), inplace_state,
        q.stride(0), k.stride(0), v.stride(0), decay.stride(0), beta.stride(0),
        replay_inputs ? reinterpret_cast<__nv_bfloat16*>(replay_inputs->data_ptr<at::BFloat16>()) : nullptr,
        replay_params ? replay_params->data_ptr<float>() : nullptr,
        replay_inputs ? replay_inputs->size(1) : 0, replay_inputs ? replay_inputs->size(2) : 0, layer);
  };
  if (state.scalar_type() == at::kHalf) launch(std::true_type{});
  else launch(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_recurrent", [](torch::Tensor q, torch::Tensor k, torch::Tensor v,
                            torch::Tensor decay, torch::Tensor beta, torch::Tensor A_log,
                            torch::Tensor dt_bias, torch::Tensor state, torch::Tensor slots,
                            c10::optional<torch::Tensor> cu_seqlens, c10::optional<torch::Tensor> inter_ssm,
                            c10::optional<torch::Tensor> inter_indices, bool inplace_state, int layer) {
    return gdp_recurrent<false>(q, k, v, decay, beta, A_log, dt_bias, state, slots, cu_seqlens,
                                inter_ssm, inter_indices, inplace_state, layer);
  });
  m.def("gdp_verify_no_inter", [](torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                 torch::Tensor decay, torch::Tensor beta, torch::Tensor A_log,
                                 torch::Tensor dt_bias, torch::Tensor state, torch::Tensor slots,
                                 torch::Tensor cu_seqlens, torch::Tensor scratch,
                                 torch::Tensor inputs, torch::Tensor params) {
    return gdp_recurrent<true>(q, k, v, decay, beta, A_log, dt_bias, state, slots, cu_seqlens,
                               std::nullopt, scratch, false, 0, inputs, params);
  });
  m.def("gdp_commit_recompute", &gdp_commit_recompute);
}
