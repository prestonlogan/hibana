// SPDX-License-Identifier: Apache-2.0
// GLM-5.4 NVFP4 TP4 prefill. Quantize the normalized input once per token,
// scatter to the grouped GEMM, then reduce down-projection channel strips.
// The original weights, K order and routing-slot order are unchanged.
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <utility>

#include "moe_nvfp4.cuh"
#include "moe_prefill_gemm.cuh"
#include "moe_prefill_tma.cuh"
#include "moe_prefill_up.cuh"

namespace {
using B = __nv_bfloat16;
using namespace glm54_prefill;
using namespace nvfp4;
constexpr int E = kExperts, H = kHidden, I = kIntermediate, K = kTopK;

struct Routes {
  const B* x;
  const int* ids;
  const float *weights, *a13, *a2;
  int *counts, *ranks, *offsets, *token;
  int2* slots;  // original pair -> (grouped code row, grouped scale row)
  uint8_t* src_scales;
  uint32_t* xq;
  uint8_t* xs;
  B* projected;
  uint32_t* hq;
  uint8_t* hs;
  B *pairs, *out;
};

__device__ __forceinline__ int warp_sum(int x) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int value = __shfl_up_sync(0xffffffffu, x, d);
    if ((threadIdx.x & 31) >= d) x += value;
  }
  return x;
}

// Atomic ranks may arrive in any order. The original pair index determines
// the final summation order. An out-of-range ID denotes an inactive slot.
__global__ void count_pairs(Routes p, int num) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num) return;
  int e = __ldg(p.ids + i);
  p.ranks[i] = static_cast<unsigned>(e) < E ? atomicAdd(p.counts + e, 1) : -1;
}

__global__ void group_offsets(Routes p) {
  __shared__ int sums[E / 32];
  int i = threadIdx.x;
  // FlashInfer's grouped NVFP4 layout pads each expert to four code rows.
  int n = (__ldg(p.counts + i) + 3) & ~3;
  int x = warp_sum(n);
  if ((i & 31) == 31) sums[i >> 5] = x;
  __syncthreads();
  if (i < 32) {
    int warp_n = i < E / 32 ? sums[i] : 0;
    int prefix = warp_sum(warp_n) - warp_n;
    if (i < E / 32) sums[i] = prefix;
  }
  __syncthreads();
  int end = sums[i >> 5] + x;
  p.offsets[i] = end - n;
  if (i == E - 1) p.offsets[E] = end;
}

// Scale factors use separate 128-row interleaved tiles. The scale base
// floor((code_base + 127 * expert) / 128) * 128 agrees with describe().
// Successive scale bases differ by at least the previous code-row count.
template <bool Compact>
__global__ void assign(Routes p, int num) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num) return;
  int rank = __ldg(p.ranks + i);
  if (rank < 0) {
    if constexpr (!Compact) p.slots[i] = make_int2(-1, 0);
    return;
  }
  int e = __ldg(p.ids + i);
  int base = __ldg(p.offsets + e);
  if constexpr (Compact) {
    // A gathered input needs only the inverse map. Keep the route slot
    // with its token so fused activation can index the correct down bank.
    p.token[base + rank] = i;
  } else {
    p.token[base + rank] = i / K;
    p.slots[i] = make_int2(base + rank, ((base + 127 * e) & ~127) + rank);
  }
}

// The sorted input rows can be much larger than L2. Split that list into
// equal-capacity windows. The first scatter also retains one packed input
// per token so later windows need no additional BF16 loads or quantization.
struct UpWindow {
  uint32_t* packed;
  int first, rows;
};

__global__ void clip_offsets(const int* src, int* dst, int first, int rows) {
  int e = threadIdx.x;
  if (e <= E) dst[e] = min(rows, max(0, src[e] - first));
}

template <bool Windowed, bool Compact = false>
__global__ void scatter(Routes p, UpWindow window) {
  int i = blockIdx.y;
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  uint4 r = __ldcs(reinterpret_cast<const uint4*>(p.x + i * H) + j);
  float v[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) v[t] = __bfloat162float(reinterpret_cast<const B*>(&r)[t]);
  uint8_t sf;
  uint32_t q = quant8(v, __ldg(p.a13), sf);
  if (!(j & 1)) p.src_scales[(H / 16) * i + j / 2] = sf;
  if constexpr (Windowed) window.packed[i * (H / 8) + j] = q;
  if constexpr (!Compact) {
#pragma unroll
    for (int t = 0; t < K; ++t) {
      int row = __ldg(&p.slots[i * K + t].x);
      // This kernel always handles the first window, which starts at zero.
      if (row >= 0 && (!Windowed || row < window.rows)) __stcs(p.xq + row * (H / 8) + j, q);
    }
  }
}

__global__ void scatter_cached(Routes p, UpWindow window) {
  int i = blockIdx.x;
  int j = threadIdx.x;
  auto* codes = reinterpret_cast<uint4*>(p.xq);
  uint4 q = __ldg(reinterpret_cast<const uint4*>(window.packed) + i * (H / 32) + j);
#pragma unroll
  for (int t = 0; t < K; ++t) {
    int row = __ldg(&p.slots[i * K + t].x) - window.first;
    if (static_cast<unsigned>(row) < window.rows) __stcs(codes + row * (H / 32) + j, q);
  }
}

// Gather scales by destination to avoid eight scattered byte stores per
// scale. Clip the valid rows before rebuilding each expert's *local* scale
// offset. Subtracting the window start from the existing swizzled address
// would misalign an expert split across the boundary.
template <bool Windowed, bool Compact = false>
__global__ void scatter_scale(Routes p, UpWindow window) {
  int e = blockIdx.y;
  int n = __ldg(p.counts + e);
  int base = __ldg(p.offsets + e);
  int local = base;
  if constexpr (Windowed) {
    int end = min(base + n, window.first + window.rows);
    base = max(base, window.first);
    n = end - base;
    local = base - window.first;
  }
  int sf_base = (local + 127 * e) & ~127;
  for (int rank = threadIdx.x; rank < n; rank += blockDim.x) {
    int row = __ldg(p.token + base + rank);
    if constexpr (Compact) row /= K;
    int start = 4 * blockIdx.x;
    const auto* src = reinterpret_cast<const uint32_t*>(p.src_scales) + row * (H / 64);
    auto* dst = reinterpret_cast<uint32_t*>(p.xs + swz_row(sf_base + rank, H / 16));
#pragma unroll
    for (int k = 0; k < 4; ++k) dst[128 * (start + k)] = __ldg(src + start + k);
  }
}

// For the down GEMM, partition by token instead of by sorted pair. Each
// bank then contains all eight contributions of every token it returns.
struct DownBanks {
  int2* slots;
  int tokens, rows, scales;
};

// The projected layout is [up, gate]. Round the activation to BF16 before
// quantizing for the down GEMM, in agreement with the stock implementation.
template <bool Windowed>
__global__ void activate(Routes p, int num, UpWindow window, DownBanks banks) {
  int i = blockIdx.x * 4 + threadIdx.x / 64;
  if (i >= num) return;
  int2 s = __ldg(p.slots + i);
  int src = s.x;
  if constexpr (Windowed) {
    src -= window.first;
    if (static_cast<unsigned>(src) >= window.rows) return;
    int bank = i / (banks.tokens * K);
    s = __ldg(banks.slots + i);
    s.x += bank * banks.rows;
    s.y += bank * banks.scales;
  } else if (src < 0) {
    return;
  }
  int j = threadIdx.x & 63;
  const auto* up = reinterpret_cast<const uint4*>(p.projected + src * 2 * I);
  uint4 u = __ldg(up + j), z = __ldg(up + I / 8 + j);
  float v[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    float a = __bfloat162float(reinterpret_cast<const B*>(&u)[t]);
    float g = __bfloat162float(reinterpret_cast<const B*>(&z)[t]);
    v[t] = bf16r(g * (1.f / (1.f + expf(-g))) * a);
  }
  uint8_t sf;
  uint32_t q = quant8(v, __ldg(p.a2), sf);
  p.hq[s.x * (I / 8) + j] = q;
  int group = j / 2;
  if (!(j & 1)) p.hs[swz_row(s.y, I / 16) + 512 * (group / 4) + group % 4] = sf;
}

// Round once, after all eight FP32 multiply-adds in routing slot order.
template <int Width>
__device__ __forceinline__ void reduce_rows(const int2* slots, const float* weights, const B* pairs,
                                            B* out, int m, int start) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int i = index / (Width / 8), j = index % (Width / 8);
  if (i >= m) return;
  float v[8] = {};
#pragma unroll
  for (int t = 0; t < K; ++t) {
    int row = __ldg(&slots[i * K + t].x);
    float a = __ldg(weights + i * K + t);
    if (row >= 0) {
      uint4 r = __ldcs(reinterpret_cast<const uint4*>(pairs + row * Width) + j);
#pragma unroll
      for (int k = 0; k < 8; ++k)
        v[k] = fmaf(a, __bfloat162float(reinterpret_cast<const B*>(&r)[k]), v[k]);
    }
  }
  uint4 o;
#pragma unroll
  for (int k = 0; k < 8; ++k) reinterpret_cast<B*>(&o)[k] = __float2bfloat16_rn(v[k]);
  __stcs(reinterpret_cast<uint4*>(out + i * H + start) + j, o);
}

template <int Width>
__global__ void reduce(Routes p, int m, int start) {
  reduce_rows<Width>(p.slots, p.weights, p.pairs, p.out, m, start);
}

__global__ void reduce_bank(const Reduction* p, int start) {
  reduce_rows<kStrip>(p->slots, p->weights, static_cast<const B*>(p->pairs),
                      static_cast<B*>(p->out), p->rows, start);
}

__global__ void reduce_tma(const Reduction* p, int start) {
  reduce_rows<kTmaStrip>(p->slots, p->weights, static_cast<const B*>(p->pairs),
                         static_cast<B*>(p->out), p->rows, start);
}

template <int Width>
void down(Routes p, int m, const uint8_t* w2, const uint8_t* s2, const float* alpha,
          void* scratch, cudaStream_t stream, int device, int sms) {
  // The branch boundary is a whole number of 128-row scale tiles,
  // so both weights and their swizzled scales stay TMA aligned.
  static_assert(H % Width == 0 && Width % 128 == 0);
  constexpr int threads = 128;
  const int blocks = (m * (Width / 8) + threads - 1) / threads;
  for (int c = 0; c < H; c += Width) {
    const auto* w = w2 + c * (I / 2);
    const auto* sf = s2 + c * (I / 16);
    gemm(p.hq, p.hs, w, sf, p.pairs, alpha, p.offsets, Width, I, scratch, stream, device, sms);
    reduce<Width><<<blocks, threads, 0, stream>>>(p, m, c);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

using Tensor = torch::Tensor;
template <bool Compact = false>
void group_pairs(Routes p, int num, cudaStream_t stream) {
  C10_CUDA_CHECK(cudaMemsetAsync(p.counts, 0, E * sizeof(int), stream));
  count_pairs<<<(num + 255) / 256, 256, 0, stream>>>(p, num);
  group_offsets<<<1, E, 0, stream>>>(p);
  assign<Compact><<<(num + 255) / 256, 256, 0, stream>>>(p, num);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

constexpr int kWindowStart = 5632;
constexpr int kBankRows = 4096;
static_assert(kWindowStart >= kBankRows && kBankRows == kTmaTokens);

// A process can issue prefill on multiple streams. Cache one graph per host
// thread and use the ordinary launches on other streams, devices or during
// an outer capture. The cached descriptor buffer belongs to this stream.
template <bool Tma>
class BankReplay {
 public:
  BankReplay(const BankReplay&) = delete;
  BankReplay& operator=(const BankReplay&) = delete;
  BankReplay() = default;
  ~BankReplay() {
    if (graph_) (void)cudaGraphExecDestroy(graph_);
    if (arena_) (void)cudaFree(arena_);
  }

  bool ready(cudaStream_t stream, int device, int sms) {
    cudaStreamCaptureStatus status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) return false;
    if (graph_) return device == device_ && stream == stream_;
    constexpr int64_t bytes = Tma ? kTmaBytes : kGemmBytes;
    void* data = nullptr;
    C10_CUDA_CHECK(cudaMalloc(&data, bytes));
    try {
      capture(data, device, sms);
    } catch (...) {
      (void)cudaFree(data);
      throw;
    }
    arena_ = data;
    stream_ = stream;
    device_ = device;
    return true;
  }

  void launch(Routes p, int m, const Tensor& w2, const Tensor& s2, const Tensor& g2) {
    TORCH_CHECK(m > 0 && m <= kWindowStart, "Invalid GLM-5.4 prefill replay bank height");
    // No layer or request address is fixed in the graph. The descriptor
    // kernel and replay run consecutively on this one CUDA stream.
    auto prepare = Tma ? prepare_tma_bank : prepare_bank;
    prepare(p.hq, p.hs, w2.data_ptr(), s2.data_ptr(), g2.data_ptr<float>(), p.offsets,
            {p.slots, p.weights, p.pairs, p.out, m}, arena_, stream_);
    C10_CUDA_CHECK(cudaGraphLaunch(graph_, stream_));
  }

 private:
  void capture(void* scratch, int device, int sms) {
    cudaStream_t staging;
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&staging, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    bool recording = false;
    try {
      C10_CUDA_CHECK(cudaStreamBeginCapture(staging, cudaStreamCaptureModeThreadLocal));
      recording = true;
      // The TMA path handles only partitioned banks of at most 4096
      // tokens. The CUTLASS graph also handles a single bank up to 5631.
      constexpr int threads = 128;
      constexpr int width = Tma ? kTmaStrip : kStrip;
      constexpr int limit = Tma ? kTmaTokens : kWindowStart;
      constexpr int blocks = (limit * (width / 8) + threads - 1) / threads;
      const auto* state = Tma ? tma_bank_reduction(scratch) : bank_reduction(scratch);
      for (int c = 0; c < H; c += width) {
        if constexpr (Tma) {
          tma_strip(c, scratch, staging);
          reduce_tma<<<blocks, threads, 0, staging>>>(state, c);
        } else {
          bank_gemm(c / kStrip, scratch, staging, device, sms);
          reduce_bank<<<blocks, threads, 0, staging>>>(state, c);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
      recording = false;
      C10_CUDA_CHECK(cudaStreamEndCapture(staging, &graph));
      C10_CUDA_CHECK(cudaGraphInstantiate(&graph_, graph, 0));
    } catch (...) {
      if (recording) cudaStreamEndCapture(staging, &graph);
      if (graph) cudaGraphDestroy(graph);
      cudaStreamDestroy(staging);
      throw;
    }
    C10_CUDA_CHECK(cudaGraphDestroy(graph));
    C10_CUDA_CHECK(cudaStreamDestroy(staging));
  }

  void* arena_ = nullptr;
  int device_ = -1;
  cudaStream_t stream_ = nullptr;
  cudaGraphExec_t graph_ = nullptr;
};

template <bool Tma = false>
BankReplay<Tma>* bank_graph(cudaStream_t stream, int device, int sms) {
  static thread_local BankReplay<Tma> cache;
  return cache.ready(stream, device, sms) ? &cache : nullptr;
}

// Exercise the complete capture before reading any layer or input tensor.
template <bool Tma>
void prebuild_bank() {
  auto stream = c10::cuda::getCurrentCUDAStream();
  int device = stream.device_index(), sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  TORCH_CHECK(bank_graph<Tma>(stream, device, sms), "Use the original, uncaptured prefill stream");
}

// One call owns one event. Only an actual two-bank TMA replay publishes
// rows. A missing graph, outer capture or aliased stream leaves rows at 0.
struct FirstBank {
  c10::cuda::CUDAStream consumer;
  int rows = 0;

  void publish(int count) {
    auto main = c10::cuda::getCurrentCUDAStream();
    if (consumer.device_index() != main.device_index() || consumer == main) return;
    cudaStreamCaptureStatus status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(consumer, &status));
    if (status != cudaStreamCaptureStatusNone) return;
    at::cuda::CUDAEvent ready;
    ready.record(main);
    ready.block(consumer);
    // CUDA retains both enqueued operations after event destruction.
    rows = count;
  }
};

// The upper bound on these allocations is independent of expert counts,
// including a single expert selected for every token in a long prompt.
Tensor prefill_large(bool replay, bool tma, bool up, const Tensor& x, const Tensor& ids,
                     const Tensor& w13, const Tensor& s13,
                     const Tensor& w2, const Tensor& s2, const Tensor& g1, const Tensor& g2,
                     const Tensor& a13, const Tensor& a2, const Tensor& weights, FirstBank* early) {
  const int m = x.size(0), num = m * K;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  int device = x.get_device(), sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  auto* direct = tma ? bank_graph<true>(stream, device, sms) : nullptr;
  // Outer captures and other streams must retain the full CUTLASS
  // workspace, including the 128-channel fallback reduction.
  const bool compact = up && direct;
  const int parts = (m + kBankRows - 1) / kBankRows;
  const int rows = num + 3 * E;
  const int up_rows = compact ? rows : ((rows + parts - 1) / parts + 127) & ~127;
  const int scale_rows = (up_rows + 127 * E + 127) & ~127;
  const int xbytes = up_rows * (H / 2), sbytes = scale_rows * (H / 16);
  const int upbytes = compact ? sbytes : up_rows * 2 * I * sizeof(B);
  const int bank_tokens = (m + parts - 1) / parts;
  const int bank_rows = bank_tokens * K + 3 * E;
  const int bank_scales = (bank_rows + 127 * E + 127) & ~127;
  constexpr int strip = kStrip;
  const int downbytes = bank_rows * (compact ? kTmaStrip : strip) * sizeof(B);

  // All projected windows finish before the first final BF16 reduction.
  // The output allocation holds the current [up, gate] tile, packed input
  // and its unswizzled scales until then. The compact kernel needs only
  // the sorted input scales in place of the BF16 projection. It gathers
  // one packed input per token and writes the quantized hidden rows.
  TORCH_CHECK(upbytes + m * (H / 2 + H / 16) <= x.nbytes(),
              "Insufficient GLM-5.4 TP4 staging space");
  auto bytes = x.options().dtype(at::kByte);
  auto ints = x.options().dtype(at::kInt);
  auto out = torch::empty_like(x);
  auto arena = torch::empty({compact ? downbytes : std::max(xbytes + sbytes, downbytes)}, bytes);
  auto hidden = torch::empty({parts * (bank_rows * (I / 2) + bank_scales * (I / 16))}, bytes);
  const int64_t scratch_bytes = compact ? kTmaBytes : kGemmBytes;
  auto scratch = torch::empty({scratch_bytes}, bytes);
  // Keep each int2 slot array eight-byte aligned even with 257 offsets.
  const int extra = compact ? 0 : 2 * num + E + 1;
  auto metadata = torch::empty({2 * E + 2 + num + rows + extra}, ints);
  auto sorted = torch::empty({parts * (E + 2) + 2 * num}, ints);
  auto* data = arena.data_ptr<uint8_t>();
  auto* staging = static_cast<uint8_t*>(out.data_ptr());
  auto* bank_offsets = sorted.data_ptr<int>();
  Routes p{};
  p.x = static_cast<const B*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.weights = weights.data_ptr<float>();
  p.a13 = a13.data_ptr<float>();
  p.a2 = a2.data_ptr<float>();
  p.counts = metadata.data_ptr<int>();
  p.offsets = p.counts + E;
  p.ranks = p.offsets + E + 2;
  p.token = p.ranks + num;
  if (!compact) p.slots = reinterpret_cast<int2*>(p.token + rows);
  p.src_scales = staging + upbytes + m * (H / 2);
  p.xq = reinterpret_cast<uint32_t*>(data);
  p.xs = compact ? staging : data + xbytes;
  p.projected = static_cast<B*>(out.data_ptr());
  p.hq = reinterpret_cast<uint32_t*>(hidden.data_ptr());
  p.hs = hidden.data_ptr<uint8_t>() + parts * bank_rows * (I / 2);
  p.pairs = reinterpret_cast<B*>(data);
  p.out = static_cast<B*>(out.data_ptr());
  DownBanks banks{reinterpret_cast<int2*>(bank_offsets + parts * (E + 2)),
                  bank_tokens, bank_rows, bank_scales};

  // The down metadata survives every up window. Counts, ranks and token
  // scratch are reused on this stream. Rebuild the full map last for up.
  for (int i = 0; i < parts; ++i) {
    const int first = i * bank_tokens;
    Routes q = p;
    q.ids = p.ids + first * K;
    q.slots = banks.slots + first * K;
    q.offsets = bank_offsets + i * (E + 2);
    group_pairs(q, min(bank_tokens, m - first) * K, stream);
  }
  if (compact) {
    // Only padding rows retain the -1 sentinel. Masked pairs never receive
    // a row. All real pairs correspond to one independently assigned bank slot.
    C10_CUDA_CHECK(cudaMemsetAsync(p.token, 0xff, rows * sizeof(int), stream));
    group_pairs<true>(p, num, stream);
    UpWindow window{reinterpret_cast<uint32_t*>(staging + upbytes), 0, rows};
    scatter<true, true><<<dim3(3, m), 256, 0, stream>>>(p, window);
    scatter_scale<false, true><<<dim3(24, E), 64, 0, stream>>>(p, window);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    project_up({window.packed, p.xs, w13.data_ptr<uint8_t>(),
                static_cast<const uint8_t*>(s13.data_ptr()), g1.data_ptr<float>(), p.a2,
                p.offsets, p.token, banks.slots, p.hq, p.hs, bank_rows, bank_tokens,
                bank_scales, m},
               scratch.data_ptr(), stream);
  } else {
    group_pairs(p, num, stream);
    int* clipped = reinterpret_cast<int*>(p.slots + num);
    for (int first = 0; first < rows; first += up_rows) {
      UpWindow window{reinterpret_cast<uint32_t*>(staging + upbytes), first, up_rows};
      clip_offsets<<<1, 288, 0, stream>>>(p.offsets, clipped, first, up_rows);
      if (first == 0)
        scatter<true><<<dim3(3, m), 256, 0, stream>>>(p, window);
      else
        scatter_cached<<<m, H / 32, 0, stream>>>(p, window);
      scatter_scale<true><<<dim3(24, E), 64, 0, stream>>>(p, window);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      gemm(p.xq, p.xs, w13.data_ptr(), s13.data_ptr(), p.projected, g1.data_ptr<float>(), clipped,
           2 * I, H, scratch.data_ptr(), stream, device, sms);
      activate<true><<<(num + 3) / 4, 256, 0, stream>>>(p, num, window, banks);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }

  auto* graph = replay && !tma ? bank_graph(stream, device, sms) : nullptr;
  // Within one bank, the compressed hidden rows and a 128-wide BF16
  // projection fit close to L2 capacity. Only the current strip is live.
  for (int i = 0; i < parts; ++i) {
    const int first = i * bank_tokens;
    Routes q = p;
    q.hq = p.hq + i * bank_rows * (I / 8);
    q.hs = p.hs + i * bank_scales * (I / 16);
    q.slots = banks.slots + first * K;
    q.weights = p.weights + first * K;
    q.offsets = bank_offsets + i * (E + 2);
    q.out = p.out + first * H;
    int height = min(bank_tokens, m - first);
    if (direct) {
      // The complete first graph precedes this point on main. All down
      // strips in the second graph write rows [first, m) exclusively.
      if (early && i == 1 && parts == 2) early->publish(first);
      direct->launch(q, height, w2, s2, g2);
      continue;
    }
    if (graph) {
      graph->launch(q, height, w2, s2, g2);
      continue;
    }
    down<strip>(q, height, w2.data_ptr<uint8_t>(),
                static_cast<const uint8_t*>(s2.data_ptr()), g2.data_ptr<float>(),
                scratch.data_ptr(), stream, device, sms);
  }
  return out;
}

template <bool UseWindows, bool Replay, bool Tma, bool Up>
Tensor prefill_impl(const Tensor& x, const Tensor& ids, const Tensor& w13, const Tensor& s13,
                    const Tensor& w2, const Tensor& s2, const Tensor& g1, const Tensor& g2,
                    const Tensor& a13, const Tensor& a2, const Tensor& weights, FirstBank* early) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == H && x.size(0) >= 1 && x.size(0) <= 16384,
              "Expected CUDA input of 1 to 16384 rows of width 6144");
  const c10::cuda::CUDAGuard guard(x.device());
  const int m = x.size(0), num = m * K;
  auto check = [&](const Tensor& t, at::ScalarType type, size_t bytes, const char* name,
                   size_t align = 16) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == type && t.is_contiguous() &&
                    t.nbytes() == bytes && reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0,
                "Unexpected GLM-5.4 TP4 tensor ", name);
  };
  check(x, at::kBFloat16, m * H * 2, "x");
  TORCH_CHECK(ids.dim() == 2 && ids.size(0) == m && ids.size(1) == K && ids.sizes() == weights.sizes(),
              "Expected [M, 8] routing");
  check(ids, at::kInt, num * 4, "ids", 4);
  check(weights, at::kFloat, num * 4, "weights", 4);
  check(w13, at::kByte, E * 2 * I * H / 2, "w13");
  check(s13, at::kInt, E * 2 * I * H / 16, "s13");
  check(w2, at::kByte, E * H * I / 2, "w2");
  check(s2, at::kInt, E * H * I / 16, "s2");
  check(g1, at::kFloat, E * 4, "g1", 4);
  check(g2, at::kFloat, E * 4, "g2", 4);
  check(a13, at::kFloat, 4, "a13", 4);
  check(a2, at::kFloat, 4, "a2", 4);

  if constexpr (UseWindows) {
    // On GB10, two banks first beat the original single grouped pass
    // near eleven 512-token tiles. Smaller calls keep that pass in full.
    if (m >= kWindowStart)
      return prefill_large(Replay, Tma, Up, x, ids, w13, s13, w2, s2, g1, g2, a13, a2, weights, early);
  }

  // Upper bounds independent of the routing histogram, for graph replay.
  const int rows = num + 3 * E;
  const int scales = (rows + 127 * E + 127) & ~127;
  const int xbytes = rows * (H / 2), sbytes = scales * (H / 16);
  const int upbytes = rows * 2 * I * sizeof(B);
  // Keep the strip close to L2 capacity for 1K-6K rows. Larger calls
  // use four wide strips to limit repeated reads of the packed hidden rows.
  const int strip = m <= 6144 ? 128 : 1536;
  const int downbytes = rows * strip * sizeof(B);
  auto bytes = x.options().dtype(at::kByte);
  auto arena = torch::empty({std::max(xbytes + sbytes, downbytes)}, bytes);
  auto metadata = torch::empty({2 * E + 2 + num + rows + 2 * num}, x.options().dtype(at::kInt));
  auto sf = torch::empty({m, H / 16}, bytes);
  auto hidden = torch::empty({rows * (I / 2) + scales * (I / 16)}, bytes);
  auto scratch = torch::empty({kGemmBytes}, bytes);
  auto projected = torch::empty({upbytes}, bytes);
  auto* data = arena.data_ptr<uint8_t>();
  Routes p{};
  p.x = static_cast<const B*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.weights = weights.data_ptr<float>();
  p.a13 = a13.data_ptr<float>();
  p.a2 = a2.data_ptr<float>();
  p.counts = metadata.data_ptr<int>();
  p.offsets = p.counts + E;
  p.ranks = p.offsets + E + 2;
  p.token = p.ranks + num;
  p.slots = reinterpret_cast<int2*>(p.token + rows);
  p.src_scales = sf.data_ptr<uint8_t>();
  p.xq = reinterpret_cast<uint32_t*>(data);
  p.xs = data + xbytes;
  p.projected = static_cast<B*>(projected.data_ptr());
  p.hq = reinterpret_cast<uint32_t*>(hidden.data_ptr());
  p.hs = hidden.data_ptr<uint8_t>() + rows * (I / 2);
  p.pairs = reinterpret_cast<B*>(data);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  int device = x.get_device(), sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  group_pairs(p, num, stream);
  scatter<false><<<dim3(3, m), 256, 0, stream>>>(p, UpWindow{});
  scatter_scale<false><<<dim3(24, E), 64, 0, stream>>>(p, UpWindow{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  gemm(p.xq, p.xs, w13.data_ptr(), s13.data_ptr(), p.projected, g1.data_ptr<float>(), p.offsets,
       2 * I, H, scratch.data_ptr(), stream, device, sms);
  activate<false><<<(num + 3) / 4, 256, 0, stream>>>(p, num, UpWindow{}, DownBanks{});
  // The 8x1024 projected BF16 values per token are dead. Release this
  // stream-local block before acquiring the smaller 6144-wide output.
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  projected.reset();
  p.projected = nullptr;
  auto out = torch::empty_like(x);
  p.out = static_cast<B*>(out.data_ptr());
  if constexpr (Replay) {
    if (auto* graph = bank_graph(stream, device, sms)) {
      graph->launch(p, m, w2, s2, g2);
      return out;
    }
  }
  auto launch = strip == 128 ? down<128> : down<1536>;
  launch(p, m, w2.data_ptr<uint8_t>(), static_cast<const uint8_t*>(s2.data_ptr()),
         g2.data_ptr<float>(), scratch.data_ptr(), stream, device, sms);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

template <bool UseWindows, bool Replay = false, bool Tma = false, bool Up = false>
Tensor prefill(const Tensor& x, const Tensor& ids, const Tensor& w13, const Tensor& s13,
               const Tensor& w2, const Tensor& s2, const Tensor& g1, const Tensor& g2,
               const Tensor& a13, const Tensor& a2, const Tensor& weights) {
  return prefill_impl<UseWindows, Replay, Tma, Up>(
      x, ids, w13, s13, w2, s2, g1, g2, a13, a2, weights, nullptr);
}

std::pair<Tensor, int> prefill_first_bank(
    c10::Stream consumer, bool up, const Tensor& x, const Tensor& ids,
    const Tensor& w13, const Tensor& s13, const Tensor& w2, const Tensor& s2,
    const Tensor& g1, const Tensor& g2, const Tensor& a13, const Tensor& a2, const Tensor& weights) {
  FirstBank early{c10::cuda::CUDAStream(consumer)};
  auto op = up ? prefill_impl<true, true, true, true> : prefill_impl<true, true, true, false>;
  auto out = op(x, ids, w13, s13, w2, s2, g1, g2, a13, a2, weights, &early);
  return {std::move(out), early.rows};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prefill", &prefill<false>, "GLM-5.4 NVFP4 TP4 prefill (SM120/121)");
  m.def("prefill4", &prefill<true>, "GLM-5.4 bounded TP4 prefill (SM120/121)");
  m.def("prefill5", &prefill<true, true>, "GLM-5.4 replayed TP4 prefill (SM120/121)");
  m.def("prefill_tma", &prefill<true, true, true>, "GLM-5.4 TP4 TMA down projection (GB10)");
  m.def("prefill_tma_up", &prefill<true, true, true, true>,
        "GLM-5.4 TP4 gathered TMA up/gate and TMA down projection (GB10)");
  m.def("prefill_first_bank", &prefill_first_bank, "TMA prefill and optional first-bank stream wait");
  m.def("prebuild_up", &glm54_prefill::prebuild_up, "Configure GB10 gathered up projection");
  m.def("prebuild_tma", &prebuild_bank<true>, "Record the GB10 TMA bank without model tensors");
  m.def("prebuild_bank", &prebuild_bank<false>, "Record one down bank without model tensors");
}
