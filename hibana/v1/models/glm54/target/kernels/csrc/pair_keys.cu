// SPDX-License-Identifier: Apache-2.0
// One CTA merges two consecutive 2048-key selections. The output never
// exceeds the input size. Column numbers refer to the original softmax.
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {
constexpr int kColumns = 2048;
constexpr int kThreads = 512;
constexpr int kItems = kColumns / kThreads;

constexpr int kLimit = 32768;

// For short contexts the full lookup table fits in static shared memory.
template<int Capacity>
struct Ranks {
  __align__(16) uint16_t table[Capacity];
  __device__ void clear(int t) {
    for (int i = t; i < Capacity / 8; i += kThreads) {
      reinterpret_cast<uint4*>(table)[i] = make_uint4(0, 0, 0, 0);
    }
  }
  __device__ void insert(int key, int i) { table[key] = i + 1; }
  __device__ void scan(int) {}
  __device__ int match(int key) {
    const int rank = table[key];
    table[key] = 0;
    return rank;
  }
  __device__ bool extra(int key, int) const { return table[key] != 0; }
};

// At 32K a direct table would need 64 KiB. For sorted, unique keys, the
// rank is the number of preceding set bits plus one. Mark matches by
// rank so neighboring lookups see an immutable bitmap and never race.
template<>
struct Ranks<kLimit> {
  static_assert(kThreads * 64 == kLimit && kItems == 4);
  using Scan = cub::BlockScan<int, kThreads>;
  Scan::TempStorage scratch;
  unsigned bits[kLimit / 32];
  uint16_t before[kLimit / 32];
  __align__(4) uint8_t used[kColumns];

  __device__ void clear(int t) {
    bits[t] = bits[t + kThreads] = 0;
    reinterpret_cast<unsigned*>(used)[t] = 0;
  }
  __device__ void insert(int key, int) { atomicOr(&bits[key / 32], 1u << (key % 32)); }
  __device__ void scan(int t) {
    const int first = __popc(bits[2 * t]);
    int sum;
    Scan(scratch).ExclusiveSum(first + __popc(bits[2 * t + 1]), sum);
    before[2 * t] = sum;
    before[2 * t + 1] = sum + first;
    __syncthreads();
  }
  __device__ int match(int key) {
    const unsigned mask = 1u << (key % 32);
    const unsigned word = bits[key / 32];
    if (!(word & mask)) return 0;
    const int i = before[key / 32] + __popc(word & (mask - 1));
    used[i] = 1;
    return i + 1;
  }
  __device__ bool extra(int, int i) const { return !used[i]; }
};

// Each packed entry contains a key in the low half, and the second
// query's one-based softmax column in the high half, or zero if absent.
// The first query owns precisely the first kColumns entries.
template<int Capacity, typename Position>
__global__ void merge(const Position* __restrict__ ids, int* __restrict__ out,
                      int* __restrict__ lengths, int start) {
  const int group = blockIdx.x;
  const int t = threadIdx.x;
  const int pos = start + 2 * group;
  const auto* src = ids + group * 2 * kColumns;
  auto* dst = out + group * 2 * kColumns;
  __shared__ Ranks<Capacity> ranks;
  __shared__ int tail;
  ranks.clear(t);
  if (t == 0) tail = kColumns;
  int a[kItems], b[kItems];
  bool invalid = false;
  #pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int i = t + j * kThreads;
    a[j] = src[i];
    b[j] = src[i + kColumns];
    invalid |= unsigned(a[j]) > unsigned(pos) || unsigned(b[j]) > unsigned(pos + 1);
    if (i != 0) {
      invalid |= a[j] <= src[i-1] || b[j] <= src[i+kColumns-1];
    }
  }
  // Only causal, strictly increasing rows enter the table. The
  // score kernel reads the original indices at the maximum length,
  // preserving duplicate slots and masking arbitrary invalid keys.
  if (__syncthreads_or(invalid)) {
    if (t == 0) lengths[group] = 2 * kColumns;
    return;
  }
  #pragma unroll
  for (int j = 0; j < kItems; ++j) {
    ranks.insert(b[j], t + j * kThreads);
  }
  __syncthreads();
  ranks.scan(t);
  #pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int rank = ranks.match(a[j]);
    dst[t + j * kThreads] = a[j] | (rank << 16);
  }
  __syncthreads();
  // Append keys used only by the second row. Warps may allocate their
  // runs in either order. Every result is scattered to its original slot.
  #pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int i = t + j * kThreads;
    const bool extra = ranks.extra(b[j], i);
    const unsigned mask = __ballot_sync(0xffffffffu, extra);
    if (mask) {
      int base = 0;
      if ((t & 31) == 0) base = atomicAdd(&tail, __popc(mask));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (extra) {
        const int lane = __popc(mask & ((1u << (t & 31)) - 1u));
        dst[base + lane] = b[j] | ((i + 1) << 16);
      }
    }
  }
  __syncthreads();
  if (t == 0) lengths[group] = tail;
}

std::tuple<torch::Tensor, torch::Tensor> prepare(const torch::Tensor& indices, int64_t start) {
  TORCH_CHECK(indices.is_cuda() &&
              (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kShort) &&
              indices.is_contiguous() && indices.dim() == 2 &&
              indices.size(0) == 512 && indices.size(1) == kColumns,
              "Expected contiguous CUDA int16 or int32 positions [512,2048]");
  TORCH_CHECK(start >= 2048 && start <= kLimit - 512, "Expected a sparse tile within 32768 positions");
  const c10::cuda::CUDAGuard guard(indices.device());
  auto stream = c10::cuda::getCurrentCUDAStream(indices.get_device());
  auto options = indices.options().dtype(at::kInt);
  auto packed = torch::empty(indices.sizes(), options);
  auto counts = torch::empty({256}, options);
  auto* dst = packed.data_ptr<int>();
  auto* lengths = counts.data_ptr<int>();
  int end = start + 512;
  auto launch = [&](const auto* src) {
    if (end <= 4096) {
      merge<4096><<<256, kThreads, 0, stream>>>(src, dst, lengths, start);
    } else if (end <= 8192) {
      merge<8192><<<256, kThreads, 0, stream>>>(src, dst, lengths, start);
    } else if (end <= 12288) {
      merge<12288><<<256, kThreads, 0, stream>>>(src, dst, lengths, start);
    } else if (end <= 17408) {
      merge<17408><<<256, kThreads, 0, stream>>>(src, dst, lengths, start);
    } else {
      merge<kLimit><<<256, kThreads, 0, stream>>>(src, dst, lengths, start);
    }
  };
  if (indices.scalar_type() == at::kShort) {
    launch(indices.data_ptr<int16_t>());
  } else {
    launch(indices.data_ptr<int>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {packed, counts};
}

// Two adjacent 64-column windows need just 65 distinct KV rows. The four
// warps on each query use a different starting row in the same shared tile.
// Each dot still accumulates all 36 consecutive groups of 16 BF16 operands.
__device__ __forceinline__ unsigned offset(int row, int col) {
  return row * 128 + 16 * (col ^ (row & 7));
}

__device__ __forceinline__ uint4 load_matrix(unsigned addr) {
  uint4 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}

__device__ __forceinline__ void multiply(float (&v)[4], uint4 a, unsigned x, unsigned y) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y));
}

template<bool Striped>
__global__ __launch_bounds__(256) void window_scores(
    const uint4* queries, const uint4* current, int start, int ring, float* logits,
    const int* wide, int skip) {
  constexpr int kStage = (32 + 65) * 128;  // [32 Q heads, 65 KV positions] by 64 BF16.
  constexpr int kStride = kColumns + 128;
  __shared__ __align__(16) unsigned char storage[3 * kStage];
  const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(storage));
  const int t = threadIdx.x, lane = t % 32;
  const int pair = 2 * blockIdx.y, local = t / 128;
  const int base = blockIdx.x * 64, tile = t / 32 % 4 * 16;
  const int first = start + pair - 127 + base;
  const uint4* source[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int r = t / 8 + 32 * j;
    if (r < 32) {
      source[j] = queries + (pair * 16 + r) * 72 + t % 8;
    } else if (r < 97) {
      const int key = first + r - 32;
      source[j] = current + (ring ? key % ring : key) * 72 + t % 8;
    }
  }
  auto issue = [&](int step) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = t / 8 + 32 * j;
      if (r < 97) {
        const unsigned dst = smem + (step % 3) * kStage + offset(r, t % 8);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                     :: "r"(dst), "l"(source[j] + step * 8) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;");
  };
  float acc[2][4] = {};
  issue(0);
  issue(1);
  #pragma unroll
  for (int i = 0; i < 9; ++i) {
    if (i < 8) {
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    if (i + 2 < 9) issue(i + 2);
    const unsigned src = smem + i % 3 * kStage;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int h = local * 16 + lane % 16;
      const int r = 32 + local + tile + lane % 8 + 8 * (lane / 16);
      uint4 a = load_matrix(src + offset(h, 2 * k + lane / 16));
      uint4 b = load_matrix(src + offset(r, 2 * k + (lane / 8) % 2));
      multiply(acc[0], a, b.x, b.y);
      multiply(acc[1], a, b.z, b.w);
    }
  }
  if constexpr (Striped) {
    if (*wide != 0) logits += skip * 16 * kStride;
  }
  const int head = (pair + local) * 16 + lane / 4;
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    float* dst = logits + head * kStride + kColumns + base + tile + 8 * j + 2 * (lane % 4);
    *reinterpret_cast<float2*>(dst) = make_float2(acc[j][0] * .0625f, acc[j][1] * .0625f);
    *reinterpret_cast<float2*>(dst + 8 * kStride) = make_float2(acc[j][2] * .0625f, acc[j][3] * .0625f);
  }
}

// Return false for layouts that must keep the original Triton path.
template<bool Striped>
bool window_impl(const torch::Tensor& q, const torch::Tensor& current, int64_t start, int64_t ring,
                 const torch::Tensor& out, const torch::Tensor& wide, int64_t skip) {
  if (!q.is_cuda() || q.device() != current.device() || q.device() != out.device() ||
      q.scalar_type() != at::kBFloat16 || current.scalar_type() != at::kBFloat16 ||
      out.scalar_type() != at::kFloat || !q.is_contiguous() || !current.is_contiguous() ||
      !out.is_contiguous() || q.dim() != 3 || q.size(1) != 16 || q.size(2) != 576 ||
      current.dim() != 2 || current.size(1) != 576 || out.dim() != 3 || out.size(1) != 16 ||
      out.size(2) != kColumns + 128 || (uintptr_t(q.data_ptr()) | uintptr_t(current.data_ptr())) % 16 ||
      uintptr_t(out.data_ptr()) % 8) return false;
  const int64_t n = Striped ? q.size(0) : out.size(0);
  if constexpr (Striped) {
    if (wide.device() != q.device() || wide.scalar_type() != at::kInt || wide.numel() != 1 ||
        skip < 0 || skip > 512 - n || skip > out.size(0) - n) return false;
  }
  if (n < 2 || n > 512 || n % 2 || q.size(0) < n || start < 2048 || start > kLimit - n ||
      (ring ? ring != current.size(0) || ring < n + 127 : current.size(0) < start + n)) return false;
  const c10::cuda::CUDAGuard guard(q.device());
  auto stream = c10::cuda::getCurrentCUDAStream(q.get_device());
  window_scores<Striped><<<dim3(2, n/2), 256, 0, stream>>>(
      static_cast<const uint4*>(q.data_ptr()), static_cast<const uint4*>(current.data_ptr()),
      start, ring, out.data_ptr<float>(), Striped ? wide.data_ptr<int>() : nullptr, skip);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

bool window(const torch::Tensor& q, const torch::Tensor& current, int64_t start, int64_t ring,
            const torch::Tensor& out) {
  return window_impl<false>(q, current, start, ring, out, {}, 0);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prepare", &prepare);
  m.def("window", &window);
  m.def("striped_window", &window_impl<true>);
}
