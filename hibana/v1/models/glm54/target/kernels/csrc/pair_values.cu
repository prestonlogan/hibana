// SPDX-License-Identifier: Apache-2.0
// Share latent value loads on TP4 GB10 without changing either operand of
// any tensor-core instruction. In particular, merging the probability
// columns in a pair would change FP32 accumulation order.
#include <cstdint>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {
constexpr int kRows = 512;
constexpr int kLimit = 32768;
constexpr int kKeys = 2048;
constexpr int kHeads = 16;
constexpr int kGroup = 8;
constexpr int kStep = 32;
constexpr int kWidth = 64;
constexpr int kThreads = 512;
constexpr int kSplitStart = 8192;
constexpr int kBlockRows = 48;
using Vec = uint4;  // Eight contiguous BF16 values.

// The map and value CTAs must agree on the geometry. The original path
// decides independently for each eight-query group. The block path lets
// one geometry cover a complete score tile, avoiding two partial waves.
template<bool Block>
__device__ __forceinline__ bool split_group(const int* counts, int group, int start, int rows) {
  if constexpr (Block) {
    constexpr int kGroups = kBlockRows / kGroup;
    const int first = group / kGroups * kBlockRows;
    if (start + first < kSplitStart) return false;
    // During remapping rows is 512. In the value kernel the pointers
    // already address a single block of 48 queries, or 32 for the tail.
    const int pairs = min(kBlockRows, rows - first) / 2;
    const int lane = threadIdx.x & 31;
    const int keys = lane < pairs ? counts[first / 2 + lane] : 0;
    return __reduce_add_sync(0xffffffffu, keys) > pairs * 3000;
  } else {
    const int* p = counts + group * 4;
    return start + group * kGroup >= kSplitStart && p[0]+p[1]+p[2]+p[3] > 4 * 3000;
  }
}

// A map entry is either a nonnegative bank position or the complement
// of another slot in this CTA's 32-key strip. Hash collisions only cost
// an extra load. The owning slot is always a direct bank position.
template<bool Block, class Index>
__global__ void remap(const Index* ids, const int* counts, int start, int16_t* map) {
  constexpr int kSlots = 2048;
  __shared__ __align__(16) unsigned table[kSlots];
  const int t = threadIdx.x;
  const int row = kGroup * blockIdx.y + t / kStep;
  const int offset = row * kKeys + blockIdx.x * kStep + t % kStep;
  const bool split = split_group<Block>(counts, blockIdx.y, start, kRows);
  int key = ids[offset];
  if (unsigned(key) > unsigned(start + row)) key = 0;
  #pragma unroll
  for (int j = t; j < kSlots / 4; j += kGroup * kStep)
    reinterpret_cast<uint4*>(table)[j] = make_uint4(~0u, ~0u, ~0u, ~0u);

  const int slot = split ? (t / 128) * 1024 + key % 1024 : key % kSlots;
  const unsigned word = (t << 16) | key;
  __syncthreads();
  atomicMin(&table[slot], word);
  __syncthreads();
  const unsigned src = table[slot];
  const int other = (src >> 16) & (split ? 127 : 255);
  map[offset] = (src != word && int(src & 65535) == key) ? ~other : key;
}

__device__ __forceinline__ uint4 load_p(unsigned addr) {
  uint4 a;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(addr) : "memory");
  return a;
}

__device__ __forceinline__ uint4 load_v(unsigned addr) {
  uint4 b;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w) : "r"(addr) : "memory");
  return b;
}

__device__ __forceinline__ void mma(float (&v)[4], uint4 a, unsigned x, unsigned y) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
               : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}

__device__ __forceinline__ unsigned pack(float x, float y) {
  unsigned v;
  asm("cvt.rn.bf16x2.f32 %0,%2,%1;" : "=r"(v) : "f"(x),"f"(y));
  return v;
}

// Each CTA maintains two shared stages, each laid out as [V | P].
// Warp groups own one query apiece. Within a group, each warp computes
// 16 heads by 32 (or 16) channels in the original 2048+window key order.
template<int Rows, bool Window>
struct Values {
  static constexpr int kWarps = kThreads / (32 * Rows);
  static constexpr int kFragments = kWidth / 8 / kWarps;
  static constexpr int kValueBytes = Rows * kStep * kWidth * 2;
  static constexpr int kStage = kValueBytes + Rows * kHeads * kStep * 2;
  // Probabilities occupy the first half of each physical FP32 logit row.
  static constexpr int kPitch = (Window ? 2176 : kKeys) / 4;

  int lane, local, warp, t;
  const Vec *p, *prefix, *cur;
  const int16_t* ids;
  unsigned *out;
  unsigned smem;
  int ring, first;
  float accum[kFragments][4] = {};

  __device__ __forceinline__ Values(const Vec* prob, const Vec* bank, const Vec* current,
                                    const int16_t* map, unsigned* dst, int start, int ring_size) {
    lane = threadIdx.x % 32;
    local = threadIdx.x / (32 * kWarps);
    t = threadIdx.x % (32 * kWarps);
    warp = t / 32;
    const int row = blockIdx.x * Rows + local;
    const int channel = blockIdx.y * kWidth;
    p = prob + row * kHeads * kPitch;
    prefix = bank + channel / 8;
    cur = current + channel / 8;
    ids = map + row * kKeys;
    out = dst + row * kHeads * 256 + channel / 2 + warp * kFragments * 4;
    first = start + blockIdx.x * Rows - 127;
    ring = ring_size;
    extern __shared__ __align__(16) char buffer[];
    smem = static_cast<unsigned>(__cvta_generic_to_shared(buffer));
  }

  // XOR the low column bits by the row to avoid bank conflicts in ldmatrix.
  template<bool Current = false>
  __device__ __forceinline__ void issue(int i, int stage, int id) {
    const unsigned base = smem + stage * kStage;
    #pragma unroll
    for (int j = 0; j < 8 / kWarps; ++j) {
      const int k = t / 8 + j * 4 * kWarps;
      const int col = t % 8;
      const int row = local * kStep + k;
      const unsigned addr = base + 16 * (row * 8 + (col ^ (k & 7)));
      if constexpr (Current) {
        // Adjacent windows are shifted by one. The union of their next
        // 32 slots is a consecutive run of 32 + Rows - 1 bank positions.
        if (row < kStep + Rows - 1) {
          int key = first + row + i * kStep;
          if (ring) key %= ring;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                       :: "r"(addr), "l"(cur + key * 72 + col) : "memory");
        }
      } else {
        const int key = __shfl_sync(0xffffffffu, id, k);
        const Vec* src = prefix + max(key, 0) * 72 + col;
        if constexpr (Rows == 8) {
          asm volatile("{ .reg .pred ok; setp.ge.s32 ok, %2, 0;"
                       " @ok cp.async.ca.shared.global [%0], [%1], 16; }"
                       :: "r"(addr), "l"(src), "r"(key) : "memory");
        } else {
          asm volatile("{ .reg .pred ok; setp.ge.s32 ok, %2, 0;"
                       " @ok cp.async.cg.shared.global [%0], [%1], 16; }"
                       :: "r"(addr), "l"(src), "r"(key) : "memory");
        }
      }
    }
    constexpr int width = 32 * kWarps / kHeads;
    constexpr int bytes = 64 / width;
    const int h = t / width;
    const int col = t % width;
    const int pc = col ^ (((h / 2) & 3) * (width / 4));
    const unsigned addr = base + kValueBytes + (local * kHeads + h) * 64 + pc * bytes;
    const int strip = (Current ? 64 : 0) + i;
    const char* src = reinterpret_cast<const char*>(p + h * kPitch + strip * 4) + col * bytes;
    if constexpr (bytes == 16)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
    else
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(addr), "l"(src) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  }

  template<bool Current = false>
  __device__ __forceinline__ void consume(int stage, int id) {
    const unsigned base = smem + stage * kStage;
    const int owner = id < 0 ? ~id : local * kStep + lane;
    const int h = lane % 16, half = lane / 16;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int pc = (k * 2 + half) ^ ((h / 2) & 3);
      const uint4 a = load_p(base + kValueBytes + (local * kHeads + h) * 64 + pc * 16);
      // Each lane supplies the address of one 16-byte row segment to
      // ldmatrix. Rows can alias across queries but never change columns.
      const int row = Current ? local + k * 16 + h : __shfl_sync(0xffffffffu, owner, k * 16 + h);
      #pragma unroll
      for (int j = 0; j < kFragments; j += 2) {
        const int col = (warp * kFragments + j + half) ^ (row & 7);
        const uint4 b = load_v(base + 16 * (row * 8 + col));
        mma(accum[j], a, b.x, b.y);
        mma(accum[j+1], a, b.z, b.w);
      }
    }
  }

  __device__ __forceinline__ void wait() {
    // Producers complete before other warps read their rows. This barrier
    // also protects the other stage before it is overwritten.
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
  }

  __device__ __forceinline__ void run() {
    int a = ids[lane], b = ids[kStep + lane];
    issue(0, 0, a);
    #pragma unroll 1
    for (int i = 0; i < 62; i += 2) {
      const int c = ids[(i+2) * kStep + lane];
      wait();
      issue(i+1, 1, b);
      consume(0, a);
      const int d = ids[(i+3) * kStep + lane];
      wait();
      issue(i+2, 0, c);
      consume(1, b);
      a = c;
      b = d;
    }
    wait();
    issue(63, 1, b);
    consume(0, a);
    wait();
    if constexpr (Window) issue<true>(0, 0, 0);
    consume(1, b);
    if constexpr (Window) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        wait();
        if (i < 3) issue<true>(i+1, (i+1) % 2, 0);
        consume<true>(i % 2, 0);
      }
    }
    #pragma unroll
    for (int j = 0; j < kFragments; ++j) {
      const int off = (lane / 4) * 256 + j * 4 + lane % 4;
      out[off] = pack(accum[j][0], accum[j][1]);
      out[off+8*256] = pack(accum[j][2], accum[j][3]);
    }
  }
};

template<int Rows, bool Window, bool Block, bool Gated>
__global__ void values(const Vec* prob, const Vec* prefix, const Vec* current, const int16_t* map,
                       const int* counts, int start, int ring, unsigned* out, int n, const int* wide) {
  if constexpr (Gated) {
    if (*wide != 0) return;
  }
  if (split_group<Block>(counts, blockIdx.x * Rows / kGroup, start, n) != (Rows == 4)) return;
  Values<Rows, Window> tile(prob, prefix, current, map, out, start, ring);
  tile.run();
}

template<bool Block>
torch::Tensor prepare(const torch::Tensor& ids, const torch::Tensor& counts, int64_t start) {
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dim() == 2 &&
              ids.size(0) == kRows && ids.size(1) == kKeys &&
              (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kShort) &&
              counts.device() == ids.device() && counts.is_contiguous() &&
              counts.scalar_type() == at::kInt && counts.numel() == kRows / 2 &&
              start >= 2048 && start <= kLimit - kRows,
              "Expected one paired sparse TP4 tile and its pair counts");
  const c10::cuda::CUDAGuard guard(ids.device());
  auto stream = c10::cuda::getCurrentCUDAStream(ids.get_device());
  auto map = torch::empty(ids.sizes(), ids.options().dtype(at::kShort));
  dim3 grid(kKeys/kStep, kRows/kGroup);
  auto launch = [&](const auto* src) {
    remap<Block><<<grid, kGroup*kStep, 0, stream>>>(src, counts.data_ptr<int>(), start, map.data_ptr<int16_t>());
  };
  if (ids.scalar_type() == at::kShort) launch(ids.data_ptr<int16_t>());
  else launch(ids.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return map;
}

// Called only with the map and counts for these rows from prepare().
template<bool Window, bool Block, bool Gated>
void launch(const Vec* prob, const Vec* prefix, const Vec* current, const int16_t* map,
            const int* counts, int start, int n, int ring, unsigned* dst, cudaStream_t stream,
            const int* wide) {
  constexpr int large = Values<8, Window>::kStage * 2;
  constexpr int small = Values<4, Window>::kStage * 2;
  static const auto configured = cudaFuncSetAttribute(values<8, Window, Block, Gated>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, large);
  C10_CUDA_CHECK(configured);
  values<8, Window, Block, Gated><<<dim3(n/8, 8), kThreads, large, stream>>>(
      prob, prefix, current, map, counts, start, ring, dst, n, wide);
  if (start + n > kSplitStart) {
    values<4, Window, Block, Gated><<<dim3(n/4, 8), kThreads, small, stream>>>(
        prob, prefix, current, map, counts, start, ring, dst, n, wide);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<bool Block, bool Gated>
void apply_impl(const torch::Tensor& prob, const torch::Tensor& prefix, const torch::Tensor& current,
                const torch::Tensor& map, const torch::Tensor& counts, int64_t start,
                const torch::Tensor& out, const torch::Tensor& wide) {
  TORCH_CHECK(prob.dim() == 3, "Expected [rows, 16, width] BF16 probabilities");
  const int n = prob.size(0), width = prob.size(2);
  const bool dual = width == 2176;
  TORCH_CHECK(prob.is_cuda() && prob.scalar_type() == at::kBFloat16 &&
              n >= kGroup && n <= kRows && n % kGroup == 0 && prob.size(1) == kHeads &&
              (width == 2048 || dual) && prob.stride(2) == 1 && prob.stride(1) == width*2 &&
              prob.stride(0) == width*2*kHeads && start >= 2048 && start <= kLimit - n &&
              start + n <= prefix.size(0),
              "Expected strided BF16 probabilities from a paired sparse TP4 tile");
  for (const auto* t : {&prefix, &current, &out}) {
    TORCH_CHECK(t->device() == prob.device() && t->is_contiguous() &&
                t->scalar_type() == at::kBFloat16 && uintptr_t(t->data_ptr()) % 16 == 0,
                "Expected aligned contiguous BF16 banks and output");
  }
  TORCH_CHECK(prefix.dim() == 2 && prefix.size(1) == 576 && current.dim() == 2 &&
              current.size(1) == 576 && (!dual || current.size(0) >= n + 127) &&
              map.device() == prob.device() && map.is_contiguous() && map.scalar_type() == at::kShort &&
              map.numel() >= n*kKeys && counts.device() == prob.device() && counts.is_contiguous() &&
              counts.scalar_type() == at::kInt && counts.numel() >= n/2 &&
              out.numel() >= n*kHeads*512 && uintptr_t(prob.data_ptr()) % 16 == 0,
              "Invalid paired sparse value arguments");
  if constexpr (Block) {
    const int64_t left = 2 * counts.numel();
    TORCH_CHECK(left <= kRows && map.numel() == left * kKeys &&
                (kRows - left) % kBlockRows == 0 &&
                n == (left < kBlockRows ? left : kBlockRows) &&
                start >= 2048 + kRows - left && start <= kLimit - left,
                "Expected the remaining map and counts for a complete paired score block");
  }
  if constexpr (Gated) {
    TORCH_CHECK(wide.device() == prob.device() && wide.scalar_type() == at::kInt && wide.numel() == 1,
                "Expected one CUDA int32 schedule flag");
  }
  const c10::cuda::CUDAGuard guard(prob.device());
  auto stream = c10::cuda::getCurrentCUDAStream(prob.get_device());
  const int ring = current.size(0) < prefix.size(0) ? current.size(0) : 0;
  auto fn = dual ? launch<true, Block, Gated> : launch<false, Block, Gated>;
  fn(static_cast<const Vec*>(prob.data_ptr()), static_cast<const Vec*>(prefix.data_ptr()),
     static_cast<const Vec*>(current.data_ptr()), map.data_ptr<int16_t>(), counts.data_ptr<int>(),
     start, n, ring, static_cast<unsigned*>(out.data_ptr()), stream, Gated ? wide.data_ptr<int>() : nullptr);
}

template<bool Block>
void apply(const torch::Tensor& prob, const torch::Tensor& prefix, const torch::Tensor& current,
           const torch::Tensor& map, const torch::Tensor& counts, int64_t start, const torch::Tensor& out) {
  apply_impl<Block, false>(prob, prefix, current, map, counts, start, out, {});
}

// Sample 32 of the 512 rows, varying the offset within each group of 16.
// More than 16,384 distinct positions already occupy 18 MiB in BF16.
// The flag changes scheduling only. Invalid keys are still masked by
// the actual score and value kernels on both paths.
template<class Position>
__global__ void choose(const Position* ids, int* wide) {
  static_assert(kLimit == 64 * kThreads && kRows == 32 * 16);
  __shared__ unsigned bits[kLimit / 32];
  __shared__ int total;
  const int t = threadIdx.x;
  bits[t] = bits[t + kThreads] = 0;
  if (t == 0) total = 0;
  __syncthreads();
  #pragma unroll 4
  for (int i = t; i < 32 * kKeys; i += kThreads) {
    const int group = i / kKeys;
    const int row = group * 16 + (group * 5 + 8) % 16;
    const int key = ids[row * kKeys + i % kKeys];
    if (unsigned(key) < kLimit) atomicOr(&bits[key / 32], 1u << (key % 32));
  }
  __syncthreads();
  const int n = __reduce_add_sync(0xffffffffu, __popc(bits[t]) + __popc(bits[t + kThreads]));
  if ((t & 31) == 0) atomicAdd(&total, n);
  __syncthreads();
  if (t == 0) *wide = int(total > 16384);
}

torch::Tensor wide(const torch::Tensor& ids) {
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.dim() == 2 &&
              ids.size(0) == kRows && ids.size(1) == kKeys &&
              (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kShort),
              "Expected contiguous CUDA int16 or int32 positions [512,2048]");
  const c10::cuda::CUDAGuard guard(ids.device());
  auto stream = c10::cuda::getCurrentCUDAStream(ids.get_device());
  auto flag = torch::empty({1}, ids.options().dtype(at::kInt));
  auto launch = [&](const auto* p) {
    choose<<<1, kThreads, 0, stream>>>(p, flag.data_ptr<int>());
  };
  if (ids.scalar_type() == at::kShort) launch(ids.data_ptr<int16_t>());
  else launch(ids.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return flag;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prepare", &prepare<false>);
  m.def("apply", &apply<false>);
  auto block = m.def_submodule("block");
  block.def("prepare", &prepare<true>);
  block.def("apply", &apply<true>);
  block.def("narrow", &apply_impl<true, true>);
  block.def("wide", &wide);
}
