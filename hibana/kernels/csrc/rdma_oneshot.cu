// Multi-rank one-shot and 4-rank cut-through ring all-reduce / all-gather over RDMA (kernels/rdma_oneshot.py).
// DGX Spark has no GPUDirect RDMA, so the NIC reads and writes cudaHostAlloc buffers registered with it (NVIDIA's
// guidance for the GB10). Sequence numbers live in device memory, so all kernels replay inside CUDA graphs.
//
// - OneShot (TP=2): one exchange of partials across both ConnectX-7 PCIe halves (~19 us at 160 KiB).
// - Group4 (TP=4):
//   * MESH mode (switched fabric): 1-hop simultaneous RDMA writes to all 3 peers across both PCIe halves.
//   * RING mode (direct-cabled 4-Spark ring, 2 ports x 2 halves = 4 RDMA devices/rank): 2-hop cut-through ring:
//       Hop 1: write local partial simultaneously to left and right neighbors over both 200G ports (1.0x M / port).
//       Hop 2: CPU proxy immediately forwards first half of left's partial to right and second half of right's partial
//              to left across both PCIe halves (0.5x M / port), without an intermediate GPU kernel.
//     Total wire traffic is 1.5x M per port (information-theoretic optimum). All 4 ranks reduce or gather buffers in
//     canonical rank order 0, 1, 2, 3 so results are bitwise identical across every rank.
// - LinkProbe: lightweight UD beacon probe to auto-discover physical ring cabling vs switched mesh and active MTU.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

constexpr int NDEV = 2;     // two PCIe Gen5 x4 halves per ConnectX-7 physical port
constexpr int NSLOT = 8;    // enough slots for 4-step RS+AG without slot reuse
constexpr int BLOCKS = 32;  // at most; all resident at once
constexpr size_t RING_PIPE_MIN_BYTES = 16ull << 10;  // >= 16 KiB: pipeline Hop-1 quarters so Hop-2 starts before Hop-1 finishes
constexpr size_t RING_BW_MIN_BYTES = 512ull << 10;   // >= 512 KiB: bidirectional RS+AG (1.5x M vs 3.0x M wire traffic)
constexpr uint32_t PROBE_QKEY = 0x11111111u;
// A peer this late is gone: trap rather than hang. NCCL's default in torch, since a rank can legitimately wait
// minutes for another (a cold kernel cache compiling on one side at startup).
constexpr uint64_t TIMEOUT_NS = 600ull * 1000 * 1000 * 1000;

#define CHECK(cond, msg) do { if (!(cond)) throw std::runtime_error(std::string(msg) + ": " + std::strerror(errno)); } while (0)
#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while (0)

struct Info {  // TP=2 peer info
  uint64_t addr;
  uint32_t rkey[NDEV];
  uint32_t qpn[NDEV];
  uint8_t gid[NDEV][16];
  uint32_t mtu[NDEV];
};

struct Group4Info {  // TP=4 peer info (covers both 4-device ring and 2-device/6-QP mesh)
  uint64_t addr;
  uint32_t rkey[4];
  uint32_t qpn[6];
  uint8_t gid[4][16];
  uint32_t mtu[4];
};

static ibv_mtu min_mtu(uint32_t a, uint32_t b) {
  uint32_t m = std::min(a, b);
  if (m < IBV_MTU_256) m = IBV_MTU_1024;
  if (m > IBV_MTU_4096) m = IBV_MTU_4096;
  return static_cast<ibv_mtu>(m);
}

static uint32_t query_active_mtu(ibv_context* ctx) {
  ibv_port_attr pattr{};
  CHECK(!ibv_query_port(ctx, 1, &pattr), "ibv_query_port");
  return static_cast<uint32_t>(pattr.active_mtu);
}

__device__ __forceinline__ uint64_t now_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint64_t load_acquire_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint64_t load_acquire_gpu(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void store_release_gpu(uint64_t* p, uint64_t v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

template <typename Load>
__device__ __forceinline__ void wait_for(const uint64_t* p, uint64_t seq, Load load) {
  const uint64_t start = now_ns();
  while (load(p) < seq)
    if (now_ns() - start > TIMEOUT_NS) __trap();
}

// ---- TP=2 kernels ----

__global__ void send_kernel(const uint4* x, uint4* send, size_t slot_vec, size_t n, uint64_t* seq_dev, unsigned* arrive,
                            uint64_t* doorbell, uint64_t* sizes) {
  const uint64_t seq = *seq_dev + 1;
  const int slot = seq % NSLOT;
  uint4* dst = send + slot * slot_vec;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) dst[i] = x[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(arrive, 1) == gridDim.x - 1) {
    *arrive = 0;
    *seq_dev = seq;
    sizes[slot] = n * 16;
    __threadfence_system();
    *(volatile uint64_t*)&doorbell[slot] = seq;
  }
}

// One poller on host memory: GPU threads spinning on the flags the NIC writes make the NIC win the lines back each
// time (a 160 KiB exchange waited 17 us with 32 pollers, 4 us with one). Block 0 polls; the others wait on device memory.
__global__ void recv_add_kernel(uint4* x, const uint4* recv, size_t slot_vec, size_t n, const uint64_t* seq_dev,
                                const uint64_t* flags, uint64_t* go) {
  const uint64_t seq = *seq_dev;
  const int slot = seq % NSLOT;
  if (threadIdx.x == 0) {
    if (blockIdx.x == 0) {
      for (int d = 0; d < NDEV; ++d) wait_for(&flags[slot * NDEV + d], seq, load_acquire_sys);
      store_release_gpu(go, seq);
    } else {
      wait_for(go, seq, load_acquire_gpu);
    }
  }
  __syncthreads();
  const uint4* src = recv + slot * slot_vec;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 a = x[i], b = __ldcv(&src[i]);
    __nv_bfloat162* pa = reinterpret_cast<__nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 fa = __bfloat1622float2(pa[j]), fb = __bfloat1622float2(pb[j]);
      pa[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    }
    x[i] = a;
  }
}

// ---- TP=4 kernels (ring and mesh share the same 4-region layout) ----

__global__ void send_bytes_kernel(const uint8_t* x, uint8_t* send, size_t slot_bytes, size_t bytes, uint64_t op,
                                  uint64_t* seq_dev, unsigned* arrive, uint64_t* doorbell, uint64_t* sizes, uint64_t* ops) {
  const uint64_t seq = *seq_dev + 1;
  const int slot = seq % NSLOT;
  uint8_t* dst = send + slot * slot_bytes;
  const size_t nvec = bytes >> 4;
  if ((reinterpret_cast<uintptr_t>(x) & 15) == 0) {
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint4* dv = reinterpret_cast<uint4*>(dst);
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += (size_t)gridDim.x * blockDim.x) dv[i] = xv[i];
    const size_t tail_off = nvec << 4;
    for (size_t i = tail_off + blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += (size_t)gridDim.x * blockDim.x) dst[i] = x[i];
  } else {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += (size_t)gridDim.x * blockDim.x) dst[i] = x[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(arrive, 1) == gridDim.x - 1) {
    *arrive = 0;
    *seq_dev = seq;
    sizes[slot] = bytes;
    if (ops) ops[slot] = op;
    __threadfence_system();
    *(volatile uint64_t*)&doorbell[slot] = seq;
  }
}

__device__ __forceinline__ void wait_flags(int nflags, int flag_stride, int slot, uint64_t seq, const uint64_t* flags, uint64_t* go) {
  if (threadIdx.x == 0) {
    if (blockIdx.x == 0) {
      for (int f = 0; f < nflags; ++f) wait_for(&flags[slot * flag_stride + f], seq, load_acquire_sys);
      store_release_gpu(go, seq);
    } else {
      wait_for(go, seq, load_acquire_gpu);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint4 bf16_add_u4(uint4 a, uint4 b) {
  __nv_bfloat162* pa = reinterpret_cast<__nv_bfloat162*>(&a);
  const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 fa = __bfloat1622float2(pa[j]), fb = __bfloat1622float2(pb[j]);
    pa[j] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
  }
  return a;
}

// Ring RS step 0: pack A[pos] and B[pos] (each chunk_vec uint4s) into SEND[slot] and ring op=1.
__global__ void ring_rs_start_kernel(const uint4* x, uint4* send, size_t slot_vec, size_t chunk_vec, int pos,
                                     uint64_t* seq_dev, unsigned* arrive, uint64_t* doorbell, uint64_t* sizes, uint64_t* ops) {
  const uint64_t seq = *seq_dev + 1;
  const int slot = seq % NSLOT;
  uint4* dst = send + slot * slot_vec;
  const uint4* src_a = x + pos * chunk_vec;
  const uint4* src_b = x + (4 + pos) * chunk_vec;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_vec; i += (size_t)gridDim.x * blockDim.x) {
    dst[i] = src_a[i];
    dst[chunk_vec + i] = src_b[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(arrive, 1) == gridDim.x - 1) {
    *arrive = 0;
    *seq_dev = seq;
    sizes[slot] = chunk_vec * 32;  // 2 * chunk_bytes
    ops[slot] = 1;
    __threadfence_system();
    *(volatile uint64_t*)&doorbell[slot] = seq;
  }
}

// Ring RS step s (1..3): wait for previous op=1 (4 flags), add incoming A & B chunks to x's A[idx_a] & B[idx_b],
// write sums into next slot's SEND (and store into x when final_step), and ring next_op (1 for RS, 2 for 3-hop AG).
__global__ void ring_rs_step_kernel(uint4* x, uint8_t* base, size_t slot_bytes, size_t chunk_vec, int flag_stride,
                                    int idx_a, int idx_b, uint64_t next_op, bool store_x, uint64_t* seq_dev,
                                    unsigned* arrive, const uint64_t* flags, uint64_t* go, uint64_t* doorbell,
                                    uint64_t* sizes, uint64_t* ops) {
  const uint64_t prev_seq = *seq_dev;
  const int prev_slot = prev_seq % NSLOT;
  wait_flags(4, flag_stride, prev_slot, prev_seq, flags, go);

  const uint64_t next_seq = prev_seq + 1;
  const int next_slot = next_seq % NSLOT;
  const size_t stride = NSLOT * slot_bytes;
  const uint4* in_a = reinterpret_cast<const uint4*>(base + 1 * stride + prev_slot * slot_bytes);  // RECV_LEFT
  const uint4* in_b = reinterpret_cast<const uint4*>(base + 2 * stride + prev_slot * slot_bytes);  // RECV_RIGHT
  uint4* dst = reinterpret_cast<uint4*>(base + next_slot * slot_bytes);
  uint4* xa = x + idx_a * chunk_vec;
  uint4* xb = x + (4 + idx_b) * chunk_vec;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_vec; i += (size_t)gridDim.x * blockDim.x) {
    uint4 sa = bf16_add_u4(__ldcv(&in_a[i]), xa[i]);
    uint4 sb = bf16_add_u4(__ldcv(&in_b[i]), xb[i]);
    if (store_x) {
      xa[i] = sa;
      xb[i] = sb;
    }
    dst[i] = sa;
    dst[chunk_vec + i] = sb;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(arrive, 1) == gridDim.x - 1) {
    *arrive = 0;
    *seq_dev = next_seq;
    sizes[next_slot] = chunk_vec * 32;
    ops[next_slot] = next_op;
    __threadfence_system();
    *(volatile uint64_t*)&doorbell[next_slot] = next_seq;
  }
}

// Ring AG finish: wait for 3-hop cut-through AG (12 flags), copy 3 A chunks and 3 B chunks into x.
__global__ void ring_ag_finish_kernel(uint4* x, const uint8_t* base, size_t slot_bytes, size_t chunk_vec, int flag_stride,
                                      int pos, const uint64_t* seq_dev, const uint64_t* flags, uint64_t* go) {
  const uint64_t seq = *seq_dev;
  const int slot = seq % NSLOT;
  wait_flags(12, flag_stride, slot, seq, flags, go);
  const size_t stride = NSLOT * slot_bytes;
  const uint4* rl = reinterpret_cast<const uint4*>(base + 1 * stride + slot * slot_bytes);
  const uint4* rr = reinterpret_cast<const uint4*>(base + 2 * stride + slot * slot_bytes);
  const uint4* ro = reinterpret_cast<const uint4*>(base + 3 * stride + slot * slot_bytes);
  uint4* a1 = x + pos * chunk_vec;
  uint4* a2 = x + ((pos + 3) & 3) * chunk_vec;
  uint4* a3 = x + ((pos + 2) & 3) * chunk_vec;
  uint4* b1 = x + (4 + pos) * chunk_vec;
  uint4* b2 = x + (4 + ((pos + 1) & 3)) * chunk_vec;
  uint4* b3 = x + (4 + ((pos + 2) & 3)) * chunk_vec;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_vec; i += (size_t)gridDim.x * blockDim.x) {
    a1[i] = __ldcv(&rl[i]);
    a2[i] = __ldcv(&ro[i]);
    a3[i] = __ldcv(&rl[chunk_vec + i]);
    b1[i] = __ldcv(&rr[i]);
    b2[i] = __ldcv(&ro[chunk_vec + i]);
    b3[i] = __ldcv(&rr[chunk_vec + i]);
  }
}

__global__ void recv_add_bf16_4_kernel(uint8_t* x, const uint8_t* base, size_t slot_bytes, size_t bytes, int nflags,
                                       int flag_stride, int r0, int r1, int r2, int r3, const uint64_t* seq_dev,
                                       const uint64_t* flags, uint64_t* go) {
  const uint64_t seq = *seq_dev;
  const int slot = seq % NSLOT;
  wait_flags(nflags, flag_stride, slot, seq, flags, go);
  const size_t region_stride = NSLOT * slot_bytes;
  const uint8_t* ptrs[4] = {
      r0 == 0 ? x : base + r0 * region_stride + slot * slot_bytes,
      r1 == 0 ? x : base + r1 * region_stride + slot * slot_bytes,
      r2 == 0 ? x : base + r2 * region_stride + slot * slot_bytes,
      r3 == 0 ? x : base + r3 * region_stride + slot * slot_bytes,
  };
  const size_t nvec = bytes >> 4;
  if ((reinterpret_cast<uintptr_t>(x) & 15) == 0 && nvec > 0) {
    uint4* xv = reinterpret_cast<uint4*>(x);
    const uint4* p0 = reinterpret_cast<const uint4*>(ptrs[0]);
    const uint4* p1 = reinterpret_cast<const uint4*>(ptrs[1]);
    const uint4* p2 = reinterpret_cast<const uint4*>(ptrs[2]);
    const uint4* p3 = reinterpret_cast<const uint4*>(ptrs[3]);
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += (size_t)gridDim.x * blockDim.x) {
      uint4 v0 = (r0 == 0) ? p0[i] : __ldcv(&p0[i]);
      uint4 v1 = (r1 == 0) ? p1[i] : __ldcv(&p1[i]);
      uint4 v2 = (r2 == 0) ? p2[i] : __ldcv(&p2[i]);
      uint4 v3 = (r3 == 0) ? p3[i] : __ldcv(&p3[i]);
      __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&v0);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
      const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(o[j]);
        float2 f1 = __bfloat1622float2(b1[j]);
        float2 f2 = __bfloat1622float2(b2[j]);
        float2 f3 = __bfloat1622float2(b3[j]);
        o[j] = __floats2bfloat162_rn(((f0.x + f1.x) + f2.x) + f3.x, ((f0.y + f1.y) + f2.y) + f3.y);
      }
      xv[i] = v0;
    }
  }
  const size_t done_elems = ((reinterpret_cast<uintptr_t>(x) & 15) == 0) ? (nvec << 3) : 0;
  const size_t total_elems = bytes >> 1;
  __nv_bfloat16* xo = reinterpret_cast<__nv_bfloat16*>(x);
  const __nv_bfloat16* s0 = reinterpret_cast<const __nv_bfloat16*>(ptrs[0]);
  const __nv_bfloat16* s1 = reinterpret_cast<const __nv_bfloat16*>(ptrs[1]);
  const __nv_bfloat16* s2 = reinterpret_cast<const __nv_bfloat16*>(ptrs[2]);
  const __nv_bfloat16* s3 = reinterpret_cast<const __nv_bfloat16*>(ptrs[3]);
  for (size_t i = done_elems + blockIdx.x * blockDim.x + threadIdx.x; i < total_elems; i += (size_t)gridDim.x * blockDim.x) {
    float sum = ((__bfloat162float(s0[i]) + __bfloat162float(s1[i])) + __bfloat162float(s2[i])) + __bfloat162float(s3[i]);
    xo[i] = __float2bfloat16_rn(sum);
  }
}

__global__ void recv_add_fp32_4_kernel(float* x, const uint8_t* base, size_t slot_bytes, size_t count, int nflags,
                                       int flag_stride, int r0, int r1, int r2, int r3, const uint64_t* seq_dev,
                                       const uint64_t* flags, uint64_t* go) {
  const uint64_t seq = *seq_dev;
  const int slot = seq % NSLOT;
  wait_flags(nflags, flag_stride, slot, seq, flags, go);
  const size_t region_stride = NSLOT * slot_bytes;
  const float* p0 = r0 == 0 ? x : reinterpret_cast<const float*>(base + r0 * region_stride + slot * slot_bytes);
  const float* p1 = r1 == 0 ? x : reinterpret_cast<const float*>(base + r1 * region_stride + slot * slot_bytes);
  const float* p2 = r2 == 0 ? x : reinterpret_cast<const float*>(base + r2 * region_stride + slot * slot_bytes);
  const float* p3 = r3 == 0 ? x : reinterpret_cast<const float*>(base + r3 * region_stride + slot * slot_bytes);
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
    float v0 = (r0 == 0) ? p0[i] : __ldcv(&p0[i]);
    float v1 = (r1 == 0) ? p1[i] : __ldcv(&p1[i]);
    float v2 = (r2 == 0) ? p2[i] : __ldcv(&p2[i]);
    float v3 = (r3 == 0) ? p3[i] : __ldcv(&p3[i]);
    x[i] = ((v0 + v1) + v2) + v3;
  }
}

__global__ void recv_gather_4_kernel(uint8_t* out, const uint8_t* x, const uint8_t* base, size_t slot_bytes, size_t bytes,
                                     size_t row_bytes, int nflags, int flag_stride, int r0, int r1, int r2, int r3,
                                     const uint64_t* seq_dev, const uint64_t* flags, uint64_t* go) {
  const uint64_t seq = *seq_dev;
  const int slot = seq % NSLOT;
  wait_flags(nflags, flag_stride, slot, seq, flags, go);
  const size_t region_stride = NSLOT * slot_bytes;
  const uint8_t* ptrs[4] = {
      r0 == 0 ? x : base + r0 * region_stride + slot * slot_bytes,
      r1 == 0 ? x : base + r1 * region_stride + slot * slot_bytes,
      r2 == 0 ? x : base + r2 * region_stride + slot * slot_bytes,
      r3 == 0 ? x : base + r3 * region_stride + slot * slot_bytes,
  };
  const int regs[4] = {r0, r1, r2, r3};
  const bool by_row = row_bytes > 0 && row_bytes < bytes;
  if (!by_row) {
    if ((bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {
      const size_t nvec = bytes >> 4;
      for (int k = 0; k < 4; ++k) {
        uint4* dst = reinterpret_cast<uint4*>(out + k * bytes);
        const uint4* src = reinterpret_cast<const uint4*>(ptrs[k]);
        const bool local = regs[k] == 0;
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += (size_t)gridDim.x * blockDim.x) {
          dst[i] = local ? src[i] : __ldcv(&src[i]);
        }
      }
    } else {
      for (int k = 0; k < 4; ++k) {
        uint8_t* dst = out + k * bytes;
        const uint8_t* src = ptrs[k];
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += (size_t)gridDim.x * blockDim.x) {
          dst[i] = src[i];
        }
      }
    }
    return;
  }
  if ((row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {
    const size_t row_vec = row_bytes >> 4;
    const size_t nrows = bytes / row_bytes;
    const size_t out_row_vec = row_vec * 4;
    uint4* dst = reinterpret_cast<uint4*>(out);
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride_t = (size_t)gridDim.x * blockDim.x;
    if (row_vec >= 256) {
      for (int k = 0; k < 4; ++k) {
        const uint4* src = reinterpret_cast<const uint4*>(ptrs[k]);
        const bool local = regs[k] == 0;
        const size_t col_off = k * row_vec;
        for (size_t r = 0; r < nrows; ++r) {
          const uint4* srow = src + r * row_vec;
          uint4* drow = dst + r * out_row_vec + col_off;
          for (size_t c = tid; c < row_vec; c += stride_t) {
            drow[c] = local ? srow[c] : __ldcv(&srow[c]);
          }
        }
      }
    } else {
      const uint32_t nvec = static_cast<uint32_t>(bytes >> 4);
      const uint32_t rv = static_cast<uint32_t>(row_vec);
      for (int k = 0; k < 4; ++k) {
        const uint4* src = reinterpret_cast<const uint4*>(ptrs[k]);
        const bool local = regs[k] == 0;
        const size_t col_off = k * row_vec;
        for (uint32_t i = static_cast<uint32_t>(tid); i < nvec; i += static_cast<uint32_t>(stride_t)) {
          const uint32_t r = i / rv;
          const uint32_t c = i - r * rv;
          dst[static_cast<size_t>(r) * out_row_vec + col_off + c] = local ? src[i] : __ldcv(&src[i]);
        }
      }
    }
  } else {
    const size_t out_row_bytes = row_bytes * 4;
    for (int k = 0; k < 4; ++k) {
      const uint8_t* src = ptrs[k];
      const size_t col_off = k * row_bytes;
      for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / row_bytes;
        const size_t c = i - r * row_bytes;
        out[r * out_row_bytes + col_off + c] = src[i];
      }
    }
  }
}

// ---- UD link-discovery probe ----

class LinkProbe {
 public:
  LinkProbe(std::vector<std::string> devices, std::vector<int64_t> gid_indices) : ndev_(devices.size()) {
    TORCH_CHECK(devices.size() == gid_indices.size() && !devices.empty(), "devices/gid_indices");
    int n = 0;
    ibv_device** list = ibv_get_device_list(&n);
    ctx_.resize(ndev_);
    pd_.resize(ndev_);
    mr_.resize(ndev_);
    cq_.resize(ndev_);
    qp_.resize(ndev_);
    gid_.resize(ndev_);
    gid_index_.resize(ndev_);
    mtu_.resize(ndev_);
    buf_.resize(ndev_);
    constexpr size_t kBufBytes = 64 * 256;
    for (size_t d = 0; d < ndev_; ++d) {
      gid_index_[d] = static_cast<int>(gid_indices[d]);
      ibv_device* found = nullptr;
      for (int i = 0; i < n; ++i)
        if (devices[d] == ibv_get_device_name(list[i])) found = list[i];
      CHECK(found, "no RDMA device " + devices[d]);
      ctx_[d] = ibv_open_device(found);
      CHECK(ctx_[d], "ibv_open_device");
      pd_[d] = ibv_alloc_pd(ctx_[d]);
      CHECK(pd_[d], "ibv_alloc_pd");
      buf_[d].assign(kBufBytes, 0);
      mr_[d] = ibv_reg_mr(pd_[d], buf_[d].data(), kBufBytes, IBV_ACCESS_LOCAL_WRITE);
      CHECK(mr_[d], "ibv_reg_mr");
      cq_[d] = ibv_create_cq(ctx_[d], 256, nullptr, nullptr, 0);
      CHECK(cq_[d], "ibv_create_cq");
      ibv_qp_init_attr init{};
      init.send_cq = init.recv_cq = cq_[d];
      init.qp_type = IBV_QPT_UD;
      init.cap.max_send_wr = 64;
      init.cap.max_recv_wr = 64;
      init.cap.max_send_sge = init.cap.max_recv_sge = 1;
      init.cap.max_inline_data = 64;
      qp_[d] = ibv_create_qp(pd_[d], &init);
      CHECK(qp_[d], "ibv_create_qp UD");
      ibv_qp_attr a{};
      a.qp_state = IBV_QPS_INIT;
      a.pkey_index = 0;
      a.port_num = 1;
      a.qkey = PROBE_QKEY;
      CHECK(!ibv_modify_qp(qp_[d], &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_QKEY), "UD INIT");
      a = {};
      a.qp_state = IBV_QPS_RTR;
      CHECK(!ibv_modify_qp(qp_[d], &a, IBV_QP_STATE), "UD RTR");
      a = {};
      a.qp_state = IBV_QPS_RTS;
      a.sq_psn = 0;
      CHECK(!ibv_modify_qp(qp_[d], &a, IBV_QP_STATE | IBV_QP_SQ_PSN), "UD RTS");
      CHECK(!ibv_query_gid(ctx_[d], 1, gid_index_[d], &gid_[d]), "ibv_query_gid");
      mtu_[d] = query_active_mtu(ctx_[d]);
      for (int r = 0; r < 64; ++r) post_recv(d, r);
    }
    ibv_free_device_list(list);
  }

  ~LinkProbe() {
    for (size_t d = 0; d < ndev_; ++d) {
      if (qp_[d]) ibv_destroy_qp(qp_[d]);
      if (cq_[d]) ibv_destroy_cq(cq_[d]);
      if (mr_[d]) ibv_dereg_mr(mr_[d]);
      if (pd_[d]) ibv_dealloc_pd(pd_[d]);
      if (ctx_[d]) ibv_close_device(ctx_[d]);
    }
  }

  std::vector<std::tuple<uint32_t, py::bytes, uint32_t>> info() const {
    std::vector<std::tuple<uint32_t, py::bytes, uint32_t>> out;
    out.reserve(ndev_);
    for (size_t d = 0; d < ndev_; ++d) {
      out.emplace_back(qp_[d]->qp_num, py::bytes(reinterpret_cast<const char*>(gid_[d].raw), 16), mtu_[d]);
    }
    return out;
  }

  void send_beacon(int64_t dev_idx, py::bytes peer_gid, uint32_t peer_qpn, uint64_t payload) {
    TORCH_CHECK(dev_idx >= 0 && (size_t)dev_idx < ndev_, "dev_idx");
    std::string gs = peer_gid;
    TORCH_CHECK(gs.size() == 16, "gid bytes");
    ibv_ah_attr ah_attr{};
    ah_attr.is_global = 1;
    ah_attr.port_num = 1;
    ah_attr.grh.sgid_index = gid_index_[dev_idx];
    ah_attr.grh.hop_limit = 64;
    std::memcpy(ah_attr.grh.dgid.raw, gs.data(), 16);
    ibv_ah* ah = ibv_create_ah(pd_[dev_idx], &ah_attr);
    if (!ah) return;  // unreachable GID / no route on this port
    ibv_sge sge{reinterpret_cast<uint64_t>(&payload), sizeof(payload), 0};
    ibv_send_wr wr{}, *bad = nullptr;
    wr.wr_id = 0x80000000ull;
    wr.opcode = IBV_WR_SEND;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
    wr.wr.ud.ah = ah;
    wr.wr.ud.remote_qpn = peer_qpn;
    wr.wr.ud.remote_qkey = PROBE_QKEY;
    if (!ibv_post_send(qp_[dev_idx], &wr, &bad)) {
      // Wait briefly for send completion before destroying AH
      auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
      ibv_wc wc[8];
      bool done = false;
      while (!done && std::chrono::steady_clock::now() < deadline) {
        int n = ibv_poll_cq(cq_[dev_idx], 8, wc);
        for (int i = 0; i < n; ++i) {
          if (wc[i].wr_id == 0x80000000ull) {
            done = true;
          } else if (wc[i].status == IBV_WC_SUCCESS) {
            handle_recv(dev_idx, wc[i].wr_id);
          }
        }
      }
    }
    ibv_destroy_ah(ah);
  }

  std::vector<std::pair<int64_t, uint64_t>> poll_beacons(int64_t timeout_ms) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    ibv_wc wc[16];
    while (std::chrono::steady_clock::now() < deadline) {
      for (size_t d = 0; d < ndev_; ++d) {
        int n = ibv_poll_cq(cq_[d], 16, wc);
        for (int i = 0; i < n; ++i) {
          if (wc[i].wr_id != 0x80000000ull && wc[i].status == IBV_WC_SUCCESS) {
            handle_recv(d, wc[i].wr_id);
          }
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return received_;
  }

 private:
  void post_recv(size_t d, int slot) {
    ibv_sge sge{reinterpret_cast<uint64_t>(buf_[d].data() + slot * 256), 256, mr_[d]->lkey};
    ibv_recv_wr wr{}, *bad = nullptr;
    wr.wr_id = static_cast<uint64_t>(slot);
    wr.sg_list = &sge;
    wr.num_sge = 1;
    ibv_post_recv(qp_[d], &wr, &bad);
  }

  void handle_recv(size_t d, uint64_t wr_id) {
    int slot = static_cast<int>(wr_id);
    uint64_t payload = 0;
    std::memcpy(&payload, buf_[d].data() + slot * 256 + 40, sizeof(payload));  // 40-byte GRH prefix
    received_.emplace_back(static_cast<int64_t>(d), payload);
    post_recv(d, slot);
  }

  size_t ndev_;
  std::vector<ibv_context*> ctx_;
  std::vector<ibv_pd*> pd_;
  std::vector<ibv_mr*> mr_;
  std::vector<ibv_cq*> cq_;
  std::vector<ibv_qp*> qp_;
  std::vector<ibv_gid> gid_;
  std::vector<int> gid_index_;
  std::vector<uint32_t> mtu_;
  std::vector<std::vector<uint8_t>> buf_;
  std::vector<std::pair<int64_t, uint64_t>> received_;
};

// ---- TP=2 OneShot ----

class OneShot {
 public:
  OneShot(std::vector<std::string> devices, std::vector<int64_t> gid_index, int64_t max_bytes) : max_bytes_(max_bytes) {
    TORCH_CHECK(devices.size() == NDEV && gid_index.size() == NDEV, "two RDMA devices");
    region_bytes_ = 2 * NSLOT * max_bytes_ + NSLOT * NDEV * 8 + 2 * NSLOT * 8;
    CUDA_CHECK(cudaHostAlloc(&host_, region_bytes_, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(host_, 0, region_bytes_);
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_, host_, 0));
    CUDA_CHECK(cudaMalloc(&state_, 3 * 8));  // sequence, arrivals, go
    CUDA_CHECK(cudaMemset(state_, 0, 3 * 8));
    int n = 0;
    ibv_device** list = ibv_get_device_list(&n);
    for (int d = 0; d < NDEV; ++d) {
      gid_index_[d] = gid_index[d];
      ibv_device* found = nullptr;
      for (int i = 0; i < n; ++i)
        if (devices[d] == ibv_get_device_name(list[i])) found = list[i];
      CHECK(found, "no RDMA device " + devices[d]);
      ctx_[d] = ibv_open_device(found);
      CHECK(ctx_[d], "ibv_open_device");
      pd_[d] = ibv_alloc_pd(ctx_[d]);
      CHECK(pd_[d], "ibv_alloc_pd");
      mr_[d] = ibv_reg_mr(pd_[d], host_, region_bytes_, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
      CHECK(mr_[d], "ibv_reg_mr");
      cq_[d] = ibv_create_cq(ctx_[d], 4096, nullptr, nullptr, 0);
      CHECK(cq_[d], "ibv_create_cq");
      ibv_qp_init_attr init{};
      init.send_cq = init.recv_cq = cq_[d];
      init.qp_type = IBV_QPT_RC;
      init.cap.max_send_wr = 4096;
      init.cap.max_recv_wr = 1;
      init.cap.max_send_sge = init.cap.max_recv_sge = 1;
      init.cap.max_inline_data = 64;
      qp_[d] = ibv_create_qp(pd_[d], &init);
      CHECK(qp_[d], "ibv_create_qp");
      ibv_qp_attr a{};
      a.qp_state = IBV_QPS_INIT;
      a.port_num = 1;
      a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
      CHECK(!ibv_modify_qp(qp_[d], &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS), "QP to INIT");
      CHECK(!ibv_query_gid(ctx_[d], 1, gid_index_[d], &gid_[d]), "ibv_query_gid");
      mtu_[d] = query_active_mtu(ctx_[d]);
    }
    ibv_free_device_list(list);
  }

  ~OneShot() {
    running_ = false;
    if (proxy_.joinable()) proxy_.join();
    for (int d = 0; d < NDEV; ++d) {
      ibv_destroy_qp(qp_[d]);
      ibv_destroy_cq(cq_[d]);
      ibv_dereg_mr(mr_[d]);
      ibv_dealloc_pd(pd_[d]);
      ibv_close_device(ctx_[d]);
    }
    cudaFree(state_);
    cudaFreeHost(host_);
  }

  py::bytes info() const {
    Info i{};
    i.addr = reinterpret_cast<uint64_t>(host_);
    for (int d = 0; d < NDEV; ++d) {
      i.rkey[d] = mr_[d]->rkey;
      i.qpn[d] = qp_[d]->qp_num;
      std::memcpy(i.gid[d], gid_[d].raw, 16);
      i.mtu[d] = mtu_[d];
    }
    return py::bytes(reinterpret_cast<const char*>(&i), sizeof(i));
  }

  void connect(py::bytes peer) {
    std::string s = peer;
    TORCH_CHECK(s.size() == sizeof(Info), "peer info");
    std::memcpy(&peer_, s.data(), sizeof(Info));
    for (int d = 0; d < NDEV; ++d) {
      ibv_qp_attr a{};
      a.qp_state = IBV_QPS_RTR;
      a.path_mtu = min_mtu(mtu_[d], peer_.mtu[d]);
      a.dest_qp_num = peer_.qpn[d];
      a.max_dest_rd_atomic = 1;
      a.min_rnr_timer = 12;
      a.ah_attr.is_global = 1;
      std::memcpy(a.ah_attr.grh.dgid.raw, peer_.gid[d], 16);
      a.ah_attr.grh.sgid_index = gid_index_[d];
      a.ah_attr.grh.hop_limit = 64;
      a.ah_attr.port_num = 1;
      CHECK(!ibv_modify_qp(qp_[d], &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                             IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER), "QP to RTR");
      a = {};
      a.qp_state = IBV_QPS_RTS;
      a.timeout = 14;
      a.retry_cnt = 7;
      a.rnr_retry = 7;
      a.max_rd_atomic = 1;
      CHECK(!ibv_modify_qp(qp_[d], &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                             IBV_QP_MAX_QP_RD_ATOMIC), "QP to RTS");
    }
    running_ = true;
    proxy_ = std::thread([this] { proxy(); });
  }

  int64_t max_bytes() const { return max_bytes_; }

  void all_reduce(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "a contiguous BF16 CUDA tensor");
    const size_t bytes = x.numel() * 2;
    TORCH_CHECK(bytes % (16 * NDEV) == 0 && (int64_t)bytes <= max_bytes_, "size");
    const size_t n = bytes / 16, slot_vec = max_bytes_ / 16;
    const int threads = 256, blocks = (int)std::min<size_t>(BLOCKS, (n + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();
    char* base = static_cast<char*>(dev_);
    send_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<uint4*>(base),
                                                slot_vec, n, state_, reinterpret_cast<unsigned*>(state_ + 1),
                                                doorbell(base), sizes(base));
    recv_add_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<uint4*>(x.data_ptr()),
                                                    reinterpret_cast<const uint4*>(base + NSLOT * max_bytes_), slot_vec, n,
                                                    state_, flags(base), state_ + 2);
  }

 private:
  uint64_t* flags(char* base) const { return reinterpret_cast<uint64_t*>(base + 2 * NSLOT * max_bytes_); }
  uint64_t* doorbell(char* base) const { return flags(base) + NSLOT * NDEV; }
  uint64_t* sizes(char* base) const { return doorbell(base) + NSLOT; }

  void proxy() {
    char* base = static_cast<char*>(host_);
    volatile uint64_t* bell = doorbell(base);
    volatile uint64_t* size = sizes(base);
    uint64_t seq = 1, posted = 0;
    ibv_wc wc[16];
    while (running_.load(std::memory_order_relaxed)) {
      const int slot = seq % NSLOT;
      if (bell[slot] != seq) {
        for (int d = 0; d < NDEV; ++d) ibv_poll_cq(cq_[d], 16, wc);
        continue;
      }
      std::atomic_thread_fence(std::memory_order_acquire);
      const uint64_t part = size[slot] / NDEV;
      for (int d = 0; d < NDEV; ++d) {
        ibv_sge data{reinterpret_cast<uint64_t>(base + slot * max_bytes_ + d * part), (uint32_t)part, mr_[d]->lkey};
        uint64_t value = seq;
        ibv_sge flag{reinterpret_cast<uint64_t>(&value), 8, 0};
        ibv_send_wr wr[2]{}, *bad = nullptr;
        wr[0].opcode = wr[1].opcode = IBV_WR_RDMA_WRITE;
        wr[0].sg_list = &data;
        wr[1].sg_list = &flag;
        wr[0].num_sge = wr[1].num_sge = 1;
        wr[0].wr.rdma.remote_addr = peer_.addr + (NSLOT + slot) * max_bytes_ + d * part;
        wr[1].wr.rdma.remote_addr = peer_.addr + 2 * NSLOT * max_bytes_ + (slot * NDEV + d) * 8;
        wr[0].wr.rdma.rkey = wr[1].wr.rdma.rkey = peer_.rkey[d];
        wr[0].next = &wr[1];
        wr[1].send_flags = IBV_SEND_INLINE | (posted % 32 == 0 ? IBV_SEND_SIGNALED : 0);
        if (ibv_post_send(qp_[d], wr, &bad)) throw std::runtime_error("ibv_post_send");
      }
      if (++posted % 32 == 0) {
        for (int d = 0; d < NDEV; ++d) ibv_poll_cq(cq_[d], 16, wc);
      }
      ++seq;
    }
  }

  int64_t max_bytes_;
  size_t region_bytes_;
  void* host_ = nullptr;
  void* dev_ = nullptr;
  uint64_t* state_ = nullptr;
  int gid_index_[NDEV]{};
  uint32_t mtu_[NDEV]{};
  ibv_context* ctx_[NDEV]{};
  ibv_pd* pd_[NDEV]{};
  ibv_mr* mr_[NDEV]{};
  ibv_cq* cq_[NDEV]{};
  ibv_qp* qp_[NDEV]{};
  ibv_gid gid_[NDEV]{};
  Info peer_{};
  std::atomic<bool> running_{false};
  std::thread proxy_;
};

// ---- TP=4 Group4 (Ring and Mesh) ----

class Group4 {
 public:
  // mode: 0 = mesh (2 devices, 6 QPs, 6 flags/slot), 1 = ring (4 devices [left0, left1, right0, right1], 4 QPs, 12 flags/slot)
  // rank_order: 4 region indices [0..3] giving which local buffer holds logical rank 0, 1, 2, 3
  // ring_pos: this rank's position [0..3] along the physical ring cycle (unused in mesh mode)
  Group4(int64_t mode, std::vector<std::string> devices, std::vector<int64_t> gid_index, std::vector<int64_t> rank_order,
         int64_t ring_pos, int64_t max_bytes)
      : mode_(static_cast<int>(mode)),
        ndev_(mode == 1 ? 4 : 2),
        nqp_(mode == 1 ? 4 : 6),
        nflags_(mode == 1 ? 12 : 6),
        ring_pos_(static_cast<int>(ring_pos)),
        max_bytes_((max_bytes + 63) & ~63LL) {
    TORCH_CHECK(mode_ == 0 || mode_ == 1, "mode must be 0 (mesh) or 1 (ring)");
    TORCH_CHECK((int)devices.size() == ndev_ && (int)gid_index.size() == ndev_, "device count mismatch");
    TORCH_CHECK(rank_order.size() == 4, "rank_order must have 4 entries");
    for (int i = 0; i < 4; ++i) rank_order_[i] = static_cast<int>(rank_order[i]);

    region_bytes_ = 4 * NSLOT * max_bytes_ + NSLOT * nflags_ * 8 + 3 * NSLOT * 8;
    CUDA_CHECK(cudaHostAlloc(&host_, region_bytes_, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(host_, 0, region_bytes_);
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_, host_, 0));
    CUDA_CHECK(cudaMalloc(&state_, 3 * 8));  // sequence, arrivals, go
    CUDA_CHECK(cudaMemset(state_, 0, 3 * 8));

    int n = 0;
    ibv_device** list = ibv_get_device_list(&n);
    for (int d = 0; d < ndev_; ++d) {
      gid_index_[d] = static_cast<int>(gid_index[d]);
      ibv_device* found = nullptr;
      for (int i = 0; i < n; ++i)
        if (devices[d] == ibv_get_device_name(list[i])) found = list[i];
      CHECK(found, "no RDMA device " + devices[d]);
      ctx_[d] = ibv_open_device(found);
      CHECK(ctx_[d], "ibv_open_device");
      pd_[d] = ibv_alloc_pd(ctx_[d]);
      CHECK(pd_[d], "ibv_alloc_pd");
      mr_[d] = ibv_reg_mr(pd_[d], host_, region_bytes_, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
      CHECK(mr_[d], "ibv_reg_mr");
      cq_[d] = ibv_create_cq(ctx_[d], 4096, nullptr, nullptr, 0);
      CHECK(cq_[d], "ibv_create_cq");
      CHECK(!ibv_query_gid(ctx_[d], 1, gid_index_[d], &gid_[d]), "ibv_query_gid");
      mtu_[d] = query_active_mtu(ctx_[d]);
    }
    for (int q = 0; q < nqp_; ++q) {
      int d = mode_ == 1 ? q : (q % NDEV);
      ibv_qp_init_attr init{};
      init.send_cq = init.recv_cq = cq_[d];
      init.qp_type = IBV_QPT_RC;
      init.cap.max_send_wr = 4096;
      init.cap.max_recv_wr = 1;
      init.cap.max_send_sge = init.cap.max_recv_sge = 1;
      init.cap.max_inline_data = 64;
      qp_[q] = ibv_create_qp(pd_[d], &init);
      CHECK(qp_[q], "ibv_create_qp");
      ibv_qp_attr a{};
      a.qp_state = IBV_QPS_INIT;
      a.port_num = 1;
      a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
      CHECK(!ibv_modify_qp(qp_[q], &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS), "QP to INIT");
    }
    ibv_free_device_list(list);
  }

  ~Group4() {
    running_ = false;
    if (proxy_.joinable()) proxy_.join();
    for (int q = 0; q < nqp_; ++q)
      if (qp_[q]) ibv_destroy_qp(qp_[q]);
    for (int d = 0; d < ndev_; ++d) {
      if (cq_[d]) ibv_destroy_cq(cq_[d]);
      if (mr_[d]) ibv_dereg_mr(mr_[d]);
      if (pd_[d]) ibv_dealloc_pd(pd_[d]);
      if (ctx_[d]) ibv_close_device(ctx_[d]);
    }
    if (state_) cudaFree(state_);
    if (host_) cudaFreeHost(host_);
  }

  py::bytes info() const {
    Group4Info i{};
    i.addr = reinterpret_cast<uint64_t>(host_);
    for (int d = 0; d < ndev_; ++d) {
      i.rkey[d] = mr_[d]->rkey;
      std::memcpy(i.gid[d], gid_[d].raw, 16);
      i.mtu[d] = mtu_[d];
    }
    for (int q = 0; q < nqp_; ++q) i.qpn[q] = qp_[q]->qp_num;
    return py::bytes(reinterpret_cast<const char*>(&i), sizeof(i));
  }

  void connect_ring(py::bytes left_bytes, py::bytes right_bytes) {
    TORCH_CHECK(mode_ == 1, "connect_ring requires ring mode");
    std::string ls = left_bytes, rs = right_bytes;
    TORCH_CHECK(ls.size() == sizeof(Group4Info) && rs.size() == sizeof(Group4Info), "Group4Info size");
    std::memcpy(&peers_[0], ls.data(), sizeof(Group4Info));  // left peer
    std::memcpy(&peers_[1], rs.data(), sizeof(Group4Info));  // right peer
    // Local left QPs [0, 1] connect to left peer's right QPs [2, 3].
    for (int h = 0; h < NDEV; ++h) {
      connect_qp(h, h, peers_[0].qpn[2 + h], peers_[0].gid[2 + h], min_mtu(mtu_[h], peers_[0].mtu[2 + h]));
    }
    // Local right QPs [2, 3] connect to right peer's left QPs [0, 1].
    for (int h = 0; h < NDEV; ++h) {
      connect_qp(2 + h, 2 + h, peers_[1].qpn[h], peers_[1].gid[h], min_mtu(mtu_[2 + h], peers_[1].mtu[h]));
    }
    running_ = true;
    proxy_ = std::thread([this] { proxy_ring(); });
  }

  void connect_mesh(std::vector<py::bytes> peer_bytes, std::vector<int64_t> peer_qp_slots,
                    std::vector<int64_t> peer_recv_regions) {
    TORCH_CHECK(mode_ == 0, "connect_mesh requires mesh mode");
    TORCH_CHECK(peer_bytes.size() == 3 && peer_qp_slots.size() == 3 && peer_recv_regions.size() == 3, "3 mesh peers");
    for (int p = 0; p < 3; ++p) {
      std::string s = peer_bytes[p];
      TORCH_CHECK(s.size() == sizeof(Group4Info), "Group4Info size");
      std::memcpy(&peers_[p], s.data(), sizeof(Group4Info));
      mesh_recv_region_[p] = static_cast<int>(peer_recv_regions[p]);
      int rslot = static_cast<int>(peer_qp_slots[p]);
      for (int h = 0; h < NDEV; ++h) {
        connect_qp(p * NDEV + h, h, peers_[p].qpn[rslot * NDEV + h], peers_[p].gid[h], min_mtu(mtu_[h], peers_[p].mtu[h]));
      }
    }
    running_ = true;
    proxy_ = std::thread([this] { proxy_mesh(); });
  }

  int64_t max_bytes() const { return max_bytes_; }
  int64_t mode() const { return mode_; }

  void all_reduce(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "contiguous CUDA tensor");
    auto dt = x.scalar_type();
    TORCH_CHECK(dt == torch::kBFloat16 || dt == torch::kFloat32, "BF16 or FP32 tensor");
    const size_t bytes = x.numel() * x.element_size();
    TORCH_CHECK(bytes > 0 && (int64_t)bytes <= max_bytes_, "size");
    auto stream = at::cuda::getCurrentCUDAStream();
    uint8_t* base = static_cast<uint8_t*>(dev_);
    // Large BF16 tensors on a direct-cabled ring: bidirectional RS+AG halves wire traffic (1.5x M vs 3.0x M).
    if (mode_ == 1 && dt == torch::kBFloat16 && bytes >= RING_BW_MIN_BYTES && (bytes % 256) == 0 &&
        (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0) {
      const size_t chunk_vec = bytes / (8 * 16);
      const int threads = 256;
      const int blocks = (int)std::min<size_t>(BLOCKS, (chunk_vec + threads - 1) / threads);
      uint4* xv = reinterpret_cast<uint4*>(x.data_ptr());
      ring_rs_start_kernel<<<blocks, threads, 0, stream>>>(
          xv, reinterpret_cast<uint4*>(base), max_bytes_ >> 4, chunk_vec, ring_pos_,
          state_, reinterpret_cast<unsigned*>(state_ + 1), doorbell(base), sizes(base), ops(base));
      for (int step = 1; step <= 3; ++step) {
        const int idx_a = (ring_pos_ - step + 4) & 3;
        const int idx_b = (ring_pos_ + step) & 3;
        const bool last = (step == 3);
        ring_rs_step_kernel<<<blocks, threads, 0, stream>>>(
            xv, base, max_bytes_, chunk_vec, nflags_, idx_a, idx_b, last ? 2ull : 1ull, last,
            state_, reinterpret_cast<unsigned*>(state_ + 1), flags(base), state_ + 2,
            doorbell(base), sizes(base), ops(base));
      }
      ring_ag_finish_kernel<<<blocks, threads, 0, stream>>>(
          xv, base, max_bytes_, chunk_vec, nflags_, ring_pos_, state_, flags(base), state_ + 2);
      return;
    }
    const int threads = 256;
    const size_t work = std::max<size_t>(1, (bytes + 15) >> 4);
    const int blocks = (int)std::min<size_t>(BLOCKS, (work + threads - 1) / threads);
    const int wait_n = mode_ == 1 ? 8 : 6;
    send_bytes_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(x.data_ptr()), base, max_bytes_, bytes, 0,
                                                      state_, reinterpret_cast<unsigned*>(state_ + 1),
                                                      doorbell(base), sizes(base), ops(base));
    if (dt == torch::kBFloat16) {
      recv_add_bf16_4_kernel<<<blocks, threads, 0, stream>>>(
          static_cast<uint8_t*>(x.data_ptr()), base, max_bytes_, bytes, wait_n, nflags_,
          rank_order_[0], rank_order_[1], rank_order_[2], rank_order_[3],
          state_, flags(base), state_ + 2);
    } else {
      recv_add_fp32_4_kernel<<<blocks, threads, 0, stream>>>(
          static_cast<float*>(x.data_ptr()), base, max_bytes_, x.numel(), wait_n, nflags_,
          rank_order_[0], rank_order_[1], rank_order_[2], rank_order_[3],
          state_, flags(base), state_ + 2);
    }
  }

  void all_gather(torch::Tensor out, torch::Tensor x, int64_t row_bytes = 0) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && out.is_cuda() && out.is_contiguous(), "contiguous CUDA tensors");
    const size_t bytes = x.numel() * x.element_size();
    TORCH_CHECK(bytes > 0 && (int64_t)bytes <= max_bytes_, "size");
    TORCH_CHECK((size_t)(out.numel() * out.element_size()) == 4 * bytes, "out must be 4x input bytes");
    const size_t rbytes = row_bytes > 0 ? static_cast<size_t>(row_bytes) : bytes;
    TORCH_CHECK(rbytes <= bytes && (bytes % rbytes) == 0, "row_bytes must divide input bytes");
    const int threads = 256;
    const size_t work = std::max<size_t>(1, (bytes + 15) >> 4);
    const int blocks = (int)std::min<size_t>(BLOCKS, (work + threads - 1) / threads);
    const int wait_n = mode_ == 1 ? 8 : 6;
    auto stream = at::cuda::getCurrentCUDAStream();
    uint8_t* base = static_cast<uint8_t*>(dev_);
    send_bytes_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(x.data_ptr()), base, max_bytes_, bytes, 0,
                                                      state_, reinterpret_cast<unsigned*>(state_ + 1),
                                                      doorbell(base), sizes(base), ops(base));
    recv_gather_4_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<uint8_t*>(out.data_ptr()), static_cast<const uint8_t*>(x.data_ptr()), base, max_bytes_, bytes, rbytes,
        wait_n, nflags_, rank_order_[0], rank_order_[1], rank_order_[2], rank_order_[3],
        state_, flags(base), state_ + 2);
  }

 private:
  void connect_qp(int q, int d, uint32_t dest_qpn, const uint8_t dest_gid[16], ibv_mtu path_mtu) {
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = path_mtu;
    a.dest_qp_num = dest_qpn;
    a.max_dest_rd_atomic = 1;
    a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1;
    std::memcpy(a.ah_attr.grh.dgid.raw, dest_gid, 16);
    a.ah_attr.grh.sgid_index = gid_index_[d];
    a.ah_attr.grh.hop_limit = 64;
    a.ah_attr.port_num = 1;
    CHECK(!ibv_modify_qp(qp_[q], &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                           IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER), "QP to RTR");
    a = {};
    a.qp_state = IBV_QPS_RTS;
    a.timeout = 14;
    a.retry_cnt = 7;
    a.rnr_retry = 7;
    a.max_rd_atomic = 1;
    CHECK(!ibv_modify_qp(qp_[q], &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                           IBV_QP_MAX_QP_RD_ATOMIC), "QP to RTS");
  }

  uint64_t* flags(uint8_t* base) const { return reinterpret_cast<uint64_t*>(base + 4 * NSLOT * max_bytes_); }
  uint64_t* doorbell(uint8_t* base) const { return flags(base) + NSLOT * nflags_; }
  uint64_t* sizes(uint8_t* base) const { return doorbell(base) + NSLOT; }
  uint64_t* ops(uint8_t* base) const { return sizes(base) + NSLOT; }

  void post_write_flag(int q, int d, uint64_t laddr, uint32_t len, uint64_t raddr, uint64_t rflag_addr, uint32_t rkey,
                       uint64_t seq, bool signaled) {
    ibv_sge data{laddr, len, mr_[d]->lkey};
    uint64_t value = seq;
    ibv_sge flag{reinterpret_cast<uint64_t>(&value), 8, 0};
    ibv_send_wr wr[2]{}, *bad = nullptr;
    wr[0].opcode = wr[1].opcode = IBV_WR_RDMA_WRITE;
    wr[0].sg_list = &data;
    wr[1].sg_list = &flag;
    wr[0].num_sge = wr[1].num_sge = 1;
    wr[0].wr.rdma.remote_addr = raddr;
    wr[1].wr.rdma.remote_addr = rflag_addr;
    wr[0].wr.rdma.rkey = wr[1].wr.rdma.rkey = rkey;
    wr[0].next = &wr[1];
    wr[1].send_flags = IBV_SEND_INLINE | (signaled ? IBV_SEND_SIGNALED : 0);
    if (ibv_post_send(qp_[q], wr, &bad)) throw std::runtime_error("ibv_post_send");
  }

  void post_write_flag_pair(int q, int d, uint64_t laddr0, uint32_t len0, uint64_t raddr0, uint64_t rflag0,
                            uint64_t laddr1, uint32_t len1, uint64_t raddr1, uint64_t rflag1, uint32_t rkey,
                            uint64_t seq, bool signaled) {
    uint64_t value = seq;
    ibv_sge sge[4] = {
        {laddr0, len0, mr_[d]->lkey},
        {reinterpret_cast<uint64_t>(&value), 8, 0},
        {laddr1, len1, mr_[d]->lkey},
        {reinterpret_cast<uint64_t>(&value), 8, 0},
    };
    ibv_send_wr wr[4]{}, *bad = nullptr;
    const uint64_t raddrs[4] = {raddr0, rflag0, raddr1, rflag1};
    for (int i = 0; i < 4; ++i) {
      wr[i].opcode = IBV_WR_RDMA_WRITE;
      wr[i].sg_list = &sge[i];
      wr[i].num_sge = 1;
      wr[i].wr.rdma.remote_addr = raddrs[i];
      wr[i].wr.rdma.rkey = rkey;
      if (i < 3) wr[i].next = &wr[i + 1];
    }
    wr[1].send_flags = IBV_SEND_INLINE;
    wr[3].send_flags = IBV_SEND_INLINE | (signaled ? IBV_SEND_SIGNALED : 0);
    if (ibv_post_send(qp_[q], wr, &bad)) throw std::runtime_error("ibv_post_send");
  }

  void reap_cqs() {
    ibv_wc wc[16];
    for (int d = 0; d < ndev_; ++d) ibv_poll_cq(cq_[d], 16, wc);
  }

  void proxy_ring() {
    uint8_t* base = static_cast<uint8_t*>(host_);
    volatile uint64_t* flg = flags(base);
    volatile uint64_t* bell = doorbell(base);
    volatile uint64_t* szp = sizes(base);
    volatile uint64_t* opp = ops(base);
    const size_t stride = NSLOT * max_bytes_;
    const uint64_t flags_off = 4 * stride;
    uint64_t seq = 1, posted = 0;
    bool sent_hop1 = false, pipe_op0 = false;
    bool fwd2_l2r[NDEV]{}, fwd2_r2l[NDEV]{}, fwd3_l2r[NDEV]{}, fwd3_r2l[NDEV]{};
    uint64_t cur_op = 0, xfer = 0, half = 0, qtr = 0;

    while (running_.load(std::memory_order_relaxed)) {
      const int slot = seq % NSLOT;
      const bool sig = (posted % 32 == 0);

      if (!sent_hop1) {
        if (bell[slot] != seq) {
          continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        cur_op = opp[slot];
        const uint64_t raw = szp[slot];
        const uint64_t src_base = reinterpret_cast<uint64_t>(base + slot * max_bytes_);
        if (cur_op == 0) {
          // 2-hop broadcast: send whole tensor to both left and right.
          xfer = std::max<uint64_t>(64, (raw + 63) & ~63ULL);
          half = xfer >> 1;
          qtr = xfer >> 2;
          pipe_op0 = (xfer >= RING_PIPE_MIN_BYTES);
          if (pipe_op0) {
            // Send the forwarded half first across both PCIe halves (flags 8..11) and chain the remaining half
            // (flags 0..3) in the same doorbell so neighbors start Hop 2 while Hop 1's second half is still in flight.
            for (int h = 0; h < NDEV; ++h) {
              post_write_flag_pair(
                  h, h,
                  src_base + half + h * qtr, (uint32_t)qtr,
                  peers_[0].addr + 2 * stride + slot * max_bytes_ + half + h * qtr,
                  peers_[0].addr + flags_off + (slot * 12 + 10 + h) * 8,
                  src_base + h * qtr, (uint32_t)qtr,
                  peers_[0].addr + 2 * stride + slot * max_bytes_ + h * qtr,
                  peers_[0].addr + flags_off + (slot * 12 + 2 + h) * 8,
                  peers_[0].rkey[2 + h], seq, sig);
            }
            for (int h = 0; h < NDEV; ++h) {
              post_write_flag_pair(
                  2 + h, 2 + h,
                  src_base + h * qtr, (uint32_t)qtr,
                  peers_[1].addr + 1 * stride + slot * max_bytes_ + h * qtr,
                  peers_[1].addr + flags_off + (slot * 12 + 8 + h) * 8,
                  src_base + half + h * qtr, (uint32_t)qtr,
                  peers_[1].addr + 1 * stride + slot * max_bytes_ + half + h * qtr,
                  peers_[1].addr + flags_off + (slot * 12 + h) * 8,
                  peers_[1].rkey[h], seq, sig);
            }
            sent_hop1 = true;
            fwd3_l2r[0] = fwd3_l2r[1] = fwd3_r2l[0] = fwd3_r2l[1] = true;
          } else {
            for (int h = 0; h < NDEV; ++h) {
              post_write_flag(h, h, src_base + h * half, (uint32_t)half,
                              peers_[0].addr + 2 * stride + slot * max_bytes_ + h * half,
                              peers_[0].addr + flags_off + (slot * 12 + 2 + h) * 8, peers_[0].rkey[2 + h], seq, sig);
            }
            for (int h = 0; h < NDEV; ++h) {
              post_write_flag(2 + h, 2 + h, src_base + h * half, (uint32_t)half,
                              peers_[1].addr + 1 * stride + slot * max_bytes_ + h * half,
                              peers_[1].addr + flags_off + (slot * 12 + h) * 8, peers_[1].rkey[h], seq, sig);
            }
            sent_hop1 = true;
            fwd2_l2r[1] = fwd2_r2l[1] = fwd3_l2r[0] = fwd3_l2r[1] = fwd3_r2l[0] = fwd3_r2l[1] = true;
          }
        } else {
          // cur_op == 1 (1-hop RS step) or cur_op == 2 (3-hop cut-through AG):
          // SEND[0..C) goes clockwise to R.RECV_LEFT[0..C); SEND[C..2C) goes ccw to L.RECV_RIGHT[0..C).
          xfer = raw;
          half = xfer >> 1;  // C (chunk bytes, multiple of 32)
          qtr = half >> 1;   // C / 2 per PCIe half
          for (int h = 0; h < NDEV; ++h) {
            post_write_flag(2 + h, 2 + h, src_base + h * qtr, (uint32_t)qtr,
                            peers_[1].addr + 1 * stride + slot * max_bytes_ + h * qtr,
                            peers_[1].addr + flags_off + (slot * 12 + h) * 8, peers_[1].rkey[h], seq, sig);
          }
          for (int h = 0; h < NDEV; ++h) {
            post_write_flag(h, h, src_base + half + h * qtr, (uint32_t)qtr,
                            peers_[0].addr + 2 * stride + slot * max_bytes_ + h * qtr,
                            peers_[0].addr + flags_off + (slot * 12 + 2 + h) * 8, peers_[0].rkey[2 + h], seq, sig);
          }
          sent_hop1 = true;
          if (cur_op == 1) {
            fwd2_l2r[0] = fwd2_l2r[1] = fwd2_r2l[0] = fwd2_r2l[1] = true;
            fwd3_l2r[0] = fwd3_l2r[1] = fwd3_r2l[0] = fwd3_r2l[1] = true;
          }
        }
      }

      if (cur_op == 0) {
        if (pipe_op0) {
          for (int h = 0; h < NDEV; ++h) {
            if (!fwd2_l2r[h] && flg[slot * 12 + 8 + h] == seq) {
              std::atomic_thread_fence(std::memory_order_acquire);
              const uint64_t src_base = reinterpret_cast<uint64_t>(base + 1 * stride + slot * max_bytes_);
              post_write_flag(2 + h, 2 + h, src_base + h * qtr, (uint32_t)qtr,
                              peers_[1].addr + 3 * stride + slot * max_bytes_ + h * qtr,
                              peers_[1].addr + flags_off + (slot * 12 + 4 + h) * 8, peers_[1].rkey[h], seq, sig);
              fwd2_l2r[h] = true;
            }
            if (!fwd2_r2l[h] && flg[slot * 12 + 10 + h] == seq) {
              std::atomic_thread_fence(std::memory_order_acquire);
              const uint64_t src_base = reinterpret_cast<uint64_t>(base + 2 * stride + slot * max_bytes_ + half);
              post_write_flag(h, h, src_base + h * qtr, (uint32_t)qtr,
                              peers_[0].addr + 3 * stride + slot * max_bytes_ + half + h * qtr,
                              peers_[0].addr + flags_off + (slot * 12 + 6 + h) * 8, peers_[0].rkey[2 + h], seq, sig);
              fwd2_r2l[h] = true;
            }
          }
        } else {
          if (!fwd2_l2r[0] && flg[slot * 12 + 0] == seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t src_base = reinterpret_cast<uint64_t>(base + 1 * stride + slot * max_bytes_);
            for (int h = 0; h < NDEV; ++h) {
              post_write_flag(2 + h, 2 + h, src_base + h * qtr, (uint32_t)qtr,
                              peers_[1].addr + 3 * stride + slot * max_bytes_ + h * qtr,
                              peers_[1].addr + flags_off + (slot * 12 + 4 + h) * 8, peers_[1].rkey[h], seq, sig);
            }
            fwd2_l2r[0] = true;
          }
          if (!fwd2_r2l[0] && flg[slot * 12 + 3] == seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t src_base = reinterpret_cast<uint64_t>(base + 2 * stride + slot * max_bytes_ + half);
            for (int h = 0; h < NDEV; ++h) {
              post_write_flag(h, h, src_base + h * qtr, (uint32_t)qtr,
                              peers_[0].addr + 3 * stride + slot * max_bytes_ + half + h * qtr,
                              peers_[0].addr + flags_off + (slot * 12 + 6 + h) * 8, peers_[0].rkey[2 + h], seq, sig);
            }
            fwd2_r2l[0] = true;
          }
        }
      } else if (cur_op == 2) {
        // 3-hop cut-through AG: forward each PCIe half independently as soon as its flag lands.
        for (int h = 0; h < NDEV; ++h) {
          if (!fwd2_l2r[h] && flg[slot * 12 + h] == seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t src_base = reinterpret_cast<uint64_t>(base + 1 * stride + slot * max_bytes_);
            post_write_flag(2 + h, 2 + h, src_base + h * qtr, (uint32_t)qtr,
                            peers_[1].addr + 3 * stride + slot * max_bytes_ + h * qtr,
                            peers_[1].addr + flags_off + (slot * 12 + 4 + h) * 8, peers_[1].rkey[h], seq, sig);
            fwd2_l2r[h] = true;
          }
          if (!fwd2_r2l[h] && flg[slot * 12 + 2 + h] == seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t src_base = reinterpret_cast<uint64_t>(base + 2 * stride + slot * max_bytes_);
            post_write_flag(h, h, src_base + h * qtr, (uint32_t)qtr,
                            peers_[0].addr + 3 * stride + slot * max_bytes_ + half + h * qtr,
                            peers_[0].addr + flags_off + (slot * 12 + 6 + h) * 8, peers_[0].rkey[2 + h], seq, sig);
            fwd2_r2l[h] = true;
          }
          if (!fwd3_l2r[h] && flg[slot * 12 + 4 + h] == seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t src_base = reinterpret_cast<uint64_t>(base + 3 * stride + slot * max_bytes_);
            post_write_flag(2 + h, 2 + h, src_base + h * qtr, (uint32_t)qtr,
                            peers_[1].addr + 1 * stride + slot * max_bytes_ + half + h * qtr,
                            peers_[1].addr + flags_off + (slot * 12 + 8 + h) * 8, peers_[1].rkey[h], seq, sig);
            fwd3_l2r[h] = true;
          }
          if (!fwd3_r2l[h] && flg[slot * 12 + 6 + h] == seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t src_base = reinterpret_cast<uint64_t>(base + 3 * stride + slot * max_bytes_ + half);
            post_write_flag(h, h, src_base + h * qtr, (uint32_t)qtr,
                            peers_[0].addr + 2 * stride + slot * max_bytes_ + half + h * qtr,
                            peers_[0].addr + flags_off + (slot * 12 + 10 + h) * 8, peers_[0].rkey[2 + h], seq, sig);
            fwd3_r2l[h] = true;
          }
        }
      }

      if (fwd2_l2r[0] && fwd2_l2r[1] && fwd2_r2l[0] && fwd2_r2l[1] &&
          fwd3_l2r[0] && fwd3_l2r[1] && fwd3_r2l[0] && fwd3_r2l[1]) {
        sent_hop1 = false;
        fwd2_l2r[0] = fwd2_l2r[1] = fwd2_r2l[0] = fwd2_r2l[1] = false;
        fwd3_l2r[0] = fwd3_l2r[1] = fwd3_r2l[0] = fwd3_r2l[1] = false;
        if (++posted % 32 == 0) reap_cqs();
        ++seq;
      }
    }
  }

  void proxy_mesh() {
    uint8_t* base = static_cast<uint8_t*>(host_);
    volatile uint64_t* bell = doorbell(base);
    volatile uint64_t* szp = sizes(base);
    const size_t stride = NSLOT * max_bytes_;
    const uint64_t flags_off = 4 * stride;
    uint64_t seq = 1, posted = 0;

    while (running_.load(std::memory_order_relaxed)) {
      const int slot = seq % NSLOT;
      if (bell[slot] != seq) {
        continue;
      }
      std::atomic_thread_fence(std::memory_order_acquire);
      const uint64_t raw = szp[slot];
      const uint64_t xfer = std::max<uint64_t>(64, (raw + 63) & ~63ULL);
      const uint64_t half = xfer >> 1;
      const uint64_t src_base = reinterpret_cast<uint64_t>(base + slot * max_bytes_);
      const bool sig = (posted % 32 == 0);
      for (int p = 0; p < 3; ++p) {
        const int reg = mesh_recv_region_[p];
        const int fbase = (reg - 1) * NDEV;
        for (int h = 0; h < NDEV; ++h) {
          post_write_flag(p * NDEV + h, h, src_base + h * half, (uint32_t)half,
                          peers_[p].addr + reg * stride + slot * max_bytes_ + h * half,
                          peers_[p].addr + flags_off + (slot * 6 + fbase + h) * 8, peers_[p].rkey[h], seq, sig);
        }
      }
      if (++posted % 32 == 0) reap_cqs();
      ++seq;
    }
  }

  int mode_;
  int ndev_;
  int nqp_;
  int nflags_;
  int ring_pos_;
  int rank_order_[4]{};
  int mesh_recv_region_[3]{};
  int64_t max_bytes_;
  size_t region_bytes_;
  void* host_ = nullptr;
  void* dev_ = nullptr;
  uint64_t* state_ = nullptr;
  int gid_index_[4]{};
  uint32_t mtu_[4]{};
  ibv_context* ctx_[4]{};
  ibv_pd* pd_[4]{};
  ibv_mr* mr_[4]{};
  ibv_cq* cq_[4]{};
  ibv_qp* qp_[6]{};
  ibv_gid gid_[4]{};
  Group4Info peers_[3]{};
  std::atomic<bool> running_{false};
  std::thread proxy_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<LinkProbe>(m, "LinkProbe")
      .def(py::init<std::vector<std::string>, std::vector<int64_t>>())
      .def("info", &LinkProbe::info)
      .def("send_beacon", &LinkProbe::send_beacon)
      .def("poll_beacons", &LinkProbe::poll_beacons);
  py::class_<OneShot>(m, "OneShot")
      .def(py::init<std::vector<std::string>, std::vector<int64_t>, int64_t>())
      .def("info", &OneShot::info)
      .def("connect", &OneShot::connect)
      .def("max_bytes", &OneShot::max_bytes)
      .def("all_reduce", &OneShot::all_reduce);
  py::class_<Group4>(m, "Group4")
      .def(py::init<int64_t, std::vector<std::string>, std::vector<int64_t>, std::vector<int64_t>, int64_t, int64_t>())
      .def("info", &Group4::info)
      .def("connect_ring", &Group4::connect_ring)
      .def("connect_mesh", &Group4::connect_mesh)
      .def("max_bytes", &Group4::max_bytes)
      .def("mode", &Group4::mode)
      .def("all_reduce", &Group4::all_reduce)
      .def("all_gather", &Group4::all_gather, py::arg("out"), py::arg("x"), py::arg("row_bytes") = 0);
}
