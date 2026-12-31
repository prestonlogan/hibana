// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hibana Authors
// RC connection setup and mapped-memory signaling adapted from Hibana's
// hibana/kernels/csrc/rdma_oneshot.cu at e082556915e040cdd301af64d8b68b3165254f55.
// See the repository LICENSE. This independent prefill channel implements
// ordered FP32 sums with BF16 returns and single-source broadcasts.
//
// Both operations follow a three-hop pipeline around the four physical links.
// The FP32 addition order is exactly (((rank0 + rank1) + rank2) + rank3).
// Each backward payload is also a credit. A final release guards changes of
// root, so even an indefinitely delayed receiver cannot lose its input slot.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "prefill_ring.cuh"

namespace prefill {
namespace {

constexpr int kChannels = 2 * kLaneCount;  // previous/next X two PCIe halves
constexpr uint64_t kTimeoutNs = 180ull * 1000 * 1000 * 1000;

struct alignas(64) Flags {
  uint64_t lane[kLaneCount];
};

struct alignas(64) Command {
  uint64_t posted, consumed, tag;
  Kind kind;
};

// A given slot is always either an RX or a TX for a particular hop. For
// middle hops the GPU consumes RX in place, then lets the NIC forward it.
struct Host {
  alignas(64) uint8_t forward[kSlots][kMaxBytes];
  alignas(64) uint8_t back[kSlots][kMaxBytes / 2];
  Flags ready[kSlots], receipt[kSlots], release;
  Command queue[kQueue];
  alignas(64) uint64_t failed;
};

struct State {
  uint64_t completed, posted;
  unsigned int arrived;
};

__device__ inline uint64_t timer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ inline uint64_t acquire(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ inline void wait(const Host* host, const uint64_t* p, uint64_t want, int shift) {
  const uint64_t start = timer();
  for (;;) {
    const uint64_t seen = acquire(p);
    if (seen == want) return;
    if ((seen >> shift) >= (want >> shift) || acquire(&host->failed) || timer() - start > kTimeoutNs) {
      printf("prefill RDMA failed, saw %llu expected %llu\n",
             (unsigned long long)seen, (unsigned long long)want);
      __trap();
    }
  }
}

__device__ inline void publish(Host* host, State* state, uint64_t tag, Kind kind) {
  const uint64_t ticket = ++state->posted;
  Command& cmd = host->queue[ticket % kQueue];
  if (ticket > kQueue) wait(host, &cmd.consumed, ticket - kQueue, 0);
  cmd.tag = tag;
  cmd.kind = kind;
  asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&cmd.posted), "l"(ticket) : "memory");
}

__device__ inline void complete(Host* host, State* state, uint64_t tag, Kind kind) {
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && atomicAdd(&state->arrived, 1u) == gridDim.x - 1) {
    state->arrived = 0;
    publish(host, state, tag, kind);
  }
}

// One thread polls before a data kernel. A separate stream-ordered kernel
// avoids spinning an entire grid that might not be concurrently resident.
__global__ void receive(Host* host, State* state, Step step, int role) {
  const uint64_t tag = step.tag(state->completed);
  const int s = slot(tag);
  const Flags& flags = step.kind == Forward ? host->ready[s] : host->receipt[s];
  wait(host, &flags.lane[0], tag, kShift);
  if (transfer_bytes(step.kind, tag)) {
    wait(host, &flags.lane[1], tag, kShift);
  } else if (role != 0) {
    // A broadcast receipt has no data. Pass it back immediately.
    publish(host, state, tag, Return);
  }
}

__global__ void release_all(Host* host, State* state, Step step, int role) {
  const uint64_t tag = step.tag(state->completed);
  if (role != 0) wait(host, &host->release.lane[0], tag, kShift);
  if (role != 3) publish(host, state, tag, Release);
  state->completed += step.index + 1;
}

__device__ inline uint2 round_once(float4 x) {
  uint2 result;
  auto* v = reinterpret_cast<__nv_bfloat162*>(&result);
  v[0] = __floats2bfloat162_rn(x.x, x.y);
  v[1] = __floats2bfloat162_rn(x.z, x.w);
  return result;
}

__global__ void forward_tile(Host* host, State* state, const uint8_t* x, uint8_t* y, Step step, int role) {
  const uint64_t tag = step.tag(state->completed);
  const int s = slot(tag);
  auto* staged = reinterpret_cast<uint4*>(host->forward[s]);
  auto* local = reinterpret_cast<const uint4*>(x + step.offset);
  auto* copy = reinterpret_cast<uint4*>(y + (step.sum ? step.offset / 2 : step.offset));
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < step.bytes / 16; i += blockDim.x * gridDim.x) {
    if (role == 0) {
      const uint4 v = local[i];
      staged[i] = v;
      if (!step.sum) copy[i] = v;
    } else if (!step.sum) {
      copy[i] = __ldcv(&staged[i]);
    } else {
      const float4 a = __ldcv(reinterpret_cast<float4*>(staged) + i);
      const float4 b = reinterpret_cast<const float4*>(local)[i];
      const float4 c = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                                   __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
      if (role == 3) {
        const uint2 packed = round_once(c);
        reinterpret_cast<uint2*>(host->back[s])[i] = packed;
        reinterpret_cast<uint2*>(y + step.offset / 2)[i] = packed;
      } else {
        reinterpret_cast<float4*>(staged)[i] = c;
      }
    }
  }
  complete(host, state, tag, role == 3 ? Return : Forward);
}

__global__ void return_tile(Host* host, State* state, uint8_t* y, Step step, int role) {
  const uint64_t tag = step.tag(state->completed);
  const auto* staged = reinterpret_cast<const uint4*>(host->back[slot(tag)]);
  auto* out = reinterpret_cast<uint4*>(y + step.offset / 2);
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < step.bytes / 32; i += blockDim.x * gridDim.x)
    out[i] = __ldcv(&staged[i]);
  if (role != 0) complete(host, state, tag, Return);
}

static void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string("prefill RDMA ") + what + ": " + std::strerror(errno));
}

struct Endpoint {
  uint32_t rkey, qpn;
  ibv_gid gid;
  ibv_mtu mtu;
};

struct Info {
  uint64_t addr;
  int rank;
  Endpoint channel[kChannels];
};

struct Lane {
  ibv_context* context = nullptr;
  ibv_pd* pd = nullptr;
  ibv_mr* mr = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  Endpoint local{}, remote{};
  int gid = 0;
  int pending = 0;
  uint64_t peer_addr = 0;

  void open(ibv_device* device, int index, Host* host) {
    gid = index;
    context = ibv_open_device(device);
    check(context, "ibv_open_device");
    pd = ibv_alloc_pd(context);
    check(pd, "ibv_alloc_pd");
    mr = ibv_reg_mr(pd, host, sizeof(Host), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    check(mr, "ibv_reg_mr");
    cq = ibv_create_cq(context, 1024, nullptr, nullptr, 0);
    check(cq, "ibv_create_cq");
    ibv_port_attr port{};
    check(!ibv_query_port(context, 1, &port), "ibv_query_port");
    check(!ibv_query_gid(context, 1, gid, &local.gid), "ibv_query_gid");

    ibv_qp_init_attr init{};
    init.send_cq = init.recv_cq = cq;
    init.qp_type = IBV_QPT_RC;
    init.cap.max_send_wr = 1024;
    init.cap.max_recv_wr = 1;
    init.cap.max_send_sge = init.cap.max_recv_sge = 1;
    init.cap.max_inline_data = 8;
    qp = ibv_create_qp(pd, &init);
    check(qp, "ibv_create_qp");
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    check(!ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS),
          "QP INIT");
    local.mtu = port.active_mtu;
    local.rkey = mr->rkey;
    local.qpn = qp->qp_num;
  }

  void connect(const Endpoint& endpoint, uint64_t addr) {
    remote = endpoint;
    peer_addr = addr;
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = std::min(local.mtu, remote.mtu);
    attr.dest_qp_num = remote.qpn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.grh.dgid = remote.gid;
    attr.ah_attr.grh.sgid_index = gid;
    attr.ah_attr.grh.hop_limit = 64;
    attr.ah_attr.port_num = 1;
    check(!ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER), "QP RTR");
    attr = {};
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = attr.rnr_retry = 7;
    attr.max_rd_atomic = 1;
    check(!ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                        IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC), "QP RTS");
  }

  // Payload and completion flag are consecutive WRs on the same RC QP.
  // No relaxed ordering, and the inline flag is always signaled locally.
  void post(Host* host, uint64_t data_offset, uint32_t bytes, uint64_t flag_offset, uint64_t tag) {
    if (pending >= 256) throw std::runtime_error("prefill RDMA completion backlog exceeded 256");
    ibv_sge data{reinterpret_cast<uint64_t>(host) + data_offset, bytes, mr->lkey};
    ibv_sge flag{reinterpret_cast<uint64_t>(&tag), 8, 0};
    ibv_send_wr wr[2]{}, *bad = nullptr;
    for (int i = 0; i < 2; ++i) {
      wr[i].opcode = IBV_WR_RDMA_WRITE;
      wr[i].sg_list = i == 0 ? &data : &flag;
      wr[i].num_sge = 1;
      wr[i].wr.rdma.remote_addr = peer_addr + (i == 0 ? data_offset : flag_offset);
      wr[i].wr.rdma.rkey = remote.rkey;
    }
    wr[0].next = &wr[1];
    wr[1].send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
    const int status = ibv_post_send(qp, bytes ? wr : wr + 1, &bad);
    if (status) throw std::runtime_error(std::string("prefill ibv_post_send: ") + std::strerror(status));
    ++pending;
  }

  void poll() {
    if (!pending) return;
    ibv_wc wc[16];
    const int n = ibv_poll_cq(cq, 16, wc);
    check(n >= 0, "ibv_poll_cq");
    for (int i = 0; i < n; ++i) {
      if (wc[i].status != IBV_WC_SUCCESS)
        throw std::runtime_error(std::string("prefill RDMA CQ: ") + ibv_wc_status_str(wc[i].status));
    }
    pending -= n;
  }

  void close() {
    if (qp) ibv_destroy_qp(qp);
    if (cq) ibv_destroy_cq(cq);
    if (mr) ibv_dereg_mr(mr);
    if (pd) ibv_dealloc_pd(pd);
    if (context) ibv_close_device(context);
    *this = {};
  }
};

class Ring {
 public:
  explicit Ring(int rank) : rank_(rank) {
    TORCH_CHECK(0 <= rank && rank < 4, "expected TP4 rank");
  }
  ~Ring() { close(); }

  py::bytes open(std::vector<std::string> devices, std::vector<int64_t> gids) {
    TORCH_CHECK(!host_ && devices.size() == kChannels && gids.size() == kChannels,
                "expected two independent PCIe halves on each of two links");
    C10_CUDA_CHECK(cudaGetDevice(&device_));
    C10_CUDA_CHECK(cudaHostAlloc(&host_, sizeof(Host), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(host_, 0, sizeof(Host));
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&mapped_, host_, 0));
    C10_CUDA_CHECK(cudaMalloc(&state_, sizeof(State)));
    C10_CUDA_CHECK(cudaMemset(state_, 0, sizeof(State)));
    int n = 0;
    std::unique_ptr<ibv_device*, decltype(&ibv_free_device_list)> list(
        ibv_get_device_list(&n), &ibv_free_device_list);
    check(list != nullptr, "ibv_get_device_list");
    Info info{};
    info.addr = reinterpret_cast<uint64_t>(host_);
    info.rank = rank_;
    for (int i = 0; i < kChannels; ++i) {
      ibv_device* dev = nullptr;
      for (int j = 0; j < n; ++j)
        if (devices[i] == ibv_get_device_name(list.get()[j])) dev = list.get()[j];
      TORCH_CHECK(dev && gids[i] >= 0 && gids[i] <= 255, "invalid prefill device or GID");
      lanes_[i].open(dev, gids[i], host_);
      info.channel[i] = lanes_[i].local;
    }
    return py::bytes(reinterpret_cast<const char*>(&info), sizeof(info));
  }

  void connect(py::bytes previous, py::bytes next) {
    TORCH_CHECK(host_ && !proxy_.joinable(), "prefill ring not ready to connect");
    const std::string peers[] = {previous, next};
    for (int side = 0; side < 2; ++side) {
      Info info{};
      TORCH_CHECK(peers[side].size() == sizeof(info), "invalid prefill peer info size");
      std::memcpy(&info, peers[side].data(), sizeof(info));
      TORCH_CHECK(info.rank == (rank_ + (side ? 1 : 3)) % 4, "wrong prefill peer");
      for (int h = 0; h < kLaneCount; ++h) {
        lanes_[side * kLaneCount + h].connect(info.channel[(1 - side) * kLaneCount + h], info.addr);
      }
    }
    stop_ = false;
    proxy_ = std::thread([this] {
      try {
        progress();
      } catch (const std::exception& e) {
        std::fprintf(stderr, "prefill RDMA rank %d: %s\n", rank_, e.what());
        __atomic_store_n(&host_->failed, 1, __ATOMIC_RELEASE);
      }
    });
  }

  void run(torch::Tensor out, torch::Tensor x, int root, bool sum, int tile) {
    TORCH_CHECK(proxy_.joinable() && !stopping_ && !failed(), "prefill ring is unavailable");
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && out.is_cuda() && out.is_contiguous() &&
                x.get_device() == device_ && out.device() == x.device(), "expected local contiguous CUDA tensors");
    TORCH_CHECK(x.sizes() == out.sizes() && x.data_ptr() != out.data_ptr(), "expected a separate output");
    TORCH_CHECK(!(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) &&
                !(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16), "expected 16-byte alignment");
    TORCH_CHECK(0 <= root && root < 4 && (!sum || root == 0), "ordered reductions start on rank 0");
    TORCH_CHECK((sum && x.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kBFloat16) ||
                (!sum && x.scalar_type() == out.scalar_type()), "invalid prefill dtypes");
    const int64_t bytes = x.numel() * x.element_size();
    TORCH_CHECK(bytes > 0 && bytes <= (512 << 20) && bytes % 64 == 0, "invalid prefill payload");
    TORCH_CHECK(tile >= (64 << 10) && tile <= kMaxBytes && tile % 64 == 0, "invalid prefill tile");
    const c10::cuda::CUDAGuard guard(x.device());
    const int role = (rank_ - root + 4) % 4;
    auto stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const auto* input = static_cast<const uint8_t*>(x.data_ptr());
    auto* output = static_cast<uint8_t*>(out.data_ptr());
    schedule(rank_, root, sum, bytes, tile, [&](Step step) {
      if (step.kind == Release) {
        release_all<<<1, 1, 0, stream>>>(mapped_, state_, step, role);
        return;
      }
      if (step.kind == Return || role != 0)
        receive<<<1, 1, 0, stream>>>(mapped_, state_, step, role);
      const int blocks = std::min(48u, (step.bytes + 4095) / 4096);
      if (step.kind == Forward) {
        forward_tile<<<blocks, 256, 0, stream>>>(mapped_, state_, input, output, step, role);
      } else if (sum) {
        return_tile<<<blocks, 256, 0, stream>>>(mapped_, state_, output, step, role);
      }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  // Call after stream synchronization and a process-group barrier. All posted
  // writes must be acknowledged locally before any peer tears down its QPs.
  void drain() {
    TORCH_CHECK(proxy_.joinable(), "prefill ring is disconnected");
    State final{};
    C10_CUDA_CHECK(cudaMemcpy(&final, state_, sizeof(final), cudaMemcpyDeviceToHost));
    final_ticket_ = final.posted;
    stopping_.store(true, std::memory_order_release);
    const auto deadline = Clock::now() + std::chrono::seconds(10);
    while (!drained_) {
      TORCH_CHECK(!failed() && Clock::now() < deadline, "failed draining prefill RDMA");
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  void close() {
    stop_.store(true, std::memory_order_release);
    if (proxy_.joinable()) proxy_.join();
    for (auto& lane : lanes_) lane.close();
    if (state_) cudaFree(state_);
    if (host_) cudaFreeHost(host_);
    state_ = nullptr;
    host_ = mapped_ = nullptr;
  }

 private:
  using Clock = std::chrono::steady_clock;

  bool failed() const { return __atomic_load_n(&host_->failed, __ATOMIC_ACQUIRE) != 0; }

  void send(Kind kind, uint64_t tag) {
    const int s = slot(tag);
    const int link = kind == Return ? 0 : kLaneCount;
    const int bytes = transfer_bytes(kind, tag);
    const int half = bytes / kLaneCount;
    const uint64_t data = kind == Forward ? offsetof(Host, forward) + s * kMaxBytes
                                          : offsetof(Host, back) + s * (kMaxBytes / 2);
    const uint64_t flag = kind == Release ? offsetof(Host, release) :
        ((kind == Forward ? offsetof(Host, ready) : offsetof(Host, receipt)) + s * sizeof(Flags));
    for (int h = 0; h < (bytes ? kLaneCount : 1); ++h)
      lanes_[link + h].post(host_, data + h * half, half, flag + h * sizeof(uint64_t), tag);
  }

  void pin_proxy() {
    int cpu = -2;
    if (const char* env = std::getenv("GLM54_PREFILL_PROXY_CPU")) cpu = std::atoi(env);
    if (cpu == -1) return;
    long ncpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus <= 2) return;
    if (cpu < 0 || cpu >= ncpus) cpu = static_cast<int>(ncpus - 2);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  }

  void progress() {
    pin_proxy();
    auto active = Clock::now();
    uint64_t ticket = 1;
    unsigned idle = 0;
    while (!stop_.load(std::memory_order_acquire)) {
      Command& cmd = host_->queue[ticket % kQueue];
      const uint64_t posted = __atomic_load_n(&cmd.posted, __ATOMIC_ACQUIRE);
      if (posted == ticket) {
        send(cmd.kind, cmd.tag);
        __atomic_store_n(&cmd.consumed, ticket, __ATOMIC_RELEASE);
        ++ticket;
        active = Clock::now();
        idle = 0;
      } else {
        if (posted > ticket) throw std::runtime_error("prefill command overwritten");
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
        if (++idle % 128) continue;
      }
      int pending = 0;
      for (auto& lane : lanes_) {
        lane.poll();
        pending += lane.pending;
      }
      if (stopping_.load(std::memory_order_acquire) && ticket > final_ticket_ && !pending) {
        drained_ = true;
        return;
      }
      if (!pending && Clock::now() - active > std::chrono::milliseconds(40))
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  int rank_, device_ = -1;
  Host* host_ = nullptr;
  Host* mapped_ = nullptr;
  State* state_ = nullptr;
  Lane lanes_[kChannels]{};
  std::thread proxy_;
  std::atomic<bool> stop_{false}, stopping_{false}, drained_{false};
  uint64_t final_ticket_ = 0;
};

}  // namespace
}  // namespace prefill

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace prefill;
  py::class_<Ring>(m, "Ring")
      .def(py::init<int>())
      .def("open", &Ring::open)
      .def("connect", &Ring::connect)
      .def("run", &Ring::run)
      .def("drain", &Ring::drain, py::call_guard<py::gil_scoped_release>())
      .def("close", &Ring::close, py::call_guard<py::gil_scoped_release>());
  m.attr("pinned_bytes") = sizeof(Host);
}
