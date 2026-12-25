// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hibana Authors
// Adapted from Hibana's hibana/kernels/csrc/rdma_oneshot.cu at
// e082556915e040cdd301af64d8b68b3165254f55 and this project's prefill_ring.cu.
// See the repository LICENSE. This optional transport serves one complete
// GLM-5.4 BF16 tile at a time and uses its own endpoints and bounded storage.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "prefill_bf16.cuh"

namespace prefill_bf16 {
namespace {
constexpr uint64_t kTimeoutNs = 180ull * 1000 * 1000 * 1000;

struct alignas(64) Cell { uint64_t value; };

// Within a generation each transport region has a single inbound write.
// GPU phases 1..3 consume it in place before granting a forwarding credit.
// The GPU only reads gathered phases 4..6, concurrently with NIC forwarding.
// Completing epoch e requires a final contribution from every rank, hence a
// sender starting e+2 knows every receiver already finished consuming e.
// Two banks suffice even if a receiver or DMA source is indefinitely delayed.
struct Host {
  alignas(64) uint8_t data[kBanks][kPhases][2][kChunk];
  Cell inbound[kBanks][kPhases][kMaxStripes][kLanes];
  Cell submitted[kBanks][4][kMaxStripes];
  Cell failed;
};

struct State {
  uint64_t completed;
  unsigned arrived;
};

__device__ inline uint64_t timer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ inline uint64_t acquire(const Cell& cell) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(&cell.value) : "memory");
  return v;
}

// Only one thread polls. In particular no CTA relies on a sibling CTA
// also being resident alongside a concurrent expert or projection GEMM.
__global__ void receive(const Host* host, const State* state, Step step) {
  const uint64_t epoch = state->completed + 1;
  const uint64_t tag = stamp(epoch, step.stripes);
  const uint64_t start = timer();
  for (int i = step.stripe; i < step.stripe + step.count(); ++i) {
    for (int lane = 0; lane < kLanes; ++lane) {
      const Cell& flag = host->inbound[bank(epoch)][step.phase][i][lane];
      for (;;) {
        const uint64_t seen = acquire(flag);
        if (seen == tag) break;
        if (generation(seen) >= epoch || acquire(host->failed) || timer() - start > kTimeoutNs) {
          printf("prefill BF16 phase %d stripe %d lane %d got %llu expected %llu\n",
                 step.phase, i, lane, (unsigned long long)seen, (unsigned long long)tag);
          __trap();
        }
      }
    }
  }
}

// Match Hibana's bf16_add_u4. Expansion and addition are FP32 and
// every intermediate is rounded back to BF16 to nearest, ties to even.
__device__ __forceinline__ uint4 add(uint4 incoming, uint4 local) {
  auto* a = reinterpret_cast<__nv_bfloat162*>(&incoming);
  const auto* b = reinterpret_cast<const __nv_bfloat162*>(&local);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 x = __bfloat1622float2(a[j]), y = __bfloat1622float2(b[j]);
    a[j] = __floats2bfloat162_rn(__fadd_rn(x.x, y.x), __fadd_rn(x.y, y.y));
  }
  return incoming;
}

enum Action { Pack, Accumulate, Reduce, Gather };

template <Action action>
__global__ void transfer(Host* host, State* state, uint4* x, int position, Step step) {
  const uint64_t epoch = state->completed + 1;
  const int slot = bank(epoch);
  const int first = step.offset() / 16;
  const int count = step.bytes() / 16;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int part = segment(position, step.phase, d);
      auto* local = x + part * (kChunk / 16) + first;
      auto* staged = reinterpret_cast<uint4*>(host->data[slot][step.phase][d]) + first;
      if constexpr (action == Pack) {
        staged[i] = local[i];
      } else if constexpr (action == Gather) {
        local[i] = __ldcv(staged + i);
      } else {
        const uint4 sum = add(__ldcv(staged + i), local[i]);
        staged[i] = sum;
        if constexpr (action == Reduce) local[i] = sum;
      }
    }
  }
  if constexpr (action != Gather) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(&state->arrived, 1u) == gridDim.x - 1) {
      state->arrived = 0;
      const auto tag = stamp(epoch, step.stripes);
      auto* flag = &host->submitted[slot][step.phase][step.stripe].value;
      asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(flag), "l"(tag) : "memory");
    }
  }
}

__global__ void finish(State* state) {
  if (++state->completed >= ((1ull << kMaxEpochBits) - 1)) __trap();
}

static void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string("prefill BF16 RDMA ") + what + ": " + std::strerror(errno));
}

struct Endpoint {
  uint32_t rkey, qpn;
  ibv_gid gid;
  ibv_mtu mtu;
};

struct Info {
  uint64_t addr;
  int position;
  Endpoint channel[kLanes];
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
  void post(uint64_t src, uint64_t dst, uint32_t bytes, uint64_t flag_offset, uint64_t tag) {
    if (pending >= 256) throw std::runtime_error("prefill BF16 RDMA completion backlog exceeded 256");
    ibv_sge data{src, bytes, mr->lkey};
    ibv_sge flag{reinterpret_cast<uint64_t>(&tag), 8, 0};
    ibv_send_wr wr[2]{}, *bad = nullptr;
    for (int i = 0; i < 2; ++i) {
      wr[i].opcode = IBV_WR_RDMA_WRITE;
      wr[i].sg_list = i == 0 ? &data : &flag;
      wr[i].num_sge = 1;
      wr[i].wr.rdma.remote_addr = peer_addr + (i == 0 ? dst : flag_offset);
      wr[i].wr.rdma.rkey = remote.rkey;
    }
    wr[0].next = &wr[1];
    wr[1].send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
    const int status = ibv_post_send(qp, wr, &bad);
    if (status) throw std::runtime_error(std::string("prefill BF16 ibv_post_send: ") + std::strerror(status));
    ++pending;
  }

  void poll() {
    if (!pending) return;
    ibv_wc wc[16];
    const int n = ibv_poll_cq(cq, 16, wc);
    check(n >= 0, "ibv_poll_cq");
    for (int i = 0; i < n; ++i) {
      if (wc[i].status != IBV_WC_SUCCESS)
        throw std::runtime_error(std::string("prefill BF16 RDMA CQ: ") + ibv_wc_status_str(wc[i].status));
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
  explicit Ring(int position) : position_(position) {
    TORCH_CHECK(0 <= position && position < 4, "expected TP4 cycle position");
  }
  ~Ring() { close(); }

  py::bytes open(std::vector<std::string> devices, std::vector<int64_t> gids) {
    TORCH_CHECK(!host_ && !stop_.load() && devices.size() == kLanes && gids.size() == kLanes,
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
    info.position = position_;
    for (int i = 0; i < kLanes; ++i) {
      ibv_device* dev = nullptr;
      for (int j = 0; j < n; ++j)
        if (devices[i] == ibv_get_device_name(list.get()[j])) dev = list.get()[j];
      TORCH_CHECK(dev && gids[i] >= 0 && gids[i] <= 255, "invalid prefill BF16 device or GID");
      lanes_[i].open(dev, gids[i], host_);
      info.channel[i] = lanes_[i].local;
    }
    return py::bytes(reinterpret_cast<const char*>(&info), sizeof(info));
  }

  void connect(py::bytes previous, py::bytes next) {
    TORCH_CHECK(host_ && !proxy_.joinable() && !stop_.load(), "prefill BF16 ring not ready to connect");
    const std::string peers[] = {previous, next};
    for (int side = 0; side < 2; ++side) {
      Info info{};
      TORCH_CHECK(peers[side].size() == sizeof(info), "invalid prefill BF16 peer info size");
      std::memcpy(&info, peers[side].data(), sizeof(info));
      TORCH_CHECK(info.position == (position_ + (side ? 1 : 3)) % 4, "wrong prefill BF16 peer");
      for (int h = 0; h < 2; ++h) {
        lanes_[side * 2 + h].connect(info.channel[(1 - side) * 2 + h], info.addr);
      }
    }
    proxy_ = std::thread([this] {
      try {
        progress();
      } catch (const std::exception& e) {
        std::fprintf(stderr, "prefill BF16 RDMA position %d: %s\n", position_, e.what());
        __atomic_store_n(&host_->failed.value, 1, __ATOMIC_RELEASE);
      }
    });
  }

  void run(torch::Tensor x, int stripes) {
    TORCH_CHECK(proxy_.joinable() && !stopping_.load() && !failed(), "prefill BF16 channel unavailable");
    TORCH_CHECK(valid(stripes), "unsupported BF16 stripe count");
    TORCH_CHECK(x.is_cuda() && x.get_device() == device_ && x.scalar_type() == torch::kBFloat16 &&
                x.dim() == 2 && x.size(0) == kRows && x.size(1) == kHidden && x.is_contiguous() &&
                !(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16),
                "expected an aligned contiguous local CUDA BF16 tensor [512,6144]");
    const c10::cuda::CUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    auto* data = static_cast<uint4*>(x.data_ptr());
    schedule(stripes, [&](Step s) {
      const int blocks = std::min(48, s.bytes() / 4096);
      if (s.phase != 0) receive<<<1, 1, 0, stream>>>(mapped_, state_, s);
      if (s.phase == 0) {
        transfer<Pack><<<blocks, 256, 0, stream>>>(mapped_, state_, data, position_, s);
      } else if (s.phase < 3) {
        transfer<Accumulate><<<blocks, 256, 0, stream>>>(mapped_, state_, data, position_, s);
      } else if (s.phase == 3) {
        transfer<Reduce><<<blocks, 256, 0, stream>>>(mapped_, state_, data, position_, s);
      } else {
        transfer<Gather><<<blocks, 256, 0, stream>>>(mapped_, state_, data, position_, s);
      }
    });
    finish<<<1, 1, 0, stream>>>(state_);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  // Synchronize streams and rendezvous with the other three workers first.
  // The second collective barrier is required before closing any endpoint.
  void drain() {
    TORCH_CHECK(proxy_.joinable(), "prefill BF16 disconnected");
    State final{};
    C10_CUDA_CHECK(cudaMemcpy(&final, state_, sizeof(final), cudaMemcpyDeviceToHost));
    final_epoch_ = final.completed;
    stopping_.store(true, std::memory_order_release);
    const auto deadline = Clock::now() + std::chrono::seconds(10);
    while (!drained_.load(std::memory_order_acquire)) {
      TORCH_CHECK(!failed() && Clock::now() < deadline, "failed draining prefill BF16");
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

  static uint64_t load(const Cell& cell) {
    return __atomic_load_n(&cell.value, __ATOMIC_ACQUIRE);
  }

  bool failed() const { return load(host_->failed) != 0; }

  int poll() {
    int pending = 0;
    for (auto& lane : lanes_) {
      lane.poll();
      pending += lane.pending;
    }
    return pending;
  }

  void send(int slot, Transfer t, uint64_t tag) {
    const int d = t.direction();
    const auto base = reinterpret_cast<uint64_t>(host_);
    const auto src = reinterpret_cast<uint64_t>(host_->data[slot][t.phase][d]) + t.offset();
    const auto dst = reinterpret_cast<uint64_t>(host_->data[slot][t.phase + 1][d]) + t.offset();
    const auto flag = &host_->inbound[slot][t.phase + 1][t.stripe][t.lane].value;
    lanes_[t.device()].post(src, dst - base, t.bytes(), reinterpret_cast<uint64_t>(flag) - base, tag);
  }

  static bool ready(const Cell& cell, uint64_t tag) {
    const auto seen = load(cell);
    if (seen == tag) return true;
    if (generation(seen) >= generation(tag))
      throw std::runtime_error("prefill BF16 slot overwritten or mismatched stripe count");
    return false;
  }

  void run_epoch(uint64_t tag) {
    const int stripes = int(tag & 15u);
    if (!valid(stripes)) throw std::runtime_error("invalid BF16 stripe count from GPU");
    const int slot = bank(generation(tag));
    const auto deadline = Clock::now() + std::chrono::seconds(180);
    unsigned idle = 0;
    auto progress_check = [&] {
      if ((++idle % 128) == 0) {
        poll();
        if (Clock::now() >= deadline) throw std::runtime_error("prefill BF16 stalled in forwarding");
      }
      return !stop_.load(std::memory_order_acquire);
    };
    // The GPU publishes stripes monotonically in each of four send phases.
    for (int phase = 0; phase < 4; ++phase) {
      for (int stripe = 0; stripe < stripes; ++stripe) {
        while (!ready(host_->submitted[slot][phase][stripe], tag))
          if (!progress_check()) return;
        for (int lane = 0; lane < kLanes; ++lane) send(slot, {phase, stripe, stripes, lane}, tag);
      }
      poll();
    }

    // Cut through both remaining gather hops independently per PCIe half.
    // A delayed half cannot hold up its opposite direction. Flags arrive
    // only after their payload writes on the same RC queue pair.
    int next[2][kLanes]{};
    int remaining = 2 * kLanes * stripes;
    while (remaining) {
      if (!progress_check()) return;
      for (int p = 0; p < 2; ++p) {
        for (int lane = 0; lane < kLanes; ++lane) {
          int& stripe = next[p][lane];
          if (stripe == stripes || !ready(host_->inbound[slot][4 + p][stripe][lane], tag)) continue;
          send(slot, {4 + p, stripe, stripes, lane}, tag);
          ++stripe;
          --remaining;
        }
      }
    }
    poll();
  }

  void progress() {
    uint64_t epoch = 1;
    unsigned idle = 0;
    auto active = Clock::now();
    while (!stop_.load(std::memory_order_acquire)) {
      const auto tag = load(host_->submitted[bank(epoch)][0][0]);
      if (generation(tag) == epoch) {
        run_epoch(tag);
        ++epoch;
        active = Clock::now();
        idle = 0;
        continue;
      }
      if (generation(tag) > epoch) throw std::runtime_error("missed prefill BF16 operation");
      if (++idle % 128) continue;
      const int pending = poll();
      if (stopping_.load(std::memory_order_acquire) && epoch > final_epoch_ && !pending) {
        drained_.store(true, std::memory_order_release);
        return;
      }
      if (!pending && Clock::now() - active > std::chrono::milliseconds(40))
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  int position_, device_ = -1;
  Host* host_ = nullptr;
  Host* mapped_ = nullptr;
  State* state_ = nullptr;
  Lane lanes_[kLanes]{};
  std::thread proxy_;
  std::atomic<bool> stop_{false}, stopping_{false}, drained_{false};
  uint64_t final_epoch_ = 0;
};

}  // namespace
}  // namespace prefill_bf16

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace prefill_bf16;
  py::class_<Ring>(m, "Ring")
      .def(py::init<int>())
      .def("open", &Ring::open)
      .def("connect", &Ring::connect)
      .def("run", &Ring::run)
      .def("drain", &Ring::drain, py::call_guard<py::gil_scoped_release>())
      .def("close", &Ring::close, py::call_guard<py::gil_scoped_release>());
  m.attr("pinned_bytes") = sizeof(Host);
}
