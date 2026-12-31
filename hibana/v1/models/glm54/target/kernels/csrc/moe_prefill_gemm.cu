// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 by FlashInfer team.
// The SM120 block-scaled mainloop and grouped GEMM argument layout are
// adapted from FlashInfer 0.6.17, gemm/group_gemm_nvfp4_groupwise_sm120.cuh.
// See moe_LICENSE.txt. This implementation specializes GLM-5.4 TP4 and
// separates the output width from the physical expert weight stride.

#include "moe_prefill_gemm.cuh"
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <stdexcept>
#include <string>

namespace glm54_prefill {
namespace {
using namespace cute;
using Code = cutlass::float_e2m1_t;
using Scale = cutlass::float_ue4m3_t;
using Nvfp4 = cutlass::nv_float4_t<Code>;
using Bf16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Problem = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
using Block = Shape<_128, _128, _256>;
using Cluster = Shape<_1, _1, _1>;
using Arch = cutlass::arch::Sm120;
using Op = cutlass::arch::OpClassBlockScaledTensorOp;
namespace epi = cutlass::epilogue::collective;
namespace coll = cutlass::gemm::collective;
using Epilogue = typename epi::CollectiveBuilder<
    Arch, Op, Block, Cluster, epi::EpilogueTileAuto, float, float, void, Row*, 8,
    Bf16, Row*, 8, epi::EpilogueScheduleAuto>::CollectiveOp;
using StockMainloop = typename coll::CollectiveBuilder<
    Arch, Op, Nvfp4, Row*, 32, Nvfp4, Col*, 32, float, Block, Cluster,
    coll::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    coll::KernelScheduleAuto>::CollectiveOp;
#include "moe_prefill_load.cuh"

using Kernel = cutlass::gemm::kernel::GemmUniversal<Problem, Mainloop, Epilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using Sfc = Mainloop::Sm1xxBlkScaledConfig;
static_assert(Mainloop::TiledMma::SFVecSize == 16);
static_assert(sizeof(Code) == 1 && sizeof(Scale) == 1);

constexpr int kStrips = kHidden / kStrip;
static_assert(kHidden % kStrip == 0 && kStrip % 128 == 0);
struct alignas(128) Problems {
  alignas(16) Problem::UnderlyingProblemShape shape[kExperts];
  alignas(16) const Code* a[kExperts];
  alignas(16) const Code* b[kExperts];
  alignas(16) const Scale* sa[kExperts];
  alignas(16) const Scale* sb[kExperts];
  alignas(16) Bf16* d[kExperts];
  alignas(16) Kernel::InternalStrideA stride_a[kExperts];
  alignas(16) Kernel::InternalStrideB stride_b[kExperts];
  alignas(16) Kernel::InternalStrideD stride_d[kExperts];
  alignas(16) Mainloop::InternalLayoutSFA layout_a[kExperts];
  alignas(16) Mainloop::InternalLayoutSFB layout_b[kExperts];
  // A bank shares shapes, strides and input/output addresses. Only the
  // weight and scale pointers change between complete 128-channel strips.
  alignas(16) const Code* strips[kStrips - 1][kExperts];
  alignas(16) const Scale* scale_strips[kStrips - 1][kExperts];
  alignas(16) float alpha[kExperts];
  Reduction state;
};
constexpr size_t kDescBytes = 1 << 20;
static_assert(sizeof(Problems) <= kDescBytes);

__device__ void set_problem(Problems* p, const Code* x, const Scale* sx, const Code* w,
                            const Scale* sw, Bf16* y, const int* offsets, int n, int k) {
  int e = threadIdx.x;
  int first = offsets[e];
  int m = offsets[e + 1] - first;
  int sf_first = (first + 127 * e) & ~127;
  int full_n = k == kIntermediate ? kHidden : 2 * kIntermediate;
  int sf_n = (n + 127) & ~127;
  p->shape[e] = make_shape(m, n, k);
  p->stride_a[e] = cutlass::make_cute_packed_stride(Kernel::InternalStrideA{}, {m, k, 1});
  p->stride_b[e] = cutlass::make_cute_packed_stride(Kernel::InternalStrideB{}, {n, k, 1});
  p->stride_d[e] = cutlass::make_cute_packed_stride(Kernel::InternalStrideD{}, {m, n, 1});
  // The code pointers use byte arithmetic (two E2M1 values per byte).
  p->a[e] = x + first * (k / 2);
  p->b[e] = w + e * full_n * (k / 2);
  p->sa[e] = sx + sf_first * (k / 16);
  p->sb[e] = sw + e * full_n * (k / 16);
  p->d[e] = y + first * n;
  auto shape = make_shape(m, sf_n, k, 1);
  p->layout_a[e] = Sfc::tile_atom_to_shape_SFA(shape);
  p->layout_b[e] = Sfc::tile_atom_to_shape_SFB(shape);
}

__global__ void describe(Problems* p, const Code* x, const Scale* sx, const Code* w,
                         const Scale* sw, Bf16* y, const int* offsets, int n, int k) {
  set_problem(p, x, sx, w, sw, y, offsets, n, k);
}

__global__ void describe_bank(Problems* p, const Code* x, const Scale* sx, const Code* w,
                              const Scale* sw, const float* alpha, const int* offsets,
                              Reduction state) {
  int e = threadIdx.x;
  int strip = blockIdx.x;
  if (strip == 0) {
    if (e == 0) p->state = state;
    // The source row may start eight bytes into a packed calibration record.
    // Read each expert's FP32 multiplier with ordinary float alignment.
    p->alpha[e] = alpha[e];
    auto* pairs = static_cast<Bf16*>(state.pairs);
    set_problem(p, x, sx, w, sw, pairs, offsets, kStrip, kIntermediate);
  } else {
    int row = e * kHidden + strip * kStrip;
    p->strips[strip - 1][e] = w + row * (kIntermediate / 2);
    p->scale_strips[strip - 1][e] = sw + row * (kIntermediate / 16);
  }
}

void check(cutlass::Status s, const char* stage) {
  if (s != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string("GLM-5.4 prefill CUTLASS ") + stage + ": " +
                             cutlassGetStatusString(s));
}

void launch(Problems* p, const float* alpha, int k, int strip, void* scratch,
            cudaStream_t stream, int device, int sms) {
  auto* weights = strip ? p->strips[strip - 1] : p->b;
  auto* scales = strip ? p->scale_strips[strip - 1] : p->sb;
  cutlass::KernelHardwareInfo hw{};
  hw.device_id = device;
  hw.sm_count = sms;
  Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGrouped, {kExperts, p->shape, nullptr},
      {p->a, p->stride_a, weights, p->stride_b, p->sa, p->layout_a, scales, p->layout_b},
      {{}, nullptr, nullptr, p->d, p->stride_d}, hw};
  // A very popular expert can serve thousands of rows. Visit adjacent
  // output tiles before advancing to another 128-row activation tile.
  // Otherwise each up-projection pass can reread the entire input from DRAM.
  if (k == kHidden) args.scheduler.raster_order = decltype(args.scheduler.raster_order)::AlongN;
  auto& ep = args.epilogue.thread;
  ep.alpha = 0;
  ep.beta = 0;
  // One FP32 multiplier per expert. These arrays may begin eight bytes
  // into a packed TP4 calibration row and require only float alignment.
  ep.alpha_ptr = alpha;
  ep.dAlpha = {_0{}, _0{}, 1};
  if (Gemm::get_workspace_size(args) > kGemmBytes - kDescBytes)
    throw std::runtime_error("Unexpected CUTLASS prefill workspace size");
  Gemm op;
  check(op.can_implement(args), "shape");
  // The workspace initializer and the GEMM must run on the caller's stream.
  check(op.initialize(args, static_cast<uint8_t*>(scratch) + kDescBytes, stream), "initialize");
  check(op.run(stream), "launch");
}
}  // namespace

void gemm(const void* x, const void* scales, const void* w, const void* ws, void* y,
          const float* alpha, const int* offsets, int n, int k, void* scratch,
          cudaStream_t stream, int device, int sms) {
  auto* p = static_cast<Problems*>(scratch);
  describe<<<1, kExperts, 0, stream>>>(p, static_cast<const Code*>(x),
      static_cast<const Scale*>(scales), static_cast<const Code*>(w),
      static_cast<const Scale*>(ws), static_cast<Bf16*>(y), offsets, n, k);
  // A synchronous launch-status check attributes an invalid descriptor launch
  // to this stage. Never synchronize the stream inside graph capture.
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("GLM-5.4 prefill descriptors: ") +
                             cudaGetErrorString(status));
  launch(p, alpha, k, 0, scratch, stream, device, sms);
}

void prepare_bank(const void* x, const void* scales, const void* w, const void* ws,
                  const float* alpha, const int* offsets, Reduction state, void* scratch,
                  cudaStream_t stream) {
  describe_bank<<<kStrips, kExperts, 0, stream>>>(static_cast<Problems*>(scratch),
      static_cast<const Code*>(x), static_cast<const Scale*>(scales),
      static_cast<const Code*>(w), static_cast<const Scale*>(ws), alpha, offsets, state);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("GLM-5.4 prefill bank: ") + cudaGetErrorString(status));
}

const Reduction* bank_reduction(void* scratch) {
  return &static_cast<Problems*>(scratch)->state;
}

void bank_gemm(int strip, void* scratch, cudaStream_t stream, int device, int sms) {
  auto* p = static_cast<Problems*>(scratch);
  launch(p, p->alpha, kIntermediate, strip, scratch, stream, device, sms);
}
}  // namespace glm54_prefill
