// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

// Shared by the CUDA extension and the CPU schedule simulator. No verbs or
// CUDA dependencies here, so the simulator also runs on an ordinary host.
namespace prefill {

constexpr int kSlots = 8;
constexpr int kQueue = 32;
constexpr int kLaneCount = 2;
constexpr int kMaxBytes = 1 << 20;
constexpr int kShift = 24;
constexpr uint64_t kBytesMask = ((1u << kShift) - 1u) & ~63u;
constexpr uint64_t kSum = 4;
constexpr uint64_t kLast = 8;
enum Kind : uint64_t { Forward, Return, Release };

#ifdef __CUDACC__
#define PREFILL_HD __host__ __device__
#else
#define PREFILL_HD
#endif

struct Step {
  Kind kind;
  uint32_t index;
  uint32_t offset;
  uint32_t bytes;
  uint32_t root;
  bool sum;
  bool last;

  // Low bits guard against accidentally matching a different size, last
  // chunk, operator or root. Every chunk has a fresh generation on replay.
  PREFILL_HD uint64_t tag(uint64_t previous) const {
    return ((previous + index + 1) << kShift) | bytes | root | (sum ? kSum : 0) | (last ? kLast : 0);
  }
};

PREFILL_HD inline int slot(uint64_t tag) {
  return (tag >> kShift) % kSlots;
}

PREFILL_HD inline int transfer_bytes(Kind kind, uint64_t tag) {
  const int bytes = tag & kBytesMask;
  if (kind == Forward) return bytes;
  if (kind == Return && (tag & kSum)) return bytes / 2;
  return 0;
}

// Rank relative to root in ascending logical order, wrapping 3 -> 0.
// Reverse traffic carries the result, or just a receipt for broadcasts.
// Each lag is strictly smaller than its upstream neighbor's. Forward i
// can always reach the tip before the root needs its receipt. No slot is
// reused until the previous result in that slot has reached the root.
template <class Fn>
void schedule(int rank, int root, bool sum, int bytes, int tile, Fn emit) {
  constexpr int lag[] = {kSlots, 5, 2, 0};
  const int role = (rank - root + 4) % 4;
  const int count = (bytes + tile - 1) / tile;
  auto step = [&](Kind kind, int i) {
    emit(Step{kind, uint32_t(i), uint32_t(i * tile), uint32_t(std::min(tile, bytes - i * tile)),
              uint32_t(root), sum, i + 1 == count});
  };
  // The tip produces the return on the final forward hop.
  for (int i = 0; i < count; ++i) {
    if (role != 3 && i >= lag[role]) step(Return, i - lag[role]);
    step(Forward, i);
  }
  if (role != 3)
    for (int i = std::max(0, count - lag[role]); i < count; ++i) step(Return, i);
  // The root has every receipt. Tell each downstream rank it may start
  // another operation, including a broadcast from a different root.
  step(Release, count - 1);
}

#undef PREFILL_HD
}  // namespace prefill
