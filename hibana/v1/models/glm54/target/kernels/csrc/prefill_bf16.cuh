// SPDX-License-Identifier: Apache-2.0
// Directional reduce-scatter and gather schedule for one complete MLP tile.
// Both the CUDA extension and the standalone CPU simulator include this file.
#pragma once
#include <cstdint>

namespace prefill_bf16 {
constexpr int kRows = 512, kHidden = 6144;
constexpr int kBanks = 2, kPhases = 7, kLanes = 4, kMaxStripes = 8;
constexpr int kChunk = kRows * kHidden * 2 / 8;
constexpr int kMaxEpochBits = 60;
static_assert(kChunk == 768 * 1024);

#ifdef __CUDACC__
#define BF16_HD __host__ __device__
#else
#define BF16_HD
#endif

BF16_HD inline bool valid(int stripes) {
  return stripes == 1 || stripes == 2 || stripes == 3 || stripes == 4 ||
         stripes == 6 || stripes == 8;
}

// The low bits catch divergent stripe counts without a per-call host exchange.
BF16_HD inline uint64_t stamp(uint64_t epoch, int stripes) {
  return (epoch << 4) | uint64_t(stripes);
}
BF16_HD inline uint64_t generation(uint64_t tag) { return tag >> 4; }
BF16_HD inline int bank(uint64_t epoch) { return int(epoch & 1); }

// Positions follow Hibana's physical cycle. In particular the cycle need
// not run in increasing logical-rank order. A and B are its two half-rings.
BF16_HD inline int segment(int position, int phase, int direction) {
  return 4 * direction + ((position + 8 + (direction ? phase : -phase)) & 3);
}

struct Step {
  int phase, stripe, stripes;
  BF16_HD bool publish() const { return phase <= 3; }
  BF16_HD int count() const { return publish() ? 1 : stripes; }
  BF16_HD int offset() const { return stripe * (kChunk / stripes); }
  BF16_HD int bytes() const { return count() * (kChunk / stripes); }
};

// Source phase p goes directly into the neighbor's phase p + 1 buffer.
// Each of the two links uses both PCIe halves. Lanes 0,1 send A forward.
// Lanes 2,3 send B backward. NICs are ordered [previous0,1, following0,1].
struct Transfer {
  int phase, stripe, stripes, lane;
  int direction() const { return lane / 2; }
  int device() const { return lane ^ 2; }
  int peer(int position) const { return (position + (direction() ? 3 : 1)) & 3; }
  int bytes() const { return kChunk / (2 * stripes); }
  int offset() const { return (stripe * 2 + (lane & 1)) * bytes(); }
};

template <class F>
inline void schedule(int stripes, F issue) {
  // At phase 0 the GPU sends the local chunk. Phases 1..3 incorporate
  // the next rank's contribution, rounding once at each hop. Phases 4..6
  // are already final; the CPU forwards them as each DMA half lands.
  for (int p = 0; p <= 3; ++p)
    for (int i = 0; i < stripes; ++i) issue(Step{p, i, stripes});
  for (int p = 4; p <= 6; ++p) issue(Step{p, 0, stripes});
}

#undef BF16_HD
}  // namespace prefill_bf16
