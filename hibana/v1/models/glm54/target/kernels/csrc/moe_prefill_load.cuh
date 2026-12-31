/***************************************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#pragma once

// Adapted from CUTLASS sm120_blockscaled_mma_array_tma.hpp. Specialize the
// producer's four TMA copies for the 128x128x256 block used by the grouped
// TP4 projections. Each down strip consumes new weight channels while
// revisiting the same compressed activations. Prefer evicting its weights.
struct Mainloop : StockMainloop {
  using StockMainloop::StockMainloop;

  template <class Inputs, class Maps, class Coord, class Iterator>
  CUTLASS_DEVICE void load(const Params& p, MainloopPipeline pipeline, PipelineState state,
                           const Inputs& inputs, const Maps& maps, const Coord& coord,
                           Iterator iter, int count, int, uint32_t, TensorStorage& shared) {
    if (cute::elect_one_sync()) {
      const auto [m, n, k, l] = coord;
      // Both the weight tile and its swizzled scale tile span 128 channels.
      static_assert(size<1>(TileShapeSFB{}) == 128 && size<1>(TileShape{}) == 128);
      auto a = p.tma_load_a.get_slice(0);
      auto b = p.tma_load_b.get_slice(0);
      auto sa = p.tma_load_sfa.get_slice(0);
      auto sb = p.tma_load_sfb.get_slice(0);
      auto ga = a.partition_S(get<0>(inputs)(_, _, m, _, l));
      auto gb = b.partition_S(get<1>(inputs)(_, _, n, _, l));
      auto gsa = sa.partition_S(get<2>(inputs)(_, _, m, _, l));
      auto gsb = sb.partition_S(get<3>(inputs)(_, _, n, _, l));
      auto da = a.partition_D(make_tensor(make_smem_ptr(shared.smem_A.begin()), SmemLayoutA{}));
      auto db = b.partition_D(make_tensor(make_smem_ptr(shared.smem_B.begin()), SmemLayoutB{}));
      auto dsa = sa.partition_D(make_tensor(make_smem_ptr(shared.smem_SFA.begin()), SmemLayoutSFA{}));
      auto dsb = sb.partition_D(make_tensor(make_smem_ptr(shared.smem_SFB.begin()), SmemLayoutSFB{}));
      // K=512 spans two steps. Retain the compressed activations while
      // streaming a single 128-channel down strip through L2. The up
      // projection and wide down strips retain ordinary cache behavior.
      bool stream_b = count == 2 && size<2>(get<1>(inputs)) == 1;
      auto policy = stream_b ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_NORMAL;
      CUTLASS_PRAGMA_NO_UNROLL
      for (; count > 0; --count, ++iter, ++state) {
        pipeline.producer_acquire(state);
        auto& barrier = *pipeline.producer_get_barrier(state);
        int stage = state.index();
        copy(p.tma_load_a.with(get<0>(maps), barrier), ga(_, _, _, *iter), da(_, _, _, stage));
        copy(p.tma_load_b.with(get<1>(maps), barrier, 0, policy), gb(_, _, _, *iter), db(_, _, _, stage));
        copy(p.tma_load_sfa.with(get<2>(maps), barrier), gsa(_, _, _, *iter), dsa(_, _, _, stage));
        copy(p.tma_load_sfb.with(get<3>(maps), barrier, 0, policy), gsb(_, _, _, *iter), dsb(_, _, _, stage));
      }
    }
    __syncwarp();
  }
};
