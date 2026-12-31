"""NVFP4 routed experts for the GLM-5.4 checkpoint on GB10."""

from __future__ import annotations

import os

import torch


class PairedRouted:
    """Run two exact TP4 slices on each of ranks 2 and 3 for a few layers.

    Send the second contribution back to its original rank before the shared
    expert addition. This preserves the rounding and rank reduction order.
    When GLM54_PAIRED_1HOP=1 on a 0-1-2-3-0 ring, pairs 2<->1 and 3<->0 (1-hop
    neighbors) over direct send_recv_1hop for 4x less wire traffic.
    """

    def __init__(self, rank, blocks, *, partner=None):
        self.rank, self.blocks = rank, blocks
        self.r3_mode = partner is not None
        self.one_hop = os.environ.get("GLM54_PAIRED_1HOP", "0") == "1"
        self.partner = (3 - rank) if (partner is None and self.one_hop) else (
            (rank - 2 if rank >= 2 else rank + 2) if partner is None else partner
        )
        if not self.r3_mode and len(blocks) != (2 if rank >= 2 else 0):
            raise ValueError("Unexpected number of expert shards")
        if self.r3_mode and len(blocks) not in (0, 1, 2):
            raise ValueError("Unexpected number of expert shards")

    def __call__(self, x, ids, weights):
        from hibana.v1.models.glm54.target import fabric

        if x.shape[0] == 0:
            return torch.empty_like(x)
        if self.r3_mode:
            # Layer-3 64K rebalance: rank 3 holds slices (3, 0), ranks 1 & 2 hold (1,) & (2,), rank 0 holds ().
            buf = self.blocks[1](x, ids, weights) if len(self.blocks) == 2 else torch.empty_like(x)
            out = torch.empty_like(buf) if len(self.blocks) == 0 else None
            for idx, piece in enumerate(buf.split(512)):
                shared = fabric.share(piece, src=3)
                if out is not None:
                    out[idx * 512 : idx * 512 + len(piece)].copy_(shared)
                del shared
            del buf
            if out is not None:
                return out
            return self.blocks[0](x, ids, weights)
        if self.blocks:
            remote = self.blocks[1](x, ids, weights)
        else:
            remote = torch.empty_like(x)
        pdir = fabric.neighbor_dir(self.partner) if self.one_hop else -1
        if pdir >= 0 and remote.is_cuda:
            out = torch.empty_like(remote) if not self.blocks else remote
            for o_piece, r_piece in zip(out.split(512), remote.split(512)):
                fabric.send_recv_1hop(
                    o_piece,
                    r_piece,
                    send_dir=pdir if self.blocks else -1,
                    recv_dir=-1 if self.blocks else pdir,
                )
            if not self.blocks:
                return out
            del remote
            return self.blocks[0](x, ids, weights)
        # A 512-row payload is 6 MiB and fits the 8 MiB RoCE slot.
        for piece in remote.split(512):
            packet = fabric.all_gather(piece.flatten())
            if not self.blocks:
                result = packet.view(4, *piece.shape)[self.partner]
                if len(remote) <= 512:
                    return result.clone()
                # A view per tile would retain all four senders for the
                # entire group. Reuse each receiving slice after its call.
                piece.copy_(result)
                del result
            del packet
        if not self.blocks:
            return remote
        del remote
        return self.blocks[0](x, ids, weights)


class Routed:
    """Hold a layer's packed experts with the CUTLASS global and block scales.

    The first projection concatenates the up and gate rows per expert. The
    caller owns routing and supplies the normalized weights with the model's
    routed scaling factor included exactly once.
    """

    def __init__(self, w13, s13, w2, s2, g1, g2, a13, a2):
        from flashinfer.fused_moe import cutlass_fused_moe

        self._cutlass = cutlass_fused_moe
        self.w13, self.s13 = w13, s13
        self.w2, self.s2 = w2, s2
        self.g1, self.g2, self.a13, self.a2 = g1, g2, a13, a2
        self._w13 = w13.view(torch.long)
        self._w2 = w2.view(torch.long)
        self._scales = [a13, s13, g1, a2, s2, g2]
        mode = os.environ.get("GLM54_MOE", "cutlass")
        self._small = None
        self.small_rows = 0
        if mode in ("hibana", "hibana8"):
            from hibana.v1.models.glm54.target.kernels.moe import MAX_ROWS, bind

            self._small = bind(w13, w2, prefetch8=mode == "hibana8")
            if self._small is not None:
                self.small_rows = MAX_ROWS
        elif mode != "cutlass":
            raise ValueError("Expected GLM54_MOE=cutlass, hibana or hibana8")

        prefill = os.environ.get("GLM54_PREFILL_MOE", "cutlass")
        self._prefill = None
        if prefill in ("grouped", "grouped4", "grouped5"):
            from hibana.v1.models.glm54.target.kernels.moe_prefill import MAX_ROWS, MIN_ROWS, bind

            self._prefill = bind(w13, w2, grouped4=prefill == "grouped4", grouped5=prefill == "grouped5")
            self._prefill_min = MIN_ROWS
            self._prefill_max = MAX_ROWS
        elif prefill != "cutlass":
            raise ValueError("Expected GLM54_PREFILL_MOE=cutlass, grouped, grouped4 or grouped5")

    def __call__(self, x, ids, weights):
        if x.shape[0] == 0:
            return torch.empty_like(x)
        if x.shape[0] <= self.small_rows and ids.shape[-1] == 8:
            return self._small(
                x.contiguous(),
                ids,
                self.w13,
                self.s13,
                self.w2,
                self.s2,
                self.g1,
                self.g2,
                self.a13,
                self.a2,
                weights,
            )
        if (
            self._prefill is not None
            and self._prefill_min <= x.shape[0] <= self._prefill_max
            and ids.shape[-1] == 8
        ):
            return self._prefill(
                x.contiguous(),
                ids,
                self.w13,
                self.s13,
                self.w2,
                self.s2,
                self.g1,
                self.g2,
                self.a13,
                self.a2,
                weights,
            )
        out = self._cutlass(
            input=x.contiguous(),
            token_selected_experts=ids,
            token_final_scales=weights,
            fc1_expert_weights=self._w13,
            fc2_expert_weights=self._w2,
            output_dtype=torch.bfloat16,
            quant_scales=self._scales,
            tune_max_num_tokens=1 << (x.shape[0] - 1).bit_length(),
            # Match Hibana's deterministic reduction in routing slot order.
            use_fused_finalize=False,
        )
        return out[0] if isinstance(out, (list, tuple)) else out
