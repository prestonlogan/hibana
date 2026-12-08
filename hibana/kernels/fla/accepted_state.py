# SPDX-License-Identifier: Apache-2.0
"""Reconstruct accepted GDN state from compact verified recurrence inputs.

The recurrence and tile/reduction order match the vendored fused update.
All layers run in one launch. StateManager validates private slots and counts
before authorizing in-place reconstruction. Each program reads its entire
K-by-BV state tile before writing that same tile; distinct V tiles never alias.
"""

import os

import torch
import triton
import triton.language as tl

from hibana.kernels.fla.fused_sigmoid_gating_recurrent import _col_dot


@triton.jit
def _reconstruct(h0, raw_k, raw_v, gates, betas, slots, counts, out,
                 STATE_LAYER: tl.constexpr, STATE_SLOT: tl.constexpr,
                 B: tl.constexpr, H: tl.constexpr, HV: tl.constexpr,
                 K: tl.constexpr, V: tl.constexpr, S: tl.constexpr,
                 BK: tl.constexpr, BV: tl.constexpr, INPLACE: tl.constexpr):
    iv, row, lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    layer, hv = (lh // HV).to(tl.int64), lh % HV
    head = hv // (HV // H)
    slot = tl.load(slots + row).to(tl.int64)
    count = tl.load(counts + row)
    ok, ov = tl.arange(0, BK), iv * BV + tl.arange(0, BV)
    mask = (ok[:, None] < K) & (ov[None, :] < V)
    state = tl.load(h0 + layer * STATE_LAYER + slot * STATE_SLOT + hv * K * V
                    + ov[None, :] * K + ok[:, None], mask, 0).to(tl.float32)
    for t in range(count):
        k = tl.load(raw_k + ((layer * B + row) * H + head) * S * K + t * K + ok,
                    ok < K, 0).to(tl.float32)
        v = tl.load(raw_v + ((layer * B + row) * HV + hv) * S * V + t * V + ov,
                    ov < V, 0).to(tl.float32)
        g = tl.load(gates + ((layer * B + row) * HV + hv) * S + t)
        beta = tl.load(betas + ((layer * B + row) * HV + hv) * S + t)
        k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
        state *= tl.exp(g)
        v -= _col_dot(state, k, BK, BV)
        v *= beta
        state += k[:, None] * v[None, :]
    if INPLACE:
        offset = layer * STATE_LAYER + slot * STATE_SLOT + hv * K * V
    else:
        offset = ((layer * B + row) * HV + hv) * K * V
    tl.store(out + offset + ov[None, :] * K + ok[:, None], state, mask)


def reconstruct(initial, raw_k, raw_v, gates, betas, slots, counts, out=None):
    """Validated unique slots only; optional separate output is the test oracle."""
    layers, capacity, hv, steps, v = raw_v.shape
    h, k = raw_k.shape[2], raw_k.shape[-1]
    _reconstruct[(triton.cdiv(v, 32), slots.numel(), layers * hv)](
        initial, raw_k, raw_v, gates, betas, slots, counts, initial if out is None else out,
        initial.stride(0), initial.stride(1), capacity, h, hv, k, v, steps,
        triton.next_power_of_2(k), min(triton.next_power_of_2(v), 32), out is None,
        num_warps=1, num_stages=3,
    )


class AcceptedState:
    """One bounded verify window, independent of cache capacity or proposer."""

    def __init__(self, pool, batch, steps, key_heads, cuda: bool = False):
        layers, _, hv, v, k = pool.ssm_all.shape
        device = pool.ssm_all.device
        self.batch, self.steps = batch, steps
        self.cuda = cuda  # the model's GDN layers verify with kernels/gdn_verify.py: commit with its replay
        # HIBANA_GDN_FUSED_COMMIT=1 (CUDA verify, FP32 pool): `run` only records the accepted counts and advances the
        # epoch; the next verify replays them over the state it loads anyway (one state read per round instead of two)
        # and writes the committed state back. Two ring halves alternate so that verify can read the last round's
        # prefix while writing its own. Any other reader first calls `flush` (SpecDecoder.join_commit).
        self.fused = (cuda and os.environ.get("HIBANA_GDN_FUSED_COMMIT") == "1" and pool.ssm_all.dtype == torch.float32
                      and device.type == "cuda")
        halves = (2,) if self.fused else ()
        self.raw_k_all = torch.empty((*halves, layers, batch, key_heads, steps, k), dtype=torch.bfloat16, device=device)
        self.raw_v_all = torch.empty((*halves, layers, batch, hv, steps, v), dtype=torch.bfloat16, device=device)
        self.gates_all = torch.empty((*halves, layers, batch, hv, steps), dtype=torch.float32, device=device)
        self.betas_all = torch.empty_like(self.gates_all)
        if self.fused:
            self.raw_k, self.raw_v, self.gates, self.betas = (t[0] for t in (self.raw_k_all, self.raw_v_all, self.gates_all, self.betas_all))
            self.ring_halves = [t.stride(0) for t in (self.raw_k_all, self.raw_v_all, self.gates_all, self.betas_all)]
            self.fc_applied = torch.zeros((layers, batch, hv * 2), dtype=torch.int32, device=device)  # VSPLIT = 2
            self.fc_epoch = torch.zeros(1, dtype=torch.int32, device=device)
            self.fc_counts = torch.zeros(batch, dtype=torch.int32, device=device)
            self.fc_slots = torch.zeros(batch, dtype=torch.int32, device=device)
            self.pending = None  # the slots (batch order) of the deferred commit, host side
        else:
            self.raw_k, self.raw_v, self.gates, self.betas = self.raw_k_all, self.raw_v_all, self.gates_all, self.betas_all
        fc = lambda j: dict(fc_applied=self.fc_applied[j], fc_epoch=self.fc_epoch, fc_counts=self.fc_counts,
                            ring_halves=self.ring_halves) if self.fused else {}
        self.layer_inputs = {lid: dict(cache_ring=True, replayssm_rawk=self.raw_k[j],
                                     replayssm_rawv=self.raw_v[j], replayssm_g=self.gates[j],
                                     replayssm_beta=self.betas[j], **fc(j)) for j, lid in enumerate(pool.layer_ids)}

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.raw_k_all, self.raw_v_all, self.gates_all, self.betas_all))

    def run(self, pool, slots, counts):
        """Write only StateManager-authorized committed slots, on the caller's stream, with the arithmetic of the verify
        recurrence that filled the ring (`model/gdn.py`: the CUDA kernel where the model uses it)."""
        from hibana.kernels import gdn_verify
        if self.fused:  # deferred to the next verify (or `flush`); device-side only, so graphs capture it
            self.fc_counts.zero_()
            self.fc_counts[:counts.numel()].copy_(counts)
            self.fc_slots.zero_()
            self.fc_slots[:slots.numel()].copy_(slots)
            self.fc_epoch.add_(1)
            return
        if self.cuda and gdn_verify.supports(self.raw_k, self.raw_v, pool.ssm_all):
            gdn_verify.commit(pool.ssm_all, self.raw_k, self.raw_v, self.gates, self.betas, slots, counts)
        else:
            reconstruct(pool.ssm_all, self.raw_k, self.raw_v, self.gates, self.betas, slots, counts)

    def flush(self, pool) -> None:
        """HIBANA_GDN_FUSED_COMMIT: commit the deferred prefix now, on the current stream, for a reader other than the
        next verify (rows a verify already committed are skipped)."""
        from hibana.kernels import gdn_verify
        gdn_verify.commit(pool.ssm_all, self.raw_k, self.raw_v, self.gates, self.betas, self.fc_slots, self.fc_counts,
                          fc_applied=self.fc_applied, fc_epoch=self.fc_epoch, ring_halves=self.ring_halves)
        self.pending = None
