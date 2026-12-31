"""Dense Clamped-ReLU^2 FFN and Shortcut Latent MXFP4 MoE for NemoChonk."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hibana.engine.config import current
from hibana.engine.context import ForwardContext
from hibana.kernels import nf12, w3, w3_moe
from hibana.kernels.mxfp4_moe import BUDGET_MAX_ROWS, mxfp4_moe, sigmoid_score_route, sigmoid_score_route_budget
from hibana.kernels.mxfp4_moe import swizzle_scales_inplace as _swizzle_inplace
from hibana.kernels.mxfp8 import (
    Mxfp8Linear,
    can_sm121_mxfp8,
    clamped_relu2,
    clamped_relu2_mxfp8,
    dense_clamped_relu2_ffn,
    quantize_mxfp8,
)
from hibana.model.nemochonk.config import (
    ACTIVATION_TANH_CLAMP_SCALE,
    EXPERTS_PER_TOKEN,
    MOE_INTERMEDIATE_SIZE,
    MOE_LATENT_SIZE,
    NUM_EXPERTS,
    ROUTED_SCALING_FACTOR,
    exact_arithmetic,
)
from hibana.model.nemochonk.wide_residual import WideResidualReadout, rms_norm


class NemoChonkDenseFfn(nn.Module):
    """MXFP8 Clamped-ReLU^2 feed-forward layer (blocks 0, 1, 38, 39 and shared experts)."""

    def __init__(self, clamp_scale: float = ACTIVATION_TANH_CLAMP_SCALE):
        super().__init__()
        self.clamp_scale = float(clamp_scale)
        self.w1: Mxfp8Linear | None = None
        self.w2: Mxfp8Linear | None = None

    def uses_w3(self, t: int) -> bool:
        return (
            1 <= t <= w3.NARROW_ROWS and w3.enabled()
            and ((self.w1 is not None and self.w1.w3 is not None) or (self.w2 is not None and self.w2.w3 is not None))
        )

    def can_prequantize_input(self) -> bool:
        return self.w1 is not None and self.w1.weight_scale_swizzled is not None and (self.w1.in_features // 32) % 4 == 0

    def forward(self, x: torch.Tensor | None, prequantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        t = x.shape[0] if x is not None else prequantized[0].shape[0]
        if t == 0:
            dev = x.device if x is not None else prequantized[0].device
            dt = x.dtype if x is not None else torch.bfloat16
            return torch.empty((0, self.w2.out_features), dtype=dt, device=dev)
        if self.uses_w3(t):
            assert x is not None
            h = w3.w3_linear(x, self.w1.w3) if self.w1.w3 is not None else self.w1(x)
            act = clamped_relu2(h, clamp_scale=self.clamp_scale)
            return w3.w3_linear(act, self.w2.w3) if self.w2.w3 is not None else self.w2(act)
        pq = prequantized if (prequantized is not None and self.can_prequantize_input()) else None
        if pq is not None:
            if (
                pq[0].is_cuda
                and pq[1].ndim == 2
                and can_sm121_mxfp8(t, self.w1.out_features, self.w1.in_features, pq[0].device)
                and can_sm121_mxfp8(t, self.w2.out_features, self.w2.in_features, pq[0].device)
            ):
                hq, hs = self.w1.forward_quantized_relu2_mxfp8(*pq, clamp_scale=self.clamp_scale)
                return self.w2.forward_quantized(hq, hs)
            h = self.w1.forward_quantized(*pq)
            if self.w2.weight_scale_swizzled is not None and (self.w2.in_features // 32) % 4 == 0:
                hq, hs = clamped_relu2_mxfp8(h, clamp_scale=self.clamp_scale, swizzled=True)
                return self.w2.forward_quantized(hq, hs)
            return self.w2(clamped_relu2(h, clamp_scale=self.clamp_scale))
        assert x is not None
        return dense_clamped_relu2_ffn(x, self.w1, self.w2, clamp_scale=self.clamp_scale)


class NemoChonkShortcutMoe(nn.Module):
    """Shortcut Latent MXFP4 MoE + MXFP8 Clamped-ReLU^2 shared expert."""

    MIN_GUARANTEE = 2
    MIN_CAP = 16

    def __init__(
        self,
        hidden_size: int,
        num_experts: int = NUM_EXPERTS,
        topk: int = EXPERTS_PER_TOKEN,
        moe_intermediate_size: int = MOE_INTERMEDIATE_SIZE,
        latent_size: int = MOE_LATENT_SIZE,
        routed_scale: float = ROUTED_SCALING_FACTOR,
        clamp_scale: float = ACTIVATION_TANH_CLAMP_SCALE,
        eps: float = 1e-5,
        enable_budget: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.topk = topk
        self.moe_intermediate_size = moe_intermediate_size
        self.latent_size = latent_size
        self.routed_scale = float(routed_scale)
        self.clamp_scale = float(clamp_scale)
        self.eps = float(eps)

        cfg = current() if enable_budget else None
        self.keep = cfg.moe_keep if (cfg is not None and 0 < cfg.moe_keep < self.topk) else 0
        self.budget = cfg.moe_budget if self.keep else 0
        self.per_request = cfg.moe_budget_per_request if cfg is not None else 0
        self.exact = exact_arithmetic(current())

        self.shortcut_moe_reader = WideResidualReadout()
        self.shortcut_moe_pre_norm = nn.Parameter(torch.ones((hidden_size,), dtype=torch.bfloat16), requires_grad=False)
        self.gate_weight = nn.Parameter(torch.empty((num_experts, hidden_size), dtype=torch.bfloat16), requires_grad=False)
        self.router_biases = nn.Parameter(torch.zeros((num_experts,), dtype=torch.float32), requires_grad=False)
        self.routed_expert_down_proj = nn.Parameter(torch.empty((latent_size, hidden_size), dtype=torch.bfloat16), requires_grad=False)
        self.routed_expert_norm = nn.Parameter(torch.ones((latent_size,), dtype=torch.bfloat16), requires_grad=False)
        self.routed_expert_up_proj = nn.Parameter(torch.empty((hidden_size, latent_size), dtype=torch.bfloat16), requires_grad=False)
        self.routed_down_fp8: Mxfp8Linear | None = None
        self.routed_up_fp8: Mxfp8Linear | None = None
        self.gate_nf12: nf12.Nf12 | None = None
        self.routed_down_nf12: nf12.Nf12 | None = None
        self.routed_up_nf12: nf12.Nf12 | None = None
        self._gate_nf12_splits: int = 1
        self._down_nf12_splits: int = 1
        self._up_nf12_splits: int = 1
        self.routed_down_w3: w3.W3Weight | None = None
        self.routed_up_w3: w3.W3Weight | None = None
        self.experts_w3: w3_moe.W3Experts | None = None

        for buf in ("w1", "s1", "w2", "s2"):
            self.register_buffer(buf, torch.empty(0, dtype=torch.uint8), persistent=False)
        self.scales_swizzled = False
        self.shared_experts = NemoChonkDenseFfn(clamp_scale=self.clamp_scale)

    def ensure_expert_buffers(self, device: torch.device) -> None:
        if self.w1.numel() == 0:
            e, i, k = self.num_experts, self.moe_intermediate_size, self.latent_size
            self.w1 = torch.empty((e, i, k // 2), dtype=torch.uint8, device=device)
            self.s1 = torch.empty((e, i, k // 32), dtype=torch.uint8, device=device)
            self.w2 = torch.empty((e, k, i // 2), dtype=torch.uint8, device=device)
            self.s2 = torch.empty((e, k, i // 32), dtype=torch.uint8, device=device)
            self.scales_swizzled = False

    def swizzle_scales_inplace(self) -> bool:
        """Pre-swizzle `s1`/`s2` in-place to SM120 128x4 layout per layer (0 persistent UMA)."""
        if self.scales_swizzled or self.s1.numel() == 0 or self.s2.numel() == 0 or not (self.s1.is_cuda and self.s2.is_cuda):
            return self.scales_swizzled
        if any(s.shape[1] % 128 or s.shape[2] % 4 for s in (self.s1, self.s2)):
            return False
        _swizzle_inplace(self.s1)
        _swizzle_inplace(self.s2)
        self.scales_swizzled = True
        return True

    def pack_fused_projections(self, trunk: str = "bf16") -> None:
        """Pack the routed router/down/up projections according to `trunk` (`fp8`, lossless `nf12`, or `bf16`)."""
        down, up = self.routed_expert_down_proj, self.routed_expert_up_proj
        if trunk == "fp8":
            if self.routed_down_fp8 is None and down is not None and up is not None and down.is_cuda and up.is_cuda and self.hidden_size % 32 == 0 and self.latent_size % 32 == 0:
                self.routed_down_fp8 = Mxfp8Linear(*quantize_mxfp8(down.data, swizzled=False))
                self.routed_up_fp8 = Mxfp8Linear(*quantize_mxfp8(up.data, swizzled=False))
                self.gate_nf12 = self.routed_down_nf12 = self.routed_up_nf12 = None
                self.register_parameter("routed_expert_down_proj", None)
                self.register_parameter("routed_expert_up_proj", None)
        elif trunk == "nf12":
            if self.gate_nf12 is None and self.gate_weight.is_cuda and self.hidden_size % nf12.CHUNK == 0:
                self.gate_nf12 = nf12.copy(self.gate_weight.data)
                if self.gate_nf12 is not None:
                    self._gate_nf12_splits = nf12.qkv_splits(self.num_experts, self.hidden_size, self.gate_weight.device)
            if self.routed_down_nf12 is None and down is not None and down.is_cuda and self.hidden_size % nf12.CHUNK == 0:
                self.routed_down_nf12 = nf12.copy(down.data)
                if self.routed_down_nf12 is not None:
                    self._down_nf12_splits = nf12.qkv_splits(self.latent_size, self.hidden_size, down.device)
            if self.routed_up_nf12 is None and up is not None and up.is_cuda and self.latent_size % nf12.CHUNK == 0:
                self.routed_up_nf12 = nf12.copy(up.data)
                if self.routed_up_nf12 is not None:
                    self._up_nf12_splits = nf12.qkv_splits(self.hidden_size, self.latent_size, up.device)

    def _cap(self, rows: int, steps: int) -> int:
        return min(self.budget, max(self.MIN_CAP, self.per_request * (rows // steps))) if self.per_request else self.budget

    def guarantee(self, rows: int, steps: int) -> int:
        """Each token's guaranteed top experts under HIBANA_MOE_BUDGET (Flash-Next's 2 * cap / rows within
        [MIN_GUARANTEE, HIBANA_MOE_KEEP]); paired with `strict=True` in `sigmoid_score_route_budget` so high-overlap
        batches keep everyone's full top-`guar` while overflow layers rank strictly inside the top-`guar` core."""
        if self.keep <= 0:
            return 0
        return max(min(self.MIN_GUARANTEE, self.keep), min(self.keep, 2 * self._cap(rows, steps) // max(rows, 1)))

    def can_prequantize_routed(self, t: int) -> bool:
        """True when `routed_down_fp8` already quantizes inputs (`33 <= t <= 64`) and can consume linear scales from `wide_write_read_norm`."""
        if self.exact or not (33 <= t <= 64) or self.routed_down_fp8 is None or not self.routed_down_fp8.weight.is_cuda:
            return False
        if self.routed_down_w3 is not None and t <= w3.NARROW_ROWS and w3.enabled():
            return False
        return can_sm121_mxfp8(t, self.routed_down_fp8.out_features, self.routed_down_fp8.in_features, self.routed_down_fp8.weight.device)

    def _linear_proj(
        self, x: torch.Tensor, fp8_lin: Mxfp8Linear | None,
        bf16_w: nn.Parameter | None, w3_w: w3.W3Weight | None = None,
        nf12_w: nf12.Nf12 | None = None, nf12_splits: int = 1,
        prequantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        t = x.shape[0]
        if w3_w is not None and 1 <= t <= w3.NARROW_ROWS and w3.enabled():
            return w3.w3_linear(x, w3_w)
        if fp8_lin is not None:
            return fp8_lin(x, prequantized=prequantized)
        if nf12_w is not None and 1 <= t <= nf12.MAX_ROWS and x.is_cuda and x.dtype == torch.bfloat16:
            return nf12.nf12_linear(x, nf12_w, splits=nf12_splits)
        return F.linear(x, bf16_w)

    def forward_routed(
        self,
        moe_in: torch.Tensor,
        ctx: ForwardContext | None = None,
        prequantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        t = moe_in.shape[0]
        if t == 0:
            return torch.empty_like(moe_in)
        if self.gate_nf12 is not None and 1 <= t <= nf12.MAX_ROWS and moe_in.is_cuda and moe_in.dtype == torch.bfloat16 and moe_in.ndim == 2:
            router_logits = nf12.nf12_linear(moe_in, self.gate_nf12, splits=self._gate_nf12_splits, out_fp32=True)
        elif moe_in.is_cuda and self.gate_weight.is_cuda and moe_in.dtype == torch.bfloat16 and self.gate_weight.dtype == torch.bfloat16 and moe_in.ndim == 2:
            router_logits = torch.mm(moe_in, self.gate_weight.t(), out_dtype=torch.float32)
        else:
            router_logits = F.linear(moe_in.float(), self.gate_weight.float())

        max_experts = None
        if ctx is not None and ctx.mode in ("decode", "verify"):
            slots = ctx.slots if ctx.mode == "decode" else ctx.seq_slots
            steps = 1 if ctx.mode == "decode" else ctx.verify_steps
            # the budget kernel takes at most BUDGET_MAX_ROWS rows; a larger call keeps each row's own top `keep`
            if self.keep and self.budget and router_logits.shape[0] <= BUDGET_MAX_ROWS:
                max_experts = self._cap(router_logits.shape[0], steps)
                # with slots the kernel applies guarantee() to the live requests: a graph's padded rows would shrink it
                keep, min_keep = (self.keep, self.MIN_GUARANTEE) if slots is not None else (self.guarantee(router_logits.shape[0], steps), None)
                ids, weights = sigmoid_score_route_budget(
                    router_logits, self.router_biases, self.topk, keep,
                    self.budget, routed_scale=self.routed_scale, slots=slots, steps=steps,
                    per_request=self.per_request, min_cap=self.MIN_CAP, strict=True, min_keep=min_keep,
                )
            else:
                ids, weights = sigmoid_score_route(
                    router_logits, self.router_biases, topk=self.keep or self.topk,
                    routed_scale=self.routed_scale, slots=slots, steps=steps,
                )
        else:
            ids, weights = sigmoid_score_route(
                router_logits, self.router_biases, topk=self.topk, routed_scale=self.routed_scale, slots=None, steps=1,
            )

        latent = self._linear_proj(
            moe_in, self.routed_down_fp8, self.routed_expert_down_proj, self.routed_down_w3,
            nf12_w=self.routed_down_nf12, nf12_splits=self._down_nf12_splits, prequantized=prequantized,
        )
        if self.experts_w3 is not None:
            moe_out = w3_moe.w3_moe(self.experts_w3, latent, ids, weights, pairs_bf16=latent.shape[0] > 64, max_experts=max_experts)
        else:
            moe_out = mxfp4_moe(
                latent, ids, weights, self.w1, self.s1, self.w2, self.s2,
                clamp_scale=self.clamp_scale, max_experts=max_experts, scales_swizzled=self.scales_swizzled,
                allow_w4a8=not self.exact,
            )
        moe_normed = rms_norm(moe_out, self.routed_expert_norm, eps=self.eps)
        return self._linear_proj(
            moe_normed, self.routed_up_fp8, self.routed_expert_up_proj, self.routed_up_w3,
            nf12_w=self.routed_up_nf12, nf12_splits=self._up_nf12_splits,
        )

    def forward_shared(self, ffn_in: torch.Tensor, prequantized: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        return self.shared_experts(ffn_in, prequantized=prequantized)
