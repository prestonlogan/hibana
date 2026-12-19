# SPDX-License-Identifier: Apache-2.0
"""Routed experts (512, top-10 softmax routing) plus the sigmoid-gated shared expert.

Two expert formats, never both resident:
- NVFP4 W4A4 (the checkpoint's ModelOpt packing) through FlashInfer's CUTLASS fused MoE, with w13 = [up rows;
  gate rows] per expert, block scales swizzled per expert, activations quantized once per layer with the
  loudest expert's calibrated scale. Decode and verify calls run the shared expert on a second stream, forked
  before routing. Those of up to the expert shape's `nvfp4_moe` row limit read the experts through
  `kernels/nvfp4_moe.py` (CUTLASS's bits); larger ones take the CUTLASS tactic FlashInfer's autotuner chose for their
  row bucket.
- 3-bit when the 3-bit copies are on and the W3 checkpoint carries this layer's experts: the layer then
  never reads the NVFP4 experts, and every call, decode to prefill, runs `kernels/w3_moe.py` (W3 format per
  expert, E4M3 activations). Under tensor parallelism each rank holds a range of whole experts (expert parallel)
  and sums the pairs routed to them: a partial sum, as the split NVFP4 experts give.
"""

from __future__ import annotations

import contextlib

import torch

from hibana.engine.config import current
from hibana.weights.sharding import ROW_PARALLEL, ColumnParallel


def swizzle_block_scales_batched(scales: torch.Tensor) -> torch.Tensor:
    """[E, M, K] float8_e4m3fn block scales -> CUTLASS SM120 interleave, viewed as int32 [E, M_pad, K_pad/4]."""
    e, m, k = scales.shape
    m_pad, k_pad = (m + 127) // 128 * 128, (k + 3) // 4 * 4
    padded = torch.zeros((e, m_pad, k_pad), dtype=scales.dtype, device=scales.device)
    padded[:, :m, :k] = scales
    padded = padded.reshape(e, m_pad // 128, 4, 32, k_pad // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous()
    return padded.reshape(e, m_pad, k_pad).view(torch.int32)


def nvfp4_expert_names(prefix: str, experts: int) -> list[str]:
    """Every tensor `load_nvfp4_experts` reads for the layer at `prefix`."""
    kinds = ("weight", "weight_scale", "weight_scale_2", "input_scale")
    return [f"{prefix}.experts.{e}.{proj}.{kind}" for e in range(experts) for proj in ("gate_proj", "up_proj", "down_proj")
            for kind in kinds]


def load_nvfp4_experts(w, prefix: str, experts: int, device, rows=None, cols=None) -> dict[str, torch.Tensor]:
    """A layer's NVFP4 experts as stored: w13 [E, 2I, H/2] = [up rows; gate rows] and w2 [E, H, I/2] uint8 (low nibble
    first), their float8_e4m3fn block scales s13 / s2 (unswizzled), the per-expert global scales scale2_13 / scale2_2
    and input scales in13 / in2 (FP32 [E]). `rows` / `cols` cut this rank's tensor-parallel part (default: whole).
    The layer's expert files are read whole and copied to the device once (`SnapshotWeights.get_whole`); the stacks
    are built there."""
    rows = rows or (lambda t: t)
    cols = cols or (lambda t: t)
    t = w.get_whole(nvfp4_expert_names(prefix, experts), device)

    def each(proj: str, kind: str, cut=lambda x: x) -> torch.Tensor:
        return torch.stack([cut(t[f"{prefix}.experts.{e}.{proj}.{kind}"]) for e in range(experts)])

    # FlashInfer's CUTLASS fused MoE reads fc1 as [up rows; gate rows] (measured: the other order
    # gives cosine 0.79 against the dequantized reference, this one 0.999).
    w13 = torch.cat([each("up_proj", "weight", rows), each("gate_proj", "weight", rows)], dim=1)
    s13 = torch.cat([each("up_proj", "weight_scale", rows), each("gate_proj", "weight_scale", rows)], dim=1)
    # packed [K, I/2] and block scales [K, I/16]: this rank's columns
    w2, s2 = each("down_proj", "weight", cols), each("down_proj", "weight_scale", cols)
    g2, u2 = each("gate_proj", "weight_scale_2").float(), each("up_proj", "weight_scale_2").float()
    differ = (g2 != u2).nonzero().flatten().tolist()
    if differ:
        raise ValueError(f"expert {differ[0]}: gate and up global scales differ; the fused kernel needs one")
    out = {"w13": w13, "w2": w2, "s13": s13, "s2": s2, "scale2_13": g2, "scale2_2": each("down_proj", "weight_scale_2").float(),
           "in13": torch.maximum(each("gate_proj", "input_scale").float(), each("up_proj", "input_scale").float()),
           "in2": each("down_proj", "input_scale").float()}
    return {k: v.contiguous() for k, v in out.items()}


_SIDE: dict[torch.device, torch.cuda.Stream] = {}  # the shared expert's stream, one per device


def _fork_shared(layer, x: torch.Tensor) -> torch.Tensor:
    """The shared expert of x on the device's side stream, which first waits for everything queued before it: the
    caller joins it (`_join`) before reading the result. In a graph the fork's wait also frees the pool blocks it reuses;
    eager, the result is recorded on the caller's stream so the allocator keeps it until the caller is done. Until the
    join the caller's stream must take no K-split `inkling.qkv` call, whose workspace is one per device: the routing
    reads its BF16 router through `inkling.gemv` alone."""
    from hibana.kernels.flashnext_fused import ACT_SILU_MUL
    cur = torch.cuda.current_stream(x.device)
    side = _SIDE.get(x.device)
    if side is None:
        side = _SIDE[x.device] = torch.cuda.Stream(x.device)
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        shared = layer.shared_down(layer.shared_gate_up(x), act=ACT_SILU_MUL)
    if not torch.cuda.is_current_stream_capturing():
        shared.record_stream(cur)
    return shared


def _join(x: torch.Tensor) -> None:
    torch.cuda.current_stream(x.device).wait_stream(_SIDE[x.device])


class MoeLayer:
    def __init__(self, w, prefix: str, device: torch.device, target, linear_cls, precision: str, w3=None, index: int = -1):
        """`w3`: this layer's 3-bit experts (kernels/w3_moe.W3Experts, from the W3 checkpoint); the NVFP4 experts are
        then not read at all. `index`: the decoder layer's, under which `ForwardContext.routing` records its experts."""
        self.device = device
        self.index = index
        self.experts, self.topk, self.hidden = target.num_experts, target.experts_per_token, target.hidden_size
        self.inter = target.moe_intermediate_size
        self.router = w.get(f"{prefix}.gate.weight").to(device).contiguous()  # [E, H] bf16
        self.shared_gate = w.get(f"{prefix}.shared_expert_gate.weight").to(device).float().reshape(1, -1)  # [1, H]
        self.shared_gate_vec = self.shared_gate.reshape(-1).contiguous()
        # Tensor parallel (`Target.shard`): every expert's intermediate is split, gate|up column-parallel and down
        # row-parallel, routed and shared alike, so each rank streams half of every selected expert and returns a
        # partial sum the decoder layer all-reduces. Router and gates stay whole.
        shared_inter = target.shared_expert_intermediate_size
        self.shared_gate_up = linear_cls.load(w, [f"{prefix}.shared_expert.gate_proj.weight", f"{prefix}.shared_expert.up_proj.weight"], device, precision,
                                              ColumnParallel((shared_inter, shared_inter)))
        self.shared_down = linear_cls.load(w, [f"{prefix}.shared_expert.down_proj.weight"], device, precision, ROW_PARALLEL)
        cfg = current()
        # Expert selection in decode and verify forwards (HIBANA_MOE_KEEP / HIBANA_MOE_BUDGET, route_budget): the call
        # reads at most a budget of distinct experts, chosen for all its tokens; each token keeps its own top experts
        # (`guarantee`, at most `keep`), then takes others from the set, up to topk. Slots left over name no expert,
        # which the w3 kernel and `nvfp4_moe` skip, or for CUTLASS's NVFP4 experts (an expert in every slot) one the
        # call reads anyway at weight 0, the same bits. HIBANA_MOE_KEEP alone: each token's top `keep`. Keeping topk or
        # more is the served route.
        self.keep = cfg.moe_keep if cfg.moe_keep < self.topk else 0
        self.budget = cfg.moe_budget if self.keep else 0
        self.per_request = cfg.moe_budget_per_request
        self.w3 = w3
        self.small_rows = 0  # decode and verify calls up to this many rows take `nvfp4_moe`
        if w3 is not None:
            if w3.base + w3.experts > self.experts:
                raise ValueError(f"3-bit experts {w3.base}..{w3.base + w3.experts - 1}: the model has {self.experts}")
            return
        nv = load_nvfp4_experts(w, prefix, self.experts, device, ColumnParallel((self.inter,)).rows, ROW_PARALLEL.cols)
        self.w13, self.w2 = nv["w13"], nv["w2"]  # [E, 2I, K/2], [E, K, I/2] uint8
        self.s13 = swizzle_block_scales_batched(nv["s13"])
        self.s2 = swizzle_block_scales_batched(nv["s2"])
        w13_in, w2_in = nv["in13"].max(), nv["in2"].max()
        self.a13 = 1.0 / w13_in
        self.a2 = 1.0 / w2_in
        self.g1 = w13_in * nv["scale2_13"]  # [E]
        self.g2 = w2_in * nv["scale2_2"]
        self.quant_scales = [self.a13, self.s13, self.g1, self.a2, self.s2, self.g2]
        self.w13_long, self.w2_long = self.w13.view(torch.long), self.w2.view(torch.long)
        from hibana.kernels import nvfp4_moe
        shape = nvfp4_moe.supports(self.w13, self.w2, self.topk)  # None for a tensor-parallel half: CUTLASS alone
        self.small_rows = shape.max_rows if shape else 0

    @property
    def expert_bytes(self) -> int:
        """Resident bytes of all routed experts (weights and their scales)."""
        if self.w3 is not None:
            return self.w3.bytes
        return self.w13.numel() + self.w2.numel() + self.s13.numel() * 4 + self.s2.numel() * 4

    @property
    def bytes(self) -> int:
        return self.expert_bytes + self.router.numel() * 2 + self.shared_gate_up.bytes + self.shared_down.bytes

    def route(self, x: torch.Tensor, ctx, repeat: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """`repeat`: the NVFP4 experts' slots left over name, at weight 0, an expert the call reads anyway (CUTLASS needs
        one in every slot); without it (the 3-bit experts, `nvfp4_moe`) expert E, which they skip."""
        repeat = repeat and self.w3 is None
        logits = None
        if self.shared_gate_up.w8a16:  # Flash-Next's FP8 trunk: a few rows' logits on its BF16-activation GEMV
            from hibana.model.flashnext.linear import small_rows
            logits = small_rows(x, self.router)
        if logits is None:
            logits = x @ self.router.T
        if self.keep and ctx.mode in ("decode", "verify"):
            if not self.budget:
                from hibana.kernels.flashnext_fused import route_topk
                return route_topk(logits, self.keep)  # ids and weights [rows, keep]: the routed experts take any k <= 10
            from hibana.kernels.flashnext_fused import route_budget
            # A graph pads with requests on the dummy state slot 0, which route_budget leaves out. A verify forward's
            # rows are request-major, verify_steps per request, and every request drafts the call's depth (adaptive
            # depth verifies the deepest any request wants), so every row of a real request is real.
            slots, steps = (ctx.slots, 1) if ctx.mode == "decode" else (ctx.seq_slots, ctx.verify_steps)
            return route_budget(logits, self.topk, self.guarantee(logits.shape[0], steps), self.budget, slots, steps,
                                repeat=repeat, per_request=self.per_request, min_cap=self.MIN_CAP)
        if x.shape[0] <= 64:
            from hibana.kernels.flashnext_fused import route_topk
            if ctx.mode in ("decode", "verify"):  # a graph's padded requests (dummy slot 0) read no extra experts
                slots, steps = (ctx.slots, 1) if ctx.mode == "decode" else (ctx.seq_slots, ctx.verify_steps)
                return route_topk(logits, self.topk, slots, steps, repeat=repeat)
            return route_topk(logits, self.topk)
        probs = torch.softmax(logits.float(), dim=-1)
        weights, ids = torch.topk(probs, self.topk, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        return ids.to(torch.int32), weights.contiguous()

    MIN_GUARANTEE = 2  # below two experts a token, GSM8K fell 3.3 points at 16 requests (keep 1 + budget 64)
    # The per-request cap's floor: one request alone at 12 experts (a depth-8 draft: 9 rows, each guaranteed 2) lost 4.7
    # points of GSM8K-300 one request at a time (3 better / 17 worse); at 16 (guaranteed 3) -1.3 (4 / 8, p 0.39), as at 20
    MIN_CAP = 16

    def _cap(self, rows: int, steps: int) -> int:
        """The most distinct experts a budgeted call of `rows` rows in `steps` steps reads (`route_budget`'s cap)."""
        return min(self.budget, max(self.MIN_CAP, self.per_request * (rows // steps))) if self.per_request else self.budget

    def guarantee(self, rows: int, steps: int) -> int:
        """Each token's guaranteed top experts under HIBANA_MOE_BUDGET: 2 cap / rows (about half of the guaranteed slots
        are distinct experts, so they fill about the cap and it binds), within [MIN_GUARANTEE, HIBANA_MOE_KEEP]; from the
        call's shape (a graph's bucket). At 4 and 12:64: decode and verify forwards of up to 4 tokens a request keep 4
        (one request, whose cap is MIN_CAP: up to 8 tokens, a depth-8 draft 3), wider drafts and bigger batches fewer,
        64 tokens and more 2."""
        return max(min(self.MIN_GUARANTEE, self.keep), min(self.keep, 2 * self._cap(rows, steps) // rows))

    _TUNED: set = set()  # (row bucket, w13 shape) pairs whose CUTLASS tactics FlashInfer's autotuner has chosen

    def routed(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, tune: bool = False) -> torch.Tensor:
        """The routed experts' weighted sum for x [M, H] bf16 -> bf16 [M, H]. `tune`: a decode or verify call, whose
        GEMM tactics FlashInfer's autotuner chooses on the first uncaptured call of each row bucket (a graph's warm-up)."""
        if self.w3 is not None:
            from hibana.kernels.w3_moe import w3_moe
            return w3_moe(self.w3, x, ids, weights)
        from flashinfer.autotuner import autotune
        from flashinfer.fused_moe import cutlass_fused_moe
        m = x.shape[0]
        bucket = max(1, 1 << (m - 1).bit_length())
        key = (bucket, tuple(self.w13.shape))
        tuning = tune and m <= 64 and key not in self._TUNED and not torch.cuda.is_current_stream_capturing()
        with autotune(True) if tuning else contextlib.nullcontext():
            routed = cutlass_fused_moe(
                input=x, token_selected_experts=ids, token_final_scales=weights,
                fc1_expert_weights=self.w13_long, fc2_expert_weights=self.w2_long,
                output_dtype=torch.bfloat16, quant_scales=self.quant_scales,
                # The tuner keys its choice on this bucket of the token count; later calls, captured ones included,
                # take the cached choice (untuned buckets: FlashInfer's default tactic).
                tune_max_num_tokens=bucket,
                # The fused finalize scatters the pairs with atomics: run-to-run nondeterministic, rounded differently.
                use_fused_finalize=False,
            )
        if tuning:
            self._TUNED.add(key)
        return routed[0] if isinstance(routed, (list, tuple)) else routed  # flashinfer 0.6 returns [output]

    def expert_bound(self, rows: int, ctx) -> int:
        """The most distinct experts a decode or verify call of `rows` rows can name, from `route`'s rules: `nvfp4_moe`'s
        grid height (its launches stride over the call's experts, so a low bound costs time, never bits)."""
        if self.keep and self.budget:
            steps = 1 if ctx.mode == "decode" else ctx.verify_steps
            most = max(self._cap(rows, steps), rows * self.guarantee(rows, steps))
        else:
            most = rows * (self.keep or self.topk)
        return min(self.experts, rows * self.topk, most)

    def __call__(self, x: torch.Tensor, ctx) -> torch.Tensor:
        x = x.contiguous()
        nvfp4_step = ctx.mode in ("decode", "verify") and self.w3 is None
        small = nvfp4_step and x.shape[0] <= self.small_rows
        # NVFP4 decode and verify: the shared expert runs beside the routing and the routed experts
        shared = _fork_shared(self, x) if nvfp4_step else None
        ids, weights = self.route(x, ctx, repeat=not small)
        if getattr(ctx, "routing", None) is not None:
            ctx.routing[self.index] = ids
        from hibana.kernels.flashnext_fused import ACT_SILU_MUL, moe_combine, moe_combine_pairs
        if self.w3 is not None:
            # the 3-bit experts' per-pair outputs, summed by the combine itself: the same bits without the routed sum's round trip
            from hibana.kernels.w3_moe import w3_moe
            from hibana.kernels.w3_moe import WIDE_ROWS
            # prefill calls return the pairs in BF16: half the traffic of their widest tensor
            pairs = w3_moe(self.w3, x, ids, weights, pairs=True, pairs_bf16=x.shape[0] >= WIDE_ROWS)
            shared = self.shared_down(self.shared_gate_up(x), act=ACT_SILU_MUL)
            return moe_combine_pairs(pairs, ids.to(torch.int32).contiguous(), weights.float().contiguous(), shared, x, self.shared_gate_vec,
                                     self.w3.base, self.w3.experts)
        if shared is None:  # prefill
            routed = self.routed(x, ids, weights)
            shared = self.shared_down(self.shared_gate_up(x), act=ACT_SILU_MUL)  # SiLU-mul inside the down projection's quantization
            return moe_combine(routed, shared, x, self.shared_gate_vec)
        if small:  # every pair's output; a slot with no expert (id E) adds nothing, as a weight-0 one does in CUTLASS's sum
            from hibana.kernels import nvfp4_moe
            pairs = nvfp4_moe.moe(x, ids, self.w13, self.s13, self.w2, self.s2, self.g1, self.g2, self.a13, self.a2,
                                  self.expert_bound(x.shape[0], ctx))
            _join(x)
            return moe_combine_pairs(pairs, ids, weights, shared, x, self.shared_gate_vec, 0, self.experts)
        routed = self.routed(x, ids, weights, tune=True)
        _join(x)
        return moe_combine(routed, shared, x, self.shared_gate_vec)
