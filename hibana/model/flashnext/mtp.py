# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's in-checkpoint MTP layer as the speculative draft (the `mtp` proposer's head).

For token x_i and the target's hyper stream h_{i-1} (the [T, hc*H] residual before the global
mixer, `forward()["norm"]`), the head fuses u = fc_embedding(norm_e(embed(x_i))) broadcast over
the streams plus fc_hidden applied per stream to norm_h(h_{i-1}), runs one hyper-connected
decoder layer (dense attention over its own BF16 KV, routed experts, shared expert) and
returns the layer's hyper stream d; `logits()` applies the MTP's own mixer and the target's
lm_head. Chained drafting feeds d back as the next hidden. The attention, the draft KV and the
call surface are the shared MTP layer's (`model/mtp_layer.py`).

When HIBANA_MTP_W3_EXPERTS=1, the 512 routed MTP experts are stored and executed in Hibana's
3-bit W3Experts format (cached on disk under $HIBANA_RESULTS/w3-checkpoints/), saving ~1.49 GiB
VRAM and ~29 MB/draft step with zero target distribution change.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from hibana.model.flashnext.hyper import HyperConnection
from hibana.model.flashnext.linear import TrunkLinear
from hibana.model.mtp_layer import MtpLayer
from hibana.model.norm import GemmaRMSNorm

PREFIX = "mtp"
_MTP_W3_CODEBOOK = (-3.25, -2.0, -1.125, -0.375, 0.375, 1.125, 2.0, 3.25)


def _quantize_w3_coord(weight: torch.Tensor, levels: tuple[float, ...], iters: int = 4):
    """Coordinate-descent W3 quantization (group_size=32) with closed-form E4M3 group scales and FP32 row scales."""
    from hibana.kernels import w3
    n, k = weight.shape
    lv = torch.tensor(levels, device=weight.device, dtype=torch.float32)
    mids = (lv[1:] + lv[:-1]) / 2.0
    g = weight.reshape(n, k // w3.GROUP, w3.GROUP)
    amax = g.abs().amax(-1)
    row_scale = (amax.amax(-1) / (lv[-1] * w3.FP8_MAX)).clamp_min(1e-12)
    sc = ((amax / (lv[-1] * row_scale[:, None])) * 0.85).clamp(0.0, w3.FP8_MAX).to(torch.float8_e4m3fn).float()
    for _ in range(iters):
        eff = (sc * row_scale[:, None]).clamp_min(1e-30)
        q = torch.bucketize(g / eff[:, :, None], mids)
        qv = lv[q]
        s_opt = (g * qv).sum(-1) / qv.square().sum(-1).clamp_min(1e-30)
        row_scale = (s_opt.amax(-1) / w3.FP8_MAX).clamp_min(1e-12)
        sc = (s_opt / row_scale[:, None]).clamp(0.0, w3.FP8_MAX).to(torch.float8_e4m3fn).float()
    eff = (sc * row_scale[:, None]).clamp_min(1e-30)
    codes = torch.bucketize(g / eff[:, :, None], mids, out_int32=True)
    dq = lv[codes.long()] * eff[:, :, None]
    alpha = (g * dq).sum((-1, -2)) / dq.square().sum((-1, -2)).clamp_min(1e-30)
    row_scale = (row_scale * alpha).clamp_min(1e-12)
    return codes.reshape(n, k), sc.to(torch.float8_e4m3fn), row_scale



class _OverlayWeights:
    def __init__(self, base, sd: dict[str, torch.Tensor]):
        self._base = base
        p = f"{PREFIX}.layers.0"
        mapping = {
            f"{PREFIX}.fc_embedding.weight": "fc_e",
            f"{PREFIX}.fc_hidden.weight": "fc_h",
            f"{PREFIX}.pre_fc_norm_embedding.weight": "norm_e",
            f"{PREFIX}.pre_fc_norm_hidden.weight": "norm_h",
            f"{p}.attn_hyper_connection.hc_norm.weight": "attn_hc.norm",
            f"{p}.attn_hyper_connection.input_mix_weight_down.weight": "attn_hc.down",
            f"{p}.attn_hyper_connection.input_mix_weight_up.weight": "attn_hc.up",
            f"{p}.attn_hyper_connection.block_inject_weight.weight": "attn_hc.inject",
            f"{p}.mlp_hyper_connection.hc_norm.weight": "mlp_hc.norm",
            f"{p}.mlp_hyper_connection.input_mix_weight_down.weight": "mlp_hc.down",
            f"{p}.mlp_hyper_connection.input_mix_weight_up.weight": "mlp_hc.up",
            f"{p}.mlp_hyper_connection.block_inject_weight.weight": "mlp_hc.inject",
            f"{PREFIX}.hyper_connection_mixer.hc_norm.weight": "mixer.norm",
            f"{PREFIX}.hyper_connection_mixer.input_mix_weight_down.weight": "mixer.down",
            f"{PREFIX}.hyper_connection_mixer.input_mix_weight_up.weight": "mixer.up",
            f"{p}.self_attn.q_proj.weight": "q_proj",
            f"{p}.self_attn.k_proj.weight": "k_proj",
            f"{p}.self_attn.v_proj.weight": "v_proj",
            f"{p}.self_attn.o_proj.weight": "o_proj",
            f"{p}.self_attn.q_norm.weight": "q_norm",
            f"{p}.self_attn.k_norm.weight": "k_norm",
            f"{p}.mlp.gate.weight": "router",
            f"{p}.mlp.shared_expert_gate.weight": "shared_gate",
            f"{p}.mlp.shared_expert.gate_proj.weight": "shared_gate_proj",
            f"{p}.mlp.shared_expert.up_proj.weight": "shared_up_proj",
            f"{p}.mlp.shared_expert.down_proj.weight": "shared_down_proj",
        }
        self._overrides = {ckpt_k: sd[sd_k] for ckpt_k, sd_k in mapping.items() if sd_k in sd}

    def get(self, name: str):
        return self._overrides[name] if name in self._overrides else self._base.get(name)

    def __getattr__(self, attr: str):
        return getattr(self._base, attr)


class FlashNextMtpHead(MtpLayer):
    DRAFT_HEADS = True  # set_draft_head: reduced vocabulary and/or 3-bit shortlist

    def __init__(self, w, device: torch.device, model, num_pages: int, precision: str | None = None, padding_rows: int = 0):
        # Tensor parallel: the draft layer is replicated, whole on every rank (built from the whole geometry), and
        # drafts through the target's vocabulary-parallel lm_head (`VocabParallelHead`: each rank reads its rows).
        mtp_weights_path = os.environ.get("HIBANA_MTP_WEIGHTS", "").strip()
        if mtp_weights_path:
            sd = torch.load(mtp_weights_path, map_location="cpu", weights_only=True)
            w = _OverlayWeights(w, sd)
            print(f"  mtp: overlaid {len(w._overrides)} distilled body tensors from {mtp_weights_path}", flush=True)
        t = self.target = getattr(model, "full_target", model.target)
        self.tensor_parallel = t is not model.target
        self.embed, self.lm_head = model.embed, model.lm_head
        from hibana.proposers.draft_head import TargetHead, VocabParallelHead
        # replaced by set_draft_head
        self.draft_head = VocabParallelHead(self.lm_head) if self.tensor_parallel else TargetHead(self.lm_head)
        self.hidden_size, self.hc = t.hidden_size, t.hc_count
        self.hidden_width = self.hc * self.hidden_size  # the "hidden" the proposer carries per row
        precision = precision or model.precision  # the draft head's projections: the trunk's precision
        eps = t.rms_norm_eps
        g = lambda name: w.get(f"{PREFIX}.{name}").to(device)  # noqa: E731
        self.fc_e = TrunkLinear.from_bf16(g("fc_embedding.weight"), precision)
        self.fc_h = TrunkLinear.from_bf16(g("fc_hidden.weight"), precision)
        self.norm_e = GemmaRMSNorm(g("pre_fc_norm_embedding.weight"), eps)
        self.norm_h = GemmaRMSNorm(g("pre_fc_norm_hidden.weight"), eps)  # over the whole hc*H vector
        p = f"{PREFIX}.layers.0"
        self.attn_hc = HyperConnection.load(w, f"{p}.attn_hyper_connection", self.hc, self.hidden_size, eps, device)
        self.mlp_hc = HyperConnection.load(w, f"{p}.mlp_hyper_connection", self.hc, self.hidden_size, eps, device)
        self.mixer = HyperConnection.load(w, f"{PREFIX}.hyper_connection_mixer", self.hc, self.hidden_size, eps, device, combine=False)
        self._attention_setup(w, f"{p}.self_attn", device, t, model.rope, precision, num_pages, padding_rows)
        self.router = w.get(f"{p}.mlp.gate.weight").to(device).contiguous()
        self.experts, self.topk, self.inter = t.num_experts, t.experts_per_token, t.moe_intermediate_size
        self.w3_experts = None
        if os.environ.get("HIBANA_MTP_W3_EXPERTS", "0") == "1":
            self.w3_experts = self._load_or_pack_w3_experts(w, p, device, t)
            self.gate_up = self.gate_up_scale = self.down = self.down_scale = None
        else:
            # Routed experts, fused [E, 2I, H] (gate rows then up rows) and [E, H, I]: stored FP8 with one
            # scale per expert matrix, upcast per token for the ten gathered experts (5.2 GB BF16 would not
            # fit beside the target on the GB10); loaded expert by expert to avoid a 3.4 GB host temporary.
            self.gate_up, self.gate_up_scale = self._fp8_experts(w, f"{p}.mlp.experts.gate_up_proj", device)
            self.down, self.down_scale = self._fp8_experts(w, f"{p}.mlp.experts.down_proj", device)
        self.shared_gate = w.get(f"{p}.mlp.shared_expert_gate.weight").to(device).float().reshape(1, -1)
        self.shared_gate_up = TrunkLinear.load(w, [f"{p}.mlp.shared_expert.gate_proj.weight", f"{p}.mlp.shared_expert.up_proj.weight"], device, precision)
        self.shared_down = TrunkLinear.load(w, [f"{p}.mlp.shared_expert.down_proj.weight"], device, precision)

    @staticmethod
    def _load_or_pack_w3_experts(w, p: str, device, t):
        from safetensors import safe_open
        from hibana.kernels import w3, w3_moe

        results_root = Path(os.environ.get("HIBANA_RESULTS", "/data"))
        cache_dir = results_root / "w3-checkpoints"
        custom_w3 = os.environ.get("HIBANA_MTP_W3_EXPERTS_PATH", "").strip()
        cache_path = Path(custom_w3) if custom_w3 else (cache_dir / f"mtp-experts-w3-{t.model_revision[:12]}-v1.pt")
        if custom_w3:
            print(f"  mtp: loading custom W3 routed experts from {cache_path}", flush=True)
        lv = _MTP_W3_CODEBOOK
        lut = w3.lut_of(lv)
        if cache_path.is_file():
            d = torch.load(cache_path, map_location=device, weights_only=True)
            return w3_moe.W3Experts(
                d["planes13"], d["scales13"], d["row13"],
                d["planes2"], d["scales2"], d["row2"],
                lv, lut, lv, lut,
            )

        E, I, H = t.num_experts, t.moe_intermediate_size, t.hidden_size
        two_i = 2 * I
        order = w3_moe.fc1_order(I, device)
        gu_name = f"{p}.mlp.experts.gate_up_proj"
        dn_name = f"{p}.mlp.experts.down_proj"
        p13_list, p2_list = [], []
        with safe_open(str(w.snap / w._map[gu_name]), framework="pt", device="cpu") as f_gu:
            gu_view = f_gu.get_slice(gu_name)
            for lo in range(0, E, 32):
                hi = min(E, lo + 32)
                gu = gu_view[lo:hi].to(device=device, dtype=torch.float32)
                # Checkpoint stores [gate; up]; w3_moe expects [up; gate] permuted by fc1_order.
                ug = torch.cat([gu[:, I:], gu[:, :I]], dim=1)[:, order].reshape((hi - lo) * two_i, H)
                c1, s1, r1 = _quantize_w3_coord(ug, lv)
                p13_list.append(w3.pack_codes(c1, s1, r1, lv, rows_per_chunk=two_i))
                del gu, ug, c1, s1, r1
        with safe_open(str(w.snap / w._map[dn_name]), framework="pt", device="cpu") as f_dn:
            dn_view = f_dn.get_slice(dn_name)
            for lo in range(0, E, 32):
                hi = min(E, lo + 32)
                dn = dn_view[lo:hi].to(device=device, dtype=torch.float32).reshape((hi - lo) * H, I)
                c2, s2, r2 = _quantize_w3_coord(dn, lv)
                p2_list.append(w3.pack_codes(c2, s2, r2, lv, rows_per_chunk=H))
                del dn, c2, s2, r2

        w13_s = w3.W3Weight(*(torch.cat([getattr(m, a) for m in p13_list]) for a in ("planes", "scales", "row_scale")), E * two_i, H, lv, lut)
        w2_s = w3.W3Weight(*(torch.cat([getattr(m, a) for m in p2_list]) for a in ("planes", "scales", "row_scale")), E * H, I, lv, lut)
        exps = w3_moe.W3Experts.from_stacked(w13_s, w2_s, E)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".pt.tmp")
            torch.save({
                "planes13": exps.planes13.cpu(), "scales13": exps.scales13.cpu(), "row13": exps.row13.cpu(),
                "planes2": exps.planes2.cpu(), "scales2": exps.scales2.cpu(), "row2": exps.row2.cpu(),
            }, tmp)
            tmp.replace(cache_path)
        except OSError:
            pass
        return exps

    @staticmethod
    def _fp8_experts(w, name: str, device) -> tuple[torch.Tensor, torch.Tensor]:
        from safetensors import safe_open
        shard = w._map[name]
        with safe_open(str(w.snap / shard), framework="pt", device="cpu") as handle:
            view = handle.get_slice(name)
            e, *rest = view.get_shape()
            out = torch.empty((e, *rest), dtype=torch.float8_e4m3fn, device=device)
            scale = torch.empty((e,), dtype=torch.float32, device=device)
            for i in range(e):
                m = view[i:i + 1][0].float()
                s = (m.abs().amax() / 448.0).clamp_min(1e-12)
                out[i].copy_((m / s).clamp(-448, 448).to(torch.float8_e4m3fn))
                scale[i] = s
        return out, scale

    @property
    def bytes(self) -> int:
        exp_bytes = self.w3_experts.bytes if self.w3_experts is not None else (self.gate_up.numel() + self.down.numel())
        weights = (self.fc_e.bytes + self.fc_h.bytes + self.attn.bytes + self.attn_hc.bytes + self.mlp_hc.bytes + self.mixer.bytes
                   + self.router.numel() * 2 + exp_bytes + self.shared_gate_up.bytes + self.shared_down.bytes)
        return weights + self.kv.bytes + self.draft_head.bytes

    # ---- pieces ----
    def _fuse(self, tokens: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        e = self.fc_e(self.norm_e(F.embedding(tokens, self.embed)))  # [T, H]
        h = self.fc_h(self.norm_h(hidden).view(-1, self.hc, self.hidden_size))  # [T, hc, H]
        return (h + e.unsqueeze(-2)).reshape(-1, self.hidden_width)

    def _moe(self, x: torch.Tensor) -> torch.Tensor:
        from hibana.kernels import flashnext_fused as fk
        ids, weights = fk.route_topk(x @ self.router.T, self.topk)
        shared = self.shared_down(self.shared_gate_up(x), act=fk.ACT_SILU_MUL)
        if self.w3_experts is not None:
            from hibana.kernels import w3_moe
            routed = w3_moe.w3_moe(self.w3_experts, x, ids, weights)
            return fk.moe_combine(routed, shared, x, self.shared_gate.reshape(-1))
        flat = ids.reshape(-1)
        # routed row r reads input row r // topk; the down projection applies silu_mul to its [gate | up] rows itself
        gu = fk.expert_gemv_fused(self.gate_up, self.gate_up_scale, x, flat, x_div=self.topk)  # [M*topk, 2I]
        y = fk.expert_gemv_fused(self.down, self.down_scale, gu, flat, act=fk.ACT_SILU_MUL)  # [M*topk, H]
        return fk.moe_combine_routed(y, weights, shared, x, self.shared_gate.reshape(-1))

    def _attention_input(self, u: torch.Tensor) -> torch.Tensor:
        return self.attn_hc.mix(u)[0]

    def _layer(self, u: torch.Tensor, positions: torch.Tensor, write_pages: torch.Tensor, wrapper) -> torch.Tensor:
        h, res = self.attn_hc.mix(u)
        a = self._attention(h, positions, write_pages, wrapper)
        u = self.attn_hc.combine(a, res)
        h, res = self.mlp_hc.mix(u)
        return self.mlp_hc.combine(self._moe(h), res)

    # ---- the vocabulary projection ----
    @torch.inference_mode()
    def logits(self, d: torch.Tensor) -> torch.Tensor:
        from hibana.distributed import all_gather
        return all_gather(self.lm_head(self.mixer.mix(d)[0]))  # the whole vocabulary on every rank

    def head_input(self, d: torch.Tensor) -> torch.Tensor:
        """What the vocabulary projection reads: the MTP's own mixer over the hyper stream."""
        return self.mixer.mix(d)[0]

    def set_draft_head(self, ids: torch.Tensor | None = None, fmt: str = "fp8", rescore: int = 0) -> None:
        """Draft through a head of its own (`proposers/draft_head.py`): over these token ids only
        (len(ids) rows of the shared lm_head instead of the vocabulary) and/or a 3-bit copy whose
        top `rescore` candidates the shared lm_head rescores."""
        from hibana.proposers.draft_head import ShortlistHead, VocabParallelHead
        if self.tensor_parallel:
            if ids is not None:
                raise ValueError("a reduced draft vocabulary (HIBANA_DRAFT_VOCAB) is not served tensor-parallel")
            self.draft_head = VocabParallelHead(self.lm_head, fmt, rescore)
            return
        self.draft_head = ShortlistHead(self.lm_head, ids, fmt, rescore)
