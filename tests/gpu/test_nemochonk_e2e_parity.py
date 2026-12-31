"""Black-box end-to-end numerical parity, MTP speculative decode, and HTTP serving
acceptance tests for NemoChonk-Nano-95B-A7B-Preview in Hibana.

Requires `HIBANA_RUN_GPU=1` and exclusive GPU (`flock ...`).
Each 95B profile (`reference`, `exact`, `fast`) runs inside a clean subprocess so
121.7 GiB UMA memory is 100% reclaimed between runs.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import httpx
import pytest
import torch
import torch.nn.functional as F

from hibana import target as targets
from hibana.engine import config
from hibana.engine.sampler import SamplingParams
from hibana.weights.mistral import drop_page_cache
from tests.gpu._nemochonk_helpers import (
    dequant_mxfp4 as _dequant_mxfp4,
    nemochonk_snapshot_or_skip as _nemochonk_snapshot_or_skip,
    ref_clamped_relu2 as _clamped_relu2,
    ref_rms_norm,
)

# ---------------------------------------------------------------------------
# Representative black-box prompt suite
# ---------------------------------------------------------------------------

PROMPTS = {
    "code": (
        "Write a Python function `binary_search(arr: list[int], target: int) -> int` "
        "that returns the index of `target` or -1 if missing."
    ),
    "math": (
        "Solve step by step: A train travels 180 km in 2 hours 15 minutes. "
        "What is its average speed in km/h and m/s?"
    ),
    "reasoning": (
        "Three boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. "
        "You pick one fruit from the Mixed box and get an Apple. Label all three boxes."
    ),
    "multilingual": (
        "Translate 'The weather in Tokyo is sunny and €12 for a café ticket' "
        "into Japanese and French."
    ),
}

_LONG_CONTEXT_FILLER = (
    "In distributed systems, consensus protocols like Raft and Paxos maintain replicated state "
    "machines across unreliable networks by separating leader election from log replication. "
)


def _mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def _long_context_prompt(tok, min_tokens: int = 2304) -> list[int]:
    """Build a deterministic >2048-token prompt with a needle near the start."""
    needle = "Remember this key: NEON-CAPYBARA-7429. "
    reps = 90
    while True:
        body = needle + (_LONG_CONTEXT_FILLER * reps) + "\nQuestion: What is the remembered key?"
        ids = tok.encode(f"<s>[INST]{body}[/INST]")
        if len(ids) >= min_tokens:
            return ids
        reps += 30


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _dequant_e8m0(scale_u8: torch.Tensor) -> torch.Tensor:
    return (scale_u8.to(torch.int32) << 23).view(torch.float32)


def _quant_dequant_ue8m0_block(x: torch.Tensor, block: int, amax_floor: float = 0.0) -> torch.Tensor:
    orig_shape = x.shape
    xg = x.float().reshape(-1, block)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    if amax_floor > 0.0:
        amax = amax.clamp_min(amax_floor)
    raw = amax / 448.0
    bits = raw.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = torch.where(raw == 0.0, torch.zeros_like(exp), torch.clamp(exp + round_up.to(torch.int32), max=254))
    scale = torch.where(e8m0 == 0, torch.zeros_like(raw), (e8m0 << 23).view(torch.float32))
    inv = torch.where(e8m0 == 0, torch.zeros_like(raw), ((254 - e8m0) << 23).view(torch.float32))
    return ((xg * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale).reshape(orig_shape)


def _rms_norm_fp32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return ref_rms_norm(x, w, eps).to(torch.bfloat16)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


class _ShardReader:
    """On-demand reader over consolidated safetensors shards with bounded tensor/expert LRU."""

    def __init__(self, snap: Path, device: torch.device):
        from safetensors import safe_open

        self.snap = snap
        self.device = device
        idx = json.loads((snap / "consolidated.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.shard_files = [snap / fname for fname in sorted(set(self.weight_map.values()))]
        self._handles = {
            p.name: safe_open(str(p), framework="pt", device="cpu")
            for p in self.shard_files
        }
        self._expert_cache: OrderedDict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()

    def get(self, name: str, device: torch.device | None = None) -> torch.Tensor:
        fname = self.weight_map[name]
        t = self._handles[fname].get_tensor(name)
        return t if device is None else t.to(device)

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def linear_bf16(self, prefix: str, x: torch.Tensor) -> torch.Tensor:
        """Compute `x @ W.T`, applying MXFP8 block-32 weight & dynamic activation quant when `qscale_weight` exists."""
        w = self.get(f"{prefix}.weight", x.device)
        if self.has(f"{prefix}.qscale_weight"):
            qs = self.get(f"{prefix}.qscale_weight", x.device)
            m, n = qs.shape
            bm, bn = w.shape[0] // m, w.shape[1] // n
            e8m0 = ((qs.float().view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
            qscale = _dequant_e8m0(e8m0)
            q = (w.float().view(m, bm, n, bn) / qscale.view(m, 1, n, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            w = (q.float().view(m, bm, n, bn) * qscale.view(m, 1, n, 1)).reshape_as(w).to(torch.bfloat16)
            x = _quant_dequant_ue8m0_block(x, 32).to(torch.bfloat16)
        return F.linear(x.to(torch.bfloat16), w.to(torch.bfloat16))

    def expert(self, layer_prefix: str, eid: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer_prefix, eid)
        if key in self._expert_cache:
            self._expert_cache.move_to_end(key)
            return self._expert_cache[key]
        p = f"{layer_prefix}.experts.{eid}"
        w1 = _dequant_mxfp4(self.get(f"{p}.w1.weight", self.device), self.get(f"{p}.w1.weight_scale", self.device)).to(torch.bfloat16)
        w2 = _dequant_mxfp4(self.get(f"{p}.w2.weight", self.device), self.get(f"{p}.w2.weight_scale", self.device)).to(torch.bfloat16)
        self._expert_cache[key] = (w1, w2)
        if len(self._expert_cache) > 512:
            self._expert_cache.popitem(last=False)
        return w1, w2

    def clear(self) -> None:
        self._expert_cache.clear()
        self._handles.clear()
        for p in self.shard_files:
            drop_page_cache(p)


class NemoChonkReference:
    """Standalone pure-PyTorch reference matching NemoChonk `params.json` semantics."""

    def __init__(self, snap: Path, device: str | torch.device = "cuda"):
        self.snap = snap
        self.device = torch.device(device)
        self.cfg = json.loads((snap / "params.json").read_text())
        self.reader = _ShardReader(snap, self.device)

    def _wide_read(self, streams: torch.Tensor, logit: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(logit.float()).to(streams.dtype).float().view(1, 3, 1)
        return (streams.unflatten(-1, (3, self.cfg["dim"])).float() * alpha).sum(dim=1).to(streams.dtype)

    def _wide_write(self, streams: torch.Tensor, update: torch.Tensor, prefix: str) -> torch.Tensor:
        w_logit = self.reader.get(f"{prefix}.writer.write_logit", self.device).float()
        r_logit = self.reader.get(f"{prefix}.writer.discount.retention_logit", self.device).float()
        max_forget = self.cfg["residual"]["wide_residual"]["retention"]["max_forget"]
        w = (2.0 * torch.sigmoid(w_logit)).view(1, 3, 1)
        r = (1.0 - max_forget * torch.sigmoid(-r_logit)).view(1, 3, 1)
        s = streams.unflatten(-1, (3, self.cfg["dim"])).float()
        return (s * r + update.float().unsqueeze(1) * w).to(streams.dtype).flatten(-2)

    def _gdp(self, prefix: str, x: torch.Tensor) -> torch.Tensor:
        gdp = self.cfg["gdp"]
        h_qk, k_dim, v_dim, u_n = gdp["n_qk_heads"], gdp["qk_head_dim"], gdp["v_head_dim"], gdp["num_householder"]
        q = self.reader.linear_bf16(f"{prefix}.wq", x)
        k = self.reader.linear_bf16(f"{prefix}.wk", x)
        v = self.reader.linear_bf16(f"{prefix}.wv", x)
        gate = self.reader.linear_bf16(f"{prefix}.wo_gate", x)
        decay = self.reader.linear_bf16(f"{prefix}.w_decay", x).float()
        beta_logits = self.reader.linear_bf16(f"{prefix}.w_beta", x).float()

        def _conv(inp: torch.Tensor, key: str) -> torch.Tensor:
            w = self.reader.get(f"{prefix}.{key}", self.device).float()
            if w.ndim == 2:
                w = w.unsqueeze(1)
            t_len = inp.shape[0]
            y = F.conv1d(inp.T.unsqueeze(0).float(), w, padding=3, groups=inp.shape[1])[..., :t_len]
            return F.silu(y.squeeze(0).T).to(torch.bfloat16)

        t_len = x.shape[0]
        q_c = _conv(q, "q_conv1d.weight")
        k_c = _conv(k, "k_conv1d.weight")
        v_c = _conv(v, "v_conv1d.weight")

        q_h = _l2norm(q_c.view(t_len, h_qk, k_dim), eps=1e-6)
        k_h = _l2norm(k_c.view(t_len, h_qk, u_n, k_dim), eps=1e-6)
        v_h = v_c.view(t_len, h_qk, u_n, v_dim).float()
        a_log = self.reader.get(f"{prefix}.decay.A_log", self.device).float()
        dt_bias = self.reader.get(f"{prefix}.decay.dt_bias", self.device).float()
        g_all = -torch.exp(a_log).unsqueeze(0) * F.softplus(decay + dt_bias.unsqueeze(0))
        beta_all = torch.sigmoid(beta_logits).view(t_len, h_qk, u_n)

        state = torch.zeros((h_qk, v_dim, k_dim), dtype=torch.float32, device=self.device)
        outs = torch.empty((t_len, h_qk, v_dim), dtype=torch.bfloat16, device=self.device)
        scale = k_dim ** -0.5
        for t in range(t_len):
            state = state * torch.exp(g_all[t]).view(h_qk, 1, 1)
            for u in range(u_n):
                ku = k_h[t, :, u, :]
                vu = v_h[t, :, u, :]
                bu = beta_all[t, :, u].unsqueeze(-1)
                pred = torch.einsum("hvk,hk->hv", state, ku)
                state = state + torch.einsum("hv,hk->hvk", bu * (vu - pred), ku)
            outs[t] = torch.einsum("hvk,hk->hv", state, q_h[t] * scale).to(torch.bfloat16)

        o_flat = outs.reshape(t_len, h_qk * v_dim)
        gated = (o_flat.float() * F.silu(gate.float())).view(t_len, h_qk, v_dim)
        o_norm_w = self.reader.get(f"{prefix}.o_norm.weight", self.device)
        if o_norm_w.numel() == v_dim:
            o_norm_w = o_norm_w.view(1, 1, v_dim)
        else:
            o_norm_w = o_norm_w.view(1, h_qk, v_dim)
        o_normed = _rms_norm_fp32(gated, o_norm_w, self.cfg["norm_eps"]).reshape(t_len, -1)
        return self.reader.linear_bf16(f"{prefix}.wo", o_normed)

    def _sparse_mqa(self, prefix: str, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[0]
        n_q, d_head = self.cfg["n_heads"], self.cfg["head_dim"]
        q = self.reader.linear_bf16(f"{prefix}.wq", x).view(t_len, n_q, d_head)
        k_raw = self.reader.linear_bf16(f"{prefix}.wk", x).view(t_len, d_head)
        v_raw = self.reader.linear_bf16(f"{prefix}.wv", x).view(t_len, d_head)
        # Model 528B packed FP8 KV cache (two 128-element groups per 256-dim vector).
        k = _quant_dequant_ue8m0_block(k_raw, 128)
        v = _quant_dequant_ue8m0_block(v_raw, 128)

        dsa = self.cfg["dsa"]
        topk = dsa["topk"]
        mask = torch.tril(torch.ones((t_len, t_len), dtype=torch.bool, device=self.device))
        if t_len > topk:
            qi_w = self.reader.get(f"{prefix}.indexer.q_input_norm.weight", self.device).float()
            qi_b = self.reader.get(f"{prefix}.indexer.q_input_norm.bias", self.device).float()
            kn_w = self.reader.get(f"{prefix}.indexer.k_norm.weight", self.device).float()
            kn_b = self.reader.get(f"{prefix}.indexer.k_norm.bias", self.device).float()
            x_ln = F.layer_norm(x.float(), (x.shape[-1],), qi_w, qi_b, dsa["norm_eps"]).to(torch.bfloat16)
            q_idx = self.reader.linear_bf16(f"{prefix}.indexer.wq_b", x_ln).view(t_len, dsa["n_heads"], dsa["head_dim"])
            k_idx_raw = self.reader.linear_bf16(f"{prefix}.indexer.wk", x).float()
            k_idx = F.layer_norm(k_idx_raw, (dsa["head_dim"],), kn_w, kn_b, dsa["norm_eps"])
            # Model UE8M0 FP8 indexer quantization (128-element head vectors).
            q_idx = _quant_dequant_ue8m0_block(q_idx, dsa["head_dim"])
            k_idx = _quant_dequant_ue8m0_block(k_idx, dsa["head_dim"], amax_floor=1e-4)
            w_idx = self.reader.linear_bf16(f"{prefix}.indexer.weights_proj", x).float() * (dsa["head_dim"] ** -0.5 * dsa["n_heads"] ** -0.5)
            raw_s = torch.einsum("thd,sd->ths", q_idx, k_idx)
            scores = (F.relu(raw_s) * w_idx.unsqueeze(-1)).sum(dim=1)
            scores = scores.masked_fill(~mask, float("-inf"))
            idx = torch.topk(scores, k=topk, dim=-1).indices
            sel_mask = torch.zeros_like(mask)
            sel_mask.scatter_(1, idx, True)
            mask = mask & sel_mask

        attn_logits = torch.einsum("thd,sd->hts", q.float(), k) * (d_head ** -0.5)
        attn_logits = attn_logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(attn_logits, dim=-1)
        out = torch.einsum("hts,sd->thd", probs, v).to(torch.bfloat16).reshape(t_len, n_q * d_head)
        return self.reader.linear_bf16(f"{prefix}.wo", out)

    def _moe(self, lp: str, normed_ffn: torch.Tensor, shortcut_raw: torch.Tensor) -> torch.Tensor:
        moe_cfg = self.cfg["moe"]
        pre_norm_w = self.reader.get(f"{lp}.shortcut_moe_pre_norm.weight", self.device)
        shortcut = _rms_norm_fp32(shortcut_raw, pre_norm_w, self.cfg["norm_eps"])

        shared_h = _clamped_relu2(self.reader.linear_bf16(f"{lp}.shared_experts.w1", normed_ffn), self.cfg["squared_relu_tanh_clamp_scale"])
        shared_out = self.reader.linear_bf16(f"{lp}.shared_experts.w2", shared_h)

        logits = self.reader.linear_bf16(f"{lp}.gate", shortcut).float()
        scores = torch.sigmoid(logits)
        bias = self.reader.get(f"{lp}.router_biases", self.device).float()
        choice = scores + bias.unsqueeze(0)
        topk_ids = torch.topk(choice, k=moe_cfg["num_experts_per_tok"], dim=-1).indices
        sel_scores = scores.gather(-1, topk_ids)
        weights = (sel_scores / sel_scores.sum(dim=-1, keepdim=True)) * moe_cfg["routed_scale"]

        latent_in = self.reader.linear_bf16(f"{lp}.routed_expert_down_proj", shortcut)
        m_tok, topk_n = latent_in.shape[0], moe_cfg["num_experts_per_tok"]
        use_mxfp8_act = m_tok > 64 or (m_tok * topk_n) > 1024
        if use_mxfp8_act:
            latent_in = _quant_dequant_ue8m0_block(latent_in, 32).to(torch.bfloat16)
        routed_latent = torch.zeros_like(latent_in, dtype=torch.float32)
        clamp_scale = self.cfg["squared_relu_tanh_clamp_scale"]
        for eid in torch.unique(topk_ids).tolist():
            tok_idx, k_pos = (topk_ids == eid).nonzero(as_tuple=True)
            w1, w2 = self.reader.expert(lp, int(eid))
            h = _clamped_relu2(F.linear(latent_in[tok_idx], w1), clamp_scale)
            if use_mxfp8_act:
                h = _quant_dequant_ue8m0_block(h, 32).to(torch.bfloat16)
            y = F.linear(h, w2).float()
            routed_latent.index_add_(0, tok_idx, y * weights[tok_idx, k_pos].unsqueeze(-1))

        exp_norm_w = self.reader.get(f"{lp}.routed_expert_norm.weight", self.device)
        routed_normed = _rms_norm_fp32(routed_latent, exp_norm_w, self.cfg["norm_eps"])
        routed_out = self.reader.linear_bf16(f"{lp}.routed_expert_up_proj", routed_normed)
        return (shared_out.float() + routed_out.float()).to(torch.bfloat16)

    @torch.inference_mode()
    def forward_last_logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Run all 40 decoder blocks over `token_ids` [T] and return FP32 logits [1, V] on CPU."""
        tok_emb = self.reader.get("tok_embeddings.weight", self.device)
        x = F.embedding(token_ids.to(self.device), tok_emb).to(torch.bfloat16)
        streams = x.repeat(1, 3)
        pattern = self.cfg["hybrid_layer_pattern"]
        eps = self.cfg["norm_eps"]
        clamp_scale = self.cfg["squared_relu_tanh_clamp_scale"]

        idx = 0
        while idx < len(pattern):
            ch = pattern[idx]
            assert ch in ("M", "*")
            lp = f"layers.{idx}"
            nxt = pattern[idx + 1] if idx + 1 < len(pattern) else None
            shortcut_raw = (
                self._wide_read(streams, self.reader.get(f"{lp}.shortcut_moe_reader.read_logit", self.device))
                if nxt == "E"
                else None
            )

            r_logit = self.reader.get(f"{lp}.attention_connection.reader.read_logit", self.device)
            norm_w = self.reader.get(f"{lp}.attention_norm.weight", self.device)
            normed = _rms_norm_fp32(self._wide_read(streams, r_logit), norm_w, eps)
            upd = self._gdp(f"{lp}.attention", normed) if ch == "M" else self._sparse_mqa(f"{lp}.attention", normed)
            streams = self._wide_write(streams, upd, f"{lp}.attention_connection")

            if nxt == "-":
                ffn_lp = f"layers.{idx + 1}"
                fr_logit = self.reader.get(f"{ffn_lp}.ffn_connection.reader.read_logit", self.device)
                fn_w = self.reader.get(f"{ffn_lp}.ffn_norm.weight", self.device)
                fnormed = _rms_norm_fp32(self._wide_read(streams, fr_logit), fn_w, eps)
                fh = _clamped_relu2(self.reader.linear_bf16(f"{ffn_lp}.ffn.ffn.w1", fnormed), clamp_scale)
                fupd = self.reader.linear_bf16(f"{ffn_lp}.ffn.ffn.w2", fh)
                streams = self._wide_write(streams, fupd, f"{ffn_lp}.ffn_connection")
                idx += 2
            elif nxt == "E":
                assert shortcut_raw is not None
                fr_logit = self.reader.get(f"{lp}.ffn_connection.reader.read_logit", self.device)
                fn_w = self.reader.get(f"{lp}.ffn_norm.weight", self.device)
                fnormed = _rms_norm_fp32(self._wide_read(streams, fr_logit), fn_w, eps)
                fupd = self._moe(lp, fnormed, shortcut_raw)
                streams = self._wide_write(streams, fupd, f"{lp}.ffn_connection")
                idx += 2
            else:
                idx += 1

        ro_logit = self.reader.get("wide_residual_readout.read_logit", self.device)
        final_w = self.reader.get("norm.weight", self.device)
        hidden = _rms_norm_fp32(self._wide_read(streams[-1:], ro_logit), final_w, eps)
        lm_w = self.reader.get("output.weight", self.device)
        return F.linear(hidden.to(torch.bfloat16), lm_w.to(torch.bfloat16)).float().cpu()


# ---------------------------------------------------------------------------
# Subprocess Workers (100% OS memory cleanup between Reference, exact, and fast)
# ---------------------------------------------------------------------------

def _apply_profile_config(profile: str, ssd_dir: str) -> tuple[dict, dict[str, str]]:
    from hibana.launch import preflight, settings as launch_settings

    resolved = launch_settings.resolve("nemochonk", profile=profile, env={}).values
    b_raw = resolved.get("HIBANA_MOE_BUDGET", "0")
    p_str, b_str = b_raw.split(":", 1) if ":" in b_raw else ("0", b_raw)
    w3_decode = resolved.get("HIBANA_W3_DECODE", "0") == "1"
    w3_checkpoint = config.current().w3_checkpoint
    if w3_decode and not w3_checkpoint:
        w3_path = preflight.ensure_w3(launch_settings.resolve("nemochonk", profile=profile), fetch=False)
        w3_checkpoint = str(w3_path) if w3_path is not None else None
    overrides = dict(
        target="nemochonk", profile=profile, kv_format="fp8", ssd=True, ssd_dir=ssd_dir, ssd_gib=2.0, max_batch=4, max_context=8192,
        w3_decode=w3_decode, w3_checkpoint=w3_checkpoint, nemochonk_lm_head=resolved.get("HIBANA_NEMOCHONK_LM_HEAD", "bf16"),
        nemochonk_trunk=resolved.get("HIBANA_NEMOCHONK_TRUNK", "nf12"), draft_head=resolved.get("HIBANA_DRAFT_HEAD", "w3"),
        draft_head_rescore=int(resolved.get("HIBANA_DRAFT_HEAD_RESCORE", "16")), device_accept=resolved.get("HIBANA_DEVICE_ACCEPT", "0") == "1",
        mtp_sample=resolved.get("HIBANA_MTP_SAMPLE", "0") == "1", accept_default=resolved.get("HIBANA_ACCEPT_DEFAULT", "off"),
        accept_soft=float(resolved.get("HIBANA_ACCEPT_SOFT", "0")), accept_soft_gate=resolved.get("HIBANA_ACCEPT_SOFT_GATE", "off"),
        moe_keep=int(resolved.get("HIBANA_MOE_KEEP", "0")), moe_budget_per_request=int(p_str), moe_budget=int(b_str),
        spec_depths=resolved.get("HIBANA_SPEC_DEPTHS", ""), spec_step_cost=float(resolved.get("HIBANA_SPEC_STEP_COST", "0.0")),
        spec_adaptive_batch=int(resolved.get("HIBANA_SPEC_ADAPTIVE_BATCH", "0")),
        stable_numerics=resolved.get("HIBANA_STABLE_NUMERICS", "0") == "1",
    )
    return overrides, resolved

def _worker_reference(snap: Path, prompt_tokens: dict[str, list[int]], out_pt: Path) -> None:
    ref = NemoChonkReference(snap, device="cuda")
    try:
        torch.save({k: ref.forward_last_logits(torch.tensor(tids, dtype=torch.long)) for k, tids in prompt_tokens.items()}, out_pt)
    finally:
        ref.reader.clear()
        del ref


def _worker_profile(profile: str, snap: Path, prompt_tokens: dict[str, list[int]], ref_pt: Path, ssd_dir: str, out_json: Path) -> None:
    from hibana.api.server import create_app
    from hibana.api.validation import parse_accept_default
    from hibana.cache.spec_budget import SpecConfig
    from hibana.engine.executor import Executor
    from hibana.engine.grammar import Grammars
    from hibana.engine.loop import EngineLoop
    from hibana.engine.scheduler import Scheduler

    target = targets.get("nemochonk")
    tok, tmpl = target.tokenizer(snap), target.chat_template(snap)
    ref_logits: dict[str, torch.Tensor] = torch.load(ref_pt, map_location="cpu")
    overrides, resolved = _apply_profile_config(profile, ssd_dir)
    mem_before = _mem_available_gib()
    results: dict = {"profile": profile, "mem_before_gib": round(mem_before, 2), "parity": {}, "mtp": {}, "ssd": {}, "http": {}}

    with config.using(config.current().replace(**overrides)):
        model = targets.load_model(target, snap)
        torch.cuda.empty_cache()
        ex = Executor(model, log=print, max_batch=4, max_context=8192,
                      spec_config=SpecConfig("mtp", int(resolved.get("HIBANA_SPEC", "3")), "reconstruct", "bf16", None))
        ex.capture_graphs(log=print)
        ex.warmup(log=print)
        ex.enable_ssd_tier(log=print)
        if ex.cache.ssd is not None:
            ex.cache.ssd.min_tokens = ex.cache.ssd.min_hit = 1
        results["mem_after_gib"] = round(_mem_available_gib(), 2)

        for key, tids in prompt_tokens.items():
            ex.flush_cache()
            req = ex.admit(tids, SamplingParams(max_new_tokens=1, temperature=0.0))
            try:
                chunk, hibana_logits = ex.profile.solo_chunk_size or len(tids), None
                while not req.prefill_done:
                    step = min(chunk, req.prefill_len - req.prefill_pos)
                    batch = ex._prepare_single_prefill(req, step)
                    with torch.inference_mode():
                        out = model.forward(batch.ids, batch.context)
                        if req.prefill_pos + batch.chunks[0][1] == req.prefill_len:
                            hibana_logits = model.logits(out["norm"][-1:]).float().cpu()
                    ex._finish_single_prefill(batch, out)
            finally:
                ex.release(req)
                ex.flush_cache()
            ref_l = ref_logits[key]
            top5_h = set(torch.topk(hibana_logits[0], k=5).indices.tolist())
            top5_r = set(torch.topk(ref_l[0], k=5).indices.tolist())
            results["parity"][key] = {
                "cos_sim": round(_cosine(hibana_logits, ref_l), 6),
                "hib_top1": int(hibana_logits.argmax(-1).item()),
                "ref_top1": int(ref_l.argmax(-1).item()),
                "top5_overlap": len(top5_h & top5_r),
                "dtype": str(hibana_logits.dtype),
                "finite": bool(torch.isfinite(hibana_logits).all()),
            }

        ex.flush_cache()
        before_free = (ex.kv_pool.free_count, ex.state_pool.free_count)
        code_ids = prompt_tokens["code"]
        atk, am = parse_accept_default(resolved.get("HIBANA_ACCEPT_DEFAULT", "off"))
        params = SamplingParams(max_new_tokens=32, temperature=0.0, accept_top_k=atk, accept_margin=am)
        ex.spec.reset_stats()
        mtp_req = ex.generate(code_ids, params)
        stats = ex.spec.stats()
        base_ids = None
        if profile == "exact":
            saved_spec, ex.spec = ex.spec, None
            try:
                ex.flush_cache()
                base_ids = ex.generate(code_ids, params).output_ids
            finally:
                ex.spec = saved_spec
        ex.flush_cache()
        ex.ledger.check_floor()
        results["mtp"] = {
            "output_len": len(mtp_req.output_ids), "rounds": stats.get("rounds", 0),
            "tokens_per_round": stats.get("tokens_per_round", 0.0),
            "matches_spec0": (mtp_req.output_ids == base_ids) if base_ids is not None else None,
            "pools_restored": before_free == (ex.kv_pool.free_count, ex.state_pool.free_count),
        }

        base_long = prompt_tokens["long_context"]
        full_long = base_long + tok.encode(" Summarize in one sentence.")
        saved_cache, ex.cache = ex.cache, None
        cold_req = ex.generate(full_long, SamplingParams(max_new_tokens=16, temperature=0.0))
        ex.cache = saved_cache
        ex.flush_cache()
        warm_req = ex.admit(base_long, SamplingParams(max_new_tokens=4, temperature=0.0))
        ex.prefill_batch([(warm_req, warm_req.prefill_len - warm_req.prefill_pos)])
        while not warm_req.finished:
            ex.decode_step([warm_req])
        ex.release(warm_req)
        persisted = ex.persist_prefixes(log=None) if (ex.cache is not None and ex.cache.ssd is not None) else 0
        while ex.cache is not None and ex.cache.ssd is not None and not ex.prefetch(full_long):
            ex.await_restore()
            ex.cache_step()
        resumed_req = ex.generate(full_long, SamplingParams(max_new_tokens=16, temperature=0.0))
        ex.flush_cache()
        results["ssd"] = {"persisted": persisted, "first_token_match": resumed_req.output_ids[:1] == cold_req.output_ids[:1], "pools_restored": before_free == (ex.kv_pool.free_count, ex.state_pool.free_count)}

        grammars = Grammars.from_tokenizer(tok._tok, target.vocab_size, target.stop_token_ids)
        loop = EngineLoop(Scheduler(ex), grammars=grammars)
        loop.start()
        app = create_app(loop, tok, tmpl, {"target": "nemochonk", "model_path": target.model_id, "context_length": 8192}, grammars=grammars)
        async def run_http() -> dict:
            http_res: dict = {}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test", timeout=120.0) as client:
                for stream in (False, True):
                    r1 = await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": PROMPTS["reasoning"]}], "reasoning_effort": "high", "max_tokens": 64, "temperature": 0.0, "stream": stream})
                    assert r1.status_code == 200
                    if not stream:
                        http_res["chat_nonstream_ok"] = bool(r1.json()["choices"][0]["message"].get("reasoning_content") or r1.json()["choices"][0]["message"].get("content"))
                    else:
                        http_res["chat_stream_events"] = sum(1 for ln in r1.text.splitlines() if ln.startswith("data: {"))
                    rg = await client.post("/generate", json={"text": f"<s>[INST]{PROMPTS['multilingual']}[/INST]", "sampling_params": {"max_new_tokens": 24, "temperature": 0.0}, "stream": stream})
                    assert rg.status_code == 200
                    if not stream:
                        b = rg.json()
                        http_res["generate_nonstream"] = {"n_out": len(b["output_ids"]), "spec_verify_ct": b["meta_info"]["spec_verify_ct"], "spec_tokens_per_round": b["meta_info"]["spec_tokens_per_round"]}
                    else:
                        ev = [json.loads(ln.removeprefix("data: ")) for ln in rg.text.splitlines() if ln.startswith("data: {")]
                        http_res["generate_stream_n_out"] = len(ev[-1]["output_ids"]) if ev else 0
                rj = await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Return the capital of France."}], "response_format": {"type": "json_schema", "json_schema": {"name": "cap", "schema": {"type": "object", "properties": {"capital": {"type": "string"}, "country": {"type": "string"}}, "required": ["capital", "country"], "additionalProperties": False}}}, "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 48, "temperature": 0.0})
                assert rj.status_code == 200
                http_res["json_keys"] = sorted(json.loads(rj.json()["choices"][0]["message"]["content"]).keys())
                rtc = await client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Check the weather in Paris."}], "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 48, "temperature": 0.0})
                assert rtc.status_code == 200
                ch = rtc.json()["choices"][0]
                http_res["tool_call"] = {"finish_reason": ch["finish_reason"], "name": ch["message"]["tool_calls"][0]["function"]["name"], "args": json.loads(ch["message"]["tool_calls"][0]["function"]["arguments"])}
            return http_res
        try:
            results["http"] = asyncio.run(run_http())
        finally:
            loop.drain(5)
            loop.thread.join(timeout=10)
            ex.flush_cache()
    out_json.write_text(json.dumps(results, indent=2) + "\n")


@pytest.fixture(scope="module")
def e2e_results(tmp_path_factory) -> dict:
    target, snap = _nemochonk_snapshot_or_skip()
    tok = target.tokenizer(snap)
    work = tmp_path_factory.mktemp("nemochonk_e2e")
    prompt_tokens = {k: tok.encode(f"<s>[INST]{v}[/INST]") for k, v in PROMPTS.items()}
    prompt_tokens["long_context"] = _long_context_prompt(tok, min_tokens=2304)
    tokens_json, ref_pt = work / "prompts.json", work / "ref_logits.pt"
    tokens_json.write_text(json.dumps(prompt_tokens))

    def _run_sub(code: str) -> None:
        env = {**os.environ, "PYTHONPATH": f"{Path(__file__).resolve().parents[2]}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}
        assert subprocess.run([sys.executable, "-c", code], env=env, check=False).returncode == 0

    _run_sub(f"import json; from pathlib import Path; from tests.gpu.test_nemochonk_e2e_parity import _worker_reference; _worker_reference(Path({str(snap)!r}), json.loads(Path({str(tokens_json)!r}).read_text()), Path({str(ref_pt)!r}))")
    out: dict = {}
    for profile in ("exact", "fast"):
        out_json = work / f"res_{profile}.json"
        _run_sub(f"import json; from pathlib import Path; from tests.gpu.test_nemochonk_e2e_parity import _worker_profile; _worker_profile({profile!r}, Path({str(snap)!r}), json.loads(Path({str(tokens_json)!r}).read_text()), Path({str(ref_pt)!r}), {str(work / f'ssd_{profile}')!r}, Path({str(out_json)!r}))")
        out[profile] = json.loads(out_json.read_text())
    return out

@pytest.mark.parametrize("profile", ["exact", "fast"])
@pytest.mark.parametrize("prompt_key", ["code", "math", "reasoning", "multilingual", "long_context"])
def test_e2e_logit_parity_against_reference(e2e_results, profile: str, prompt_key: str):
    row = e2e_results[profile]["parity"][prompt_key]
    # exact: BF16/NF12 trunk + MXFP4 experts + BF16 LM head (>= 0.97, exact top-1, top-5 overlap >= 4);
    # fast: calibrated 3-bit W3-GPTQ mixers/experts/LM head + 6/24:128 expert sharing (>= 0.88, top-5 overlap >= 3).
    assert (
        row["dtype"] == "torch.float32"
        and row["finite"] is True
        and row["cos_sim"] >= (0.97 if profile == "exact" else 0.88)
        and row["top5_overlap"] >= (4 if profile == "exact" else 3)
    )
    if profile == "exact":
        assert row["hib_top1"] == row["ref_top1"]

@pytest.mark.parametrize("profile", ["exact", "fast"])
def test_profile_mtp_ssd_and_http(e2e_results, profile: str):
    mtp, ssd, h = e2e_results[profile]["mtp"], e2e_results[profile]["ssd"], e2e_results[profile]["http"]
    assert mtp["output_len"] > 0 and mtp["rounds"] > 0 and mtp["tokens_per_round"] > 1.0 and mtp["pools_restored"] is True
    assert profile != "exact" or mtp["matches_spec0"] is True
    assert ssd["persisted"] > 0 and ssd["first_token_match"] is True and ssd["pools_restored"] is True
    assert h["chat_nonstream_ok"] is True and h["chat_stream_events"] >= 1 and h["generate_stream_n_out"] > 0
    assert h["generate_nonstream"]["spec_verify_ct"] >= 1 and h["generate_nonstream"]["spec_tokens_per_round"] >= 1.0
    assert h["json_keys"] == ["capital", "country"] and h["tool_call"]["finish_reason"] == "tool_calls" and h["tool_call"]["name"] == "get_weather" and "city" in h["tool_call"]["args"]

def test_nemochonk_launch_profiles_and_tools_smoke():
    from hibana.launch import settings as launch_settings
    exact, fast = launch_settings.resolve("nemochonk", profile="exact", env={}).values, launch_settings.resolve("nemochonk", profile="fast", env={}).values
    assert exact["HIBANA_SPEC"] == "3" and exact["HIBANA_NEMOCHONK_TRUNK"] == "nf12" and exact["HIBANA_DRAFT_HEAD"] == "w2"
    assert (
        fast["HIBANA_SPEC"] == "6"
        and fast["HIBANA_NEMOCHONK_TRUNK"] == "fp8"
        and fast["HIBANA_NEMOCHONK_LM_HEAD"] == "w3"
        and fast["HIBANA_W3_DECODE"] == "1"
        and fast["HIBANA_DRAFT_HEAD"] == "w2"
        and fast["HIBANA_DRAFT_HEAD_RESCORE"] == "16"
        and fast["HIBANA_MOE_KEEP"] == "6"
        and fast["HIBANA_MOE_BUDGET"] == "24:128"
    )
    assert subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "tools" / "evaluate.py"), "--help"], capture_output=True, text=True).returncode == 0
