"""Shared synthetic targets, model/pool/MTP builders, and quant/ref helpers for NemoChonk GPU tests."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from hibana import target as targets
from hibana.cache.kv_pool import KvPool
from hibana.cache.state_pool import StatePool
from hibana.engine import config as engine_config
from hibana.kernels.dsa_indexer import INDEX_TOPK
from hibana.kernels.mxfp8 import Mxfp8Linear, e8m0_to_f32, quantize_mxfp8
from hibana.model.nemochonk.config import parse_hybrid_layer_pattern
from hibana.model.nemochonk.model import NemoChonk
from hibana.target import NEMOCHONK


def make_small_target(
    pattern: str = "M-*E",
    max_context: int = 2500,
    *,
    hidden_size: int = 256,
    vocab_size: int = 512,
    num_experts: int = 16,
    experts_per_token: int = 4,
    moe_intermediate_size: int = 128,
    moe_latent_size: int = 128,
    indexer_budget: int = INDEX_TOPK,
    name: str = "nemochonk-synth",
):
    layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    return replace(
        NEMOCHONK,
        name=name,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_layers=len(layer_types),
        layer_types=layer_types,
        ffn_layer_types=ffn_layer_types,
        num_attention_heads=16,
        num_kv_heads=1,
        head_dim=256,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_conv_kernel=4,
        linear_num_householder=3,
        vocab_size=vocab_size,
        max_position_embeddings=max_context,
        num_experts=num_experts,
        experts_per_token=experts_per_token,
        moe_intermediate_size=moe_intermediate_size,
        moe_latent_size=moe_latent_size,
        shared_expert_intermediate_size=moe_intermediate_size,
        indexer_budget=indexer_budget,
        indexer_n_heads=4,
        indexer_head_dim=128,
    )


def rand_bf16(shape, std: float = 0.05, device: str | torch.device = "cuda") -> torch.Tensor:
    return (torch.randn(shape, device=device, dtype=torch.float32) * std).to(torch.bfloat16)


def pack_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shape, k = w.shape, w.shape[-1]
    wg = w.float().reshape(*shape[:-1], k // 32, 32)
    raw = wg.abs().amax(dim=-1) / 6.0
    bits = raw.view(torch.int32)
    exp, mant = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = torch.where(raw == 0.0, torch.zeros_like(exp), torch.clamp(exp + round_up.to(torch.int32), max=254))
    inv = torch.where(e8m0 == 0, torch.zeros_like(raw), ((254 - e8m0) << 23).view(torch.float32))
    scaled = wg * inv[..., None]
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w.device)
    idx = (scaled.abs()[..., None] - levels).abs().argmin(dim=-1).to(torch.uint8)
    nibbles = (((scaled < 0).to(torch.uint8) << 3) | idx).reshape(*shape[:-1], k // 2, 2)
    return nibbles[..., 0] | (nibbles[..., 1] << 4), e8m0.to(torch.uint8)


def dequant_mxfp4(packed: torch.Tensor, e8m0: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                       device=packed.device, dtype=torch.float32)
    vals = torch.stack([lut[(packed & 0xF).long()], lut[((packed >> 4) & 0xF).long()]], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    scale = torch.where(e8m0 == 0, torch.zeros((), device=packed.device), (e8m0.to(torch.int32) << 23).view(torch.float32))
    return (vals.reshape(*packed.shape[:-1], packed.shape[-1] * 2 // 32, 32) * scale[..., None]).reshape_as(vals)


def ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def ref_clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    return torch.relu((clamp_scale * torch.tanh(x.float() / clamp_scale)).to(torch.bfloat16)).square()


def init_random_nemochonk(target, device: str | torch.device = "cuda", seed: int = 1234, *, fp8_lm_head: bool = False) -> NemoChonk:
    torch.manual_seed(seed)
    with engine_config.using(engine_config.current().replace(nemochonk_lm_head="fp8" if fp8_lm_head else "bf16")):
        model = NemoChonk(target=target, device=device).to(device)
    h = target.hidden_size
    model.tok_embeddings.data.copy_(rand_bf16((target.vocab_size, h), 0.1, device))
    model.norm.data.copy_((1.0 + torch.randn(h, device=device) * 0.05).to(torch.bfloat16))
    out_w = rand_bf16((target.vocab_size, h), 0.05, device)
    if fp8_lm_head:
        model.lm_head = Mxfp8Linear.from_bf16(out_w)
    else:
        model.output_weight.data.copy_(out_w)
    model.wide_residual_readout.logits.data.copy_(torch.randn(3, device=device) * 0.2)
    for blk in model.layers:
        blk.attention_norm.data.copy_((1.0 + torch.randn(h, device=device) * 0.05).to(torch.bfloat16))
        for p in (blk.attention_connection.read_logits, blk.attention_connection.write_logits, blk.attention_connection.retention_logits):
            p.data.copy_(torch.randn(3, device=device) * 0.2)
        if blk.layer_type == "linear_attention":
            g = blk.mixer
            for p, s in ((g.qkv_weight, 0.05), (g.z_weight, 0.05), (g.w_decay_beta, 0.05), (g.conv_weight, 0.08), (g.dt_bias, 0.1), (g.out_weight, 0.05)):
                p.data.copy_(rand_bf16(p.shape, s, device))
            g.A_log.data.copy_(torch.randn(g.num_v_heads, device=device) * 0.3 - 1.0)
            g.o_norm_weight.data.copy_((1.0 + torch.randn(g.output_dim, device=device) * 0.05).to(torch.bfloat16))
        else:
            a, ix = blk.mixer, blk.mixer.indexer
            for attr, (r, c) in (("wq", (a.num_heads * a.head_dim, h)), ("wk", (a.num_kv_heads * a.head_dim, h)),
                                 ("wv", (a.num_kv_heads * a.head_dim, h)), ("wo", (h, a.num_heads * a.head_dim))):
                setattr(a, attr, Mxfp8Linear.from_bf16(rand_bf16((r, c), 0.05, device)))
            ix.wq_b = Mxfp8Linear.from_bf16(rand_bf16((ix.n_heads * ix.head_dim, h), 0.05, device))
            ix.wk_weights_proj.data.copy_(rand_bf16(ix.wk_weights_proj.shape, 0.05, device))
            for nw in (ix.q_input_norm_weight, ix.k_norm_weight):
                nw.data.copy_((1.0 + torch.randn_like(nw.float()) * 0.05).to(torch.bfloat16))
            for nb in (ix.q_input_norm_bias, ix.k_norm_bias):
                nb.data.copy_(rand_bf16(nb.shape, 0.02, device))
        if blk.ffn_connection is not None:
            blk.ffn_norm.data.copy_((1.0 + torch.randn(h, device=device) * 0.05).to(torch.bfloat16))
            for p in (blk.ffn_connection.read_logits, blk.ffn_connection.write_logits, blk.ffn_connection.retention_logits):
                p.data.copy_(torch.randn(3, device=device) * 0.2)
        if blk.dense_ffn is not None:
            blk.dense_ffn.w1 = Mxfp8Linear.from_bf16(rand_bf16((target.intermediate_size, h), 0.05, device))
            blk.dense_ffn.w2 = Mxfp8Linear.from_bf16(rand_bf16((h, target.intermediate_size), 0.05, device))
        if blk.shortcut_moe is not None:
            moe = blk.shortcut_moe
            moe.shortcut_moe_reader.logits.data.copy_(torch.randn(3, device=device) * 0.2)
            moe.shortcut_moe_pre_norm.data.copy_((1.0 + torch.randn(h, device=device) * 0.05).to(torch.bfloat16))
            moe.routed_expert_norm.data.copy_((1.0 + torch.randn(moe.latent_size, device=device) * 0.05).to(torch.bfloat16))
            for p in (moe.gate_weight, moe.routed_expert_down_proj, moe.routed_expert_up_proj):
                p.data.copy_(rand_bf16(p.shape, 0.05, device))
            moe.router_biases.data.copy_(torch.linspace(-2.0, 2.0, moe.num_experts, device=device))
            moe.w1, moe.s1 = pack_mxfp4(rand_bf16((moe.num_experts, moe.moe_intermediate_size, moe.latent_size), 0.05, device))
            moe.w2, moe.s2 = pack_mxfp4(rand_bf16((moe.num_experts, moe.latent_size, moe.moe_intermediate_size), 0.05, device))
            moe.shared_experts.w1 = Mxfp8Linear.from_bf16(rand_bf16((target.shared_expert_intermediate_size, h), 0.05, device))
            moe.shared_experts.w2 = Mxfp8Linear.from_bf16(rand_bf16((h, target.shared_expert_intermediate_size), 0.05, device))
    return model.eval()


def make_pools(model: NemoChonk, num_pages: int = 512, num_slots: int = 8, padding_rows: int = 16) -> tuple[KvPool, StatePool]:
    kv_pool = KvPool(num_pages, model.device, target=model.target, padding_rows=padding_rows)
    model.register_pages(kv_pool)
    state_pool = StatePool(num_slots, model.device, target=model.target)
    model.register_state(state_pool)
    return kv_pool, state_pool


def make_mtp_weights(target, *, seed: int = 42, scale: float = 0.04) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    h, e, inter, lat = target.hidden_size, target.num_experts, target.moe_intermediate_size, target.moe_latent_size
    nq, nkv = target.num_attention_heads * target.head_dim, target.num_kv_heads * target.head_dim
    ixh, ixd = target.indexer_n_heads, target.indexer_head_dim
    bf = lambda s: (torch.randn(s, generator=g) * scale).to(torch.bfloat16)
    nw = lambda d: (1.0 + torch.randn(d, generator=g) * 0.05).to(torch.bfloat16)
    w: dict[str, torch.Tensor] = {
        "mtp_norm_e.weight": nw(h), "mtp_norm_h.weight": nw(h), "mtp_norm.weight": nw(h),
        "mtp_layers.0.attention_norm.weight": nw(h), "mtp_layers.0.ffn_norm.weight": nw(h),
        "mtp_layers.0.attention.indexer.wk.weight": bf((ixd, h)), "mtp_layers.0.attention.indexer.weights_proj.weight": bf((ixh, h)),
        "mtp_layers.0.attention.indexer.q_input_norm.weight": nw(h), "mtp_layers.0.attention.indexer.q_input_norm.bias": bf((h,)),
        "mtp_layers.0.attention.indexer.k_norm.weight": nw(ixd), "mtp_layers.0.attention.indexer.k_norm.bias": bf((ixd,)),
        "mtp_layers.0.shortcut_moe_pre_norm.weight": nw(h), "mtp_layers.0.gate.weight": (torch.randn((e, h), generator=g) * 0.1).to(torch.bfloat16),
        "mtp_layers.0.router_biases": torch.linspace(-2.0, 2.0, e),
        "mtp_layers.0.routed_expert_down_proj.weight": bf((lat, h)), "mtp_layers.0.routed_expert_norm.weight": nw(lat),
        "mtp_layers.0.routed_expert_up_proj.weight": bf((h, lat)),
    }
    for p, r, c in (("mtp_linear", h, 2 * h), ("mtp_layers.0.attention.wq", nq, h), ("mtp_layers.0.attention.wk", nkv, h),
                    ("mtp_layers.0.attention.wv", nkv, h), ("mtp_layers.0.attention.wo", h, nq),
                    ("mtp_layers.0.attention.indexer.wq_b", ixh * ixd, h), ("mtp_layers.0.shared_experts.w1", inter, h),
                    ("mtp_layers.0.shared_experts.w2", h, inter)):
        wb = bf((r, c))
        _, e8m0 = quantize_mxfp8(wb.cuda(), swizzled=False)
        w[f"{p}.weight"], w[f"{p}.qscale_weight"] = wb, e8m0_to_f32(e8m0).cpu()
    p1, s1 = pack_mxfp4((torch.randn((e, inter, lat), generator=g) * scale).cuda())
    p2, s2 = pack_mxfp4((torch.randn((e, lat, inter), generator=g) * scale).cuda())
    for i in range(e):
        w[f"mtp_layers.0.experts.{i}.w1.weight"], w[f"mtp_layers.0.experts.{i}.w1.weight_scale"] = p1[i].cpu(), s1[i].cpu()
        w[f"mtp_layers.0.experts.{i}.w2.weight"], w[f"mtp_layers.0.experts.{i}.w2.weight_scale"] = p2[i].cpu(), s2[i].cpu()
    return w


def nemochonk_snapshot_or_skip() -> tuple[object, Path]:
    try:
        target = targets.get("nemochonk")
        snap = target.snapshot_dir(engine_config.current().hf_cache or Path.home() / ".cache" / "huggingface")
    except Exception as exc:
        pytest.skip(f"nemochonk snapshot unavailable: {exc}")
    if len(list(snap.glob("consolidated-*-of-*.safetensors"))) < 4:
        pytest.skip(f"NemoChonk shards incomplete in {snap}")
    return target, snap
