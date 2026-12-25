"""Lifecycle tests for NemoChonk speculative decoding (Executor, RadixCache, SsdTier, SpecDecoder, ShortlistHead, cancellation, retraction, SSD restore > 2048)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from hibana.cache.spec_budget import SpecConfig
from hibana.engine import config
from hibana.engine.depth import AcceptanceDepth, BatchDepth
from hibana.engine.executor import Executor
from hibana.engine.sampler import SamplingParams
from hibana.kernels.mxfp8 import e8m0_to_f32, quantize_mxfp8
from hibana.target import Target
from tests.gpu._nemochonk_helpers import init_random_nemochonk, make_small_target, pack_mxfp4

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _build_synthetic_model_and_mtp_snap(target: Target, snap_dir: Path, *, seed: int = 303):
    model = init_random_nemochonk(target, device="cuda", seed=seed)
    snap_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    h, e, inter, lat = target.hidden_size, target.num_experts, target.moe_intermediate_size, target.moe_latent_size
    nq, nkv, (idx_h, idx_d) = target.num_attention_heads * target.head_dim, target.num_kv_heads * target.head_dim, (target.indexer_n_heads, target.indexer_head_dim)
    bf = lambda sh, s=0.04: (torch.randn(sh, generator=g) * s).to(torch.bfloat16)
    norm_w = lambda sz: (1.0 + torch.randn(sz, generator=g) * 0.05).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "mtp_norm_e.weight": norm_w(h), "mtp_norm_h.weight": norm_w(h), "mtp_norm.weight": norm_w(h),
        "mtp_layers.0.attention_norm.weight": norm_w(h), "mtp_layers.0.ffn_norm.weight": norm_w(h),
        "mtp_layers.0.attention.indexer.wk.weight": bf((idx_d, h)), "mtp_layers.0.attention.indexer.weights_proj.weight": bf((idx_h, h)),
        "mtp_layers.0.attention.indexer.q_input_norm.weight": norm_w(h), "mtp_layers.0.attention.indexer.q_input_norm.bias": bf((h,)),
        "mtp_layers.0.attention.indexer.k_norm.weight": norm_w(idx_d), "mtp_layers.0.attention.indexer.k_norm.bias": bf((idx_d,)),
        "mtp_layers.0.shortcut_moe_pre_norm.weight": norm_w(h), "mtp_layers.0.gate.weight": bf((e, h), 0.1),
        "mtp_layers.0.router_biases": (torch.randn((e,), generator=g) * 0.02).to(torch.float32),
        "mtp_layers.0.routed_expert_down_proj.weight": bf((lat, h)), "mtp_layers.0.routed_expert_norm.weight": norm_w(lat), "mtp_layers.0.routed_expert_up_proj.weight": bf((h, lat)),
    }
    for prefix, out_f, in_f in (("mtp_linear", h, 2*h), ("mtp_layers.0.attention.wq", nq, h), ("mtp_layers.0.attention.wk", nkv, h),
                                 ("mtp_layers.0.attention.wv", nkv, h), ("mtp_layers.0.attention.wo", h, nq), ("mtp_layers.0.attention.indexer.wq_b", idx_h*idx_d, h),
                                 ("mtp_layers.0.shared_experts.w1", inter, h), ("mtp_layers.0.shared_experts.w2", h, inter)):
        w_bf = bf((out_f, in_f))
        tensors[f"{prefix}.weight"], tensors[f"{prefix}.qscale_weight"] = w_bf, e8m0_to_f32(quantize_mxfp8(w_bf.cuda(), swizzled=False)[1]).cpu()
    p1, s1 = pack_mxfp4(bf((e, inter, lat)).cuda())
    p2, s2 = pack_mxfp4(bf((e, lat, inter)).cuda())
    for i in range(e):
        tensors[f"mtp_layers.0.experts.{i}.w1.weight"], tensors[f"mtp_layers.0.experts.{i}.w1.weight_scale"] = p1[i].cpu(), s1[i].cpu()
        tensors[f"mtp_layers.0.experts.{i}.w2.weight"], tensors[f"mtp_layers.0.experts.{i}.w2.weight_scale"] = p2[i].cpu(), s2[i].cpu()
    save_file(tensors, str(snap_dir / "consolidated-00001-of-00001.safetensors"))
    (snap_dir / "consolidated.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}))
    return model


@pytest.fixture(scope="module")
def synth_env(tmp_path_factory):
    snap = tmp_path_factory.mktemp("nemochonk_mtp_snap")
    target = make_small_target(pattern="M-*E", max_context=4300, vocab_size=512, num_experts=16, experts_per_token=4, moe_intermediate_size=128, moe_latent_size=128)
    with patch.object(Target, "snapshot_dir", return_value=snap):
        model = _build_synthetic_model_and_mtp_snap(target, snap, seed=303)
        yield target, model, snap
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _generate_greedy(ex: Executor, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
    req = ex.admit(list(prompt_ids), SamplingParams(max_new_tokens=max_new_tokens, ignore_eos=True))
    try:
        ex.prefill_batch([(req, req.prefill_len - req.prefill_pos)])
        while not req.finished:
            ex.decode_step([req])
        return list(req.output_ids)
    finally:
        ex.release(req)
        ex.flush_cache()


def test_nemochonk_exact_vs_baseline_bit_identical(synth_env):
    target, model, snap = synth_env
    prompt = [((i * 17 + 5) % (target.vocab_size - 10)) + 10 for i in range(24)]
    with patch.object(Target, "snapshot_dir", return_value=snap):
        with config.using(config.current().replace(target="nemochonk", kv_format="fp8", ssd=False)):
            ex_base = Executor(model, num_pages=256, num_slots=6, max_batch=2, max_context=256, spec_config=None)
            base_tokens = _generate_greedy(ex_base, prompt, 16)
            del ex_base
            gc.collect()
            torch.cuda.empty_cache()
            ex_spec = Executor(model, num_pages=256, num_slots=6, max_batch=2, max_context=256, spec_config=SpecConfig("mtp", 3, "reconstruct"))
            try:
                before = (ex_spec.kv_pool.free_count, ex_spec.state_pool.free_count)
                assert _generate_greedy(ex_spec, prompt, 16) == base_tokens and (ex_spec.kv_pool.free_count, ex_spec.state_pool.free_count) == before
                ex_spec.capture_graphs(log=None)
                assert _generate_greedy(ex_spec, prompt, 16) == base_tokens and (ex_spec.kv_pool.free_count, ex_spec.state_pool.free_count) == before
                ex_spec.state.check()
                ex_spec.ledger.check_floor()
            finally:
                del ex_spec
                gc.collect()
                torch.cuda.empty_cache()


def test_nemochonk_fast_optimizations_and_adaptive_depth(synth_env):
    target, model, snap = synth_env
    with patch.object(Target, "snapshot_dir", return_value=snap):
        fast_cfg = config.current().replace(
            target="nemochonk", kv_format="fp8", ssd=False, draft_head="w2", draft_head_rescore=16,
            moe_keep=2, moe_budget=16, moe_budget_per_request=6, device_accept=True, accept_default="4:0.5",
            mtp_sample=True, accept_soft=0.5, accept_soft_gate="4:1.0", spec_depths="2:3,4:1", spec_step_cost=0.14,
        )
        with config.using(fast_cfg):
            ex = Executor(model, num_pages=512, num_slots=8, max_batch=4, max_context=256, spec_config=SpecConfig("mtp", 3, "reconstruct"))
            try:
                assert isinstance(ex.spec.depth_policy, AcceptanceDepth) and isinstance(ex.spec.depth_policy.base, BatchDepth)
                assert ex.spec.proposer.sample is True and ex.spec.proposer.head.draft_head.w3 is not None
                assert ex.spec.proposer.head.moe.scales_swizzled is True
                ex.capture_graphs(log=None)
                before = (ex.kv_pool.free_count, ex.state_pool.free_count)
                for graphs in (False, True):
                    ex.use_graphs = graphs
                    for sampled in (False, True):
                        reqs = []
                        try:
                            for idx in range(2):
                                ids = [((j * 13 + idx * 7 + 10) % (target.vocab_size - 10)) + 10 for j in range(18)]
                                p = SamplingParams(max_new_tokens=16, temperature=1.0, top_k=16, top_p=0.95, seed=10 + idx, ignore_eos=True) if sampled else SamplingParams(max_new_tokens=16, ignore_eos=True)
                                reqs.append(ex.admit(ids, p))
                            ex.prefill_batch([(r, r.prefill_len - r.prefill_pos) for r in reqs])
                            for _ in range(3):
                                ex.decode_step(reqs)
                                ex.state.check()
                        finally:
                            for r in reqs:
                                ex.release(r)
                            ex.flush_cache()
                        assert (ex.kv_pool.free_count, ex.state_pool.free_count) == before
                    reqs4 = [ex.admit([((j * 11 + idx * 5 + 10) % (target.vocab_size - 10)) + 10 for j in range(16)], SamplingParams(max_new_tokens=12, ignore_eos=True)) for idx in range(4)]
                    try:
                        ex.prefill_batch([(r, r.prefill_len - r.prefill_pos) for r in reqs4])
                        assert ex.spec.depth_policy.choose(reqs4) == 1
                        ex.decode_step(reqs4)
                    finally:
                        for r in reqs4:
                            ex.release(r)
                        ex.flush_cache()
                assert ex.spec.rounds > 0
                ex.ledger.check_floor()
            finally:
                del ex
                gc.collect()
                torch.cuda.empty_cache()


def test_nemochonk_cancellation_retraction_and_prefix_reuse(synth_env):
    target, model, snap = synth_env
    with patch.object(Target, "snapshot_dir", return_value=snap):
        with config.using(config.current().replace(target="nemochonk", kv_format="fp8", ssd=False, device_accept=True)):
            ex = Executor(model, num_pages=512, num_slots=8, max_batch=2, max_context=256, spec_config=SpecConfig("mtp", 3, "reconstruct"))
            try:
                ex.capture_graphs(log=None)
                before = (ex.kv_pool.free_count, ex.state_pool.free_count)
                prefix = [((i * 19 + 11) % (target.vocab_size - 10)) + 10 for i in range(64)]
                r1 = ex.admit(prefix + [21, 22, 23, 24], SamplingParams(max_new_tokens=16, ignore_eos=True))
                r2 = ex.admit(prefix + [31, 32, 33, 34], SamplingParams(max_new_tokens=16, ignore_eos=True))
                ex.prefill_batch([(r1, r1.prefill_len), (r2, r2.prefill_len)])
                ex.decode_step([r1, r2])
                ex.release(r2)
                ex.decode_step([r1])
                ex.retract(r1)
                assert r1.replay_len > 0
                ex.admit(r1.prefill_ids + r1.output_ids, SamplingParams(max_new_tokens=16, ignore_eos=True), req=r1)
                assert r1.prefill_pos > 0
                if r1.prefill_pos < r1.prefill_len:
                    ex.prefill_batch([(r1, r1.prefill_len - r1.prefill_pos)])
                ex.decode_step([r1])
                ex.release(r1)
                hits_before = ex.spec.proposer.cache_hits
                r3 = ex.admit(prefix + [41, 42, 43, 44], SamplingParams(max_new_tokens=10, ignore_eos=True))
                assert r3.prefill_pos > 0
                ex.prefill_batch([(r3, r3.prefill_len - r3.prefill_pos)])
                ex.decode_step([r3])
                assert ex.spec.proposer.cache_hits > hits_before
                ex.release(r3)
                ex.flush_cache()
                assert (ex.kv_pool.free_count, ex.state_pool.free_count) == before
                ex.ledger.check_floor()
            finally:
                del ex
                gc.collect()
                torch.cuda.empty_cache()


def test_nemochonk_ssd_tier_store_and_restore_past_2048(synth_env, tmp_path):
    target, model, snap = synth_env
    prompt = [((i * 29 + 13) % (target.vocab_size - 10)) + 10 for i in range(4160)]
    with patch.object(Target, "snapshot_dir", return_value=snap):
        cfg = config.current().replace(target="nemochonk", kv_format="fp8", ssd=True, ssd_dir=str(tmp_path / "ssd"), ssd_gib=1.0, ssd_block_tokens=256, device_accept=True)
        with config.using(cfg):
            ex = Executor(model, num_pages=4600, num_slots=6, max_batch=1, max_context=4250, spec_config=SpecConfig("mtp", 3, "reconstruct"))
            try:
                ex.enable_ssd_tier(log=None)
                assert ex.cache.ssd is not None and {"draft.0.k", "draft.0.v", "draft.paux.idx.0"} <= {n for n, _ in ex.spec.proposer.stored_pages()}
                before, lid = (ex.kv_pool.free_count, ex.state_pool.free_count), target.attention_layer_ids[0]
                r1 = ex.admit(prompt, SamplingParams(max_new_tokens=8, ignore_eos=True))
                ex.prefill_batch([(r1, r1.prefill_len - r1.prefill_pos)])
                while not r1.finished:
                    ex.decode_step([r1])
                pgs1 = r1.pages[:4096].clone()
                tkv1, taux1 = ex.kv_pool.k[lid][pgs1].clone(), ex.kv_pool.page_aux[f"idx.{lid}"][pgs1].clone()
                dk1, dv1, daux1 = ex.spec.proposer.head.kv.k[0][pgs1].clone(), ex.spec.proposer.head.kv.v[0][pgs1].clone(), ex.spec.proposer.head.kv.page_aux["idx.0"][pgs1].clone()
                ex.release(r1)
                assert ex.persist_prefixes(log=None) > 0 and (ex.kv_pool.free_count, ex.state_pool.free_count) == before
                hits_before = ex.spec.proposer.cache_hits
                while not ex.prefetch(prompt):
                    ex.await_restore()
                    ex.cache_step()
                r2 = ex.admit(prompt, SamplingParams(max_new_tokens=8, ignore_eos=True))
                assert r2.prefill_pos >= 4096
                pgs2 = r2.pages[:4096]
                assert torch.equal(ex.kv_pool.k[lid][pgs2], tkv1) and torch.equal(ex.kv_pool.page_aux[f"idx.{lid}"][pgs2], taux1)
                assert torch.equal(ex.spec.proposer.head.kv.k[0][pgs2], dk1) and torch.equal(ex.spec.proposer.head.kv.v[0][pgs2], dv1) and torch.equal(ex.spec.proposer.head.kv.page_aux["idx.0"][pgs2], daux1)
                if r2.prefill_pos < r2.prefill_len:
                    ex.prefill_batch([(r2, r2.prefill_len - r2.prefill_pos)])
                while not r2.finished:
                    ex.decode_step([r2])
                assert r2.finished and len(r2.output_ids) == 8 and ex.spec.proposer.cache_hits > hits_before
                ex.release(r2)
                ex.flush_cache()
                assert (ex.kv_pool.free_count, ex.state_pool.free_count) == before
                ex.ledger.check_floor()
            finally:
                del ex
                gc.collect()
                torch.cuda.empty_cache()
