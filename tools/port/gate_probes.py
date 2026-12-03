#!/usr/bin/env python3
"""Later SM120 work: measure real dispatch on matched synthetic inputs in one GPU process."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

from port import GATES


def run_probes(out):
    import torch
    from hibana.engine.config import EngineConfig, using
    from hibana.kernels import flashnext_fused, mamba2, mamba2_prefill, mlp_fusion, ops
    from hibana.kernels.nvfp4_quant import nvfp4_quantize, silu_mul_nvfp4_quantize
    from hibana.kernels.qsa import score_exact, selection
    from hibana.target import FLASHNEXT
    from hibana.weights.modelopt import interleave_pairs
    from tests.gpu import test_flashnext_fused as fused_fixture
    from tests.gpu import test_mamba2_kernels as mamba_fixture
    from tests.gpu.test_mlp_fusion import copy, random_linear
    from tests.gpu.test_qsa_exact import _inputs
    from tests.qsa_fixture import QsaFixture

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("gate probes require an SM120 CUDA device")
    config = replace(EngineConfig.from_env(), force_fallback=(), qsa_prefill_backend="auto")
    results = {}

    def compare(gate, op, *, rtol=0, atol=0):
        trial = {}
        for forced in (False, True):
            with using(replace(config, force_fallback=(gate,) if forced else ())):
                used, values = op()
                if used == forced:
                    raise RuntimeError(f"{gate} did not take the expected {'fallback' if forced else 'native'} path")
                tensors = tuple(x.clone() for x in values)
                torch.cuda.synchronize()
                samples = []
                for _ in range(5):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    op()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end))
                trial[forced] = (tensors, median(samples))
        results[gate] = {"pass": False, "native_ms": trial[False][1], "fallback_ms": trial[True][1]}
        try:
            torch.testing.assert_close(trial[False][0], trial[True][0], rtol=rtol, atol=atol)
        except AssertionError as exc:
            results[gate]["error"] = str(exc)
            raise
        else:
            results[gate]["pass"] = True
            print(f"PASS {gate}: {trial[False][1]:.3f} / {trial[True][1]:.3f} ms", flush=True)
        finally:
            (out / "gate-probes.json").write_text(json.dumps(results, indent=2) + "\n")

    with torch.inference_mode():
        rows, hidden = 128, 5120
        natural = random_linear(2048, hidden, seed=2)
        paired = interleave_pairs(copy(natural), mlp_fusion.PAIRS)
        scale = torch.tensor(1 / 0.11, device="cuda")
        rng = torch.Generator(device="cuda").manual_seed(3)
        x = torch.randn(rows, hidden, device="cuda", generator=rng).bfloat16()
        packed, scales = nvfp4_quantize(x, natural.input_scale_inv)
        pre = packed, scales.clone()

        def mlp():
            used = mlp_fusion.applies(rows, paired)
            if used:
                q, sf = mlp_fusion.gate_up_silu_quantize(pre, paired, scale)
            else:
                q, sf = silu_mul_nvfp4_quantize(ops.nvfp4_linear(None, paired, prequantized=pre), scale, paired.pairs)
            return used, (q, sf.view(torch.uint8)[:rows])

        compare("mlp_fusion", mlp)

        # Reuse the regression fixture with its synthetic parameter fallback if no Nemotron shard is present.
        layer = mamba_fixture.layer.__wrapped__()
        params, _ = layer
        seq = mamba_fixture._inputs(layer, 2048, 5)
        plan = mamba2.plan_prefill([2048], [0], [1], torch.device("cuda"), [])
        conv0, ssm0 = mamba_fixture._pools(2)
        conv, ssm = conv0.clone(), ssm0.clone()
        scan = mamba2_prefill.scan_norm

        def mamba():
            conv.copy_(conv0)
            ssm.copy_(ssm0)
            with patch.object(mamba2_prefill, "scan_norm", wraps=scan) as calls:
                values = mamba2.prefill(seq, params, conv, ssm, plan, normalize=True)
            return bool(calls.call_count), (values, conv, ssm)

        compare("mamba2", mamba, rtol=4e-3, atol=4e-3)

        x, w = fused_fixture._inject_operands(8, 0, 6)

        def inject():
            used = flashnext_fused.inject_splits(x.shape[0], x.shape[1], x.device) is not None
            return used, (flashnext_fused.inject_logits(x, w) if used else x @ w.T,)

        compare("flashnext_fused", inject)

        with using(config):
            fixture = QsaFixture(1, 4096, 0, hidden=256)
            fixture.ctx.mrope_positions = None
            fixture.ctx.rope = lambda: fixture.ctx.positions
            fixture.indexer.configure_prefill(FLASHNEXT, fixture.module.rope.cos_sin)
        adapter = fixture.indexer._prefill
        if adapter is None:
            raise RuntimeError("optimized QSA fixture was not selected")
        aux0 = fixture.aux.clone()

        def qsa_step(attr):
            fixture.aux.copy_(aux0)
            if attr is None:
                result = fixture.native()
                return fixture.ctx.extras.qsa_optimized_prefill, (result, fixture.aux)
            native = getattr(adapter, attr)
            with patch.object(adapter, attr, wraps=native) as calls:
                result = fixture.native()
            return bool(calls.call_count), (result, fixture.aux)

        for gate, attr in (("qsa/compression", "compress"), ("qsa/query_prep", "query"), ("qsa/topk_pages", "topk"),
                           ("flashnext/indexer", None)):
            compare(gate, lambda: qsa_step(attr), rtol=0.02, atol=0.02)

        scale = 128 ** -0.5
        q, a, table, base, pos = _inputs([4096], [32], seed=7)

        def exact():
            enabled = score_exact.supported(q, a, 4, 2048)
            args = (q, a, table, base, pos)
            pages = (score_exact.select_exact(*args, 1024, scale, [32]) if enabled else
                     selection.select_pages(*args, 4, 2048, 1024, scale, chunk=256))
            return enabled, pages

        compare("qsa/score_exact", exact)
        q, a, table, base, pos = _inputs([262144], [4], seed=8)
        score = selection.score_groups

        def fused_topk():
            with patch.object(selection, "score_groups", wraps=score) as called:
                pages = selection.select_pages(q, a, table, base, pos, 4, 2048, 65536, scale, fused_topk=True)
            return bool(called.call_args.kwargs.get("visible_only")), pages

        compare("qsa/selection", fused_topk)
    if set(results) != set(GATES):
        raise RuntimeError("gate probe coverage differs from the fallback gate list")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        plan = "\n".join(f"Would run native and forced fallback with CUDA-event timing: {gate}" for gate in GATES)
        result = plan + "\nPASS gate probes dry run"
        (args.out / "gate-probes-dry.log").write_text(result + "\n")
        print(result)
        return 0
    try:
        run_probes(args.out)
    except Exception as exc:
        print(f"FAIL gate probes: {exc}", flush=True)
        return 1
    print("PASS all nine gate probes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
