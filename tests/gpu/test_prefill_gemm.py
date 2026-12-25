"""Prefill-sized NVFP4 MLP GEMMs with the chosen CUTLASS tactics, and the consuming residual norm: both bitwise equal
to the default dispatch on real weights."""

import pytest
import torch


@pytest.fixture(scope='module', params=['gate_up', 'down'])
def projection(request):
    from hibana import config
    from hibana.weights.modelopt import load_nvfp4_linear
    from hibana.weights.safetensors import SnapshotWeights
    w = SnapshotWeights(config.snapshot_dir())
    prefix = 'model.language_model.layers.32.mlp.'
    try:
        names = ('gate_proj', 'up_proj') if request.param == 'gate_up' else ('down_proj',)
        linear = load_nvfp4_linear(w, [prefix + name for name in names], 'cuda')
    finally:
        w.close()
    yield request.param, linear


@pytest.mark.parametrize('rows', [512, 1024, 1536, 2048, 3000, 4096])
@torch.inference_mode()
def test_prefill_tactics_match_the_default_dispatch(projection, rows, monkeypatch):
    from hibana.kernels import ops, prefill_gemm
    name, linear = projection
    major = torch.cuda.get_device_capability(linear.weight.device)[0]
    rule = prefill_gemm.TACTICS.get(major, {}).get((linear.out_features, linear.in_features))
    tuned = prefill_gemm.tactic(rows, linear.out_features, linear.in_features, linear.weight.device)
    assert (tuned is not None) == (rule is not None and rows >= rule[0])
    for seed, amplitude in [(41, 1.), (42, .01), (43, 4.)]:
        torch.manual_seed(seed)
        x = torch.randn(rows, linear.in_features, device='cuda', dtype=torch.bfloat16) * amplitude
        out = ops.nvfp4_linear(x, linear)
        monkeypatch.setattr(prefill_gemm, 'TACTICS', {})
        reference = ops.nvfp4_linear(x, linear)
        monkeypatch.undo()
        assert torch.equal(out.view(torch.int16), reference.view(torch.int16)), (name, rows, seed)


@pytest.mark.parametrize('rows', [1, 2048])
@torch.inference_mode()
def test_consuming_norm_matches_the_copying_norm(rows):
    from hibana.model.norm import GemmaRMSNorm
    torch.manual_seed(7)
    norm = GemmaRMSNorm(torch.randn(5120, device='cuda', dtype=torch.bfloat16) * 0.1, 1e-6)
    x = torch.randn(rows, 5120, device='cuda', dtype=torch.bfloat16)
    residual = torch.randn(rows, 5120, device='cuda', dtype=torch.bfloat16)
    scale = torch.tensor([0.05], device='cuda')
    want, want_q, want_residual = norm.fused_add_quant(x.clone(), residual.clone(), scale, inplace=True)
    given = x.clone()
    got, got_q, got_residual = norm.fused_add_quant(given, residual.clone(), scale, inplace=True, consume_input=True)
    assert got.data_ptr() == given.data_ptr()  # no copy
    assert torch.equal(got, want) and torch.equal(got_q.view(torch.uint8), want_q.view(torch.uint8))
    assert torch.equal(got_residual, want_residual)
    want, want_residual = norm.fused_add(x.clone(), residual.clone(), inplace=True)
    got, got_residual = norm.fused_add(x.clone(), residual.clone(), inplace=True, consume_input=True)
    assert torch.equal(got, want) and torch.equal(got_residual, want_residual)


@pytest.mark.parametrize('names', [
    ('model.language_model.layers.0.linear_attn.in_proj_qkv',),
    ('model.language_model.layers.0.linear_attn.in_proj_z',),
    ('model.language_model.layers.0.linear_attn.out_proj',),
    ('model.language_model.layers.3.self_attn.o_proj',),
])
@pytest.mark.parametrize('rows', [2047, 2048])
@torch.inference_mode()
def test_fp8_algorithms_match_scaled_mm(names, rows, monkeypatch):
    from hibana import config
    from hibana.kernels import ops, prefill_gemm
    from hibana.weights.modelopt import load_fp8_linear
    from hibana.weights.safetensors import SnapshotWeights
    w = SnapshotWeights(config.snapshot_dir())
    try:
        linear = load_fp8_linear(w, list(names), 'cuda')
    finally:
        w.close()
    torch.manual_seed(rows)
    x = torch.randn(rows, linear.weight.shape[1], device='cuda', dtype=torch.bfloat16)
    out = ops.fp8_linear(x, linear)
    monkeypatch.setattr(prefill_gemm, 'FP8_ALGOS', {})
    reference = ops.fp8_linear(x, linear)
    assert torch.equal(out.view(torch.int16), reference.view(torch.int16))


@pytest.mark.parametrize('shape', [(10240, 320), (320, 10240), (10240, 2560), (6144, 2560), (2560, 6144), (13312, 2560),
                                   (2560, 640), (18560, 4096), (4096, 4096)])
@torch.inference_mode()
def test_fp8_algorithms_with_dynamic_scales(shape):
    """Flash-Next and Nemotron trunk shapes, with a per-call activation scale as TrunkLinear passes it."""
    from hibana.kernels import prefill_gemm
    n, k = shape
    major = torch.cuda.get_device_capability()[0]
    if (n, k) not in prefill_gemm.FP8_ALGOS.get(major, {}):
        pytest.skip(f"no tuned FP8 algorithm for {(n, k)} on SM{major}x")
    torch.manual_seed(n + k)
    weight = (torch.randn(n, k, device='cuda') * 0.05).to(torch.float8_e4m3fn)
    x_q = (torch.randn(2048, k, device='cuda') * 3).to(torch.float8_e4m3fn)
    scale_a, scale_b = torch.tensor([[0.013]], device='cuda'), torch.tensor([[0.002]], device='cuda')
    out = prefill_gemm.fp8_gemm(x_q, weight, scale_a, scale_b)
    reference = torch._scaled_mm(x_q, weight.t(), scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)
    assert out is not None and prefill_gemm._fp8_checked[(n, k)]
    assert torch.equal(out.view(torch.int16), reference.view(torch.int16))
