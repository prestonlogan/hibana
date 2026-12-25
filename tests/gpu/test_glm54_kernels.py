"""GPU parity and bounds checks for GLM-5.4 SM121 prefill, indexer, and gate kernels."""

from __future__ import annotations

import pytest
import torch

from hibana.v1.models.glm54.target.attention import attend
from hibana.v1.models.glm54.target.kernels.gate import select as gate_select
from hibana.v1.models.glm54.target.kernels.indexer import select as radix_select
from hibana.v1.models.glm54.target.kernels.indexer_streaming import select_streaming
from hibana.v1.models.glm54.target.kernels.mla_prefill_ptx import prefill_mla_ptx

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="GLM-5.4 SM120/SM121 kernels require Blackwell GB10 GPU",
)


@pytest.mark.parametrize(
    ("kv_len", "start", "nq", "dual", "idx_dtype"),
    [
        (4096, 3000, 32, False, torch.int32),
        (4096, 3000, 32, True, torch.int32),
        (4096, 3000, 32, False, torch.int16),
        (36000, 35000, 16, False, torch.int32),
        (36000, 35000, 16, True, torch.int32),
    ],
)
def test_mla_prefill_ptx_matches_reference(kv_len, start, nq, dual, idx_dtype):
    torch.manual_seed(123)
    q = torch.randn(nq, 16, 576, device="cuda", dtype=torch.bfloat16) * 0.2
    kv_a = torch.randn(kv_len, 576, device="cuda", dtype=torch.bfloat16) * 0.2
    kv_b = torch.randn(kv_len, 576, device="cuda", dtype=torch.bfloat16) * 0.2 if dual else None
    ix = torch.full((nq, 2048), -1, device="cuda", dtype=torch.int32)
    for r in range(nq):
        ix[r] = torch.randperm(start + r + 1, device="cuda")[:2048].to(torch.int32)
    ref = attend(q, kv_a, kv_b, ix, start, block=8)
    out = prefill_mla_ptx(q, kv_a, kv_b, ix.to(idx_dtype), start)
    assert torch.isfinite(out).all()
    assert (ref.float() - out.float()).abs().max().item() <= 5e-4


def test_mla_prefill_ptx_guards_empty_and_overflow():
    kv = torch.randn(4096, 576, device="cuda", dtype=torch.bfloat16)
    out0 = prefill_mla_ptx(
        torch.empty(0, 16, 576, device="cuda", dtype=torch.bfloat16),
        kv,
        None,
        torch.empty(0, 2048, device="cuda", dtype=torch.int32),
        0,
    )
    assert out0.shape == (0, 16, 512)
    q = torch.randn(4, 16, 576, device="cuda", dtype=torch.bfloat16)
    ix16 = torch.zeros(4, 2048, device="cuda", dtype=torch.int16)
    big_kv = torch.empty(33000, 576, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="int16"):
        prefill_mla_ptx(q, big_kv, None, ix16, 32766)
    with pytest.raises(RuntimeError, match="prefix capacity"):
        prefill_mla_ptx(q, kv, None, torch.zeros(4, 2048, device="cuda", dtype=torch.int32), 4094)


def test_indexer_streaming_matches_topk_and_guards_width():
    torch.manual_seed(7)
    scores = torch.randn(32, 24576, device="cuda", dtype=torch.float32)
    row_idx = torch.arange(32, device="cuda")[:, None]
    col_idx = torch.arange(24576, device="cuda")[None, :]
    scores = scores.masked_fill(col_idx > (24544 + row_idx), float("-inf"))
    got = select_streaming(scores)
    ref = torch.topk(scores, 2048, dim=-1).indices.to(torch.int32)
    assert torch.equal(got.sort(dim=-1).values, ref.sort(dim=-1).values)
    with pytest.raises(ValueError, match="width >= 2048"):
        radix_select(torch.randn(4, 1024, device="cuda", dtype=torch.float32))


def test_gate_select_guards_all_nan_row():
    scores = torch.full((2, 256), float("nan"), device="cuda", dtype=torch.float32)
    scores[1] = torch.linspace(-1.0, 1.0, 256, device="cuda", dtype=torch.float32)
    bias = torch.zeros(256, device="cuda", dtype=torch.float32)
    idx, _ = gate_select(scores, bias)
    assert int(idx.min()) >= 0 and int(idx.max()) < 256
    assert idx[1].tolist() == list(range(255, 247, -1))
