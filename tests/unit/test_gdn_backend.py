import pytest
import torch

from hibana.engine.config import EngineConfig, using
from hibana.kernels.gdn_prefill import backend


@pytest.mark.parametrize("policy", ["auto", "triton"])
def test_cpu_uses_existing_backend(policy):
    q = torch.empty(1, 1, 2, 128, dtype=torch.bfloat16)
    v = torch.empty(1, 1, 6, 128, dtype=torch.bfloat16)
    state = torch.empty(1, 6, 128, 128)
    with using(EngineConfig(gdn_prefill=policy)):
        assert backend(q, q, v, state) == "triton"


@pytest.mark.parametrize("policy,match", [("cute", "SM120/121"), ("invalid", "invalid")])
def test_forced_unsupported_or_invalid_backend_fails(policy, match):
    q = torch.empty(1, 1, 2, 128, dtype=torch.bfloat16)
    v = torch.empty(1, 1, 6, 128, dtype=torch.bfloat16)
    with using(EngineConfig(gdn_prefill=policy)):
        with pytest.raises(ValueError, match=match):
            backend(q, q, v, torch.empty(1, 6, 128, 128))


def test_int8_window_writes_packed_states_and_checkpoint_destinations(monkeypatch):
    from types import SimpleNamespace

    from hibana.kernels import gdn_prefill, ssm_window

    q = torch.empty(1, 256, 1, 128)
    state = torch.tensor([[1.], [2.]])
    layout = SimpleNamespace(bits=8)
    views = object()
    plan = SimpleNamespace(cache_indices=torch.tensor([9, 4], dtype=torch.int32),
                           checkpoint_indices=torch.tensor([1, 0]),
                           checkpoint_destinations=torch.tensor([12, 6]))
    calls = []

    def run_cute(q, k, v, g, beta, packed, plan):
        packed.add_(10)
        return q, torch.tensor([[21.], [22.]])

    def quantize(destination_layout, destination_views, values, slots):
        assert destination_layout is layout and destination_views is views
        assert slots.dtype == torch.int32
        calls.append((values.tolist(), slots.tolist()))

    monkeypatch.setattr(gdn_prefill, "backend", lambda *_: "cute")
    monkeypatch.setattr(gdn_prefill, "_cute_packed", run_cute)
    monkeypatch.setattr(ssm_window, "quantize", quantize)
    kwargs = dict(q=q, k=q, v=q, g=None, beta=None, state=state, plan=plan, layout=layout, views=views)
    with using(EngineConfig()):
        assert gdn_prefill.prefill_int8_window(**kwargs) is None
    assert not calls
    with using(EngineConfig.from_env({"HIBANA_GDN_CUTE_INT8_PREFILL": "1"})):
        assert gdn_prefill.prefill_int8_window(**kwargs) is q
    assert calls == [([[11.], [12.]], [9, 4]), ([[22.], [21.]], [12, 6])]
