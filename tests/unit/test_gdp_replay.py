from types import SimpleNamespace

import pytest
import torch

from hibana.cache.request_state import RequestState, Reservation, StateManager
from hibana.cache.spec_budget import verify_bytes
from hibana.engine.config import EngineConfig
from hibana.engine.context import ForwardContext
from hibana.kernels import gdp_verify
from hibana.model.nemochonk import gdp
from hibana.target import NEMOCHONK


class ReplayRequest(RequestState):
    finished = False


def replay_pool():
    layer_ids = [0, 4, 8]
    return SimpleNamespace(
        layer_ids=layer_ids, num_slots=5,
        ssm_all=torch.zeros(len(layer_ids), 5, 24, 64, 128),
        conv_all=torch.zeros(len(layer_ids), 5, 2, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("batch,steps", [(1, 1), (1, 4), (4, 4), (4, 9)])
def test_compact_budget_matches_allocations(batch, steps):
    assert not EngineConfig.from_env({}).nemochonk_gdp_no_inter_ssm
    assert EngineConfig.from_env({"HIBANA_NEMOCHONK_GDP_NO_INTER_SSM": "1"}).nemochonk_gdp_no_inter_ssm

    layers = len(NEMOCHONK.gdn_layer_ids)
    pool = SimpleNamespace(layer_ids=NEMOCHONK.gdn_layer_ids,
                           ssm_all=torch.empty(layers, 1, 24, 64, 128, device="meta"))
    replay = gdp_verify.AcceptedState(pool, batch, steps, NEMOCHONK)
    assert replay.inputs.shape == (32, batch, steps, 13920)
    assert replay.inputs.dtype == torch.bfloat16 and replay.params.dtype == torch.float32
    assert replay.params.shape == (32, 2, 24)
    assert replay.layer_inputs[4][0].storage_offset() == 3 * batch * steps * 13920
    conv = layers * batch * steps * 16896 * 3 * 2
    snapshots = verify_bytes(batch, steps, "snapshots", NEMOCHONK)
    assert snapshots == conv + layers * batch * steps * 24 * 64 * 128 * 4
    assert verify_bytes(batch, steps, "snapshots", NEMOCHONK, gdp_no_inter_ssm=True) == replay.bytes + conv
    assert snapshots > replay.bytes + conv


@pytest.mark.parametrize("compact", [False, True])
def test_gdp_verify_dispatch_preserves_scratch_and_slot_mapping(monkeypatch, compact):
    replay = gdp_verify.AcceptedState(replay_pool(), 4, 9, NEMOCHONK)
    layer = gdp.NemochonkGDP.__new__(gdp.NemochonkGDP)
    layer.layer_id, layer.cuda_verify_conv = 4, False
    layer.q_dim, layer.k_dim, layer.v_dim = 3072, 9216, 4608
    layer.num_k_heads = layer.num_v_heads = 24
    layer.head_k_dim, layer.head_v_dim, layer.num_h = 128, 64, 3
    projection = torch.zeros((6, 16896), dtype=torch.bfloat16)
    decay, beta = torch.zeros(6, 24), torch.zeros(6, 24, 3)
    layer._project = lambda x: (projection, None, decay, beta)
    layer._finish = lambda recurrence, gate: recurrence
    layer.A_log = layer.dt_bias = torch.zeros(24)
    state, conv, window, snapshot, layer.conv_weight = [object() for _ in range(5)]
    layer._states = lambda ctx: (conv, state)
    slots, scratch, cu = torch.tensor([4, 1]), torch.tensor([0, 1]), torch.tensor([0, 3, 6])
    ctx = ForwardContext(
        mode="verify", kv_pool=None, state_pool=None, positions=None, verify_steps=3, seq_slots=slots, cu_seqlens=cu,
        verify_scratch=scratch, inter_ssm={} if compact else {4: snapshot},
        verify_replay=replay.layer_inputs if compact else {}, verify_conv_windows={4: window},
    )
    filtered = torch.ones_like(projection)
    monkeypatch.setattr(gdp, "verify_convolve", lambda *args, **kwargs: filtered)

    def check_saved(q, k, v, g, b, a, bias, h, read_slots, offsets, scratch_indices, buffers):
        assert q.shape == (6, 24, 128) and k.shape == (6, 24, 3, 128) and v.shape == (6, 24, 3, 64)
        assert all(t.untyped_storage().data_ptr() == filtered.data_ptr() for t in (q, k, v))
        assert g is decay and b is beta and h is state and read_slots is slots
        assert offsets is cu and scratch_indices is scratch and buffers is replay.layer_inputs[4]
        return "compact"

    def check_snapshots(*args, **kwargs):
        assert args[-2] is state and args[-1] is slots
        assert kwargs == dict(cu_seqlens=cu, inter_ssm=snapshot, inter_indices=scratch, inplace_state=False)
        return "snapshots"

    monkeypatch.setattr(gdp_verify, "verify_no_inter", check_saved)
    monkeypatch.setattr(gdp_verify, "recurrent", check_snapshots)
    assert layer._verify(None, ctx) == ("compact" if compact else "snapshots")


@pytest.mark.parametrize("counts", [(1, 1, 1), (1, 3, 2), (4, 4, 4)])
def test_host_commit_launches_one_recompute_for_unique_slots(monkeypatch, counts):
    pool = replay_pool()
    replay = gdp_verify.AcceptedState(pool, 4, 9, NEMOCHONK)
    released = []
    kv = SimpleNamespace(sliding=None, free_ids=released.extend)
    manager = StateManager(kv, pool, None)
    width = max(counts)
    slots = (4, 1, 3)
    requests = []
    for row, slot in enumerate(slots):
        reserved = list(range(10 + row * width, 10 + (row + 1) * width))
        requests.append(ReplayRequest(
            slot=slot, committed_len=1, page_ids=[row],
            pages=torch.tensor([row]), reservation=Reservation(torch.tensor(reserved), reserved),
        ))
    windows = torch.arange(3 * 4 * 9 * 2, dtype=torch.bfloat16).view(3, 4, 9, 2)
    calls = []

    def fake_native(inputs, params, state, slot_indices, accepted):
        assert inputs is replay.inputs and params is replay.params and state is pool.ssm_all
        assert slot_indices.dtype == accepted.dtype == torch.int32
        calls.append((tuple(slot_indices.tolist()), tuple(accepted.tolist())))
        state[:, slot_indices.long()] = 1

    monkeypatch.setattr(gdp_verify, "module", lambda: SimpleNamespace(gdp_commit_recompute=fake_native))
    manager.commit_reconstructed(requests, counts, replay, windows, verified_steps=width)
    assert calls == [(slots, counts)]
    for row, (req, count) in enumerate(zip(requests, counts)):
        assert req.committed_len == 1 + count and req.reservation is None and req.pages.numel() == 1 + count
        assert torch.equal(pool.conv_all[:, req.slot], windows[:, row, count - 1])
    assert len(released) == len(counts) * width - sum(counts)
    assert not torch.count_nonzero(pool.ssm_all[:, 0])
