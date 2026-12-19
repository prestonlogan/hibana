import pytest
import torch

from hibana.distributed import set_tp_info
from hibana.target import QWEN38
from hibana.weights.sharding import REPLICATED, ROW_PARALLEL, ColumnParallel


@pytest.fixture
def rank1_of_2():
    set_tp_info(1, 2)
    yield
    set_tp_info(0, 1)


def test_column_parallel_keeps_its_rows_of_every_fused_block(rank1_of_2):
    # q|k|v as the checkpoint fuses them: 4 q rows, 2 k rows, 2 v rows; rank 1 keeps the second half of each
    t = torch.arange(8).repeat_interleave(3).view(8, 3)
    assert ColumnParallel((2, 1, 1))(t)[:, 0].tolist() == [2, 3, 5, 7]
    # a packed layout whose dim 0 indexes two rows: blocks of 2 + 2 units, rank 1 keeps the second unit of each
    assert ColumnParallel((2, 2)).rows(torch.arange(4), unit=2).tolist() == [1, 3]


def test_row_parallel_keeps_its_input_columns(rank1_of_2):
    t = torch.arange(12).view(2, 6)
    assert ROW_PARALLEL(t).tolist() == [[3, 4, 5], [9, 10, 11]]
    assert ROW_PARALLEL.rows(t) is t and ColumnParallel((1,)).cols(t) is t and REPLICATED(t) is t


def test_column_parallel_replicates_kv_blocks_across_rank_groups():
    # q|k|v fused: 8 q rows (2 per rank), 2 k rows (1 per 2-rank group), 2 v rows (1 per 2-rank group)
    t = torch.arange(12).repeat_interleave(2).view(12, 2)
    expected = {0: [0, 1, 8, 10], 1: [2, 3, 8, 10], 2: [4, 5, 9, 11], 3: [6, 7, 9, 11]}
    shard = ColumnParallel((2, 1, 1), repeat=(1, 2, 2))
    for rank, rows in expected.items():
        set_tp_info(rank, 4)
        try:
            assert shard(t)[:, 0].tolist() == rows
        finally:
            set_tp_info(0, 1)
    # packed layout (unit=2): 4 q units + 2 k units + 2 v units -> each rank gets 1 q + 1 k + 1 v unit
    packed = torch.arange(8)
    expected_packed = {0: [0, 4, 6], 1: [1, 4, 6], 2: [2, 5, 7], 3: [3, 5, 7]}
    shard_packed = ColumnParallel((2, 2, 2), repeat=(1, 2, 2))
    for rank, rows in expected_packed.items():
        set_tp_info(rank, 4)
        try:
            assert shard_packed.rows(packed, unit=2).tolist() == rows
        finally:
            set_tp_info(0, 1)


def test_target_shard_is_one_ranks_share():
    t = QWEN38.shard(2)
    assert (t.num_attention_heads, t.num_kv_heads, t.kv_head_repeat, t.linear_num_key_heads, t.linear_num_value_heads, t.intermediate_size) == (12, 2, 1, 8, 24, 8704)
    assert (t.hidden_size, t.vocab_size) == (QWEN38.hidden_size, QWEN38.vocab_size)
    assert t.conv_dim == QWEN38.conv_dim // 2 and t.kv_bytes_per_token == QWEN38.kv_bytes_per_token // 2
    assert QWEN38.shard(1) is QWEN38
    t4 = QWEN38.shard(4)
    assert (t4.num_attention_heads, t4.num_kv_heads, t4.kv_head_repeat, t4.linear_num_key_heads, t4.linear_num_value_heads, t4.intermediate_size) == (6, 1, 1, 4, 12, 4352)


def test_flashnext_shard_splits_heads_and_every_expert_width():
    from hibana.target import FLASHNEXT
    t = FLASHNEXT.shard(2)
    assert (t.num_attention_heads, t.num_kv_heads, t.kv_head_repeat, t.linear_num_key_heads, t.linear_num_value_heads) == (12, 1, 1, 8, 24)
    assert (t.moe_intermediate_size, t.shared_expert_intermediate_size) == (320, 320)
    assert (t.num_experts, t.experts_per_token, t.hidden_size, t.hc_count) == (FLASHNEXT.num_experts, FLASHNEXT.experts_per_token, FLASHNEXT.hidden_size, FLASHNEXT.hc_count)
    assert t.intermediate_size == FLASHNEXT.intermediate_size  # no dense MLP: left unset
    t4 = FLASHNEXT.shard(4)
    assert (t4.num_attention_heads, t4.num_kv_heads, t4.kv_head_repeat, t4.linear_num_key_heads, t4.linear_num_value_heads) == (6, 1, 2, 4, 12)
    assert (t4.moe_intermediate_size, t4.shared_expert_intermediate_size) == (160, 160)
    with pytest.raises(ValueError):
        FLASHNEXT.shard(3)


def test_trunk_linear_parts_are_the_whole_matrix_in_fp8():
    """Every rank quantizes with the whole matrix's scale, so the ranks' parts are exactly the single-GPU copy's
    rows (column-parallel) or columns (row-parallel)."""
    from hibana.model.flashnext.linear import TrunkLinear
    w = torch.randn(64, 32, dtype=torch.bfloat16)
    whole = TrunkLinear.from_bf16(w, "fp8")
    rows, cols = [], []
    for rank in range(2):
        set_tp_info(rank, 2)
        try:
            rows.append(TrunkLinear.from_bf16(w, "fp8", ColumnParallel((32,))))
            cols.append(TrunkLinear.from_bf16(w, "fp8", ROW_PARALLEL))
        finally:
            set_tp_info(0, 1)
    assert all(torch.equal(p.scale, whole.scale) for p in rows + cols)
    assert torch.equal(torch.cat([p.weight for p in rows]).view(torch.uint8), whole.weight.view(torch.uint8))
    assert torch.equal(torch.cat([p.weight for p in cols], dim=1).view(torch.uint8), whole.weight.view(torch.uint8))
    assert rows[1].shard == ColumnParallel((32,)) and cols[0].shard is ROW_PARALLEL


def test_single_rank_collectives_are_identities():
    from hibana.distributed import all_reduce_min, common_values
    assert all_reduce_min(3, 1) == [3, 1]
    assert common_values([5, 2, 9]) == [5, 2, 9]


def test_rdma_topology_discovery_finds_ring_and_mesh():
    from hibana.kernels.rdma_oneshot import _find_mesh, _find_ring4
    # Physical ring 0 <-> 2 <-> 3 <-> 1 <-> 0 with arbitrary port indices (0/1) on each rank
    ring_adj = {
        (0, 0): {(2, 1)}, (0, 1): {(1, 0)},
        (2, 1): {(0, 0)}, (2, 0): {(3, 0)},
        (3, 0): {(2, 0)}, (3, 1): {(1, 1)},
        (1, 1): {(3, 1)}, (1, 0): {(0, 1)},
    }
    assert _find_mesh(4, ring_adj) is None
    cycle, port_to = _find_ring4(ring_adj)
    assert cycle in ([0, 2, 3, 1], [0, 1, 3, 2])
    assert port_to[(0, 2)] == 0 and port_to[(0, 1)] == 1 and port_to[(2, 3)] == 0 and port_to[(3, 1)] == 1

    # Switched mesh where every rank's port 0 reaches all 3 peers
    mesh_adj = {(r, 0): {(o, 0) for o in range(4) if o != r} for r in range(4)}
    assert _find_mesh(4, mesh_adj) == [0, 0, 0, 0]


def test_engine_config_remap_home_rewrites_all_home_paths():
    from hibana.engine.config import EngineConfig
    cfg = EngineConfig(
        hf_cache="/home/alice/hf-cache",
        flashnext_cache="/home/alice/fn-cache",
        results="/home/alice/hibana-results",
        w3_checkpoint="/home/alice/hibana-results/w3/flashnext",
        draft_dir="/home/alice/drafts/d1",
        ssd_dir="/home/alice/hibana-results/ssd/flashnext",
        traces="/data/shared-traces",  # outside $HOME: stays untouched
    )
    mapped = cfg.remap_home("/home/alice", "/home/bob")
    assert mapped.hf_cache == "/home/bob/hf-cache"
    assert mapped.flashnext_cache == "/home/bob/fn-cache"
    assert mapped.results == "/home/bob/hibana-results"
    assert mapped.w3_checkpoint == "/home/bob/hibana-results/w3/flashnext"
    assert mapped.draft_dir == "/home/bob/drafts/d1"
    assert mapped.ssd_dir == "/home/bob/hibana-results/ssd/flashnext"
    assert mapped.traces == "/data/shared-traces"
    assert cfg.remap_home("/home/alice", "/home/alice") is cfg


def test_tp_peers_parses_list_and_validates_count():
    from types import SimpleNamespace
    from hibana.launch import tp
    s = SimpleNamespace(get=lambda k, d="": {"HIBANA_TP_PEERS": "u1@10.0.0.1, u2@10.0.0.2, u3@10.0.0.3"}.get(k, d))
    assert tp.peers(s, 4) == ["u1@10.0.0.1", "u2@10.0.0.2", "u3@10.0.0.3"]
    with pytest.raises(RuntimeError, match="must list 1"):
        tp.peers(s, 2)
    both = {"HIBANA_TP_PEERS": "u1@10.0.0.1, u2@10.0.0.2, u3@10.0.0.3", "HIBANA_TP_PEER": "u3@10.0.0.3"}
    s_both = SimpleNamespace(get=lambda k, d="": both.get(k, d))
    assert tp.peers(s_both, 2) == ["u3@10.0.0.3"] and len(tp.peers(s_both, 4)) == 3
    s2 = SimpleNamespace(get=lambda k, d="": {"HIBANA_TP_PEER": "10.0.0.1"}.get(k, d))
    assert tp.peers(s2, 2) == ["10.0.0.1"]
    with pytest.raises(RuntimeError, match="HIBANA_TP_PEERS"):
        tp.peers(s2, 4)


@pytest.mark.parametrize("payload", [[], [("submit", list(range(3000)), {"seed": 7})]])
def test_broadcast_step_carries_the_primary_commands_over_the_transport(monkeypatch, payload):
    import hibana.distributed as distributed
    sent = []
    monkeypatch.setattr(distributed, "_GROUP4", object())
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(distributed, "all_gather", lambda x: sent.append(x.clone()) or torch.cat([x] * 4))
    set_tp_info(0, 4)
    try:
        assert distributed.broadcast_step(payload) is payload
        primary_sends = list(sent)
        assert len(primary_sends) == (2 if len(payload) else 1)
        set_tp_info(2, 4)
        replay = iter(primary_sends)
        monkeypatch.setattr(distributed, "all_gather", lambda x: torch.cat([next(replay)] + [x] * 3))
        assert distributed.broadcast_step(None) == payload
    finally:
        set_tp_info(0, 1)
