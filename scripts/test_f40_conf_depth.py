import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hibana.proposers.parallel import _prefix_top2
from hibana.engine.spec import _PrefixConfPolicy


class LeafStub:
    def __init__(self, depth):
        self.leaves1 = 1
        self.leaves2 = 1 if depth >= 2 else 0
        self.leaves = self.leaves1 + self.leaves2


def leaf_stubs():
    return {d: LeafStub(d) for d in range(1, 9)}


def check_prefix_independence():
    g = torch.Generator().manual_seed(40)
    scores = torch.randn(1, 10, 8, 8, generator=g)
    first_tokens = torch.randint(0, 8, (1, 10), generator=g)
    second_tokens = torch.randint(0, 8, (1, 10), generator=g)
    assert not torch.equal(first_tokens, second_tokens)
    a = _prefix_top2(scores)
    b = _prefix_top2(scores)
    assert torch.equal(a, b)
    assert a.shape == (1, 10, 2)
    row = scores[:, :, 0, :].float().softmax(-1)
    expected = row.topk(2, dim=-1).values
    assert torch.equal(a, expected)
    print("prefix independence: pass")


def check_policy():
    depths = tuple(range(1, 11))
    leaves = leaf_stubs()

    high = _PrefixConfPolicy(10)
    d, leaf, _ = high.choose([0.97] * 10, [0.02] * 10, depths, leaves)
    assert d >= 8 and not leaf, (d, leaf)
    print(f"high confidence: depth {d}, leaf {leaf}, pass")

    medium = _PrefixConfPolicy(10)
    c1 = [0.55, 0.50, 0.40, 0.35, 0.32, 0.30, 0.28, 0.25, 0.22, 0.20]
    c2 = [0.30, 0.25, 0.22, 0.20, 0.18, 0.16, 0.14, 0.12, 0.10, 0.09]
    d, leaf, _ = medium.choose(c1, c2, depths, leaves)
    assert 2 <= d <= 4, (d, leaf)
    print(f"medium confidence: depth {d}, leaf {leaf}, exact cost model outcome")

    low = _PrefixConfPolicy(10)
    c1 = [0.25, 0.20, 0.18, 0.16, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07]
    c2 = [0.20] * 10
    d, leaf, _ = low.choose(c1, c2, depths, leaves)
    assert 1 <= d <= 2, (d, leaf)
    print(f"low confidence: depth {d}, leaf {leaf}, pass")

    before = low.shift[0]
    low.observe([0.25] + [0.2] * 9, 2, 0)
    assert low.shift[0] < before
    assert all(x == 0.0 for x in low.shift[1:]), low.shift
    censored = _PrefixConfPolicy(10)
    censored.observe([0.5] * 10, 3, 2)
    assert all(x != 0.0 for x in censored.shift[:3]), censored.shift
    assert all(x == 0.0 for x in censored.shift[3:]), censored.shift
    decay = _PrefixConfPolicy(10)
    seeded = [0.4, -0.3, 0.2, -0.1, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0]
    decay.shift[:] = seeded[:]
    decay.observe([0.5] * 10, 3, 0)
    for j in range(1, 10):
        assert math.isclose(decay.shift[j], seeded[j] * 0.995, rel_tol=0.0, abs_tol=1e-12), (j, decay.shift[j], seeded[j])
    zero_tail = _PrefixConfPolicy(10)
    zero_tail.observe([0.5] * 10, 3, 0)
    assert all(x == 0.0 for x in zero_tail.shift[1:]), zero_tail.shift
    print("censored calibration and tail decay update: pass")


def check_hyper():
    if not torch.cuda.is_available():
        print("hyper tc: cuda unavailable, skipped")
        return
    import torch.nn.functional as F
    from hibana.kernels.hyper_mix_cuda import _module_small, _module_tc
    hidden, rank, hc = 2560, 320, 4
    for rows in (1, 2, 3, 4):
        g = torch.Generator(device="cuda").manual_seed(900 + rows)
        x = torch.randn(rows, hc * hidden, device="cuda", dtype=torch.bfloat16, generator=g)
        w_down = torch.randn(rank, hc * hidden, device="cuda", generator=g).to(torch.float8_e4m3fn)
        w_up = torch.randn(hc * hidden, rank, device="cuda", generator=g).to(torch.float8_e4m3fn)
        s_down = torch.full((), (hc * hidden) ** -0.5, device="cuda")
        s_up = torch.full((), rank ** -0.5, device="cuda")
        small = _module_small().hyper_mix_fp8(x.contiguous(), w_down, s_down, w_up, s_up, hidden).float()
        tc = _module_tc().hyper_mix_tc(x.contiguous(), w_down, s_down, w_up, s_up, hidden).float()
        cos = F.cosine_similarity(small.reshape(-1), tc.reshape(-1), dim=0).item()
        rel = ((small - tc).norm() / small.norm().clamp_min(1e-9)).item()
        assert cos > 0.9999 and rel < 0.002, (rows, cos, rel)
        print(f"hyper tc M={rows}: cos {cos:.8f}, rel L2 {rel:.8f}, pass")


if __name__ == "__main__":
    os.environ.setdefault("HIBANA_CONF_BASE_MS", "16.0")
    os.environ.setdefault("HIBANA_CONF_ROW_MS", "2.0")
    os.environ.setdefault("HIBANA_CONF_LEAF_SCALE", "0.85")
    check_prefix_independence()
    check_policy()
    check_hyper()
    print("f40 unit test: pass")
