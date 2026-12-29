"""Copy proposer: the incremental index against brute force, and the hybrid's gating."""
import random
from types import SimpleNamespace

import torch

from hibana.engine.contracts import Capabilities, ProposerRequirements, check_capabilities
from hibana.engine.rejection import Proposal
from hibana.proposers.copy import CopyDepth, CopyIndex, CopyHybridProposer, CopyProposer


def brute(tokens, key=3, max_draft=8):
    m = len(tokens)
    if m < 2 * key:
        return None
    pat = tuple(tokens[m - key:m])
    pos = None
    for p in range(m - 1, key - 1, -1):
        if tuple(tokens[p - key:p]) == pat:
            pos = p
            break
    if pos is None:
        return None
    L = key
    while L < 64 and pos - L - 1 >= 0 and tokens[pos - L - 1] == tokens[m - L - 1]:
        L += 1
    return pos, L, min(pos + max_draft, m) - pos


def test_index_matches_brute_force():
    rng = random.Random(0)
    for _ in range(3):
        seq = [rng.randrange(rng.choice([2, 3, 5])) for _ in range(300)]
        idx = CopyIndex(key=3, horizon=10_000)
        for i, t in enumerate(seq):
            assert idx.match() == brute(seq[:i]), i
            idx.append([t])


def test_index_horizon_rebuilds():
    idx = CopyIndex(key=3, horizon=64)
    seq = list(range(50)) * 6  # forces rebuilds
    for t in seq:
        idx.append([t])
    assert len(idx.tokens) <= 2 * idx.horizon
    assert idx.match() is not None  # the periodic tail still matches


def test_copy_proposer_indexes_each_token_once_past_the_horizon():
    rng = random.Random(1)
    req = SimpleNamespace(prompt_ids=[rng.randrange(6) for _ in range(150)], output_ids=[])
    prop = CopyProposer(context=None, k=3, key=3, min_key=3, horizon=64)
    appended = []
    index = prop._index_for(req)
    append = index.append
    index.append = lambda toks: (appended.append(len(toks)), append(toks))
    for _ in range(200):
        req.output_ids.append(rng.randrange(6))
        prop._index_for(req)
        history = req.prompt_ids + req.output_ids
        assert index.tokens == history[-len(index.tokens):]
        assert index.match() == brute(index.tokens)
    assert appended == [1] * 200


def test_copy_proposer_drafts_a_long_match():
    span = list(range(100, 140))
    req = SimpleNamespace(prompt_ids=span + [7, 8, 9] + span[:-3], output_ids=[])
    prop = CopyProposer(context=None, k=3, key=3, min_key=6)
    assert prop.draft(req, 3) == span[-3:]
    prop.release(req)


def test_copy_proposer_needs_a_long_key():
    # only a 3-token match: below min_key, no draft
    req = SimpleNamespace(prompt_ids=[1, 2, 3, 4, 5, 1, 2, 3], output_ids=[])
    prop = CopyProposer(context=None, k=3, key=3, min_key=6)
    assert prop.draft(req, 3) is None


def test_copy_proposer_never_drafts_an_image_placeholder():
    # text, an image (negative ids), then the model repeats the text: the match continues into the image
    text = list(range(100, 110))
    req = SimpleNamespace(prompt_ids=text + [-5, -6, -7, -8] + [50], output_ids=list(text))
    prop = CopyProposer(context=None, k=3, key=3, min_key=6)
    assert prop.draft(req, 3) is None and prop.peek(req, 8) is None
    # a continuation that stops short of the image is still offered
    req = SimpleNamespace(prompt_ids=text + [-5, -6, -7, -8] + [50], output_ids=text[:-3])
    prop = CopyProposer(context=None, k=3, key=3, min_key=6)
    assert prop.draft(req, 3) == text[-3:] and prop.draft(req, 4) is None


class _Head:
    def set_draft_head(self, ids, fmt, rescore):
        pass


class _Base:
    """An MTP-like proposer declaring every capability MTP declares."""

    def __init__(self):
        self.k = 3
        self.head = _Head()
        self.context = SimpleNamespace(device=torch.device("cpu"), max_batch=8, max_context=1 << 20)
        self.requirements = ProposerRequirements(
            "mtp-like", greedy_only=False, max_depth=8,
            capabilities=Capabilities(device_feedback=True, draft_head=True, short_drafts=True, stored_payload=True))

    def ready(self, req):
        return True

    def ingest_prefill(self, req, ids, start, result):
        pass

    def start(self, req, token):
        pass

    def propose(self, requests, pages, inputs, *, graphs, depth=None):
        return Proposal(torch.zeros((len(requests), depth or self.k), dtype=torch.int64))

    def accepted_batch(self, requests, emitted, features):
        pass

    def accepted_prepare(self, requests):
        pass

    def feedback_device(self, features, starts, ring_slots, counts, steps, **kw):
        pass

    def accepted_publish(self, requests, emitted):
        pass

    def prepare_release(self, req, snapshot):
        pass

    def release(self, req):
        pass

    def capture_graphs(self, log=None, depths=None):
        pass

    def auxiliary_codec(self):
        return None


def test_hybrid_declares_the_base_capabilities():
    check_capabilities(CopyHybridProposer(_Base(), None))


def test_hybrid_replaces_only_single_row_long_matches():
    base = _Base()
    hyb = CopyHybridProposer(base, None, key=3, min_key=6)
    inputs = SimpleNamespace(tokens=torch.zeros(1, dtype=torch.int64))
    span = list(range(100, 140))

    req = SimpleNamespace(prompt_ids=span + [7, 8, 9] + span[:-3], output_ids=[])
    assert hyb.propose([req], None, inputs, graphs=False, depth=3).tokens.tolist() == [span[-3:]]
    hyb.release(req)

    short = SimpleNamespace(prompt_ids=[1, 2, 3, 4, 5, 1, 2, 3], output_ids=[])
    assert hyb.propose([short], None, inputs, graphs=False, depth=3).tokens.tolist() == [[0, 0, 0]]
    hyb.release(short)

    two = [SimpleNamespace(prompt_ids=[1, 2], output_ids=[]), SimpleNamespace(prompt_ids=[3, 4], output_ids=[])]
    assert hyb.propose(two, None, inputs, graphs=False, depth=3).tokens.tolist() == [[0, 0, 0], [0, 0, 0]]


def test_copy_depth_goes_deep_only_for_a_long_single_match():
    from hibana.engine.depth import BatchDepth, FixedDepth

    copy = CopyProposer(None, k=3, key=3, min_key=6)
    pol = CopyDepth(FixedDepth(3), copy)
    assert pol.verify_depths == (3, 8)
    assert pol.sizes_for(8, (1, 2, 4, 8)) == (1,)
    assert pol.sizes_for(3, (1, 2, 4, 8)) == (1, 2, 4, 8)
    # the served depth policy: only the single-request bucket captures the deep graph
    served = CopyDepth(BatchDepth({1: 3, 2: 2, 4: 1, 8: 1}, 3), copy)
    assert served.sizes_for(8, (1, 2, 4, 8)) == (1,)

    span = list(range(100, 140))
    req = SimpleNamespace(prompt_ids=span + [7, 8, 9] + span + [7, 8, 9] + span[:-3], output_ids=[])
    assert pol.choose([req]) == 8
    copy.release(req)

    short = SimpleNamespace(prompt_ids=[1, 2, 3, 4, 5, 1, 2, 3], output_ids=[])
    assert pol.choose([short]) == 3
    assert pol.choose([req, short]) == 3  # a batch keeps the base depth
    copy.release(short)


def test_copy_depth_passes_drafter_rounds_to_an_adaptive_base():
    from hibana.engine.depth import AcceptanceDepth, FixedDepth
    from hibana.proposers.copy import CopyDepth

    class Request:
        spec_rate = None

    assert CopyDepth(FixedDepth(3), None).observe is None  # a fixed base learns nothing
    policy, r = CopyDepth(AcceptanceDepth(FixedDepth(3), 0.1), None), Request()
    policy.observe(r, 8, 8)  # a deep copy round says nothing about the drafter
    assert r.spec_rate is None
    policy.observe(r, 3, 0)
    assert r.spec_rate is not None


def test_hybrid_in_the_engine_keeps_greedy_output_and_fires(monkeypatch):
    from hibana.engine.contracts import ProposerContext
    from hibana.engine.sampler import SamplingParams
    from tests.ngram_proposer import NGramProposer
    from tests.unit.test_runtime_safety import tiny_executor

    ex = tiny_executor(monkeypatch)

    def logits(norm):
        out = torch.zeros((len(norm), 128))
        out[:, 7] = 5
        return out

    ex.model.logits = logits
    params = SamplingParams(max_new_tokens=8)
    # a repeated block after an earlier 7: the base n-gram is ready and the copy key occurs
    # earlier with a full continuation available on the very first round
    prompt = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6]
    expected = ex.generate(prompt, params).output_ids
    ctx = ProposerContext(ex.device, ex.max_batch, ex.max_context)
    hyb = CopyHybridProposer(NGramProposer(ctx, k=3), ctx, key=3, min_key=6)
    fired = []
    orig = hyb.copy.draft

    def draft(req, depth):
        out = orig(req, depth)
        if out is not None:
            fired.append(out)
        return out

    hyb.copy.draft = draft
    ex.set_proposer(hyb)
    assert ex.generate(prompt, params).output_ids == expected
    assert fired, "copy never fired on a repeating prompt"
