"""Muse Glimmer's kernels against PyTorch operators, and its executor on the pinned checkpoint with the DFlash2 draft:
repeat runs, the law of what it emits, the prefix cache past the sliding window, and retracted and stopped requests."""
import gc

import pytest
import torch

from hibana.engine.sampler import SamplingParams
from hibana.model.muse import config as c
from hibana.target import MUSE

PROMPTS = ["Write a Python function that returns the n-th Fibonacci number iteratively.",
           "Explain in three sentences how a hash map resolves collisions.",
           "Translate 'good morning' into Spanish, French and German, one per line.",
           "Name three rivers in Africa."]


@pytest.fixture(scope="module", params=("sim-bf16", "nvfp4"))  # the full layers' K/V: `exact`'s, the other profiles'
def runtime(request):
    from hibana.cache.spec_budget import SpecConfig
    from hibana.engine import config
    from hibana.engine.executor import Executor
    from hibana.target import load_model
    try:
        snap = MUSE.snapshot_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    gc.collect()
    torch.cuda.empty_cache()
    with config.using(config.current().replace(target="muse", w3_decode=False, w3_checkpoint=None, kv_format=request.param)):
        model = load_model(MUSE, snap, log=None)
        ex = Executor(model, max_batch=4, max_context=16384, spec_config=SpecConfig("dflash2", 15))
        ex.capture_graphs(log=None)
    template, tok = MUSE.chat_template(snap), MUSE.tokenizer(snap)
    yield ex, lambda text: tok.encode(template.render([{"role": "user", "content": text}]))
    ex.flush_cache()
    del ex, model
    gc.collect()
    torch.cuda.empty_cache()


def long_text() -> str:
    """A prompt more than a prefill chunk past the sliding window."""
    from hibana.benchmark_workloads import CODE_QUESTION, frozen_source
    source = frozen_source()
    backwards = "\n".join(source.splitlines()[::-1])
    return f"Here is inference-engine source, then its lines backwards, then the source again:\n{source}\n{backwards}\n{source}\n{CODE_QUESTION}"


def free(ex) -> tuple[int, int, int, int]:
    return (ex.kv_pool.free_count, ex.kv_pool.sliding.free_count, ex.state_pool.free_count, len(ex.spec.proposer.free_slots))


@pytest.mark.parametrize("rows", [1, 16, 17, 65, 1100])  # each tile, and an input split into pieces
def test_packed_linear_matches_the_dequantized_product(rows):
    from hibana.model.muse.linear import PackedLinear
    from hibana.weights.modelopt import unpack_fp4
    gen = torch.Generator(device="cuda").manual_seed(rows)
    n, k = (192, 64), 6656  # two projections stacked, padded to a multiple of 128 rows
    tensors = {"b.weight_scale_2": torch.tensor(0.01), "a.weight_scale_2": torch.tensor(0.01)}
    for name, out in zip("ab", n):
        tensors[f"{name}.weight"] = torch.randint(0, 256, (out + 8, k // 2), dtype=torch.uint8, generator=gen, device="cuda")
        tensors[f"{name}.weight_scale"] = (torch.rand(out + 8, k // 16, generator=gen, device="cuda") * 0.9 + 0.1).to(torch.float8_e4m3fn)
    lin = PackedLinear.load(tensors, ("a", "b"), "cuda")
    x = torch.randn(rows, k, generator=gen, device="cuda").bfloat16()
    want = x.double() @ torch.cat([unpack_fp4(tensors[f"{p}.weight"], tensors[f"{p}.weight_scale"]) for p in "ab"]).double().T * 0.01
    out = lin(x)
    assert out.shape == (rows, 384) and not out[:, want.shape[1]:].any()
    assert (out[:, :want.shape[1]].double() - want).norm() / want.norm() < 3e-3  # BF16's rounding is 1.7e-3
    assert torch.equal(out[-1:], lin(x[-1:]))  # a row's bits do not depend on its company


@pytest.mark.parametrize("lengths", [(16, 4, 1, 8), (1, 1, 1), (5, 16, 2), (16,)])
def test_packed_window_rows_match_each_row_alone(lengths):
    """Adaptive verification's packed sequences: contexts within and past the window, and one key short of a block."""
    from hibana.kernels.inkling_attention import attention
    from hibana.model.muse.attention import SCALE, WINDOW_STEPS, PackedRows
    gen = torch.Generator(device="cuda").manual_seed(len(lengths))
    normal = lambda *shape: torch.randn(shape, generator=gen, device="cuda").bfloat16()  # noqa: E731
    integers = lambda values: torch.tensor(values, dtype=torch.int32, device="cuda")  # noqa: E731
    keys = [n + held for n, held in zip(lengths, (3000, 31, 2047, 0))]
    offsets, indptr = (torch.nn.functional.pad(integers(x).cumsum(0), (1, 0)).int() for x in (lengths, keys))
    seq = integers([i for i, n in enumerate(lengths) for _ in range(n)])
    pos = integers([j for n in lengths for j in range(n)])
    rows = PackedRows(offsets, seq, pos, indptr)
    q, gate = normal(sum(lengths), c.NUM_ATTENTION_HEADS, c.HEAD_DIM), normal(sum(lengths), c.NUM_ATTENTION_HEADS * c.HEAD_DIM)
    caches = tuple(normal(sum(keys), 1, c.NUM_KV_HEADS, c.HEAD_DIM) for _ in range(2))
    indices = torch.randperm(sum(keys), generator=gen, device="cuda").int()

    def run(q, starts, row_len, gate, steps):
        none = torch.full(q.shape[:2], float("-inf"), device="cuda")
        return attention(q, None, None, none, caches, starts, indices, row_len, c.SLIDING_WINDOW, SCALE, gate, 0, steps)
    assert rows.rows.shape[0] == (sum(lengths) + (WINDOW_STEPS - 1) * len(lengths)) // WINDOW_STEPS * WINDOW_STEPS
    packed = run(q[rows.rows], rows.program_starts, rows.program_len, gate[rows.rows], WINDOW_STEPS)[rows.cells]
    alone = run(q, indptr[seq], rows.row_len, gate, 1)
    assert rows.row_len.tolist() == [k - n + j + 1 for n, k in zip(lengths, keys) for j in range(n)]
    assert (packed.float() - alone.float()).norm() / alone.float().norm() < 5e-3


@pytest.mark.parametrize("rows", [1, 16, 2048])
def test_kernels_match_pytorch(rows):
    from hibana.kernels.muse import gated, sandwich
    gen = torch.Generator(device="cuda").manual_seed(rows)
    normal = lambda *shape: torch.randn(shape, generator=gen, device="cuda")  # noqa: E731
    y, stream = normal(rows, c.HIDDEN_SIZE).bfloat16(), (normal(rows, c.HIDDEN_SIZE) * 30).bfloat16()
    post, following = (1 + 0.1 * normal(c.HIDDEN_SIZE) for _ in range(2))

    def norm(x, weight, eps):
        x = x.double()
        return (x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.double()).bfloat16()

    def close(got, want):  # one BF16 step apart at most, where the FP32 sum rounds to the other side
        assert got.dtype == want.dtype == torch.bfloat16
        assert ((got.double() - want.double()).abs() <= 2.0 ** -7 * want.double().abs()).all()
        assert (got == want).double().mean() > 0.99

    want = (stream.double() + norm(y, post, c.POST_NORM_EPS).double()).bfloat16()
    out = sandwich(y, stream, post, following, c.POST_NORM_EPS, c.RMS_NORM_EPS)
    assert (stream == want).double().mean() > 0.99 and (stream.double() - want.double()).abs().max() <= 1.0  # the stream, in place
    close(out, norm(stream, following, c.RMS_NORM_EPS))
    product = normal(rows, 9216).bfloat16() * 4  # the gate is a slice of the fused projection
    x, gate = normal(rows, 4096).bfloat16(), product[:, -4096:]
    close(gated(x, gate), (x.double() * torch.sigmoid(gate.double())).bfloat16())


@pytest.mark.parametrize("graphs, batch", [(True, 1), (False, 3), (True, 3), (True, 4)])
def test_repeat_runs_are_identical_and_return_their_memory(runtime, graphs, batch):
    """Three requests replay the graphs of four, with a padded row."""
    ex, chat = runtime
    ex.flush_cache()
    before, rounds = free(ex), ex.spec.emitted - ex.spec.accepted
    ex.use_graphs = graphs
    try:
        runs = []
        for _ in range(2):
            reqs = ex.generate_batch([(chat(p), SamplingParams(max_new_tokens=48)) for p in PROMPTS[:batch]])
            runs.append([r.output_ids for r in reqs])
            ex.flush_cache()
            assert free(ex) == before
    finally:
        ex.use_graphs = True
    assert runs[0] == runs[1]
    assert ex.spec.emitted - ex.spec.accepted > rounds and ex.spec.accepted > 0


@pytest.mark.parametrize("graphs, temperature", [(True, 0.0), (False, 0.0), (True, 1.0)])
def test_reported_logprobs_are_the_model_law_at_the_predicting_row(runtime, graphs, temperature):
    """Prefill, then verified rounds, one request past the sliding window beside short ones: every emitted token's
    logprob against a stand-alone prefill of prompt + output, whose attention is `attention.reference`. Not exact: that
    forward keeps its K/V in BF16 and its products see other row counts. A rejected draft's K/V left in place, a window
    off by a page or another request's row would put the typical token nats away."""
    ex, chat = runtime
    ex.flush_cache()
    ex.use_graphs = graphs
    prompts = [chat(long_text())[-c.SLIDING_WINDOW - 700:], *(chat(p) for p in PROMPTS[:2])]
    try:
        reqs = ex.generate_batch([(ids, SamplingParams(max_new_tokens=64, logprobs=True, temperature=temperature, seed=3)) for ids in prompts])
    finally:
        ex.use_graphs = True
    for r in reqs:
        assert len(r.output_logprobs) == len(r.output_ids) > 1
        ids = torch.tensor(r.prompt_ids + r.output_ids[:-1], device=ex.device)
        with torch.inference_mode():
            norm = ex.model.prefill(ids)["norm"][len(r.prompt_ids) - 1:]
            law = torch.log_softmax(ex.model.logits(norm).float(), -1)
        gaps = (torch.tensor(r.output_logprobs, device=ex.device) - law.gather(1, torch.tensor(r.output_ids, device=ex.device)[:, None])[:, 0]).abs()
        print(f"prompt {len(r.prompt_ids)}: |gap| median {gaps.median():.4f} mean {gaps.mean():.4f} max {gaps.max():.4f}")
        assert gaps.median() < 0.05 and gaps.mean() < 0.5


def test_prefix_cache_continues_past_the_window_like_a_cold_prefill(runtime):
    """A follow-up resumes at the first reply's end, whose window of 2,048 keys lives in the sliding pool."""
    ex, chat = runtime
    ex.flush_cache()
    before = free(ex)
    first = ex.generate(chat(long_text()), SamplingParams(max_new_tokens=48))
    assert len(first.prompt_ids) > c.SLIDING_WINDOW + c.PREFILL_CHUNK
    ids = first.prompt_ids + first.output_ids + chat("Now make it twice as fast.")
    params = SamplingParams(max_new_tokens=32, logprobs=True)
    hit = ex.generate(ids, params)
    assert hit.prefix_len >= len(first.prompt_ids)
    saved, ex.cache = ex.cache, None
    try:
        cold = ex.generate(ids, params)
    finally:
        ex.cache = saved
    same = next((i for i, (a, b) in enumerate(zip(hit.output_ids, cold.output_ids)) if a != b), len(cold.output_ids))
    gaps = [abs(a - b) for a, b in zip(hit.output_logprobs[:same], cold.output_logprobs[:same])]
    print(f"resumed at {hit.prefix_len} of {len(ids)}: {same} tokens equal, |gap| max {max(gaps, default=0):.4f}")
    assert same >= 8 and sum(gaps) / same < 0.1
    ex.flush_cache()
    assert free(ex) == before


def test_retracted_and_stopped_requests_continue_and_return_their_memory(runtime):
    ex, chat = runtime
    ex.flush_cache()
    before = free(ex)
    prompts = [chat(p) for p in PROMPTS[:3]]
    full = ex.generate_batch([(ids, SamplingParams(max_new_tokens=40, ignore_eos=True)) for ids in prompts])
    ex.flush_cache()
    stop = full[1].output_ids[9]
    reqs = [ex.admit(ids, SamplingParams(max_new_tokens=40, ignore_eos=i != 1, stop_token_ids=(stop,) if i == 1 else None))
            for i, ids in enumerate(prompts)]
    ex.prefill_batch([(r, len(r.prompt_ids)) for r in reqs])
    ex.decode_step(reqs)
    ex.release(reqs[2])  # cancelled while its batch goes on
    ex.retract(reqs[0])
    streamed = reqs[0].output_ids[:]
    ex.admit(reqs[0].prompt_ids, reqs[0].params, reqs[0])
    ex.prefill(reqs[0])
    while active := [r for r in reqs[:2] if not r.finished]:
        ex.decode_step(active)
    assert reqs[0].output_ids[:len(streamed)] == streamed and len(reqs[0].output_ids) == 40
    assert reqs[1].finish_reason == "stop" and reqs[1].output_ids[-1] == stop and reqs[1].output_ids.count(stop) == 1
    for r in reqs[:2]:
        ex.release(r)
    ex.flush_cache()
    assert free(ex) == before
