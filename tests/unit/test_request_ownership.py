"""Request ownership regressions; real control flow and small CPU state buffers."""

import asyncio
import time
from types import SimpleNamespace

import pytest
import torch

from hibana.engine.loop import EngineLoop, Ticket
from hibana.engine.request import Request, State
from hibana.engine.sampler import SamplingParams
from hibana.engine.scheduler import Scheduler
from hibana.engine.spec import SpecDecoder
from hibana.engine.contracts import VerifiedFeatures
from hibana.cache.request_state import StateManager, Reservation
from tests.unit.test_radix import make, snaps
from tests.unit.test_scheduler import FakeExecutor


@pytest.mark.parametrize('stop', ['length', 'eos'])
def test_finished_prefill_releases_once(stop):
    ex = FakeExecutor(pages=100, slots=4)
    sched = Scheduler(ex)
    params = SamplingParams(max_new_tokens=1 if stop == 'length' else 8,
                            stop_token_ids=(1000,) if stop == 'eos' else ())
    r = sched.submit([1] * 10, params)
    sched.run_until_idle()
    sched.cancel(r)
    sched.step()
    assert r.finished and r.released
    assert ex.released == [r.request_id]
    assert len(ex.kv_pool._free) == 100 and len(ex.state_pool._free) == 4
    assert sched.metrics.finished == 1 and sched.metrics.cancelled == 0


def test_queued_cancellation_is_terminal_and_idempotent():
    ex = FakeExecutor(pages=100, slots=4)
    sched = Scheduler(ex)
    r = sched.submit([1], SamplingParams())
    sched.cancel(r)
    sched.cancel(r)
    sched.step()
    assert r.finished and r.finish_reason == 'cancelled'
    assert r.state == State.CANCELLED and r.released
    assert sched.metrics.cancelled == 1 and sched.active == 0
    assert len(ex.kv_pool._free) == 100 and len(ex.state_pool._free) == 4


def test_idle_engine_publishes_queued_cancellation():
    async def scenario():
        ex = FakeExecutor(pages=1)
        engine = EngineLoop(Scheduler(ex))
        engine.start()
        try:
            ticket = await asyncio.wait_for(engine.submit([1], SamplingParams()), 2)
            engine.cancel(ticket)
            tokens, finished, reason = await asyncio.wait_for(ticket.queue.get(), 2)
            assert tokens == [] and finished and reason == 'cancelled'
            assert not engine.tickets
        finally:
            engine.stop = True
            await asyncio.to_thread(engine.thread.join, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('reason', ['length', 'stop', 'cancelled'])
def test_terminal_notification_observes_retired_ticket(monkeypatch, reason):
    from hibana.engine import loop as server

    async def scenario():
        engine = EngineLoop(Scheduler(FakeExecutor()))
        loop = asyncio.get_running_loop()
        finished = engine.sched.submit([1], SamplingParams(max_new_tokens=1, stop_token_ids=(7,)))
        active = engine.sched.submit([2], SamplingParams(max_new_tokens=8))
        tickets = [Ticket(queue=asyncio.Queue(), loop=loop, ready=loop.create_future(), req=req)
                   for req in (finished, active)]
        engine.tickets.update((t.req.request_id, t) for t in tickets)
        if reason == 'cancelled':
            engine.sched.cancel(finished)
        else:
            finished.push(7 if reason == 'stop' else 8)
        active.push(9)
        notify = server._notify

        def observe_notification(event_loop, callback, event):
            # The HTTP loop can consume a notification as soon as it is posted.
            # Inspect that boundary directly instead of relying on thread timing.
            if event[1]:
                assert finished.request_id not in engine.tickets
            assert active.request_id in engine.tickets
            notify(event_loop, callback, event)

        monkeypatch.setattr(server, '_notify', observe_notification)
        engine._publish()
        tokens = [] if reason == 'cancelled' else [7 if reason == 'stop' else 8]
        assert await asyncio.wait_for(tickets[0].queue.get(), 2) == (tokens, True, reason)
        assert await asyncio.wait_for(tickets[1].queue.get(), 2) == ([9], False, '')
        engine._publish()
        await asyncio.sleep(0)  # execute any erroneously repeated notification
        assert all(t.queue.empty() for t in tickets)
        assert engine.tickets == {active.request_id: tickets[1]}

    asyncio.run(scenario())


def test_streamed_tokens_wait_for_the_next_rounds_gpu_wait():
    """After a step whose round waited for the GPU, a running request's new tokens are held until the next round's
    wait (SpecDecoder.on_wait), off the host's path between rounds; first tokens and finished requests go at once, and
    a step without a wait delivers as before."""
    async def scenario():
        ex = FakeExecutor()
        ex.spec = SimpleNamespace(on_wait=None)
        engine = EngineLoop(Scheduler(ex))
        assert ex.spec.on_wait == engine._on_wait
        loop = asyncio.get_running_loop()
        active = engine.sched.submit([2], SamplingParams(max_new_tokens=8))
        ending = engine.sched.submit([3], SamplingParams(max_new_tokens=2))
        engine.sched.running += [active, ending]
        tickets = [Ticket(queue=asyncio.Queue(), loop=loop, ready=loop.create_future(), req=req) for req in (active, ending)]
        engine.tickets.update((t.req.request_id, t) for t in tickets)
        engine._waited = True  # the step's round waited for the GPU
        active.push(5)
        ending.push(6)
        engine._publish()  # first tokens go now
        assert await asyncio.wait_for(tickets[0].queue.get(), 2) == ([5], False, '')
        assert await asyncio.wait_for(tickets[1].queue.get(), 2) == ([6], False, '')
        active.push(7)
        ending.push(8)  # finishes (length)
        engine._publish()
        assert await asyncio.wait_for(tickets[1].queue.get(), 2) == ([8], True, 'length')
        await asyncio.sleep(0)
        assert tickets[0].queue.empty() and engine._held
        engine._on_wait()  # the next round waits for the GPU
        assert await asyncio.wait_for(tickets[0].queue.get(), 2) == ([7], False, '')
        assert not engine._held
        active.push(9)
        engine._waited = False  # a step without a wait (plain decode, prefill): delivered after it
        engine._publish()
        assert await asyncio.wait_for(tickets[0].queue.get(), 2) == ([9], False, '')

    asyncio.run(scenario())


@pytest.mark.parametrize('accepted', range(4))
@pytest.mark.parametrize('budget', range(1, 5))
@pytest.mark.parametrize('stop_kind', ['length', 'eos'])
@pytest.mark.parametrize('strategy', ['snapshots', 'reconstruct'])
def test_speculative_commit_matches_returned_prefix(accepted, budget, stop_kind, strategy):
    # Marker j+1 represents the state after processing j+1 verify input tokens.
    pool = SimpleNamespace(ssm_all=torch.zeros((1, 2, 1)), conv_all=torch.zeros((1, 2, 1)), num_slots=2)
    freed = []
    ex = SimpleNamespace(state_pool=pool, kv_pool=SimpleNamespace(free_ids=freed.extend))
    ex.state = StateManager(ex.kv_pool, pool)
    spec = SpecDecoder.__new__(SpecDecoder)
    spec.ex, spec.k, spec.steps, spec.timing = ex, 3, 4, False
    spec.proposer = SimpleNamespace(accepted_batch=lambda *args: None)
    spec.inter_ssm_all = torch.arange(1, 5).reshape(1, 1, 4, 1).float()
    spec.conv_windows_all = spec.inter_ssm_all.clone()
    if strategy == 'reconstruct':
        def replay(pool, slots, counts):
            for row, (slot, count) in enumerate(zip(slots, counts)):
                pool.ssm_all[:, slot] = spec.inter_ssm_all[:, row, count - 1]
        spec.replay = SimpleNamespace(batch=1, steps=4, run=replay)
    spec.reset_stats()
    draft = [20, 30, 40]
    target = draft + [50]
    if accepted < 3:
        target[accepted] = 99
    proposed_output = draft[:accepted] + [target[accepted]]
    count = min(len(proposed_output), budget)
    stop_ids = (proposed_output[budget - 1],) if stop_kind == 'eos' and budget <= len(proposed_output) else ()
    params = SamplingParams(max_new_tokens=budget + 1 if stop_kind == 'length' else 20,
                            stop_token_ids=stop_ids)
    r = Request([1, 2, 3], params, slot=1, pages=torch.tensor([101, 102, 103]), prefill_pos=3)
    r.committed_len = 3
    r.push(10)
    r.reservation = Reservation(torch.tensor([104, 105, 106, 107]), [104, 105, 106, 107])
    now = time.perf_counter()
    spec._accept([r], torch.tensor([draft]), torch.tensor([target]), VerifiedFeatures(), now, now)
    expected = count if stop_kind == 'length' or stop_ids else len(proposed_output)
    assert r.output_ids == [10] + proposed_output[:expected]
    assert pool.ssm_all[0, 1, 0].item() == expected
    assert pool.conv_all[0, 1, 0].item() == expected
    assert r.pages.tolist() == list(range(101, 104 + expected))
    assert freed == list(range(104 + expected, 108))
    assert spec.emitted == expected
    assert r.committed_len == len(r.prompt_ids) + len(r.output_ids) - 1


def test_flush_preserves_active_prefix_until_last_release():
    cache, kv, st = make()
    pages = kv.alloc(4)
    slot = st.alloc_slot()
    cache.insert([1, 2, 3, 4], pages, snaps({4: slot}))
    match = cache.match([1, 2, 3, 4, 5])
    first, second = cache.lock(match.node, owner="a"), cache.lock(match.node, owner="b")
    cache.flush()
    assert not set(pages.tolist()) & set(kv._free)
    assert slot not in st._free
    assert cache.match([1, 2, 3, 4, 5]).length == 0
    cache.unlock(first)
    assert not set(pages.tolist()) & set(kv._free)
    cache.unlock(second)
    assert len(kv._free) == 999 and len(st._free) == 19
    assert cache.cached_tokens == 0


@pytest.mark.parametrize("copy_source", [True, False])
@pytest.mark.parametrize("env,guard_reason", [
    pytest.param({}, "stop", id="default"),
    pytest.param({"HIBANA_REPORT_REPETITION_STOP": "1"}, "repetition", id="opt-in"),
])
def test_visible_guard_distinguishes_a_shared_prefix_copy_from_a_loop(copy_source, env, guard_reason):
    from hibana.engine.config import EngineConfig, using
    from hibana.engine.think_guard import apply_think_guard

    # The shared URL stem repeats every 31 tokens and fills the short window.
    stem = list(range(100, 128))
    lines = [stem + [400 + i, 198, 271] for i in range(50)]
    source = [token for line in lines for token in line]
    output = source if copy_source else lines[0] * 50
    stop = 248046
    req = Request([9, *source, 8], SamplingParams(max_new_tokens=2400, stop_token_ids=(stop,)))
    with using(EngineConfig.from_env(env)):
        for token in [*output, stop]:
            for emitted in apply_think_guard(req, [token], enabled_override=True):
                req.push(emitted)
            if req.finished:
                break
    if copy_source:
        assert req.output_ids == [*source, stop]
        assert req.finish_reason == "stop"
    else:
        assert req.finish_reason == guard_reason
        assert req.output_ids[-1] == stop and len(req.output_ids) < len(output)


@pytest.mark.parametrize("start,restated,closes", [
    (81, False, False),
    (640, True, False),
    (640, False, True),
])
def test_thinking_guard_allows_early_and_restated_multiplier_schedules(start, restated, closes):
    from hibana.engine.config import current
    from hibana.engine.think_guard import apply_think_guard

    cfg = current()
    # The diagnosed long gram repeats four times, 43 tokens apart, as the
    # model writes a periodic multiplier schedule for a 60-step chain.
    schedule = list(range(100, 143)) * 4
    prompt = [9, *schedule, 8] if restated else [9, 8]
    req = Request([*prompt, cfg.think_open_id, 198], SamplingParams(max_new_tokens=24000, stop_token_ids=(cfg.think_eos_id,)))
    trace = [*range(1000, 1000 + start), *schedule]
    for token in trace:
        next_token, = apply_think_guard(req, [token], enabled_override=True)
        req.push(next_token)
        if next_token == cfg.think_close_id:
            break
    if closes:
        assert req.output_ids[-1] == cfg.think_close_id
        assert start < len(req.output_ids) <= len(trace)
    else:
        assert req.output_ids == trace


def test_explicit_thinking_budget_forces_close_on_the_plain_path_without_a_newline():
    from hibana.engine import think_close
    from hibana.engine.config import current, using

    with using(current().replace(think_open_id=62, think_close_id=63)):
        req = Request([62, 7], SamplingParams(max_new_tokens=10, stop_token_ids=(), thinking_budget=0))
        logits = torch.zeros((1, 64))
        logits[0, 5] = 10
        think_close.sample(logits, [req], [7], torch.zeros(64, dtype=torch.bool))
        assert logits.argmax(-1).tolist() == [63]
        req.push(63)
        logits.zero_()
        logits[0, 5] = 10
        think_close.sample(logits, [req], [63], torch.zeros(64, dtype=torch.bool))
        assert logits.argmax(-1).tolist() == [5]


def test_explicit_budget_forces_the_right_verify_row_and_respects_an_earlier_close():
    from hibana.engine import think_close
    from hibana.engine.config import current, using

    with using(current().replace(think_open_id=62, think_close_id=63)):
        reqs = [Request([62], SamplingParams(max_new_tokens=20, stop_token_ids=())) for _ in range(2)]
        for req in reqs:
            req.params.thinking_budget = 5
            for token in [2, 3, 4]:
                req.push(token)
        logits = torch.zeros((8, 64))
        logits[:, 5] = 10
        logits[4, 63] = 20
        drafts = torch.tensor([[5, 6, 7], [63, 6, 7]])
        prev = torch.tensor([4, 5, 6, 7, 4, 63, 6, 7])
        newline = torch.zeros(64, dtype=torch.bool)
        newline[4] = True
        think_close.verify(logits, reqs, drafts, prev, newline)
        assert logits.argmax(-1).view(2, 4).tolist() == [[5, 5, 63, 5], [63, 5, 5, 5]]


def test_explicit_budget_replaces_the_legacy_fractional_cap():
    from hibana.engine.config import current
    from hibana.engine.think_guard import apply_think_guard

    cfg = current()
    req = Request([cfg.think_open_id], SamplingParams(max_new_tokens=1800, stop_token_ids=(cfg.think_eos_id,)))
    req.params.thinking_budget = 1500
    req.output_ids = list(range(3000, 4400))
    assert apply_think_guard(req, [198], enabled_override=True) == [198]
