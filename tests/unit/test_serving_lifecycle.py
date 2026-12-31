import asyncio
import threading
import multiprocessing
import os
import signal
import socket
import time
from types import SimpleNamespace

import pytest
import torch
import httpx

from hibana.api.server import _persist_prefixes
from hibana.engine import config
from hibana.engine.loop import DRAIN_RELEASE_S, EngineLoop, EngineUnavailable
from hibana.api.validation import _sampling_from
from hibana.engine.sampler import SamplingParams
from hibana.engine.scheduler import Scheduler, SchedulerConfig
from hibana.engine.contracts import ProposerContext
from hibana.proposers.mtp import MtpProposer
from tests.unit.test_runtime_safety import tiny_executor


def _shutdown_server(pipe):
    import uvicorn
    from contextlib import asynccontextmanager
    from hibana.api.server import create_app
    with pytest.MonkeyPatch.context() as patches:
        ex = tiny_executor(patches)
        original = ex.decode_step
        def slow(reqs):
            time.sleep(.01)
            return original(reqs)
        ex.decode_step = slow
        engine = EngineLoop(Scheduler(ex))
        engine.start()
        tok = SimpleNamespace(encode=lambda text: [1], decode=lambda ids, **kwargs: 'x' * len(ids))
        app = create_app(engine, tok, None, {})
        original_lifespan = app.router.lifespan_context
        @asynccontextmanager
        async def observe_shutdown(app):
            async with original_lifespan(app):
                yield
            pipe.send((engine.failure, engine.sched.active, ex.kv_pool.free_count))
        app.router.lifespan_context = observe_shutdown
        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        pipe.send(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(app, log_level='error', timeout_graceful_shutdown=5))
        try:
            server.run(sockets=[sock])
        finally:
            engine.drain(2)
            engine.thread.join(3)


@pytest.mark.skipif(os.name != 'posix', reason='SIGTERM lifecycle on the serving platform')
def test_sigterm_drains_an_inflight_http_stream():
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_shutdown_server, args=(child,))
    process.start()
    try:
        assert parent.poll(10)
        url = f'http://127.0.0.1:{parent.recv()}'
        with httpx.Client(timeout=5, trust_env=False) as client:
            for _ in range(100):
                try:
                    if client.get(url + '/health').status_code == 200:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(.05)
            with client.stream('POST', url + '/v1/completions', json={
                    'prompt': [1, 2], 'max_tokens': 128.0, 'temperature': 0, 'stream': True}) as response:
                assert response.status_code == 200
                lines = response.iter_lines()
                first = next(line for line in lines if line.startswith('data:'))
                os.kill(process.pid, signal.SIGTERM)
                text = first + '\n' + '\n'.join(lines)
                assert '"finish_reason": "length"' in text and '[DONE]' in text
                assert '"error"' not in text
        assert parent.poll(10)
        assert parent.recv() == (None, 0, 1024)
        process.join(5)
        assert not process.is_alive()
    finally:
        if process.is_alive():
            process.kill()
        process.join(5)
        parent.close()
        child.close()


def test_http_integral_numbers_keep_internal_integer_contract():
    params = _sampling_from({'max_tokens': 128.0, 'top_k': 20.0, 'seed': 7.0})
    assert type(params.max_new_tokens) is int and params.max_new_tokens == 128
    assert type(params.top_k) is int and type(params.seed) is int
    with pytest.raises(ValueError):
        SamplingParams(max_new_tokens=128.0).validate()


def test_engine_thread_owns_inference_context_for_startup_tensors(monkeypatch):
    async def scenario():
        with torch.inference_mode():
            ex = tiny_executor(monkeypatch)
        engine = EngineLoop(Scheduler(ex))
        engine.start()
        try:
            ticket = await engine.submit([1, 2], SamplingParams(max_new_tokens=3))
            while True:
                _, done, reason = await asyncio.wait_for(ticket.queue.get(), 2)
                if done:
                    assert reason == 'length' and len(ticket.req.output_ids) == 3
                    break
            assert engine.failure is None
        finally:
            engine.drain(1)
            await asyncio.to_thread(engine.thread.join, 2)
    asyncio.run(scenario())


@pytest.mark.parametrize('deadline', [0, 2])
def test_drain_finishes_accepted_work_or_bounds_it(monkeypatch, deadline):
    async def scenario():
        ex = tiny_executor(monkeypatch)
        engine = EngineLoop(Scheduler(ex))
        entered, proceed = threading.Event(), threading.Event()
        original = ex.decode_step
        def pause(reqs):
            entered.set()
            assert proceed.wait(2)
            return original(reqs)
        ex.decode_step = pause
        engine.start()
        try:
            ticket = await engine.submit([1, 2], SamplingParams(max_new_tokens=8))
            assert await asyncio.to_thread(entered.wait, 2)
            engine.drain(deadline)
            assert not engine.healthy
            with pytest.raises(EngineUnavailable):
                await engine.submit([1], SamplingParams())
            proceed.set()
            tokens, reason = [], None
            while True:
                new, done, reason = await asyncio.wait_for(ticket.queue.get(), 2)
                tokens += new
                if done:
                    break
            await asyncio.to_thread(engine.thread.join, 2)
            assert not engine.thread.is_alive() and engine.sched.active == 0
            assert len(ex.kv_pool._free) == 1024 and engine.failure is None
            if deadline:
                assert len(tokens) == 8 and reason == 'length'
            else:  # the passed deadline cancels it as the server, and it stays cacheable
                assert reason == 'cancelled' and len(tokens) < 8 and ticket.req.cacheable
        finally:
            proceed.set()
            engine.stop = True
            await asyncio.to_thread(engine.thread.join, 2)
    asyncio.run(scenario())


PROMPT = list(range(1, 71))


def _draining_engine(monkeypatch, exit_on_failure: bool):
    """An engine on the CPU executor with a prefix cache, a slowed decode and one request running at a time;
    `os._exit` and the SSD tier's persist recorded instead of run."""
    ex = tiny_executor(monkeypatch, cache=True)
    decode = ex.decode_step
    def slow(reqs):
        time.sleep(.02)
        return decode(reqs)
    ex.decode_step = slow
    exits, persisted = [], []
    monkeypatch.setattr('hibana.engine.loop.os._exit', exits.append)
    with config.using(config.current().replace(exit_on_failure=exit_on_failure)):
        engine = EngineLoop(Scheduler(ex, SchedulerConfig(max_running=1)))
    ex.persist_prefixes = lambda log=None: persisted.append(engine.thread.is_alive()) or 0
    return ex, engine, exits, persisted


async def _finish_reason(ticket, tokens: int = 0):
    """The finish reason, or with `tokens` None once that many tokens have streamed (before the end)."""
    got = 0
    while True:
        new, done, reason = await asyncio.wait_for(ticket.queue.get(), 5)
        got += len(new)
        if done:
            return reason
        if tokens and got >= tokens:
            return None


@pytest.mark.parametrize('exit_on_failure', [True, False])
@pytest.mark.parametrize('release_raises', [False, True])
def test_a_passed_drain_deadline_cancels_and_caches_what_is_left(monkeypatch, exit_on_failure, release_raises):
    """Requests nobody cancelled over HTTP (a force-exited server) are cancelled at the drain deadline and cached as any
    cancelled request, the engine stops cleanly and the persist runs, with HIBANA_EXIT_ON_FAILURE on or off. A release
    that raises still fails the engine: not cacheable, and the process ends when asked."""
    async def scenario():
        ex, engine, exits, persisted = _draining_engine(monkeypatch, exit_on_failure)
        if release_raises:
            release = ex.release
            def broken(req):
                if req.cancel_requested:
                    raise RuntimeError('injected release failure')
                return release(req)
            ex.release = broken
        engine.start()
        try:
            running = await engine.submit(PROMPT, SamplingParams(max_new_tokens=400))  # 8 s of decode
            queued = await engine.submit(PROMPT[:40] + [99] * 10, SamplingParams(max_new_tokens=400))  # behind it
            assert await _finish_reason(running, tokens=3) is None
            engine.drain(.2)
            reasons = (await _finish_reason(running), await _finish_reason(queued))
            await asyncio.to_thread(engine.thread.join, 5)
            assert not engine.thread.is_alive() and engine.sched.active == 0
            if release_raises:
                assert reasons[0] == 'error' and 'injected release failure' in engine.failure
                assert not running.req.cacheable and exits == ([1] if exit_on_failure else [])
                return
            assert reasons == ('cancelled', 'cancelled') and engine.failure is None and exits == []
            req = running.req
            seq = req.prompt_ids + req.output_ids[:-1]
            assert req.cacheable and 3 <= len(req.output_ids) < 400
            assert ex.cache.match(seq, touch=False).length == len(seq)  # its prompt and partial reply, in the tree
            assert queued.req.released and ex.kv_pool.free_count + ex.cache.cached_tokens == 1024
            _persist_prefixes(ex, engine, print)
            assert persisted == [False]  # it ran, with the engine stopped
        finally:
            engine.stop = True
            await asyncio.to_thread(engine.thread.join, 2)
    asyncio.run(scenario())


def test_a_step_past_the_drain_deadline_still_skips_the_persist_then_caches_its_request(monkeypatch):
    """A step that outlasts the deadline keeps the engine thread alive, so the persist is skipped meanwhile; once it
    returns, the request is cancelled and cached (the release allowance counts from the cancel, not the deadline)."""
    async def scenario():
        ex, engine, exits, persisted = _draining_engine(monkeypatch, exit_on_failure=True)
        decode = ex.decode_step
        wedged, proceed = threading.Event(), threading.Event()
        def hang(reqs):
            if engine.drain_deadline is not None:
                wedged.set()
                assert proceed.wait(10)
            return decode(reqs)
        ex.decode_step = hang
        engine.start()
        try:
            ticket = await engine.submit(PROMPT, SamplingParams(max_new_tokens=400))
            assert await _finish_reason(ticket, tokens=3) is None
            engine.drain(.1)
            assert await asyncio.to_thread(wedged.wait, 5)
            await asyncio.to_thread(engine.thread.join, .5 + DRAIN_RELEASE_S)  # past the deadline and the allowance
            assert engine.thread.is_alive()
            _persist_prefixes(ex, engine, print)
            assert persisted == []
            proceed.set()
            assert await _finish_reason(ticket) == 'cancelled'
            await asyncio.to_thread(engine.thread.join, 5)
            assert engine.failure is None and exits == [] and ticket.req.cacheable
            seq = ticket.req.prompt_ids + ticket.req.output_ids[:-1]
            assert ex.cache.match(seq, touch=False).length == len(seq)
        finally:
            proceed.set()
            engine.stop = True
            await asyncio.to_thread(engine.thread.join, 2)
    asyncio.run(scenario())


def test_drain_deadline_cancels_a_submit_still_in_inbox_and_fails_a_stuck_release(monkeypatch):
    """A submit still in `inbox` when `drain(0)` fires is cancelled once admitted (not missed and failed after
    DRAIN_RELEASE_S). A request that stays active past DRAIN_RELEASE_S after cancellation still fails the engine."""
    from hibana.engine.loop import Ticket

    async def late_inbox():
        ex, engine, exits, _ = _draining_engine(monkeypatch, exit_on_failure=True)
        monkeypatch.setattr('hibana.engine.loop.DRAIN_RELEASE_S', 0.15)
        loop = asyncio.get_running_loop()
        ticket = Ticket(queue=asyncio.Queue(), loop=loop, ready=loop.create_future())
        fired = False
        idle = engine.sched.idle
        def enqueue_at_drain():
            nonlocal fired
            idle()
            if not fired:
                fired = True
                engine._enqueue(('submit', PROMPT, SamplingParams(max_new_tokens=400), ticket, ()))
                engine.drain(0.0)
        engine.sched.idle = enqueue_at_drain
        engine.start()
        try:
            await asyncio.wait_for(ticket.ready, 5)
            assert await _finish_reason(ticket) == 'cancelled'
            await asyncio.to_thread(engine.thread.join, 5)
            assert engine.failure is None and exits == [] and not engine.thread.is_alive()
        finally:
            engine.stop = True
            await asyncio.to_thread(engine.thread.join, 2)

    async def stuck_release():
        ex, engine, exits, _ = _draining_engine(monkeypatch, exit_on_failure=True)
        monkeypatch.setattr('hibana.engine.loop.DRAIN_RELEASE_S', 0.15)
        step = engine.sched.step
        def ignore_cancel():
            for r in (*engine.sched.running, *engine.sched.prefilling):
                if r.cancel_requested:
                    time.sleep(.02)
                    return
            step()
        engine.sched.step = ignore_cancel
        engine.start()
        try:
            ticket = await engine.submit(PROMPT, SamplingParams(max_new_tokens=400))
            assert await _finish_reason(ticket, tokens=2) is None
            engine.drain(0.05)
            assert await _finish_reason(ticket) == 'error'
            await asyncio.to_thread(engine.thread.join, 5)
            assert 'drain deadline exceeded' in (engine.failure or '') and exits == [1]
        finally:
            engine.stop = True
            await asyncio.to_thread(engine.thread.join, 2)

    asyncio.run(late_inbox())
    asyncio.run(stuck_release())


def _graceful_server(pipe, grace: float):
    """`serve`'s HTTP part as it runs: `_serve_http` under HIBANA_SHUTDOWN_GRACE_S=`grace`, then the engine's drain and
    `_persist_prefixes`. Reports what the engine released (finish reason, outputs, the sequence's length and how much of
    it the tree holds) and whether the engine thread was alive when the persist ran, and when."""
    from hibana.api.server import _serve_http, create_app
    config.install(config.EngineConfig(shutdown_grace_s=grace))
    with pytest.MonkeyPatch.context() as patches:
        ex = tiny_executor(patches, cache=True)
        decode = ex.decode_step
        def slow(reqs):
            time.sleep(.05)
            return decode(reqs)
        ex.decode_step = slow
        released, persisted = [], []
        release = ex.release
        def record(req):
            release(req)
            seq = req.prompt_ids + req.output_ids[:-1]
            released.append((req.finish_reason, len(req.output_ids), len(seq), ex.cache.match(seq, touch=False).length))
        ex.release = record
        engine = EngineLoop(Scheduler(ex))
        ex.persist_prefixes = lambda log=None: persisted.append((engine.thread.is_alive(), time.monotonic())) or 0
        engine.start()
        tok = SimpleNamespace(encode=lambda text: [1], decode=lambda ids, **kwargs: 'x' * len(ids))
        app = create_app(engine, tok, None, {})
        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        sock.close()
        pipe.send(port)
        http_stopped = None
        try:
            _serve_http(app, '127.0.0.1', port)
            http_stopped = time.monotonic()
        finally:
            engine.drain(timeout=5)
            engine.thread.join(timeout=6)
            _persist_prefixes(ex, engine, print)
        pipe.send({'failure': engine.failure, 'released': released, 'persisted': persisted, 'http_stopped': http_stopped,
                   'pages': ex.kv_pool.free_count + ex.cache.cached_tokens})


@pytest.mark.skipif(os.name != 'posix', reason='SIGTERM lifecycle on the serving platform')
def test_sigterm_past_the_shutdown_grace_cuts_the_stream_and_caches_it_for_the_persist():
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_graceful_server, args=(child, 1.0))
    process.start()
    error, lines, t_term = None, [], None
    try:
        assert parent.poll(30)
        url = f'http://127.0.0.1:{parent.recv()}'
        with httpx.Client(timeout=60, trust_env=False) as client:
            for _ in range(200):
                try:
                    if client.get(url + '/health').status_code == 200:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(.05)
            with client.stream('POST', url + '/v1/completions', json={
                    'prompt': PROMPT, 'max_tokens': 400, 'temperature': 0, 'stream': True}) as response:  # 20 s of decode
                assert response.status_code == 200
                try:
                    for line in response.iter_lines():
                        lines.append(line)
                        if t_term is None and line.startswith('data:'):
                            t_term = time.monotonic()
                            os.kill(process.pid, signal.SIGTERM)
                except httpx.HTTPError as exc:
                    error = type(exc).__name__
                t_end = time.monotonic()
        assert parent.poll(30)
        server = parent.recv()
        process.join(10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
        process.join(5)
        parent.close()
        child.close()
    text = '\n'.join(lines)
    # the client: cut off at the grace (an incomplete chunked body), never a reply that looks finished
    assert error == 'RemoteProtocolError' and '[DONE]' not in text and '"finish_reason": "' not in text
    assert t_term is not None and 1.0 <= t_end - t_term < 6.0
    # the engine: the cancelled request's prompt and partial reply in the tree; the persist after the HTTP server
    # stopped, with the engine stopped
    [(reason, outputs, n, cached)] = server['released']
    assert reason == 'disconnected' and 1 < outputs < 400 and cached == n == len(PROMPT) + outputs - 1
    [(alive, at)] = server['persisted']
    assert server['failure'] is None and not alive and at >= server['http_stopped'] and server['pages'] == 1024


def test_mtp_bonus_and_cached_prefix_never_read_unwritten_draft_kv(monkeypatch):
    ex = tiny_executor(monkeypatch, cache=True)
    kv = torch.full((1025,), float('nan'))
    writes = []
    def write(tokens, hidden, positions, pages):
        assert len(tokens) == len(hidden) == len(pages)
        kv[pages.long()] = hidden[:, 0]
        writes.extend(pages.tolist())
    def forward(tokens, hidden, positions, pages, qo_lens, kv_pages):
        write(tokens, hidden, positions, pages)
        assert all(torch.isfinite(kv[p.long()]).all() for p in kv_pages)
        return hidden
    def logits(hidden):
        out = torch.zeros((len(hidden), 128))
        out[:, 7] = 10
        return out
    ex.model.logits = logits
    from hibana.proposers.draft_head import TargetHead
    head = SimpleNamespace(bytes=0, write_kv=write, forward=forward, logits=logits, draft_head=TargetHead(logits), head_input=lambda d: d)
    proposer = MtpProposer(head, ProposerContext(ex.device, 4, 512))
    ex.set_proposer(proposer)
    for _ in range(2):
        r = ex.admit([7] * 70, SamplingParams(max_new_tokens=13))
        ex.prefill(r)
        while not r.finished:
            ex.decode_step([r])
            assert torch.isfinite(kv[r.pages[1:r.committed_len].long()]).all()
        assert r.spec_emitted == 12
        ex.release(r)
    assert proposer.cache_hits == 1 and proposer.cache_fallbacks == 0
    # A missing or foreign row (an SSD store written without it) keeps the target hit, and the draft goes on from a
    # stand-in row: one approximate draft KV row, every one written. Updated from main, where it stopped drafting.
    match = ex.cache.match([7] * 69)
    match.snapshot.auxiliary.clear()
    r = ex.admit([7] * 70, SamplingParams(max_new_tokens=3))
    ex.prefill(r)
    assert r.prefix_len > 0 and proposer.ready(r) and proposer.cache_fallbacks == 1
    while not r.finished:
        ex.decode_step([r])
        assert torch.isfinite(kv[r.pages[1:r.committed_len].long()]).all()
    assert r.spec_rounds > 0 and r.output_ids == [7] * 3
    ex.release(r)
    ex.flush_cache()
    assert ex.kv_pool.free_count == 1024


def test_mtp_guide_uses_its_requests_last_accepted_row():
    from hibana.engine.config import current, using
    from hibana.engine.contracts import StepInputs, VerifiedFeatures
    from hibana.proposers.draft_head import TargetHead
    from hibana.proposers.mtp import MtpState
    from hibana.target import FLASHNEXT

    attended = []

    def forward(tokens, hidden, positions, pages, lengths, kv_pages):
        attended.extend(p.tolist() for p in kv_pages)
        return hidden

    def logits(hidden):
        return torch.ones(len(hidden), 8)

    device = torch.device("cpu")
    head = SimpleNamespace(target=FLASHNEXT, bytes=0, forward=forward, head_input=lambda value: value,
                           draft_head=TargetHead(logits))
    with using(current().replace(mtp_qsa_guide=True, mtp_qsa_guide_width=3, mtp_qsa_guide_local=4)):
        proposer = MtpProposer(head, ProposerContext(device, 2, 100_000), k=1)

    length = 65_537
    requests = [
        SimpleNamespace(context_len=length, pages=torch.arange(start, start + length, dtype=torch.int32),
                        output_ids=[1], params=SamplingParams(),
                        proposer_state=MtpState(draft_pos=length - 1, pending_token=1, pending_hidden=torch.ones(1, 1)))
        for start in (10, 100_000)
    ]
    selection = torch.tensor([[[50, 51, 52], [10, 100, 105]],
                              [[100_010, 100_015, 100_020], [100_030, 100_035, 100_040]]], dtype=torch.int32)
    features = VerifiedFeatures(layers={43: selection})
    for row, (req, count) in enumerate(zip(requests, (2, 1))):
        req.proposer_state.qsa_guide_pages = proposer._capture_qsa_guide(req, features, row, count)
    selection.fill_(0)

    pages = torch.tensor([[300_000], [300_001]], dtype=torch.int32)
    inputs = StepInputs(torch.ones(2, dtype=torch.int64), torch.full((2,), length - 1), torch.tensor([1, 2]))
    proposer.propose(requests, pages, inputs, graphs=False)
    assert attended == [
        [11, 100, 105, 65_543, 65_544, 65_545, 300_000],
        [100_010, 100_015, 100_020, 165_533, 165_534, 165_535, 300_001],
    ]


def test_prefill_checkpoints_align_to_each_forward_not_absolute_positions(monkeypatch):
    """Updated from main (placement): the forward that ends a prompt places one snapshot, its last chunk end, the last
    point of its own 64-token grid before the end (main also placed a 2,048-token grid)."""
    ex = tiny_executor(monkeypatch, cache=True)
    req = SimpleNamespace(prefill_len=2172, branching_seqlen=0, cache_enabled=True, cacheable=True, params=SamplingParams())
    assert ex._checkpoint_positions(req, 1910, 2172) == [(2166, False)]
    assert ex._checkpoint_positions(req, 0, 2172) == [(2112, False)]
    for start in range(1900, 2050):
        positions = [p for p, _ in ex._checkpoint_positions(req, start, 2172)]
        assert all(start < p < 2172 and (p - start) % 64 == 0 for p in positions)
        assert not positions or 2172 - positions[-1] <= 64
