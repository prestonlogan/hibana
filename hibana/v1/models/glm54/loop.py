"""EngineLoop adapter connecting GLM-5.4 TP4 + DFlash2 directly to hibana.api.server.

Rank 0 serves OpenAI (/v1/chat/completions, /v1/completions, /v1/models),
Anthropic (/v1/messages), SGLang (/generate), and Hibana (/health, /get_server_info)
through `hibana.api.server.create_app`. Requests submitted on Rank 0 are broadcast
in lockstep to Ranks 1..3 over `hibana.distributed.broadcast_step`; each committed
speculative block is streamed directly from Rank 0 into the request's asyncio queue.
"""

from __future__ import annotations

import asyncio
from collections import deque
import inspect
import logging
import math
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch

from hibana.distributed import broadcast_step, expect_peer_exit, get_tp_info
from hibana.engine.loop import EngineUnavailable, Ticket, _notify, _resolve
from hibana.engine.sampler import InvalidRequest, SamplingParams
from hibana.engine.scheduler import Metrics, QueueFull
from hibana.v1.models.glm54.target.config import STOP_TOKEN_IDS, VOCAB_SIZE


@dataclass
class _GlmRequest:
    request_id: int
    prompt_ids: list[int]
    params: SamplingParams
    output_ids: list[int] = field(default_factory=list)
    prefix_len: int = 0
    spec_rounds: int = 0
    spec_proposed: int = 0
    spec_accepted: int = 0
    spec_emitted: int = 0
    spec_relaxed: int = 0
    finish_reason: str | None = None
    finished: bool = False
    cancelled: bool = False
    cancel_reason: str = "cancelled"

    @property
    def prompt_tokens(self) -> int:
        return len(self.prompt_ids)


class _GlmSpecStats:
    """Minimal spec stats adapter read by server.py:/get_server_info."""

    def __init__(self) -> None:
        self.rounds = 0
        self.proposed = 0
        self.accepted = 0
        self.emitted = 0
        self.verify_seconds = 0.0

    def record(self, stats: dict, elapsed: float) -> None:
        rounds = int(stats.get("verify_steps", 0))
        accepted = int(stats.get("accepted_tokens", 0))
        emitted = int(stats.get("emitted_tokens", accepted + rounds))
        self.rounds += rounds
        self.proposed += int(stats.get("drafted_tokens", 0))
        self.accepted += accepted
        self.emitted += emitted
        self.verify_seconds += float(stats.get("decode_seconds", elapsed if rounds else 0.0))

    def stats(self) -> dict:
        r = max(1, self.rounds)
        return {
            "rounds": self.rounds,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "emitted": self.emitted,
            "accept_rate": self.accepted / max(1, self.proposed),
            "tokens_per_round": self.emitted / r,
            "round_ms": 1000.0 * self.verify_seconds / r if self.rounds else 0.0,
        }


class Glm54EngineLoop:
    """Thread-owning single-stream TP4 loop compatible with `hibana.api.server.create_app`."""

    def __init__(self, glm_engine, *, max_queued: int = 16):
        self.glm_engine = glm_engine
        self.tp = get_tp_info()
        self.max_queued = max_queued
        self.inbox: queue.Queue = queue.Queue()
        self.stop = False
        self.drain_deadline: float | None = None
        self.failure: str | None = None
        self._status_lock = threading.Lock()
        self._next_rid = 1
        self._queued_submits = 0
        self._cancelled_tickets: dict[int, str] = {}
        self._active_req: _GlmRequest | None = None
        self._active_ticket: Ticket | None = None
        self._finished = 0
        self._latencies: deque[float] = deque(maxlen=1024)
        self._spec_stats = _GlmSpecStats()
        # Expose `engine.sched.ex.spec` for `server.py:/get_server_info`.
        self.sched = SimpleNamespace(ex=SimpleNamespace(spec=self._spec_stats if glm_engine.speculate else None))
        gen_params = inspect.signature(glm_engine.generate).parameters
        self._accepts_stop_ids = "stop_token_ids" in gen_params
        self._accepts_should_stop = "should_stop" in gen_params
        self._accepts_on_prime = "on_prime" in gen_params
        self.thread = threading.Thread(target=self._run, name="hibana-glm54-engine", daemon=True)

    def start(self) -> None:
        self.thread.start()

    @property
    def healthy(self) -> bool:
        return self.failure is None and not self.stop and self.drain_deadline is None and self.thread.is_alive()

    def drain(self, timeout: float = 30.0) -> None:
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("drain timeout must be finite and nonnegative")
        with self._status_lock:
            deadline = time.monotonic() + timeout
            self.drain_deadline = min(self.drain_deadline, deadline) if self.drain_deadline is not None else deadline

    def _drain_expired(self) -> bool:
        with self._status_lock:
            return self.drain_deadline is not None and time.monotonic() >= self.drain_deadline

    def _enqueue(self, cmd) -> None:
        with self._status_lock:
            available = self.failure is None and not self.stop and self.thread.is_alive()
            if not available or (self.drain_deadline is not None and cmd[0] != "cancel"):
                raise EngineUnavailable("engine unavailable")
            if cmd[0] == "submit":
                if self._queued_submits >= self.max_queued:
                    raise QueueFull(f"request queue full ({self.max_queued})")
                self._queued_submits += 1
            self.inbox.put(cmd)

    async def submit(self, prompt_ids: list[int], params: SamplingParams, media: tuple = ()) -> Ticket:
        del media
        if not isinstance(prompt_ids, list) or not prompt_ids:
            raise InvalidRequest("prompt cannot be empty")
        if any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < VOCAB_SIZE for t in prompt_ids):
            raise InvalidRequest(f"prompt token IDs must be integers in [0, {VOCAB_SIZE})")
        params.validate()
        if params.constraint is not None:
            raise InvalidRequest("constrained output (response_format, required or named tool_choice) is not supported for glm54")
        if params.logprobs:
            raise InvalidRequest("logprobs are not supported for glm54")
        if params.relaxed or params.accept_soft > 0:
            raise InvalidRequest("relaxed acceptance is not supported for glm54")
        cap = getattr(self.glm_engine.model, "capacity", 32768)
        if len(prompt_ids) > cap:
            raise InvalidRequest(f"prompt ({len(prompt_ids)}) exceeds capacity {cap}")
        if len(prompt_ids) + max(params.max_new_tokens - 1, 0) > cap:
            raise InvalidRequest(
                f"prompt ({len(prompt_ids)}) + max_new_tokens ({params.max_new_tokens}) exceeds capacity {cap}"
            )
        loop = asyncio.get_running_loop()
        ticket = Ticket(queue=asyncio.Queue(), loop=loop, ready=loop.create_future())
        self._enqueue(("submit", list(prompt_ids), params, ticket))
        try:
            await ticket.ready
        except asyncio.CancelledError:
            self.cancel(ticket)
            raise
        return ticket

    def cancel(self, ticket: Ticket, reason: str = "cancelled") -> None:
        with self._status_lock:
            req = ticket.req
            if req is not None:
                if not req.finished:
                    req.cancelled = True
                    req.cancel_reason = reason
            else:
                self._cancelled_tickets[id(ticket)] = reason

    async def flush_cache(self) -> None:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._enqueue(("flush", fut, loop))
        await fut

    def stats(self) -> dict:
        with self._status_lock:
            running = 1 if self._active_req is not None else 0
            queued = self._queued_submits
            finished = self._finished
            latencies = tuple(self._latencies)
        return {
            "running": running,
            "queued": queued,
            "finished": finished,
            **Metrics.latency_summary(latencies),
        }

    def _broadcast(self, item):
        if self.tp.size > 1:
            return broadcast_step(item)
        return item

    def _run(self) -> None:
        with torch.inference_mode():
            self._run_loop()

    def _reject_pending(self, err: Exception) -> None:
        while True:
            try:
                cmd = self.inbox.get_nowait()
            except queue.Empty:
                break
            if cmd[0] == "submit":
                with self._status_lock:
                    self._queued_submits = max(0, self._queued_submits - 1)
                    self._cancelled_tickets.pop(id(cmd[3]), None)
                _notify(cmd[3].loop, _resolve, cmd[3].ready, None, err)
            elif cmd[0] == "flush":
                _notify(cmd[2], _resolve, cmd[1], None, err)

    def _run_loop(self) -> None:
        try:
            while not self.stop:
                cmd = None
                if self.tp.is_primary():
                    if self._drain_expired():
                        self._reject_pending(EngineUnavailable("engine draining"))
                        cmd = ("stop",)
                    else:
                        try:
                            cmd = self.inbox.get(timeout=0.05)
                        except queue.Empty:
                            if self.drain_deadline is not None:
                                cmd = ("stop",)
                    if cmd is None:
                        continue
                    kind = cmd[0]
                    if kind == "submit":
                        _, prompt_ids, params, ticket = cmd
                        with self._status_lock:
                            self._queued_submits = max(0, self._queued_submits - 1)
                            cancelled_reason = self._cancelled_tickets.pop(id(ticket), None)
                        if cancelled_reason is not None:
                            req = _GlmRequest(0, prompt_ids, params, finish_reason=cancelled_reason, finished=True, cancelled=True, cancel_reason=cancelled_reason)
                            ticket.req = req
                            _notify(ticket.loop, _resolve, ticket.ready, True)
                            _notify(ticket.loop, ticket.queue.put_nowait, ([], True, cancelled_reason))
                            continue
                        rid = self._next_rid
                        self._next_rid += 1
                        req = _GlmRequest(rid, prompt_ids, params)
                        with self._status_lock:
                            ticket.req = req
                            self._active_req = req
                            self._active_ticket = ticket
                        _notify(ticket.loop, _resolve, ticket.ready, True)
                        stop_ids = tuple(params.stop_token_ids) if params.stop_token_ids is not None else None
                        self._broadcast(("submit", prompt_ids, int(params.max_new_tokens), not params.ignore_eos, stop_ids))
                        self._execute_request(prompt_ids, int(params.max_new_tokens), not params.ignore_eos, stop_ids, req, ticket)
                    elif kind == "flush":
                        _, fut, loop = cmd
                        self._broadcast(("flush",))
                        self.glm_engine.prefix = None
                        self.glm_engine.window_state = None
                        self.glm_engine.prompt_state = None
                        _notify(loop, _resolve, fut, True)
                    elif kind == "stop":
                        self.stop = True
                        expect_peer_exit()
                        self._broadcast(("stop",))
                else:
                    msg = self._broadcast(None)
                    if msg is None:
                        continue
                    if msg[0] == "submit":
                        _, prompt_ids, max_tokens, stop_at_eos, stop_ids = msg
                        self._execute_request(prompt_ids, max_tokens, stop_at_eos, stop_ids, None, None)
                    elif msg[0] == "flush":
                        self.glm_engine.prefix = None
                        self.glm_engine.window_state = None
                        self.glm_engine.prompt_state = None
                    elif msg[0] == "stop":
                        self.stop = True
                        expect_peer_exit()
        except Exception as exc:
            logging.exception("hibana glm54 engine failed")
            self._fail(exc)

    def _execute_request(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        stop_at_eos: bool,
        stop_token_ids: tuple[int, ...] | None,
        req: _GlmRequest | None,
        ticket: Ticket | None,
    ) -> None:
        t0 = time.perf_counter()
        first_seen = False

        def on_prime(cached: int) -> None:
            if req is not None:
                req.prefix_len = int(cached)

        def emit(block) -> None:
            nonlocal first_seen
            toks = [block] if isinstance(block, int) else list(block)
            if not toks or req is None or ticket is None or req.cancelled:
                return
            if not first_seen:
                first_seen = True
                with self._status_lock:
                    self._latencies.append(time.perf_counter() - t0)
            else:
                req.spec_rounds += 1
                req.spec_emitted += len(toks)
            req.output_ids.extend(toks)
            _notify(ticket.loop, ticket.queue.put_nowait, (toks, False, None))

        def should_stop() -> bool:
            cancelled = bool((req is not None and req.cancelled) or self._drain_expired())
            return bool(self._broadcast(cancelled if self.tp.is_primary() else None))

        extra = {}
        if self._accepts_stop_ids and stop_token_ids is not None:
            extra["stop_token_ids"] = stop_token_ids
        if self._accepts_should_stop:
            extra["should_stop"] = should_stop
        if self._accepts_on_prime:
            extra["on_prime"] = on_prime

        stats = self.glm_engine.generate(prompt_ids, max_tokens, emit, stop_at_eos=stop_at_eos, **extra)
        elapsed = time.perf_counter() - t0
        self._spec_stats.record(stats, elapsed)
        if req is not None and ticket is not None:
            req.prefix_len = int(stats.get("cached_tokens", req.prefix_len))
            req.spec_rounds = int(stats.get("verify_steps", 0))
            req.spec_proposed = int(stats.get("drafted_tokens", 0))
            req.spec_accepted = int(stats.get("accepted_tokens", 0))
            req.spec_emitted = int(stats.get("emitted_tokens", req.spec_accepted + req.spec_rounds))
            eos_set = set(STOP_TOKEN_IDS if stop_token_ids is None else stop_token_ids)
            hit_eos = stop_at_eos and bool(req.output_ids) and req.output_ids[-1] in eos_set
            if req.cancelled:
                reason = req.cancel_reason
            elif hit_eos:
                reason = "stop"
            elif len(req.output_ids) >= max_tokens:
                reason = "length"
            else:
                reason = "stop"
            req.finish_reason = reason
            req.finished = True
            with self._status_lock:
                self._finished += 1
                self._active_req = None
                self._active_ticket = None
            _notify(ticket.loop, ticket.queue.put_nowait, ([], True, reason))

    def _fail(self, exc: Exception) -> None:
        with self._status_lock:
            self.failure = f"{type(exc).__name__}: {exc}"
        err = EngineUnavailable("engine unavailable")
        if self._active_ticket is not None:
            _notify(self._active_ticket.loop, _resolve, self._active_ticket.ready, None, err)
            _notify(self._active_ticket.loop, self._active_ticket.queue.put_nowait, ([], True, "error"))
            with self._status_lock:
                self._active_ticket = None
                self._active_req = None
        self._reject_pending(err)
        if self.tp.size > 1:
            os._exit(1)


def _weights_root(served) -> Path:
    env_root = os.environ.get("GLM54_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    snap = served.snapshot_dir()
    return snap.parent if (snap / "config.json").is_file() and (snap.parent / "target").is_dir() else snap


def _tokenizer_dir(root: Path) -> Path:
    for candidate in (root / "target", root / "tokenizer", root):
        if (candidate / "tokenizer.json").is_file() and (candidate / "chat_template.jinja").is_file():
            return candidate
    return root / "target" if (root / "target").is_dir() else root


def serve_glm54(
    host: str,
    port: int,
    *,
    log=print,
    spec: int = 7,
    target: str = "glm54",
    max_context: int | None = None,
    draft_dir: str | Path | None = None,
    ssl_certfile: str | None = None,
    ssl_keyfile: str | None = None,
    ssl_ca_certs: str | None = None,
) -> None:
    """Boot GLM-5.4 TP4 across all 4 Sparks and serve OpenAI/Anthropic/SGLang HTTP or HTTPS on Rank 0."""
    from hibana import target as targets
    from hibana.api.server import _memory_gib, _serve_http, create_app
    from hibana.engine.config import current as current_cfg
    from hibana.v1.models.glm54.engine import ENGINE, Glm54Engine
    from hibana.v1.models.glm54.target import fabric

    served = targets.get(target)
    root = _weights_root(served)
    tok_dir = _tokenizer_dir(root)
    capacity = int(max_context or os.environ.get("GLM54_CAPACITY", "17408"))
    chunk = int(os.environ.get("GLM54_PREFILL_GROUP", os.environ.get("GLM54_CHUNK", "8192")))
    max_queued = max(16, int(getattr(current_cfg(), "max_queued", 0) or 0))

    model = ENGINE.load(served, root, log=log, capacity=capacity, dflash=spec > 0, draft_dir=draft_dir)
    glm_engine = Glm54Engine(model, chunk=chunk)
    loop = Glm54EngineLoop(glm_engine, max_queued=max_queued)

    if not get_tp_info().is_primary():
        log(f"glm54 rank {get_tp_info().rank}: serving rank 0's requests")
        loop.start()
        loop.thread.join()
        fabric.close_prefill()
        return

    tok, tmpl = served.tokenizer(tok_dir), served.chat_template(tok_dir)
    describe = {
        "engine": "hibana",
        "target": served.name,
        "model_path": served.model_id,
        "revision": served.model_revision,
        "context_length": capacity,
        "tp_size": get_tp_info().size,
        "max_running_requests": 1,
        "chunked_prefill_size": chunk,
        "memory_gib": _memory_gib(),
        "speculative": {
            "algorithm": "dflash2",
            "draft": "dflash2",
            "draft_precision": "bf16",
            "num_draft_tokens": spec,
            "adapt": os.environ.get("GLM54_ADAPT", "off"),
        }
        if spec > 0
        else None,
        "attention_backend": os.environ.get("GLM54_PREFILL", "paired"),
        "kv_cache_dtype": "bfloat16",
        "tls": ssl_certfile is not None,
    }
    loop.start()
    app = create_app(loop, tok, tmpl, describe)
    scheme = "https" if ssl_certfile is not None else "http"
    log(f"serving on {scheme}://{host}:{port}")
    try:
        _serve_http(app, host, port, ssl_certfile=ssl_certfile, ssl_keyfile=ssl_keyfile, ssl_ca_certs=ssl_ca_certs)
    finally:
        loop.drain(timeout=5)
        loop.thread.join(timeout=8)
        if not loop.thread.is_alive():
            fabric.close_prefill()
