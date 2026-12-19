"""`hibana serve <target> --dp N`: N copies of one target, one a Spark, behind one endpoint (docs/data-parallel.md).

Each copy is the one-Spark server (`hibana serve <target> --<profile>`): here, and on each peer that `hibana serve
--tp` would use (`HIBANA_TP_PEERS`, `HIBANA_TP_PEER` for two). The checkout, Python environment and model are prepared
on the peers as for tensor parallel (`tp._prepare_peers`), and each peer's copy reads this Spark's settings, its paths
inside `$HOME` mapped onto the peer's. Every copy listens on 127.0.0.1 at the target's port + 100; the peers' are
reached through ssh tunnels, so no copy is exposed on the network. `router.Router` serves the target's own port.

SIGTERM or Ctrl-C stops the router and asks every copy to stop (SIGTERM: each drains its requests and stores its SSD
tier as one Spark does). A copy that exits leaves the others serving; when every copy has exited, so does this.
"""
from __future__ import annotations

import asyncio
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from hibana.engine.config import rehome
from hibana.launch import tp
from hibana.launch.router import Router
from hibana.launch.settings import CHECKOUT, Settings, config_file, read_config_file

BACKEND_OFFSET = 100  # each copy's port: the target's + 100 (the peers' tunnels: + 100 + rank)


def _user_settings() -> dict[str, str]:
    """The HIBANA_* settings this Spark resolved from (its config file, then its environment over it)."""
    values = read_config_file(config_file())
    values.update({k: v for k, v in os.environ.items() if k.startswith("HIBANA_")})
    return values


def _serve_args(s: Settings, args, port: int, home: Path | None = None) -> list[str]:
    """One copy's `hibana serve` arguments: the target and profile, this launch's options, its port."""
    out = ["serve", s.target, f"--{s.profile}", "--port", str(port), "--no-fetch"]
    for flag, attr in (("--context-length", "context_length"), ("--max-batch", "max_batch"),
                       ("--proposer", "proposer"), ("--spec", "spec"), ("--draft-precision", "draft_precision"),
                       ("--spec-depths", "spec_depths"), ("--accept-default", "accept_default")):
        value = getattr(args, attr, None)
        if value is not None:
            out += [flag, str(value)]
    if getattr(args, "traces", False):
        out.append("--traces")
    if getattr(args, "draft", None):
        draft = str(Path(args.draft).expanduser().resolve())
        out += ["--draft", rehome(draft, str(Path.home()), str(home)) if home is not None else draft]
    return out


class Copies:
    """The N servers: copy 0 here, copies 1..N-1 on the peers through ssh (a tunnel each)."""

    def __init__(self, s: Settings, args, peers: list[str], homes: dict[str, Path], port: int):
        self.s, self.args, self.peers, self.homes, self.port = s, args, peers, homes, port
        self.procs: list[subprocess.Popen] = []

    def pidfile(self) -> str:
        return f"/tmp/hibana-dp-{self.port}.pid"

    def start(self) -> None:
        python = str(Path(sys.prefix) / "bin" / "python")
        # Every copy starts with SIGINT ignored (it stays so across exec): Ctrl-C reaches this process alone, which
        # stops each copy with SIGTERM once the router has stopped taking requests.
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            base = {k: v for k, v in os.environ.items()}
            self.procs.append(subprocess.Popen([python, "-u", "-m", "hibana", *_serve_args(self.s, self.args, self.port)],
                                               env=base, cwd=CHECKOUT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                               text=True, errors="replace"))
            user = _user_settings()
            for rank, host in enumerate(self.peers, start=1):
                home = self.homes[host]
                env = {k: rehome(v, str(Path.home()), str(home)) for k, v in user.items()}
                rpython = tp.remote_path(Path(python), home)
                remote = (f"cd {shlex.quote(str(tp.remote_path(CHECKOUT, home)))} && echo $$ > {self.pidfile()} && exec env "
                          + " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
                          + f" {shlex.quote(str(rpython))} -u -m hibana "
                          + shlex.join(_serve_args(self.s, self.args, self.port, home)))
                tunnel = f"{self.port + rank}:127.0.0.1:{self.port}"
                self.procs.append(subprocess.Popen(["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                                                    "-L", tunnel, host, remote], stdin=subprocess.DEVNULL,
                                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"))
        finally:
            signal.signal(signal.SIGINT, previous)
        for rank, proc in enumerate(self.procs):
            threading.Thread(target=self._relay, args=(rank, proc.stdout), daemon=True).start()

    @staticmethod
    def _relay(rank: int, stream) -> None:
        for line in stream:
            print(f"[copy {rank}] {line.rstrip()}", flush=True)

    def addresses(self) -> list[tuple[str, int]]:
        return [("127.0.0.1", self.port)] + [("127.0.0.1", self.port + rank) for rank in range(1, len(self.procs))]

    def alive(self) -> list[bool]:
        return [p.poll() is None for p in self.procs]

    def stop(self, timeout: float = 60.0) -> None:
        """SIGTERM to every copy (each drains, as one Spark does), then wait; whatever is left is ended."""
        if self.procs and self.procs[0].poll() is None:
            self.procs[0].send_signal(signal.SIGTERM)
        for host in self.peers:
            tp.ssh(host, f"test -f {self.pidfile()} && kill -TERM $(cat {self.pidfile()}) 2>/dev/null; rm -f {self.pidfile()}",
                   capture_output=True)
        deadline = time.monotonic() + timeout
        for p in self.procs:
            try:
                p.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait()


def peers(s: Settings, dp: int) -> list[str]:
    """The first dp - 1 peers: HIBANA_TP_PEER for dp=2 (so a config listing four Sparks still serves two), else the
    first dp - 1 of HIBANA_TP_PEERS, else RoCE neighbors."""
    if dp == 2:
        one = tp._parse_peer_list(s.get("HIBANA_TP_PEER"))
        if one:
            if len(one) != 1:
                raise RuntimeError(f"HIBANA_TP_PEER must name one peer for --dp 2, got {len(one)}: {one}")
            return one
    listed = tp._parse_peer_list(s.get("HIBANA_TP_PEERS") or s.get("HIBANA_TP_PEER"))
    if not listed:
        return tp.peers(s, dp)
    if len(listed) < dp - 1:
        raise RuntimeError(f"--dp {dp} needs {dp - 1} peers; HIBANA_TP_PEERS lists {len(listed)}")
    return listed[:dp - 1]


def serve(s: Settings, w3: Path | None, args, dp: int, log=print) -> int:
    """Every copy and the router in the foreground; returns once the router has stopped and every copy has exited."""
    sys.stdout.reconfigure(line_buffering=True)
    hosts = peers(s, dp)
    log(f"data parallel: {dp} copies, this Spark and {', '.join(hosts)}")
    homes = tp._prepare_peers(s, hosts, w3, log, models=True)
    copies = Copies(s, args, hosts, homes, s.port + BACKEND_OFFSET)
    copies.start()
    router = Router(copies.addresses(), log=log)
    stop = asyncio.Event()

    async def main() -> int:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        while not all(await router.check()):  # every copy loads before the endpoint opens
            if not all(copies.alive()) or stop.is_set():
                log("data parallel: a copy exited before serving; stopping the others")
                return 1
            await asyncio.sleep(2)
        ready = asyncio.Event()
        server = asyncio.create_task(router.serve(s.host, s.port, ready))
        waiter = asyncio.create_task(ready.wait())
        done, _ = await asyncio.wait({server, waiter}, return_when=asyncio.FIRST_COMPLETED)
        if server in done:
            waiter.cancel()
            server.result()  # propagate bind error
        log(f"serving on {s.url} (data parallel: {dp} copies)")
        while not stop.is_set() and any(copies.alive()):
            await asyncio.sleep(1)
            for rank, ok in enumerate(copies.alive()):
                if not ok and router.policy.healthy[rank]:
                    router.policy.healthy[rank] = False
                    log(f"data parallel: copy {rank} exited; the others keep serving")
        server.cancel()
        return 0

    try:
        code = asyncio.run(main())
    finally:
        log("data parallel: stopping every copy")
        copies.stop()
    return code
