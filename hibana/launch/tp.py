"""`hibana serve <target> --tp N`: one target tensor-parallel on 2 or 4 DGX Sparks (docs/tensor-parallel.md).

Rank 0 runs here and serves HTTP; ranks 1..N-1 run on the peers: `HIBANA_TP_PEERS` (comma-separated, or
`HIBANA_TP_PEER` for two Sparks), else hosts at the other end of RoCE links that answer ssh. Before each serve the
checkout is mirrored to each peer (`rsync --delete`, .git included: it replaces whatever is at that path there), each
peer's Python environment is synced (`uv sync --frozen`), and the model, draft and 3-bit checkpoint are copied to it
(rsync copies only what changed). Paths inside `$HOME` map onto each peer's `$HOME` so peers may use different
usernames. Every rank runs `hibana engine ... --tp N --tp-rank R`; rank 0 broadcasts its EngineConfig, so every rank
serves with rank 0's settings.

A rank that ends, however it ends, ends the others within a second (the ranks' TCP link to the primary), and the group
restarts, up to 5 times in 10 minutes. SIGTERM or Ctrl-C reaches rank 0 alone: it drains its requests, and the stop it
broadcasts ends ranks 1..N-1; with the SSD tier on, every rank stores its cache first. HIBANA_TP_PREFIX is a command
every rank runs under, e.g. "nsys profile -o /path/tp4_%h ..." (%h: each host's name).
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hibana.engine.config import rehome
from hibana.launch import guard
from hibana.launch.preflight import pinned_snapshots, snapshot_dir
from hibana.launch.settings import CHECKOUT, Settings

TP_PORT = 29500  # where the ranks meet on rank 0's link address
RESTARTS, RESTART_WINDOW = 5, 600


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def ssh(peer_host: str, command: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", peer_host, command], **kw)


def _host_of(peer_spec: str) -> str:
    """Strip an optional `user@` prefix from an ssh peer specification."""
    return peer_spec.rsplit("@", 1)[-1]


def _parse_peer_list(raw: str) -> list[str]:
    return [item for item in re.split(r"[\s,]+", raw.strip()) if item]


def peers(s: Settings, tp: int = 2) -> list[str]:
    """`tp - 1` peer ssh targets: HIBANA_TP_PEER for tp=2 (so a config listing four Sparks still serves two),
    HIBANA_TP_PEERS, else RoCE neighbors answering ssh (a switch shows every peer; a 4-Spark ring shows only the two
    neighbors, so --tp 4 on a ring needs HIBANA_TP_PEERS)."""
    need = tp - 1
    if need < 1:
        return []
    raw_one = s.get("HIBANA_TP_PEER")
    raw_list = s.get("HIBANA_TP_PEERS")
    if raw_one and need == 1:
        found = _parse_peer_list(raw_one)
        if len(found) != 1:
            raise RuntimeError(f"HIBANA_TP_PEER must name one peer for --tp 2, got {len(found)}: {found}")
        return found
    if raw_list:
        found = _parse_peer_list(raw_list)
        if len(found) != need:
            hint = "; set HIBANA_TP_PEER to the peer for --tp 2" if need == 1 else ""
            raise RuntimeError(f"HIBANA_TP_PEERS must list {need} peer(s) for --tp {tp}, got {len(found)}: {found}{hint}")
        return found
    if raw_one:
        raise RuntimeError(f"HIBANA_TP_PEER names one peer; set HIBANA_TP_PEERS to {need} peers for --tp {tp}")
    discovered: list[str] = []
    for net in sorted(Path("/sys/class/infiniband").glob("*/device/net/*")):
        out = subprocess.run(["ip", "-4", "neigh", "show", "dev", net.name], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if "FAILED" in line or not line.split():
                continue
            ip = line.split()[0]
            if ip in discovered:
                continue
            if subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", ip, "true"], capture_output=True).returncode == 0:
                discovered.append(ip)
                if len(discovered) == need:
                    return discovered
    if need == 1:
        raise RuntimeError("no peer found: set HIBANA_TP_PEER to the other Spark's address on the RoCE link")
    raise RuntimeError(f"found {len(discovered)} of {need} peers on the RoCE links (a ring shows only the two neighbors): "
                       f"set HIBANA_TP_PEERS to {need} comma-separated ssh targets")


def peer(s: Settings) -> str:
    """HIBANA_TP_PEER, else the first host at the other end of a RoCE link that answers ssh."""
    return peers(s, 2)[0]


def peer_home(peer_host: str) -> Path:
    """`peer_host`'s `$HOME`, so paths inside this Spark's `$HOME` map cleanly when usernames differ."""
    out = ssh(peer_host, 'printf %s "$HOME"', capture_output=True, text=True, check=True).stdout.strip()
    return Path(out) if out else Path.home()


def remote_path(local: Path, remote_home: Path) -> Path:
    """`local` mapped onto `remote_home` when it lies under this Spark's `$HOME`, else unchanged."""
    home = Path.home()
    try:
        return remote_home / local.relative_to(home)
    except ValueError:
        return local


def _resolve_peer_addr(peer_spec: str) -> str:
    """Resolve an SSH host alias or DNS name to an IP address suitable for `ip route get`."""
    import ipaddress
    import socket

    host = _host_of(peer_spec)
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    resolved = host
    try:
        ssh_cfg = subprocess.run(["ssh", "-G", peer_spec], capture_output=True, text=True, timeout=5)
        if ssh_cfg.returncode == 0:
            for line in ssh_cfg.stdout.splitlines():
                if line.startswith("hostname "):
                    resolved = line.split(None, 1)[1].strip()
                    break
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        ipaddress.ip_address(resolved)
        return resolved
    except ValueError:
        pass
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            return socket.getaddrinfo(resolved, None, family)[0][4][0]
        except OSError:
            continue
    return resolved


def link(peer_hosts: str | list[str]) -> tuple[str, str]:
    """(where the ranks meet, the network device NCCL uses) for the route to the peer(s)."""
    hosts = [peer_hosts] if isinstance(peer_hosts, str) else list(peer_hosts)
    target_ip = _resolve_peer_addr(hosts[0])
    route = subprocess.run(["ip", "-o", "route", "get", target_ip], capture_output=True, text=True, check=True).stdout.split()
    return f"{route[route.index('src') + 1]}:{TP_PORT}", route[route.index("dev") + 1]


def mirror(peer_host: str, remote_home: Path | None = None) -> None:
    """This checkout at the matching path on the peer."""
    dst = remote_path(CHECKOUT, remote_home) if remote_home is not None else CHECKOUT
    ssh(peer_host, f"mkdir -p {shlex.quote(str(dst))}", check=True)
    run(["rsync", "-a", "--delete", "--exclude", ".venv", "--exclude", "__pycache__", "--exclude", "*.egg-info",
         "--exclude", "results", f"{CHECKOUT}/", f"{peer_host}:{dst}/"])


# The RDMA all-reduce (kernels/rdma_oneshot.py) builds against the ibverbs headers: the system's, else unpacked into the
# Python environment from the distribution's package (no root needed).
IBVERBS = ('test -e /usr/include/infiniband/verbs.h || test -d ibverbs || '
           '{ apt-get download libibverbs-dev >/dev/null 2>&1 && dpkg -x libibverbs-dev_*.deb ibverbs && rm -f libibverbs-dev_*.deb; }')


def _ensure_local_ibverbs(log=print) -> None:
    venv = Path(sys.prefix)
    r = subprocess.run(["bash", "-c", f"cd {shlex.quote(str(venv))} && {{ {IBVERBS}; }}"])
    if r.returncode:
        log("note: no ibverbs headers on this Spark; the RDMA all-reduce cannot build (HIBANA_TP_ALLREDUCE=nccl works without)")


def setup(s: Settings, peer_host: str, w3: Path | None, log=print, models: bool = True, remote_home: Path | None = None,
          check_local_ibverbs: bool = True) -> None:
    """One peer's Python environment and copies of the model, draft and 3-bit checkpoint (only what changed; `models`
    False: the environment only, for the diagnostics)."""
    rhome = remote_home if remote_home is not None else peer_home(peer_host)
    rcheckout = remote_path(CHECKOUT, rhome)
    rvenv = remote_path(Path(sys.prefix), rhome)
    local_uv = Path.home() / ".local" / "bin" / "uv"
    found_uv = shutil.which("uv")
    if local_uv.is_file():
        uv = str(local_uv)
    elif found_uv and not found_uv.startswith("/snap/"):
        uv = found_uv
    else:
        uv = str(local_uv)
    if ssh(peer_host, "test -x ~/.local/bin/uv || command -v uv", capture_output=True).returncode:
        ssh(peer_host, "mkdir -p ~/.local/bin", check=True)
        run(["scp", "-q", uv, f"{peer_host}:.local/bin/uv"])
    log(f"syncing the Python environment on {peer_host}")
    ssh(peer_host, f"cd {shlex.quote(str(rcheckout))} && PATH=$HOME/.local/bin:/snap/bin:$PATH UV_PROJECT_ENVIRONMENT={shlex.quote(str(rvenv))} "
        "uv sync --frozen --quiet", check=True)
    if check_local_ibverbs:
        _ensure_local_ibverbs(log)
    r = ssh(peer_host, f"cd {shlex.quote(str(rvenv))} && {{ {IBVERBS}; }}")
    if r.returncode:
        log(f"note: no ibverbs headers on {peer_host}; the RDMA all-reduce cannot build (HIBANA_TP_ALLREDUCE=nccl works without)")
    if not models:
        return
    copies: list[Path] = []
    # GLM-5.4 stages per-Spark ~120 GiB slices locally (GLM54_ROOT) and scatters over RoCE; skip 474 GiB snapshot rsync.
    if not (s.target == "glm54" and s.get("GLM54_ROOT")):
        for cache, repo, revision in pinned_snapshots(s):
            snap = snapshot_dir(cache, repo, revision)
            if snap is not None:
                copies.append(snap.parents[1])  # models--<repo>, into its cache root
    if s.draft_dir is not None:
        copies.append(s.draft_dir)
    if w3 is not None:  # the served checkpoint only: w3-checkpoints/ also holds other targets' and older calibrations
        copies.append(w3)
    if copies:
        copy(peer_host, copies, log, remote_home=rhome)
    for d in (s.traces, s.ssd):
        if d is not None:
            ssh(peer_host, f"mkdir -p {shlex.quote(str(remote_path(d, rhome)))}", check=True)


def copy(peer_host: str, paths: list[Path], log=print, remote_home: Path | None = None) -> None:
    """Each directory at the matching path on the peer (rsync copies only what changed). Links out of the directory (a
    cache's blobs can link into a shared store) are copied as files: the trailing slash makes the directory the transfer root."""
    for src in paths:
        dst = remote_path(src, remote_home) if remote_home is not None else src
        ssh(peer_host, f"mkdir -p {shlex.quote(str(dst))}", check=True)
        log(f"copying {src} to {peer_host}:{dst}")
        run(["rsync", "-a", "--copy-unsafe-links", f"{src}/", f"{peer_host}:{dst}/"])


def _remap_env(env: dict[str, str], remote_home: Path) -> dict[str, str]:
    src, dst = str(Path.home()), str(remote_home)
    return {k: ":".join(rehome(part, src, dst) for part in v.split(":")) if k == "PATH" else rehome(v, src, dst)
            for k, v in env.items()}


def _is_roce_netdev(device: str) -> bool:
    return any(p.name == device for p in Path("/sys/class/infiniband").glob("*/device/net/*"))


def rank_env(s: Settings, w3: Path | None, device: str, tp: int = 2) -> dict[str, str]:
    venv_bin = str(Path(sys.prefix) / "bin")
    env = {**s.engine_env(w3), "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "CUDA_HOME": "/usr/local/cuda",
           "NCCL_SOCKET_IFNAME": device, "GLOO_SOCKET_IFNAME": device,
           "PATH": f"{venv_bin}:/usr/local/cuda/bin:/usr/bin:/bin", "PYTHONUNBUFFERED": "1"}
    env.setdefault("HIBANA_TP_ALLREDUCE", "rdma")
    for key in ("NCCL_IB_DISABLE", "NCCL_IB_HCA", "NCCL_IB_GID_INDEX", "NCCL_ALGO", "NCCL_DEBUG"):
        val = os.environ.get(key) or s.get(key)
        if val:
            env[key] = val
    # Direct-cabled ring across 4 Sparks: control plane runs over LAN sockets while RDMA carries the data plane.
    if tp > 2 and not _is_roce_netdev(device) and "NCCL_IB_DISABLE" not in env:
        env["NCCL_IB_DISABLE"] = "1"
    return env


class Group:
    """Rank 0 here and ranks 1..N-1 on the peers, each `python -u -m <module> ARGS --tp-rank R`."""

    def __init__(self, peer_hosts: str | list[str], env: dict[str, str], module: str, args: list[str],
                 show_remote: bool = True, peer_homes: dict[str, Path] | None = None):
        self.peers = [peer_hosts] if isinstance(peer_hosts, str) else list(peer_hosts)
        self.env, self.module, self.args, self.show_remote = env, module, args, show_remote
        self.peer_homes = peer_homes or {}
        self.rank0: subprocess.Popen | None = None
        self.remotes: list[subprocess.Popen] = []

    def command(self, rank: int, remote_home: Path | None = None) -> list[str]:
        prefix = shlex.split(os.environ.get("HIBANA_TP_PREFIX", ""))
        py = remote_path(Path(sys.prefix) / "bin" / "python", remote_home) if remote_home is not None else Path(sys.prefix) / "bin" / "python"
        return [*prefix, str(py), "-u", "-m", self.module, *self.args, "--tp-rank", str(rank)]

    def start(self) -> None:
        # Ctrl-C signals the terminal's whole process group. Every rank starts with SIGINT ignored (an ignored signal
        # stays ignored across exec, and Python and ssh keep it so), so only this process acts on it and passes SIGTERM
        # to rank 0 alone: the remote ssh sessions stay up until rank 0's stop has ended every rank (after storing caches).
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        self.remotes = []
        try:
            for rank, host in enumerate(self.peers, start=1):
                rhome = self.peer_homes.get(host, Path.home())
                renv = _remap_env(self.env, rhome)
                rcheckout = remote_path(CHECKOUT, rhome)
                exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in renv.items())
                remote = f"cd {shlex.quote(str(rcheckout))} && env {exports} {shlex.join(self.command(rank, rhome))}"
                # A terminal for each remote rank (-tt): it gets SIGHUP and exits when its ssh ends, which ends with this process.
                proc = subprocess.Popen(["ssh", "-tt", host, remote], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors="replace")
                self.remotes.append(proc)
            # The engine's settings are exactly the resolved ones (`rank_env`), as on one Spark (`run.install_env`): none of
            # the caller's HIBANA_* settings, e.g. HIBANA_TRACES=off, which the engine would read as a trace directory.
            base = {k: v for k, v in os.environ.items() if not k.startswith(("HIBANA_", "SHARAR_", "GLM54_"))}
            self.rank0 = subprocess.Popen(self.command(0), env={**base, **self.env}, cwd=CHECKOUT)
        finally:
            signal.signal(signal.SIGINT, previous)
        for rank, proc in enumerate(self.remotes, start=1):
            threading.Thread(target=self._relay, args=(rank, proc.stdout, self.show_remote), daemon=True).start()

    @staticmethod
    def _relay(rank: int, stream, show: bool) -> None:
        for line in stream:
            if show:
                print(f"[rank {rank}] {line.rstrip()}", flush=True)

    def wait(self) -> int:
        """Rank 0's exit status, once every remote rank is gone too: each ends by itself when rank 0's stop reaches it,
        else wait() terminates it after 30 s. With the SSD tier on, every rank stores its cache in lockstep first."""
        code = self.rank0.wait()
        deadline = time.monotonic() + 30
        for proc in self.remotes:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=max(0.1, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait()
        return code

    def signal_rank0(self, sig=signal.SIGTERM) -> None:
        if self.rank0 is not None and self.rank0.poll() is None:
            self.rank0.send_signal(sig)


def _prepare_peers(s: Settings, peer_hosts: list[str], w3: Path | None, log=print, models: bool = True) -> dict[str, Path]:
    _ensure_local_ibverbs(log)
    with ThreadPoolExecutor(max_workers=len(peer_hosts)) as pool:
        homes = dict(zip(peer_hosts, pool.map(peer_home, peer_hosts)))
        list(pool.map(lambda h: mirror(h, homes[h]), peer_hosts))
        list(pool.map(lambda h: setup(s, h, w3, log, models=models, remote_home=homes[h], check_local_ibverbs=False), peer_hosts))
    return homes


def serve(s: Settings, w3: Path | None, log=print, tp: int = 2) -> int:
    """All ranks in the foreground, restarted when any fails; returns rank 0's last exit status."""
    sys.stdout.reconfigure(line_buffering=True)  # this process's lines in order with the ranks'
    peer_hosts = peers(s, tp)
    log(f"{tp} Sparks: this one and {', '.join(peer_hosts)}")
    homes = _prepare_peers(s, peer_hosts, w3, log, models=True)
    address, device = link(peer_hosts)
    env = rank_env(s, w3, device, tp=tp)
    args = ["engine", *s.engine_args(tp=tp), "--tp-address", address]
    stopping = False
    group: Group | None = None

    def on_signal(signum, frame):  # noqa: ARG001
        nonlocal stopping
        stopping = True
        if group is not None:
            group.signal_rank0()  # rank 0 drains; the stop it broadcasts ends ranks 1..N-1

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    guard.start_thread(log=log, stop=lambda: on_signal(signal.SIGTERM, None), floor=guard.guard_kib(s.values))
    starts: list[float] = []
    while True:
        if starts:
            with ThreadPoolExecutor(max_workers=len(peer_hosts)) as pool:
                list(pool.map(lambda h: mirror(h, homes[h]), peer_hosts))
        group = Group(peer_hosts, env, "hibana", args, peer_homes=homes)
        group.start()
        code = group.wait()
        if code == 0 or stopping:
            return code
        now = time.monotonic()
        starts = [t for t in starts if now - t < RESTART_WINDOW] + [now]
        if len(starts) >= RESTARTS:
            log(f"the group failed {len(starts)} times in 10 minutes (exit {code}); not restarting")
            return code
        log(f"the group exited (status {code}); restarting in 5 s")
        time.sleep(5)


def diagnostic(module: str, args: list[str], s: Settings, log=print, tp: int = 2) -> int:
    """A multi-rank profiler (profiling.tp_comm, profiling.tp_draft_head) on all Sparks; remote output is dropped."""
    sys.stdout.reconfigure(line_buffering=True)
    peer_hosts = peers(s, tp)
    homes = _prepare_peers(s, peer_hosts, None, log, models=False)
    address, device = link(peer_hosts)
    env = rank_env(s, None, device, tp=tp)
    group = Group(peer_hosts, env, module, [*args, "--tp", str(tp), "--tp-address", address], show_remote=False, peer_homes=homes)
    group.start()
    return group.wait()
