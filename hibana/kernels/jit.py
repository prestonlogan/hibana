"""torch.utils.cpp_extension.load for Hibana's JIT-built kernels, which recovers the build lock a killed first build
leaves behind.

torch's FileBaton waits on `<build dir>/lock` until it disappears, so a first compile killed mid-build (Ctrl-C, OOM, a
container stopped during startup) hangs every later start. Before loading, a lock that no process holds open is removed;
a lock held by a live build (in this or another container sharing the cache) is waited on as before.
"""

from __future__ import annotations

import errno
import fcntl
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path


_BUSY = 75  # the probe's exit status for a lock still held
_UNVERIFIED = 76  # a lock it cannot probe (another user's file, a filesystem without leases): torch waits on it as before


def _remove_unheld_lock(lock: Path) -> int:
    """Remove `lock` if no process has it open: Linux grants a write lease only then. 0 removed or absent, _BUSY held,
    _UNVERIFIED when it cannot tell."""
    try:
        fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return 0
    except OSError:
        return _UNVERIFIED
    try:
        held = os.fstat(fd)
        if not stat.S_ISREG(held.st_mode) or held.st_nlink != 1 or held.st_size != 0:
            raise RuntimeError(f"Not an empty torch extension lock: {lock}")
        try:
            fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_WRLCK)
        except OSError as exc:
            return _BUSY if exc.errno == errno.EAGAIN else _UNVERIFIED
        try:
            current = lock.lstat()
        except FileNotFoundError:
            return 0
        if (current.st_dev, current.st_ino) != (held.st_dev, held.st_ino):
            return _BUSY
        lock.unlink()
        print(f"torch extension {lock.parent.name}: removed abandoned lock", flush=True)
        return 0
    finally:
        os.close(fd)


def load(name, sources, *, build_directory=None, **kwargs):
    from torch.utils.cpp_extension import _get_build_directory, load as torch_load

    directory = Path(build_directory or _get_build_directory(name, verbose=False))
    directory.mkdir(parents=True, exist_ok=True)
    baton = directory / "lock"
    # A lock file of our own serializes Hibana's loaders; a torch build holding the baton is seen by the lease check,
    # also from another container sharing the cache.
    fd = os.open(directory / ".hibana-build.lock", os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o666)
    with os.fdopen(fd, "rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        waiting = False
        while os.path.lexists(baton):
            # In a child process: breaking a lease can deliver SIGIO, which the server must not receive.
            probe = subprocess.run([sys.executable, "-B", "-m", __name__, str(baton)], check=False)
            if probe.returncode == 0:
                break
            if probe.returncode == _UNVERIFIED:
                print(f"torch extension {name}: cannot check its build lock, waiting on it", flush=True)
                break
            if probe.returncode != _BUSY:
                raise RuntimeError(f"Could not safely verify torch extension lock: {baton}")
            if not waiting:
                print(f"torch extension {name}: waiting for live lock owner", flush=True)
                waiting = True
            time.sleep(1)
        return torch_load(name=name, sources=sources, build_directory=str(directory), **kwargs)


if __name__ == "__main__":
    signal.signal(signal.SIGIO, signal.SIG_IGN)
    raise SystemExit(_remove_unheld_lock(Path(sys.argv[1])))
