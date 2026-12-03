"""Share a torch extension cache without waiting forever on an abandoned FileBaton."""
import errno
import fcntl
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time


_BUSY = 75


def _remove_unheld_lock(lock: Path) -> int:
    """A kernel write lease succeeds only when no other process has the inode open."""
    try:
        fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return 0
    try:
        held = os.fstat(fd)
        if not stat.S_ISREG(held.st_mode) or held.st_nlink != 1 or held.st_size != 0:
            raise RuntimeError(f"Not an empty torch extension lock: {lock}")
        try:
            fcntl.fcntl(fd, fcntl.F_SETLEASE, fcntl.F_WRLCK)
        except OSError as exc:
            if exc.errno == errno.EAGAIN:
                return _BUSY
            raise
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


def load(name, *args, build_directory=None, **kwargs):
    from torch.utils.cpp_extension import _get_build_directory, load as torch_load

    directory = Path(build_directory or _get_build_directory(name, verbose=False))
    baton = directory / "lock"
    # A stable advisory lock serializes Hibana loaders. A legacy torch owner is
    # detected by the kernel lease check even if it runs in another container.
    fd = os.open(directory / ".hibana-build.lock", os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o666)
    with os.fdopen(fd, "rb") as stream:
        print(f"torch extension {name}: checking build cache", flush=True)
        fcntl.flock(stream, fcntl.LOCK_EX)
        waiting = False
        while os.path.lexists(baton):
            probe = subprocess.run([sys.executable, "-B", "-m", __name__, str(baton)], check=False)
            if probe.returncode == 0:
                break
            if probe.returncode != _BUSY:
                raise RuntimeError(f"Could not safely verify torch extension lock: {baton}")
            if not waiting:
                print(f"torch extension {name}: waiting for live lock owner", flush=True)
                waiting = True
            time.sleep(1)
        kwargs["verbose"] = True
        return torch_load(name, *args, build_directory=str(directory), **kwargs)


if __name__ == "__main__":
    # Lease breaks can deliver SIGIO. Isolate the signal handler from the server.
    signal.signal(signal.SIGIO, signal.SIG_IGN)
    raise SystemExit(_remove_unheld_lock(Path(sys.argv[1])))
