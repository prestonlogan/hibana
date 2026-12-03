# fix(kernels): recover abandoned torch extension build locks

Fork branch `fix/stale-extension-lock`.

CPU-checked at `837a70d` against upstream main `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. GB10 verification is pending on this base.

## What and why

Recover Torch extension locks left by interrupted builds. A shared wrapper serializes Hibana loads in the same build directory and uses a Linux write lease to confirm that no process holds the baton before removing it. Torch retains its usual handling when the lease cannot be verified. The startup workers from main still compile while the weights load.

## Checks run

- `python -m compileall -q hibana` passed.
- `bash tools/check.sh cpu -rs` reported 1,345 passed and 19 skipped.
- `git diff --check upstream/main...HEAD` and `python tools/check_links.py` passed.
- The focused `tests/unit/test_kernel_builds.py` suite reported 8 passed on the published head.
- The first local merge test hit two serving-lifecycle timeouts. Both passed on a focused rerun, and its isolated full run passed. The fork branch was updated independently while those tests ran.

## Measurements

Run the GB10 suite with a fresh Torch extension cache. Verify that a live first-use CUDA build keeps its baton and an abandoned baton permits a new build and load. The earlier 2,819-pass Spark receipt and native PLE recovery were on the old base. [Spark command and output format](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md)

## AI assistance

Claude Code assisted with the original change. Codex assisted with the update and CPU verification. A human must review the change and complete GB10 verification before marking it ready.
