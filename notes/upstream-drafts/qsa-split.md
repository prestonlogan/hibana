# perf(qsa): split sparse decode and verify attention

Fork branch `perf/qsa-splitk-decode-rebased`.

CPU-checked at `db137eb` against upstream main `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. GB10 verification is pending on this base.

## What and why

Split sparse attention for 1 to 16 Flash-Next decode or verify rows into eight page ranges. Each call owns its scratch and the reduction masks empty partials. Eligible calls use this path by default.

## Checks run

- `python -m compileall -q hibana` passed.
- `bash tools/check.sh cpu -rs` reported 1,343 passed and 19 skipped.
- `git diff --check upstream/main...HEAD` and `python tools/check_links.py` passed.

## Measurements

Run the GB10 suite, including the sparse kernel checks for empty partials and continuation. Rerun both Fast main baselines, the paired quick quality and speed evaluations, and the FP8 KV head-to-head table. The prior Spark baselines and split-K quick quality receipt were on the old base. [Spark command and output format](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md)

## AI assistance

Claude Code assisted with the original change. Codex assisted with the update and CPU verification. A human must review the change and complete GB10 verification before marking it ready.
