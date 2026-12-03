# feat(engine): offer a smoother mixed prefill cadence

Fork branch `upstream/smooth-streaming-r2`.

CPU-checked at `e78aecd` against upstream main `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. GB10 verification is pending on this base.

## What and why

An active decode can wait through two chunks while another request is prefilling. Set `HIBANA_SMOOTH_STREAMING=1` to yield after one chunk under that mixed load. A new prefill arrival can still use the second opportunity and an isolated prefill retains its cadence.

## Checks run

- `python -m compileall -q hibana` passed.
- `bash tools/check.sh cpu -rs` reported 1,345 passed and 19 skipped.
- `git diff --check upstream/main...HEAD` and `python tools/check_links.py` passed.
- The Cloud executor interrupted the first run. I matched its completed progress to the collected test IDs and ran the remaining cases at the same tip. The totals cover both portions.

## Measurements

Run the GB10 suite, paired quick quality and speed and the Flash-Next head-to-head table. Check maximum token-emission gaps with a long prefill overlapping active decode. [Spark command and output format](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md)

## AI assistance

Codex assisted with the update and CPU verification. A human must review the change and complete GB10 verification before marking it ready.
