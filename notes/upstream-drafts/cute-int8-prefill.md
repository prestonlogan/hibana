# perf(gdn): offer cute prefill for int8 state windows

Fork branch `upstream/cute-int8-prefill-r2`.

CPU-checked at `66ac671` against upstream main `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. GB10 verification is pending on this base.

## What and why

Set `HIBANA_GDN_CUTE_INT8_PREFILL=1` to reuse the indexed CuTe prefill launch on materialized int8 GDN windows. State returns to the original sequence and checkpoint slots. The existing Triton path handles the default and ineligible shapes.

## Checks run

- `python -m compileall -q hibana` passed.
- `bash tools/check.sh cpu -rs` reported 1,344 passed and 19 skipped.
- `git diff --check upstream/main...HEAD` and `python tools/check_links.py` passed.
- The Cloud executor interrupted the first run. I matched its completed progress to the collected test IDs and ran the remaining cases at the same tip. The totals cover both portions.

## Measurements

Run the GB10 suite and compare Flash-Next and Qwen 27B with int8 state in both arms. Capture paired quick quality and speed, the two head-to-head tables, checkpoint parity and the lossy gate verdicts. [Spark command and output format](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md)

## AI assistance

Codex assisted with the update and CPU verification. A human must review the change and complete GB10 verification before marking it ready.
