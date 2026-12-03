# perf(w3): tune flashnext expert and trunk decode geometry

Fork branch `perf/w3-gated-decode-geometry-rebased`.

CPU-checked at `c59bd17` against upstream main `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. GB10 verification is pending on this base.

## What and why

Use two-warp CUDA blocks for eligible gated Flash-Next W3 expert calls and four K splits for its 13,312 by 2,560 trunk at 16 rows. Inkling keeps its upstream softcap arithmetic, split entries and launch ordering.

## Checks run

- `python -m compileall -q hibana` passed.
- `bash tools/check.sh cpu -rs` reported 1,343 passed and 19 skipped.
- `git diff --check upstream/main...HEAD` and `python tools/check_links.py` passed.

## Measurements

Run the GB10 suite and compare W3 numerics at the eligible row counts, including upstream Inkling coverage. Record paired quick quality, decode speed and the Flash-Next head-to-head table. [Spark command and output format](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md)

## AI assistance

Claude Code assisted with the original change. Codex assisted with the update and CPU verification. A human must review the change and complete GB10 verification before marking it ready.
