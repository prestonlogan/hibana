# perf(flashnext): add opt-in cuda hyperconnection mixing

Fork branch `perf/hyper-mix-cuda-rebased`.

CPU-checked at `fc5e3a6` against upstream main `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. GB10 verification is pending on this base.

## What and why

Set `HIBANA_HYPER_MIX_CUDA=16` to opt into CUDA HyperConnection mixing through 16 rows. The path mixes BF16 activations and may differ from the FP8 path. The SSD prefix identity includes the selected mix setting.

## Checks run

- `python -m compileall -q hibana` passed.
- `bash tools/check.sh cpu -rs` reported 1,343 passed and 19 skipped.
- `git diff --check upstream/main...HEAD` and `python tools/check_links.py` passed.

## Measurements

Run the GB10 suite, paired quick quality and speed, Flash-Next head-to-head and the lossy gate with the mix enabled in the candidate. Verify that SSD prefix reuse stays isolated across modes. [Spark command and output format](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md)

## AI assistance

Claude Code assisted with the original change. Codex assisted with the update and CPU verification. A human must review the change and complete GB10 verification before marking it ready.
