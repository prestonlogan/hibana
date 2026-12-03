Not tested on any GPU. CPU-checked only.

# feat(engine): offer a smoother mixed prefill cadence

Fork branch `upstream/smooth-streaming` at `c762d5f`, based on upstream main `739ee71`.

## What and why

An active decode can wait through two prefill chunks when one other request is prefilling. Add an opt-in scheduling policy that yields after one chunk under that mixed load. A new prefill arrival can still use the second opportunity, and a lone prefill keeps its existing chunk cadence.

Set `HIBANA_SMOOTH_STREAMING=1` to try it. The default remains off.

## Checks run

- `bash tools/check.sh cpu -rs`: 1,282 passed, 19 skipped, zero failures.
- The scheduler file had 16 passes. CPU timing fixtures exercise the optional yield and preserve solo prefill cadence.

## Measurement needed

Run the `smooth-streaming` arm on GB10 and compare active-stream maximum gaps, output parity, and short and long decode speed under mixed load.

## AI assistance

Codex assisted. A human must review and validate the change before submission.
