Not tested on any GPU. CPU-checked only.

# perf(gdn): offer cute prefill for int8 state windows

Fork branch `upstream/cute-int8-prefill` at `68ee4ba`, based on upstream main `739ee71`.

## What and why

Reuse the indexed CuTe prefill launch on materialized int8 GDN windows. Completed and checkpoint states are quantized to their original sequence and cache slots. Opt in with `HIBANA_GDN_CUTE_INT8_PREFILL=1`. The existing dispatch still checks the supported GPU, shapes and numerics policy. The Triton path remains the default and handles short or ineligible prefills.

## Checks run

- `bash tools/check.sh cpu -rs`: 1,281 passed, 19 skipped, zero failures.
- GDN backend, prefill plan and SSM format checks: 25 passed. The CPU fixture exercises the off default and distinct sequence and checkpoint destinations.
- Documentation links passed.

## Measurement needed

Run the `cute-int8` arm on the Spark. Compare the same int8 model under both backends with cached prefixes and indexed checkpoints. Capture cold prefill, greedy parity and subsequent decode. Complete the relevant GDN GPU correctness suite before enabling broader use.

## AI assistance

Codex assisted. A human must review and validate the change before submission.
