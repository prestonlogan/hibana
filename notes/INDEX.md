# Hibana fork and GPU verification index

All code and tool refs below are in [prestonlogan/hibana](https://github.com/prestonlogan/hibana). The links for existing upstream drafts are references. The new upstream candidates have offline PR bodies in [upstream-drafts](upstream-drafts/AUDIT.md).

The shorthand in the table refers to these scripts.

| Script | Availability |
|---|---|
| GB10 A/B and RTX bring-up | [`gb10_ab.sh` and `rtx_bringup.sh`](https://github.com/prestonlogan/hibana/tree/port/sm120-testkit/tools/port) |
| Release-case comparison | [`v15_fixes_gb10.sh`](https://github.com/prestonlogan/hibana/blob/port/v15-fixes-gb10/tools/port/README.md#gb10-recipe-rc-fixes) |
| RTX retune | [`rtx_sweep.sh`](https://github.com/prestonlogan/hibana/blob/port/sm120-v15-retune/tools/port/RTX-SWEEP.md) |
| Spark history | [`tc87_bisect.sh`](https://github.com/prestonlogan/hibana/blob/tools/tc87-bisect/tools/port/TC87-CHANGES.md) |
| Upstream comparisons | [`upstream_gb10.sh`](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md) |

## Current upstream drafts

All rows use upstream main `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. Fetch `upstream main` and the fork
branches in `$HIBANA`. Set `RUNNER="$TOOLS/tools/port/upstream_gb10.sh"` using the
`tools/upstream-gb10` worktree and point `$HF_CACHE`, `$DATA_DIR` and
`$OUT` at the Spark's model cache, Hibana data and output parent. The exact
invocations are below. [Runner usage](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md)

| Draft | Fork branch at checked tip | CPU passed / skipped | Mergeability | Spark command |
|---|---|---:|---|---|
| [#27](https://github.com/sharar-project/hibana/pull/27) and [body](upstream-drafts/stale-lock.md) | `fix/stale-extension-lock` at `837a70d` | 1,345 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/stale-lock" --arm stale-lock` |
| [#28](https://github.com/sharar-project/hibana/pull/28) and [body](upstream-drafts/qsa-split.md) | `perf/qsa-splitk-decode-rebased` at `db137eb` | 1,343 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/qsa-split" --arm qsa-split` |
| [#29](https://github.com/sharar-project/hibana/pull/29) and [body](upstream-drafts/w3-decode.md) | `perf/w3-gated-decode-geometry-rebased` at `c59bd17` | 1,343 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/w3-decode" --arm w3-decode` |
| [#30](https://github.com/sharar-project/hibana/pull/30) and [body](upstream-drafts/hyper-mix.md) | `perf/hyper-mix-cuda-rebased` at `fc5e3a6` | 1,343 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/hyper-mix" --arm hyper-mix` |
| [#31](https://github.com/sharar-project/hibana/pull/31) and [body](upstream-drafts/mtp-qsa.md) | `perf/mtp-qsa-guided-draft-rebased` at `f49b33e` | 1,344 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/mtp-qsa" --arm mtp-qsa` |
| [smooth-streaming](upstream-drafts/smooth-streaming.md) | `upstream/smooth-streaming-r2` at `e78aecd` | 1,345 / 19 | Clean against pinned main | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/smooth-streaming" --arm smooth-streaming` |
| [cute-int8-prefill](upstream-drafts/cute-int8-prefill.md) | `upstream/cute-int8-prefill-r2` at `66ac671` | 1,344 / 19 | Clean against pinned main | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/cute-int8" --arm cute-int8` |

## All fork branches

| Branch | PR or description | GPU run and script |
|---|---|---|
| `main` | Original fork base at the recipe pin | Historical control with Spark history. |
| `base/recipe-v1.5-rc` | Original recipe 0001 through 0028 | Raw RC control for release-case comparison and GB10 A/B. |
| `fix/rc-cpu-tests` | [Fork #3](https://github.com/prestonlogan/hibana/pull/3) | Compare its greedy outputs and decode to the raw RC in release-case comparison. |
| `fix/visible-copy-guard` | [Fork #4](https://github.com/prestonlogan/hibana/pull/4) | Verbatim list and real-loop cases in release-case comparison. Set `HIBANA_REPORT_REPETITION_STOP=1` on that candidate image for the kit's loop check. |
| `fix/thinking-restatement-guard` | [Fork #5](https://github.com/prestonlogan/hibana/pull/5) | Long repeating multiplier chain in release-case comparison. |
| `fix/explicit-thinking-budget` | [Fork #6](https://github.com/prestonlogan/hibana/pull/6) | Chat Completions and Messages budget checks in release-case comparison. |
| `fix/moe-pair-rounding` | [Fork #7](https://github.com/prestonlogan/hibana/pull/7) | 256-row parity and 1024-row full tool-suite comparison. |
| `fix/exit-on-engine-failure` | [Landed upstream #7](https://github.com/sharar-project/hibana/pull/7) | Legacy source ref. Use the isolated recipe healthcheck for the failure and restart case. |
| `fix/stale-extension-lock` | [Existing upstream #27](https://github.com/sharar-project/hibana/pull/27) | Upstream comparisons `stale-lock`, with first-use compile and startup receipts. |
| `perf/qsa-splitk-decode` | Alias of the existing #28 head | Upstream comparisons `qsa-split`. |
| `perf/qsa-splitk-decode-rebased` | [Existing upstream #28](https://github.com/sharar-project/hibana/pull/28) | Upstream comparisons `qsa-split` and sparse kernel correctness on the Spark. |
| `perf/w3-gated-decode-geometry` | Alias of the existing #29 head | Upstream comparisons `w3-decode`. |
| `perf/w3-gated-decode-geometry-rebased` | [Existing upstream #29](https://github.com/sharar-project/hibana/pull/29) | Upstream comparisons `w3-decode` and W3 kernel correctness. |
| `perf/hyper-mix-cuda` | Alias of the existing #30 head | Upstream comparisons `hyper-mix`. |
| `perf/hyper-mix-cuda-rebased` | [Existing upstream #30](https://github.com/sharar-project/hibana/pull/30) | Opt-in comparisons through 16 rows, plus arithmetic and SSD identity checks. |
| `perf/mtp-qsa-guided-draft` | Alias of the existing #31 head | Upstream comparisons `mtp-qsa`. |
| `perf/mtp-qsa-guided-draft-rebased` | [Existing upstream #31](https://github.com/sharar-project/hibana/pull/31) | Upstream comparisons `mtp-qsa`, including the 128K quality sample. |
| `port/sm120-discrete` | [Fork #1](https://github.com/prestonlogan/hibana/pull/1) | GB10 A/B first, then RTX bring-up, fallback parity and allocator fit. |
| `port/sm120-testkit` | [Fork #2](https://github.com/prestonlogan/hibana/pull/2) | Runs the GB10 A/B and rental bring-up against the original port. |
| `port/v15-fixes-gb10` | [Fork #8](https://github.com/prestonlogan/hibana/pull/8) | Runs seven release-case comparison arms against RC. |
| `release/v15-patches` | Five [recipe-ready exports](https://github.com/prestonlogan/hibana/tree/release/v15-patches/tools/recipe-v15) | Run release cases and compare the combined image against RC for greedy fixtures and decode speed. |
| `port/sm120-on-v15` | [Fork #9](https://github.com/prestonlogan/hibana/pull/9) | GB10 A/B against the fixed release, then RTX startup and untuned rental control. |
| `port/sm120-v15-retune` | [Fork #10](https://github.com/prestonlogan/hibana/pull/10) | RTX sweep against the untuned fixed port. |
| `tools/tc87-bisect` | [Fork #11](https://github.com/prestonlogan/hibana/pull/11) | Spark history with the reporter's dev5 executable. |
| `upstream/smooth-streaming-r2` | [Offline draft body](upstream-drafts/smooth-streaming.md) | Upstream comparisons `smooth-streaming`, including the longest mixed-load emission gap. |
| `upstream/cute-int8-prefill-r2` | [Offline draft body](upstream-drafts/cute-int8-prefill.md) | Upstream comparisons `cute-int8`, plus model parity for the opt-in route. |
| `tools/upstream-gb10` | Seven paired [GPU comparisons](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md) | All upstream cases in the shared harness. |
| `rebase-report` | [Report](../REPORT.md), this index and offline drafts | Documentation. |

## Spark order

1. Prepare populated model caches and an exclusively reserved Spark with an unused private port. Keep the gateway under the operator's control.
2. Run Spark history for TC-87. Capture the isolated runs first, then use a separate output directory for the five-scenario warm matrix if the first run has no bracket.
3. Run release-case comparison against the raw RC. Build and compare the combined fixed image and the same image with patch 0034 using GB10 A/B.
4. Run upstream comparisons for the five existing drafts and two fork-only candidates. Reuse the same pinned upstream main per pair.
5. Record output differences and timings before any release or upstream submission.

## RTX rental order

1. Bring up the original discrete port with RTX bring-up. Check device identity, allocator headroom, pool admission and the kernel fallbacks. Use the idle guard only under the rental's separate operating instructions.
2. Build the fixed recipe with patch 0034 for Linux amd64. Confirm startup and the untuned control on the rental. Build the retune image from that same untuned image.
3. Run RTX retune with its opt-ins and three paired trials. Save the winning environment, loadable kernel JSON and measurements before stopping the rental.
