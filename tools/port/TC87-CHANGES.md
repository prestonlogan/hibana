# TC-87 recipe change list

The Spark bisect compares the runtime snapshots between `v1.0.0` and `v1.1.1`. It deduplicates identical Dockerfiles, patch trees, Compose files and scripts. Documentation and media commits share those runtime trees.

| Revision | Runtime change | Plausible relevance |
|---|---|---|
| `c4700cd` | v1.0.0 control. Hibana at `d474b74` plus 0001 tool arguments, 0002 vision and 0003 speculative vision graphs. | Throughput control. |
| `6d73245` | Adds 0004, the preliminary v1.1 mode, and the optional distilled head download. | First W3 split, W3 decode geometry and QSA split changes. |
| `c9b9304` | Makes the fast v1.1 mode relaxed by default and adds `v1.1-exact`. This runtime tree shipped in v1.1.0. | Fast-only guard and acceptance controls are outside the throughput checks. |
| `651cb24` | Healthcheck now terminates an engine on repeated HTTP 503 so the existing opt-in restart policy can restart it. | Crash or timeout handling. The bisect uses dedicated containers without automatic restarts so failures stay visible. |
| `aa7a0be` | Revises 0004's host-path thinking bias and rejects the old `batch.eager` reference in the Dockerfile. This tree shipped in v1.1.1. | Can turn host-path crashes into valid responses. The no-think greedy run isolates the main symptom. |

### Patch and launch differences

- 0001 through 0003 and the base Hibana, CUDA image, uv, and Python pins stay byte-identical. 0004 is the sole new patch, then gets a host-path correction in v1.1.1.
- The recipe image default moves from `d474b74d-v1` to `d474b74d-v2`. The healthcheck changes from a direct curl probe to the 503-aware script with the same interval, timeout and retry settings. `RESTART=no` remains the default. The recovery grace is 60 seconds when a 503 persists.
- The new `TUNING` default is `v1.1`. `stock` keeps the old engine defaults. The initial v1.1 mode uses exact acceptance, then the release changes it to `HIBANA_ACCEPT_DEFAULT=3:2.0` and `HIBANA_ACCEPT_SOFT=0.35`. The new `v1.1-exact` mode uses `exact` and `0.0`. The downloaded draft source defaults to `prestonlogan/Qwen3.8-Flash-Next-MTP-Draft-Head`; both files are pinned by SHA-256. The fast v1.1 modes load both distilled files, with `HIBANA_MTP_W3_EXPERTS=1`.
- `DRAFT_VOCAB` changes from `131072` to an empty Compose value that resolves to `98304` with v1.1 tuning or `131072` with stock. Explicit `0` remains full vocabulary, and is pinned here. `PROFILE=fast`, `PROPOSER=mtp`, profile-defined `SPEC` and `PARALLEL`, `CONTEXT=262144`, `SSD=on`, `SSD_GIB=100`, `HOST_FLOOR_GIB=12`, `HOST=0.0.0.0`, `PORT=8888`, and `VISION=1` retain their recipe defaults. The script pins throughput and eight serving slots.
- In v1.1 fast, step cost is `0.055`, vision speculation stays enabled, `W3_SKIP_REGEX=\.ple\.`, SSM becomes `int8` with eight compensators and KV uses FP8. Expert routing uses keep four, budget `18:64`, Parseval on, 20 candidates and beta `-0.25`. HyperConnection CUDA allows 16 rows and prefill warmup is 4096 tokens. The thinking guard is enabled with soft bias `5.5`, firm bias `16.0`, absolute start/mid/firm endpoints `4096/8192/12288` and fractions `0.40/0.58/0.70`. These overrides apply only to fast at both tags.
- The recipe's separate `bench.py` adds `BENCH_ACCEPT=server` to let the serving profile choose acceptance. Its default still sends the stock greedy values. It is independent of tool-eval-bench.

| 0004 group | What changed | Plausible effect on tool order |
|---|---|---|
| Guard, bias, host transfer | Phase-aware repetition detection, late close bias, and pinned speculative result copies. The v1.1.1 correction passes an explicit bias flag between acceptance paths and prevents a duplicate bias on graph fallback. | Guard and bias are opt-in and the measured guard toggle held the hard-mode score. Host transfer should preserve IDs; a crash changes run validity. |
| Warmup | New 2,048 and 4,096-token prefill stages when context permits. | Could affect warmed state or first-use timing. |
| HyperConnection | Optional FP8 for 1 to 4 rows and BF16 tensor core mix for 5 to 16 rows. | Arithmetic could affect actions when enabled. The historical throughput launcher leaves it off. |
| Expert routing | Optional full-mass renormalization and James-Stein shrinkage. | Could affect logits when enabled. The historical throughput launcher leaves it off. |
| W3 exceptions | Optional regex skips selected calibrated projection copies. | Could affect greedy paths. The historical throughput launcher leaves it unset. |
| Distilled draft | Optional overlay and packed routed experts, with existing checkpoint equivalents as defaults. | Proposal trajectories can interact with relaxed acceptance. The historical throughput launcher leaves the overlay off. |
| Sparse attention | Eight-way split-K for 1 to 16 rows with at least 256 selected keys. | Distinct reduction grouping. The reported QSA-off control still failed TC-87. |
| W3 decode geometry | Adds configurable warp geometry for decode kernels. | A timing or rounding hypothesis. The reported geometry-only revert kept the regression when the tuned split remained. |
| W3 trunk split | Adds `(13312, 2560, 16): 4` for the fused QKV projection. | Changes FP32 reduction order. The reported replay sent a digest before it could finish pagination, then sent a corrected second digest. Removing only this entry restored all three passes in a warm comparison. |

### Engine environment defaults added by 0004

The values below are the engine fallbacks in the historical patch. The launch overrides appear above.

| Setting | Default |
|---|---|
| `HIBANA_CODE_FENCE_IDS` | `71093,52451` |
| `HIBANA_HYPER_MIX_CUDA` | `0` |
| `HIBANA_MTP_W3_EXPERTS` | `0` |
| `HIBANA_MTP_W3_EXPERTS_PATH` | `empty` |
| `HIBANA_MTP_WEIGHTS` | `empty` |
| `HIBANA_ROUTE_BETA` | `0.0` |
| `HIBANA_ROUTE_CANDIDATES` | `20` |
| `HIBANA_ROUTE_PARSEVAL` | `0` |
| `HIBANA_TG_CODE_LONG_K` | `6` |
| `HIBANA_TG_CODE_LONG_N` | `64` |
| `HIBANA_TG_CODE_LONG_WIN` | `2048` |
| `HIBANA_TG_CODE_NOVELTY_MAX` | `0.25` |
| `HIBANA_TG_CODE_PERIODIC_P1_REPS` | `64` |
| `HIBANA_TG_CODE_PERIODIC_REPS` | `12` |
| `HIBANA_TG_LONG_N` | `24` |
| `HIBANA_TG_LONG_THINK_HARD_K` | `6` |
| `HIBANA_TG_LONG_THINK_K` | `4` |
| `HIBANA_TG_LONG_THINK_NOV_MAX` | `0.58` |
| `HIBANA_TG_LONG_VIS_HARD_K` | `4` |
| `HIBANA_TG_LONG_VIS_K` | `3` |
| `HIBANA_TG_LONG_VIS_NOV_MAX` | `0.58` |
| `HIBANA_TG_LONG_WIN` | `4096` |
| `HIBANA_TG_NOVELTY_MAX` | `0.45` |
| `HIBANA_TG_SHORT_HARD_K` | `12` |
| `HIBANA_TG_SHORT_HARD_NOV_MAX` | `0.65` |
| `HIBANA_TG_SHORT_N` | `10` |
| `HIBANA_TG_SHORT_THINK_K` | `8` |
| `HIBANA_TG_SHORT_VIS_K` | `6` |
| `HIBANA_TG_SHORT_WIN` | `512` |
| `HIBANA_THINK_BUDGET_FRAC` | `0.75` |
| `HIBANA_THINK_BUDGET_GRACE` | `48` |
| `HIBANA_THINK_CLOSE_ID` | `248069` |
| `HIBANA_THINK_EOS_ID` | `248046` |
| `HIBANA_THINK_GUARD` | `0` |
| `HIBANA_THINK_GUARD_LOG` | `1` |
| `HIBANA_THINK_MAX_TOKENS` | `24576` |
| `HIBANA_THINK_OPEN_ID` | `248068` |
| `HIBANA_THINK_SOFT_BIAS` | `0.0` |
| `HIBANA_THINK_SOFT_END` | `8192` |
| `HIBANA_THINK_SOFT_END_FRAC` | `0.50` |
| `HIBANA_THINK_SOFT_FIRM_BIAS` | `16.0` |
| `HIBANA_THINK_SOFT_FIRM_END` | `12288` |
| `HIBANA_THINK_SOFT_FIRM_FRAC` | `0.68` |
| `HIBANA_THINK_SOFT_START` | `3584` |
| `HIBANA_THINK_SOFT_START_FRAC` | `0.25` |
| `HIBANA_TOOL_CLOSE_ID` | `248059` |
| `HIBANA_TOOL_OPEN_ID` | `248058` |
| `HIBANA_W3_SKIP_REGEX` | `empty` |
| `HIBANA_WARMUP_PREFILL_TOKENS` | `4096` |

### Run on the Spark

Use the reporter's tool-eval-bench build `3.1.1.dev5+g3dde22497` from an existing checkout or executable. This revision was unavailable from upstream's public commit lookup during the CPU review. The script validates the version and result schema. Use populated model caches and a free loopback port.

```sh
tools/port/tc87_bisect.sh --recipe "$RECIPE" --out "$OUT/tc87" \
  --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --port 18889 --tool-eval "$TOOL_EVAL"
```

Add `--dry-run` for the planned builds and commands. Each historical runtime step gets a dedicated container and three seed-42 trials with backend `vllm`, thinking off and a 120-second request timeout. The test uses the semantic per-trial points and records the harness's tool and turn trace. It then walks cumulative, independently applyable 0004 groups in the first bad build and checks the full patch with only the W3 entry dropped. The linear check covers a non-monotonic history or a regression that disappears in later steps.

The known isolated cold runs all passed, while the warm matched sequence reached 2, 2, 0 with the trunk split. Use a separate `--out` and `--warm-matrix` to rerun with the five reported scenarios in the same harness session when isolated TC-87 provides no bracket. The script reports an incomplete bracket as a failure to localize. A partial result does not establish the cause of the overall hard-mode score drop.

Sources are the [recipe tag range](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/compare/v1.0.0...v1.1.1), the [reporter's results](https://gist.github.com/PTom08/e92c82b95dc95f04e6b19eaea357de2c) and the [diagnosis](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/25#issuecomment-7367095537).
