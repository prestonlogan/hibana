# Hibana rebase and RTX PRO 6000 port

The upstream refresh is pinned to `0c4417e`. The earlier report's `739ee71` base was stale. [Upstream refresh and Spark commands](#follow-up-upstream-main-refresh)

## Part A. Upstream drafts

Git and GitHub both reported upstream `main` at `739ee71003863c0bb927e60b49ac0497a46136a9`, the original base of all four branches. Each rebase was a no-op. No conflicts arose, no equivalent code was dropped, and each rebased diff matched its original diff byte for byte. The four drafts target `sharar-project/hibana:main` from their `prestonlogan:perf/*-rebased` branches.

| Performance branch | Original and rebased tip | CPU unit suite | Upstream draft |
|---|---|---|---|
| `qsa-splitk-decode` | `fd902c4833a21c5a74d27c4711f2fc098e56c83b` | 1,280 passed, 0 failed, 19 skipped | [Draft #28](https://github.com/sharar-project/hibana/pull/28) |
| `w3-gated-decode-geometry` | `b03dc1547eeff663bca9ced9d81939b2b2ea7513` | 1,280 passed, 0 failed, 19 skipped | [Draft #29](https://github.com/sharar-project/hibana/pull/29) |
| `hyper-mix-cuda` | `d2d81d171b5158c3a58b16a806a98a20385b4ec0` | 1,280 passed, 0 failed, 19 skipped | [Draft #30](https://github.com/sharar-project/hibana/pull/30) |
| `mtp-qsa-guided-draft` | `d690ced4a667a22562ae6bfb56bf464deade8f99` | 1,281 passed, 0 failed, 19 skipped | [Draft #31](https://github.com/sharar-project/hibana/pull/31) |

All four passed `python -m compileall -q hibana`, `git diff --check`, `python tools/check_links.py`, and the distribution check with `python tools/check_distribution.py`. Split-K used `bash tools/check.sh setup-cpu -rs`. The other branches used `bash tools/check.sh cpu -rs` with the same prepared CPU environment. The 19 unit skips were one CUDA case, `test_indexer_rows.py::test_static_rows_match_the_per_sequence_rule[cuda]`, and 18 tests requiring local checkpoints. The `tests/gpu` suite was excluded.

All four still need GB10 correctness and decode-speed measurements at the rebased tips. The first three also need the paired quick evaluation and Flash-Next head-to-head results.

- **qsa-splitk-decode**. Correctness and finite output versus unpatched sparse attention, including empty splits. Paired FP8 KV decode speed.
- **w3-gated-decode-geometry**. W3 gated GEMM and end-to-end output versus main at eligible row counts. Paired Flash-Next decode speed.
- **hyper-mix-cuda**. Numerics and model quality with `HIBANA_HYPER_MIX_CUDA=16`, including SSD reuse and the BF16 activation change. Paired decode speed.
- **mtp-qsa-guided-draft**. Output, continuation and draft acceptance with `HIBANA_MTP_QSA_GUIDE=1`. Paired decode speed around 100K tokens, past the 65,536-token threshold.

The existing stale build-lock draft was left alone. [Upstream draft #27](https://github.com/sharar-project/hibana/pull/27)

## Part B. Discrete GPU engine port

All 28 patches applied cleanly in Dockerfile order and all Dockerfile grep checks passed. The recipe source was `f87b8dc938de2b756e37cffe4085dc281fb060b7`. The Hibana pin was `d474b74d5a892b2cd1cc8fc50cb17946e2a539bb` and the resulting single recipe-base commit is `e6ad1ff82fe17658de6547ce3e36e79be3e10c59`. The port tip is `e2659f4942df8a9f547e397c37cc9849ff0b6efb`. The draft is entirely inside `prestonlogan/hibana`, from `port/sm120-discrete` into `base/recipe-v1.5-rc`. [Fork draft #1](https://github.com/prestonlogan/hibana/pull/1)

| Item | Implementation |
|---|---|
| A. Hardware | `hibana/hardware/rtx_pro_6000.py`, `hibana/hardware/__init__.py`, `hibana/target.py`, `hibana/config.py`, `hibana/launch/preflight.py`. Select by exact supported device name and capability. The RTX profile requires 90 GiB of reported device memory. GB10 retains its aarch64 and host-memory requirements. |
| B. Memory | `hibana/cache/ledger.py`, `hibana/cache/ssd.py`, `hibana/engine/executor.py`, `hibana/model/qwen38.py`, `hibana/model/flashnext/model.py`, `hibana/model/nemotron/model.py`, and `hibana/model/bolt/model.py`. Device free memory sets weight-load headroom, pool sizes and admission on the RTX. The device reserve is 1 GiB. Host RAM separately covers staging and pinned SSD buffers. GB10 retains `POOL_COST` and its original formula. |
| D and E. Dispatch | `hibana/kernels/_compat.py` and the nine gates below. `hibana/kernels/qsa/compression.py` supplies the configured QSA build flags. Set `HIBANA_CUDA_ARCH=12.0a` for the RTX. The default remains `12.1a`. CuTe GDN prefill and IQ2 MoE already supported both capabilities and now share the helper. |
| G. Lock | `pyproject.toml` and `uv.lock` now support Linux x86_64 and aarch64. `uv 0.13.6` preserved all 106 aarch64 locked versions, sources, applicable dependency edges and existing artifact pins. |

Compare these nine widened gates against their fallbacks.

- `hibana/kernels/mlp_fusion.py` covers fused MLP gate/up path.
- `hibana/kernels/mamba2.py` covers fused Mamba-2 prefill.
- `hibana/kernels/flashnext_fused.py` covers Flash-Next split-K inject GEMM.
- `hibana/kernels/qsa/compression.py` covers QSA key compressor.
- `hibana/kernels/qsa/query_prep.py` covers QSA index query prep and raw scatter.
- `hibana/kernels/qsa/topk_pages.py` covers QSA native top-k page selection.
- `hibana/kernels/qsa/score_exact.py` covers QSA exact eager scorer.
- `hibana/kernels/qsa/selection.py` covers recipe fused top-k for short verify batches.
- `hibana/model/flashnext/indexer.py` covers optimized QSA prefill configuration.

### Package check

All 37 locked GPU-related packages checked have a Linux x86_64-compatible wheel at the pinned version. FlashInfer also publishes the compatible 0.6.17 cubin companion, which the recipe lock does not use. The JIT-cache publisher release lists the CUDA 13 x86_64 asset. A temporary index of the two published and hashed CUDA 13 wheels allowed the relock after the configured index was inaccessible from Cloud. The committed lock uses the original FlashInfer registry. All 106 aarch64 package versions, sources, applicable dependency edges and existing artifact pins matched. [FlashInfer release assets](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.6.17)

| Package | Locked or companion version | Linux x86_64 build |
|---|---|---|
| `apache-tvm-ffi` | `0.1.13.post3` | Yes |
| `b12x` | `1.5.0` | Yes |
| `cuda-bindings` | `13.3.1` | Yes |
| `cuda-core` | `1.0.1` | Yes |
| `cuda-pathfinder` | `1.6.0` | Yes |
| `cuda-python` | `13.3.1` | Yes |
| `cuda-tile` | `1.5.0` | Yes |
| `cuda-toolkit` | `13.0.3.0` | Yes |
| `flashinfer-cubin` | `0.6.17` | Yes, universal companion outside the lock |
| `flashinfer-jit-cache` | `0.6.17+cu130` | Yes, CUDA 13 x86_64 release wheel |
| `flashinfer-python` | `0.6.17` | Yes |
| `nccl4py` | `0.5.0` | Yes |
| `nvidia-cublas` | `13.6.1.10` | Yes |
| `nvidia-cuda-cupti` | `13.0.85` | Yes |
| `nvidia-cuda-nvdisasm` | `13.3.73` | Yes |
| `nvidia-cuda-nvrtc` | `13.0.88` | Yes |
| `nvidia-cuda-runtime` | `13.0.96` | Yes |
| `nvidia-cudnn-cu13` | `9.20.0.48` | Yes |
| `nvidia-cudnn-frontend` | `1.28.0` | Yes |
| `nvidia-cufft` | `12.0.0.61` | Yes |
| `nvidia-cufile` | `1.15.1.6` | Yes |
| `nvidia-curand` | `10.4.0.35` | Yes |
| `nvidia-cusolver` | `12.0.4.66` | Yes |
| `nvidia-cusparse` | `12.6.3.3` | Yes |
| `nvidia-cusparselt-cu13` | `0.8.1` | Yes |
| `nvidia-cutlass-dsl` | `4.7.1` | Yes |
| `nvidia-cutlass-dsl-libs-base` | `4.7.1` | Yes |
| `nvidia-cutlass-dsl-libs-core` | `4.7.1` | Yes |
| `nvidia-cutlass-dsl-libs-cu12` | `4.7.1` | Yes |
| `nvidia-cutlass-dsl-libs-cu13` | `4.7.1` | Yes |
| `nvidia-ml-py` | `13.610.43` | Yes |
| `nvidia-nccl-cu13` | `2.29.7` | Yes |
| `nvidia-nvjitlink` | `13.3.33` | Yes |
| `nvidia-nvshmem-cu13` | `3.4.5` | Yes |
| `nvidia-nvtx` | `13.0.85` | Yes |
| `torch` | `2.13.0+cu130` | Yes |
| `triton` | `3.7.1` | Yes |
| `xgrammar` | `0.2.8` | Yes |

`uv lock --check --offline` and `uv sync --frozen --dry-run --no-install-project --offline` passed on x86_64. The package install itself remains unverified.

### CPU and hardware checks

- `python -m compileall -q hibana`, `python tools/check_links.py`, `git diff --check`, and the CPU distribution check passed. The dedicated profile, memory, capability and preflight test run had **88 passed and 2 checkpoint skips**.
- `bash tools/check.sh cpu -rs --tb=short` on the port had **1,172 passed, 50 failed, 19 skipped**. The recipe base with only the two CPU compatibility fixes had **1,150 passed, 50 failed, 19 skipped** and the exact same failed test IDs. The 22 added CPU cases all passed. The exact recipe base imports FlashInfer during CPU test collection. After that import was deferred, CPU speculative decode also needed to bypass CUDA-pinned allocation for CPU tensors. The remaining inherited failures are in `test_chat_controls.py` (8), `test_completion_reporting.py` (6), `test_engine_config.py` (1), `test_executor_warmup.py` (10), `test_iq2_moe.py` (1), `test_messages_api.py` (17), `test_parsers.py` (5), `test_refusal_guard.py` (1), `test_w3_pack.py` (1).
- The same one CUDA unit case and 18 checkpoint cases were skipped. The GPU suite was excluded. GPU startup, output parity, and speed remain unverified on both devices.
- GB10 validation should compare the recipe base and port for matching outputs, pool sizes, SSD behavior, and decode speed. On RTX PRO 6000, verify startup, first-use allocator headroom, pool fit, admission under device pressure, pinned SSD backup and restore, and each widened path against its fallback. There are no GPU measurements yet for the 90 GiB minimum or 1 GiB reserve.

## Follow-up. Port hardening, GPU kit and RC triage

### Part 1. Port hardening

The hardened port tip is `9be1d00f319b4639df4a81913cc134ed3946de5b`. The comment-only change to `hibana/launch/settings.py` was reverted. The port draft now explains the scope of the other 12 files and why their GB10 paths retain the recipe behavior. The two CPU accommodations stay in the isolated `a12d93a` commit. [Fork draft #1](https://github.com/prestonlogan/hibana/pull/1)

`HIBANA_FORCE_FALLBACK` accepts a comma-separated list or `all`. The nine names are `mlp_fusion`, `mamba2`, `flashnext_fused`, `qsa/compression`, `qsa/query_prep`, `qsa/topk_pages`, `qsa/score_exact`, `qsa/selection`, and `flashnext/indexer`. Its empty default retains the existing dispatch. Set the switch before server startup so the selected routes are reflected in captured graphs. The optimized QSA prefill adapter can switch query preparation, compression, and top-k independently.

The exact recipe base and the hardened port produced identical CPU probe records for the following unified-memory inputs. Each also made the same three admission decisions around the host floor and request-capacity check. The selected paths for fused MLP, Flash-Next inject GEMM, exact QSA scoring, and optimized indexer prefill matched on the simulated GB10.

| Target | Available host GiB | Batch | Context | Later allocations, GiB | KV pages | State slots |
|---|---:|---:|---:|---:|---:|---:|
| 27B | 90 | 4 | 32,768 | 0 | 1,858,901 | 166 |
| 27B | 90 | 4 | 262,144 | 6 | 1,763,815 | 146 |
| Flash-Next | 41 | 4 | 131,072 | 4 | 784,994 | 96 |
| Flash-Next | 58 | 16 | 262,144 | 5 | 1,628,927 | 158 |

The port added nine passing CPU tests for recipe parity, fallback parsing, and dispatch overrides. The focused run had 90 passes and one deselected known recipe setting-audit failure. The complete suite had **1,181 passed, 50 failed, and 19 skipped**. All 50 failed test IDs matched the prior port and recipe comparator. Compilation, link checks, and diff checks passed. GPU behavior remains unverified.

### Part 2. GPU kit

The test kit is under `tools/port/` on `port/sm120-testkit`, targeting `port/sm120-discrete` inside the fork. [Fork draft #2](https://github.com/prestonlogan/hibana/pull/2)

| Deliverable | Local result |
|---|---|
| `export_patch.sh` | Dry run passed. The real CPU export also reconstructed the exact 28-patch recipe base and verified that the generated 0029 applies cleanly. |
| `Dockerfile.x86` | Static check matched the recipe CUDA image digest, uv version, Hibana pin, and patch order. Patch 0029 precedes the x86_64 lock sync. The RTX build dry run printed the build command. |
| `gb10_ab.sh` | Dry run passed for sequential RC and port server runs, four greedy fixtures, startup pool capture, five 512-token decode runs per arm, and comparison against the 2% limit. |
| `rtx_bringup.sh` | Build and pull dry runs passed. The plan includes the device check, model download, recipe smoke, startup memory capture, nine native/fallback comparisons, and ten 512-token runs per temperature. |
| `gate_probes.py` | Dry run passed and listed all nine CUDA-event probes. The probe plan includes synthetic 27B MLP and Nemotron Mamba-2 inputs so Flash-Next serving alone cannot mask a missed gate. |
| `idle_watch.sh` | Dry runs passed for the default and custom stop commands. The test did not invoke either command. |
| `README.md` | Records the run order, pass/fail criteria, output files, and estimated GPU minutes. |

Each shell entrypoint passed `bash -n` and both Python files passed `python -m py_compile`. The RTX GPU probes compare both modes in one process. The serving checks start a fresh test container for each setting on the same host, reusing compiler caches. No GPU commands, container build, checkpoint download, machine shutdown, or GPU benchmark ran in this session.

### Part 3. RC CPU failures

The targeted suite traced all 50 existing cases across all 29 recipe prefixes. The first failures appeared at the five patches below. Three cases first broken by 0006 report a secondary missing-field error at the full RC because of 0010. [Per-test failure report](RC-CPU-FAILURES.md)

| First patch | Cause | Tests | Verdict |
|---|---|---:|---|
| 0002 | Vision bypasses EngineConfig for a setting read | 1 | Real bug |
| 0004 | Warm-up fixture lacks the real executor's context field | 10 | Tests out of date after an intended change |
| 0006 | Parser and API fixtures lack real close-token metadata | 12 | Tests out of date after an intended change |
| 0009 | JIT mocks accept only keyword arguments | 2 | Tests out of date after an intended change |
| 0010 | Streaming request mocks lack the real request's finish reason | 25 | Tests out of date after an intended change |

The total is one real bug, 49 stale tests, and zero CPU-environment-only failures among the 50. Two CPU-only blockers outside that count required the prior scratch compatibility shims to reach the 50 cases. No fixes to those 50 were made.

## Follow-up. RC CPU fixes and GB10 comparisons

The notebook entries from the rebase and port-hardening sessions were saved as eight Markdown files under [notes](notes/README.md) in commit `43f7a9a`. The notebook indexes in that snapshot contain the Hibana entries from those sessions.

### Drafts and CPU results

Each engine row ran `bash tools/check.sh cpu -rs` with CPU PyTorch and CUDA hidden. All five had zero failures or errors. There were no xfails on any branch. The 19 skips on each were 18 model-cache cases and one CUDA-only unit case.

| Branch | Tested tip | Passed | Failed | Skipped | Xfailed | Draft |
|---|---|---:|---:|---:|---:|---|
| `fix/rc-cpu-tests` | `b0194f5` | 1,202 | 0 | 19 | 0 | [RC CPU tests](https://github.com/prestonlogan/hibana/pull/3) |
| `fix/visible-copy-guard` | `80198ab` | 1,204 | 0 | 19 | 0 | [Visible copy guard](https://github.com/prestonlogan/hibana/pull/4) |
| `fix/thinking-restatement-guard` | `2196a9a` | 1,205 | 0 | 19 | 0 | [Thinking restatement guard](https://github.com/prestonlogan/hibana/pull/5) |
| `fix/explicit-thinking-budget` | `9a7099b` | 1,217 | 0 | 19 | 0 | [Explicit thinking budget](https://github.com/prestonlogan/hibana/pull/6) |
| `fix/moe-pair-rounding` | `8d6ddbd` | 1,204 | 0 | 19 | 0 | [MoE pair rounding](https://github.com/prestonlogan/hibana/pull/7) |
| `port/v15-fixes-gb10` | `b0d8318` | 7 dry-run arms | 0 | 0 | 0 | [GB10 verification kit](https://github.com/prestonlogan/hibana/pull/8) |

All 50 cases from [RC CPU failures](RC-CPU-FAILURES.md) passed the focused rerun. Patches 0004, 0006, 0009 and 0010 each have a fixture commit describing its assertions. The branch also includes the two CPU compatibility shims and centralizes the recipe settings in EngineConfig, including the dynamically constructed HTTP sampling defaults. The first full run exposed two import failures from the config migration. The Flash-Next import was corrected and the complete suite passed at the published tip.

The [RC CPU patch](https://github.com/prestonlogan/hibana/blob/port/v15-fixes-gb10/tools/port/rc-cpu-tests.patch) has SHA-256 `6616f29cdbcee9c19214f184ec9749776606adb33bd6a63c6245684494a35635`. Starting from the pinned Hibana source, I reapplied recipe patches 0001 through 0028 in Dockerfile order and checked the grep guards. The result matched `base/recipe-v1.5-rc`. The export passed `git apply --check` and applying it yielded exactly the published fixed tree.

### Issue reproductions

| Recipe issue | On the RC CPU test branch | With the fix |
|---|---|---|
| [34, visible list](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/34#issuecomment-7359953312) | Two failures. The shared-prefix fixture stopped at visible token 196 and a true loop returned `stop`. | Both passed. A contiguous copied span survives. A guard stop returns `repetition` and natural EOS returns `stop`. |
| [43, reasoning restatement](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/43#issuecomment-7359953784) | Two failures and one passing control. A 43-token period closed both the early chain and a late copy of the prompt. | All three passed. The long low-novelty check starts at 512 tokens by default and exempts a matching restatement. A late unquoted loop still closes. |
| [35, thinking budget](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/35#issuecomment-7358009913) | Fifteen failures across request admission, ordinary and speculative close selection, and the inherited fractional cap. | All fifteen passed. Chat Completions and Messages carry the explicit budget into Qwen token selection and enforce it independently of the total completion cap. |
| [40, MoE pair precision](https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast/issues/40#issuecomment-7367384988) | The 256-row control passed. The 1024-row override failed at the boundary. | Both passed. The default is 256. An explicit setting of 1024 selects FP32 pair outputs from 256 to 1023 rows and raises the associated eligible overlap cutoff. Kernel dispatch stays at 256. |

Issues 24, 25, 33, 36, 37, 38, 39 and 42 were outside this set of fixes and were skipped as requested.

### GB10 verification and open items

The [GB10 kit instructions](https://github.com/prestonlogan/hibana/blob/port/v15-fixes-gb10/tools/port/README.md#gb10-recipe-rc-fixes) cover seven arms, estimated GPU minutes and separate output folders within one results directory. All seven dry-run arms passed. The previous GB10 script also passed its dry run. Bash syntax checks, Python compilation, documentation link checks, and offline checks of request-log grouping and the acceptance gates passed. The pinned tool-eval-bench CLI dry run listed all 104 scenarios. The default maximum decode slowdown is 5% per fixed prompt. The opt-in 1024-row arm records greedy differences for review because its rounding can change outputs.

The exact reporter URL list and modular-chain prompt are unavailable in the public issues. The fixtures follow the token widths and repeating schedule in the diagnoses. Tokenization changes at the edge of a source span can affect the guard exemption. The Chat Completions finish reason `repetition` is a Hibana extension. Clients that validate a closed finish-reason list need compatibility checks. The 512-token floor is a tunable choice and needs GB10 confirmation.

The image builds, GPU execution and measured GPU minutes remain pending. MoE warning changes, arithmetic parity, end-to-end guard behavior and decode performance remain unverified on hardware. The CPU logs, JUnit XML, dry-run transcript and patch verification receipt are under the Codex Cloud task's `/tmp/hibana-v15-fixes`.

## Follow-up. v1.5 stack, port and GPU prep

### Recipe stack and port

`release/v15-patches` carries five recipe-format patches. 0029 packages the RC CPU fixes, 0030 the visible copy guard with opt-in repetition reporting, 0031 the thinking restatement guard, 0032 explicit budgets and 0033 the MoE pair threshold. [Copy and build instructions](https://github.com/prestonlogan/hibana/tree/release/v15-patches/tools/recipe-v15)

I applied the original 28 patches and recipe grep checks over `d474b74`. The five new patches passed `git apply --check` in Dockerfile order and reconstructed tree `061092372f33f7a8708216ee9329b30b82725bb8`, identical to the combined fixes before packaging files. One intermediate conflict-resolution commit, `4ffe26a`, dropped file content. Follow-up `17f24df` restored it before the stack was generated and tested. The visible and thinking guards share the exact token-span match in the combined implementation.

Patch 0034 adds the existing discrete port on the fixed release. It reconstructs the port engine and dependency tree on the fixed recipe. The port passed 63 targeted ledger and QSA dispatch checks. Four GB10 CPU-probed memory plans, admission decisions, and the recorded GB10 dispatch choices matched the fixed release exactly. [Port draft](https://github.com/prestonlogan/hibana/pull/9)

### CPU and script checks

| Branch or tree | Passed | Failed | Skipped | Other checks |
|---|---:|---:|---:|---|
| `release/v15-patches` reconstructed source | 1,226 | 0 | 19 | Original and new recipe patch apply, tree identity |
| `port/sm120-on-v15` | 1,257 | 0 | 19 | 63 focused checks and the matching GB10 receipts |
| `port/sm120-v15-retune` | 1,258 | 0 | 19 | 38 focused CPU checks and the RTX sweep dry run |
| `tools/tc87-bisect` | 16 dry-run steps | 0 | 0 | Five historical runtime steps, eleven patch stages, and CPU patch applicability at two historical tips |
| `upstream/smooth-streaming` | 1,282 | 0 | 19 | 16 focused scheduler checks |
| `upstream/cute-int8-prefill` | 1,281 | 0 | 19 | 25 focused GDN, plan and state-format checks |
| `tools/upstream-gb10` | 7 dry-run pairs | 0 | 0 | Five existing upstream candidates and two fork-only candidates |

The five engine suites ran with `bash tools/check.sh cpu -rs`. There were no xfails. The skip sets are model-cache cases and one CUDA-only case. Logs and verification receipts are under the task's `/tmp/hibana-release-v15/`.

### Retune and Spark history

The retune draft is stacked on the verified port so the original port diff remains reviewable by itself. GB10 keeps its W3 splits, QSA splits, verify-attention search and norm launch choices. The RTX values scale with the reported SM count and can be overridden by JSON. The sweep checks greedy parity against the untuned port, pairs three decode and synthetic NVFP4 verify-attention repetitions, and saves the winner and a loadable kernel JSON. It stops after three sweeps with gains below 3%. Timing stability, real GPU numerical parity and coverage of alternate RTX editions remain unverified. [Retune draft](https://github.com/prestonlogan/hibana/pull/10)

The Spark history script walks every distinct runtime snapshot and separates the W3 trunk entry from the surrounding CUDA geometry. It also checks the full bundle with only that entry removed. The reporter's modified `3.1.1.dev5+g3dde22497` executable was unavailable in this environment. The harness parser was checked against the reporter's public JSON. The prior diagnosis reproduced the case in a warm matrix and cold isolated runs passed. The script records an unbracketed run as inconclusive and supports the warm matrix separately. [TC-87 draft](https://github.com/prestonlogan/hibana/pull/11)

### Upstream readiness and handoff

Fetched upstream main stayed at `739ee71`, the base of all four existing rebased branches. No second rebase was needed. The audit covers 28 recipe patches against upstream main and the five draft heads. Smooth streaming and CuTe int8-window prefill were the two model-generic candidates. They were pushed to the fork with offline PR bodies. [Patch audit](notes/upstream-drafts/AUDIT.md)

The upstream GB10 kit compares each candidate with a fresh, unpatched main process and records greedy output, steady decode, first long prefill and mixed-load gaps where relevant. Image builds, GPU comparisons and the public TC-87 diagnosis remain pending. [Fork index and run order](notes/INDEX.md)

## Follow-up. RC environment parity

The scan of `base/recipe-v1.5-rc` at `e6ad1ff82fe17658de6547ce3e36e79be3e10c59` found 66 distinct `HIBANA_*` variables read directly in the package. The generated CPU test covers 61 EngineConfig variables across 63 cases. It checks the original default and a non-default value under the original name. The count includes both dynamically named HTTP sampling defaults and the existing `HIBANA_TARGET` setting. Two legacy aliases are also checked against the visible-window fields that consume them as fallbacks. The test cases run from an archive without the RC Git object. The five launcher-only variables are `HIBANA_CLAUDE_CONFIG`, `HIBANA_CLAUDE_MODEL`, `HIBANA_LXCFS_WRAPPED`, `HIBANA_TP_PREFIX` and `HIBANA_URL`.

The one mismatch was `HIBANA_CODE_FENCE_IDS`. The RC's set discarded duplicates. EngineConfig now deduplicates the IDs while keeping a serializable tuple. The test failed before that change. It also failed when a scratch copy renamed an environment key or removed its EngineConfig field.

The regenerated patch 0029 has SHA-256 `e941f5ecf2dd63e5c3e4c101b786b5eedf948d2166f73bf1e5e01f6442ab5649`. I applied recipe patches 0001 through 0028 from the original pin, then checked and applied 0029 through 0034 in order. Each intermediate tree matched the corresponding branch code. The 0033 tree matched the release code at `60dffd92b7ed79202fa614050acf572674512e09`. The 0034 tree matched the SM120 port with the RC parity change at `7b742c0b12dcf889d58905d529f4a3ad3a51494f`. [Patch 0029](https://github.com/prestonlogan/hibana/blob/release/v15-patches/tools/recipe-v15/patches/0029-rc-cpu-tests.patch)

| Branch | Tested tip | Passed | Failed | Skipped |
|---|---|---:|---:|---:|
| [`fix/rc-cpu-tests`](https://github.com/prestonlogan/hibana/pull/3) | `a7c29b0` | 1,265 | 0 | 19 |
| [`release/v15-patches`](https://github.com/prestonlogan/hibana/tree/release/v15-patches) | `0139c13` | 1,289 | 0 | 19 |

Both suites ran with `bash tools/check.sh cpu -rs` and had zero xfails. Logs and the patch comparison receipt are in `/tmp/hibana-rc-env-parity` in Codex Cloud.

## Follow-up. Upstream main refresh

The earlier report used the local `upstream/main` tracking ref. Its reflog shows that `git fetch upstream` had stored `739ee71` at 11:54 a.m. Eastern. The `0c4417e` integration commit was created at 12:55 p.m. Eastern. The 2:00 p.m. report still repeated the old tracking ref as current. I found no retained wire trace from the later check that would distinguish a stale fetch response from reuse of the local ref. The configured URL and fetch refspec both point to the real upstream, with no URL rewrite. On the refresh, the public Git advertisement and GitHub's branch and ref endpoints agreed on `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`, 73 commits past `739ee71`. An explicit fetch of `refs/heads/main` fast-forwarded the local tracking ref to the advertised commit. The pull-request API initially still reported `739ee71` as the base SHA, so I verified the merge base from Git objects.

### Draft heads and conflicts

All CPU suites ran with `bash tools/check.sh cpu -rs`. Every branch passed `python -m compileall -q hibana`, the documentation link check and the diff check. The Cloud executor interrupted guided MTP and the two candidates. The counts combine the completed cases from the original runs with the remaining cases rerun at the same commits. The branch heads contain upstream main `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`.

| Draft | Fork branch at checked tip | CPU passed / skipped | Mergeability | Spark command |
|---|---|---:|---|---|
| [#27](https://github.com/sharar-project/hibana/pull/27) and [body](notes/upstream-drafts/stale-lock.md) | `fix/stale-extension-lock` at `837a70d` | 1,345 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/stale-lock" --arm stale-lock` |
| [#28](https://github.com/sharar-project/hibana/pull/28) and [body](notes/upstream-drafts/qsa-split.md) | `perf/qsa-splitk-decode-rebased` at `db137eb` | 1,343 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/qsa-split" --arm qsa-split` |
| [#29](https://github.com/sharar-project/hibana/pull/29) and [body](notes/upstream-drafts/w3-decode.md) | `perf/w3-gated-decode-geometry-rebased` at `c59bd17` | 1,343 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/w3-decode" --arm w3-decode` |
| [#30](https://github.com/sharar-project/hibana/pull/30) and [body](notes/upstream-drafts/hyper-mix.md) | `perf/hyper-mix-cuda-rebased` at `fc5e3a6` | 1,343 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/hyper-mix" --arm hyper-mix` |
| [#31](https://github.com/sharar-project/hibana/pull/31) and [body](notes/upstream-drafts/mtp-qsa.md) | `perf/mtp-qsa-guided-draft-rebased` at `f49b33e` | 1,344 / 19 | Yes, draft against `0c4417e` | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/mtp-qsa" --arm mtp-qsa` |
| [smooth-streaming](notes/upstream-drafts/smooth-streaming.md) | `upstream/smooth-streaming-r2` at `e78aecd` | 1,345 / 19 | Clean against pinned main | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/smooth-streaming" --arm smooth-streaming` |
| [cute-int8-prefill](notes/upstream-drafts/cute-int8-prefill.md) | `upstream/cute-int8-prefill-r2` at `66ac671` | 1,344 / 19 | Clean against pinned main | `bash "$RUNNER" --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --out "$OUT/cute-int8" --arm cute-int8` |

- The fork advanced independently to the resolved head. Kept its upstream startup changes, live and abandoned lock coverage and fallback for unverifiable leases. The local merge and overlapping test were superseded. [#27](https://github.com/sharar-project/hibana/pull/27)
- Merged without conflicts. The added and removed lines in all three branch files stayed identical. [#28](https://github.com/sharar-project/hibana/pull/28)
- Kept Inkling's added split table entries alongside the Flash-Next trunk override. Scoped the two-warp dispatch and dependent launches to exclude Inkling's softcap path. [#29](https://github.com/sharar-project/hibana/pull/29)
- Kept upstream's new Inkling trunk choices alongside the independent HyperConnection field and its existing SSD identity. [#30](https://github.com/sharar-project/hibana/pull/30)
- Retained upstream's Inkling query request and the independent Flash-Next page-selection request. Upstream target-page sharing does not replace the guide. [#31](https://github.com/sharar-project/hibana/pull/31)
- Created a new branch on the pinned main. The scheduler and test changes applied cleanly. [smooth-streaming](notes/upstream-drafts/smooth-streaming.md)
- Created a new branch on the pinned main. The dispatch and existing test extensions applied cleanly. [cute-int8-prefill](notes/upstream-drafts/cute-int8-prefill.md)

The first local lock-branch CPU run hit two serving-lifecycle timeouts. Both passed on a focused rerun alongside the seven kernel-build tests, and the isolated full retry passed. A normal push was rejected because the fork had independently advanced to `837a70d`. That head already contained the upstream integration and added coverage for locks Torch must still handle. I kept the published head and ran its own CPU suite. The table uses that result.

The published lock integration superseded the overlapping local work. The new upstream base did not supersede the remaining features. The one overlapping W3 dispatch would have applied Flash-Next's kernel to Inkling after an automatic merge, so its upstream path was explicitly preserved.

While the suites ran, upstream main advanced to `1e8234f`. Its changes are limited to the per-tensor FP8 quantization in `hibana/kernels/draft_fp8.py` and its GPU test. I checked mergeability against the live tip and kept `0c4417e` as the requested branch and Spark comparison pin.

### Commit and draft audit

Audited the five draft histories and the two candidate histories against the contribution rules. New commits made for this refresh use Preston Logan's requested author identity, lowercase Conventional Commit titles and the exact `Assisted-by: Codex` trailer. The legacy W3 and HyperConnection titles used uppercase names, and the older Codex trailers identify the model in parentheses. The lock branch also has an independently authored new commit. Their history was preserved. The prepared titles and bodies follow the template, record checks and credit AI assistance. The five revised upstream titles and bodies were verified after explicit approval for the metadata edits. The author, branch-only diffs and EngineConfig and operations documentation were checked. Neither offline candidate was submitted upstream.

### Spark handoff

The Spark runner pins the updated main, reruns both split-K baselines, records paired quick quality and speed, and uses the repository's head-to-head and lossy-gate tools where applicable. The all-arm dry run and a synthetic run covering stop-on-failure and PR Markdown generation passed in Cloud. The guided MTP arm also runs paired 128K quality and frozen-input 100K decode timing. The hardware measurements belong on the Spark. The raw CPU and dry-run logs are under `/tmp/hibana-main-r2` in Cloud. [Spark setup and output guide](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md)
