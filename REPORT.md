# Hibana rebase and RTX PRO 6000 port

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
