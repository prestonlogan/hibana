# GB10 checks for upstream candidates

Run on an exclusively reserved Spark. The script starts each branch and the pinned upstream main in separate, foreground-owned processes. It uses populated caches and a private port. All source trees, launch logs, fixture replies and summaries are under one output directory.

```sh
git -C "$HIBANA" fetch origin
tools/port/upstream_gb10.sh --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" \
  --port 18889 --out "$OUT/upstream"
```

The baseline is upstream main at `739ee71003863c0bb927e60b49ac0497a46136a9`. Use `--arm` to run individual pairs or `--dry-run` to print all commands. The source archive for each variant is from the fork ref, then `uv sync --frozen` installs its dependencies. Each pair compares the fixture outputs and all timed greedy token IDs, then reports median decode speed for short and long contexts and the initial long prefill. A slowdown over 5% fails by default. The CUDA HyperConnection candidate is opt-in and its arithmetic can change greedy results. Any such difference is saved for review.

| Arm | Workload and settings | Estimated GPU minutes per pair |
|---|---|---:|
| `stale-lock` | Flash-Next short, tool and 30K context, including server startup logs | 15 to 40 |
| `qsa-split` | Flash-Next 30K context decode | 15 to 40 |
| `w3-decode` | Flash-Next with its fast W3 geometry and exact greedy acceptance | 15 to 40 |
| `hyper-mix` | Flash-Next with the candidate mix enabled through 16 rows | 15 to 40 |
| `mtp-qsa` | 100K context on Flash-Next to cross the guided MTP threshold | 20 to 60 |
| `smooth-streaming` | Flash-Next mixed load with a new long prefill during active decode, with per-stream output parity and longest gap | 20 to 50 |
| `cute-int8` | Qwen 27B with int8 state in both arms and CuTe prefill on the candidate | 15 to 40 |

The estimates depend on caches and first-use compilation. The media and tool harnesses in the release kit serve separate tests.
