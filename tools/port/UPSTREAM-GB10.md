# GB10 checks for Hibana drafts

Free the Spark's GPU before running the script. Hibana's evaluation tools start
and stop their own servers on the supplied port range. Use populated model and
W3 checkpoint caches.

```sh
git -C "$HIBANA" fetch upstream main
git -C "$HIBANA" fetch origin
tools/port/upstream_gb10.sh --hibana "$HIBANA" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" \
  --port 30200 --out "$OUT/upstream"
```

`HIBANA` is the checkout with the fetched refs, `HF_CACHE` contains the pinned
checkpoints and drafters, and `DATA_DIR` contains `w3-checkpoints/*-current`.
Use a new output directory for each run. It contains detached source trees,
configuration, logs, review artifacts, and each arm's ready-to-paste `PR.md`.
The virtual environment is also there unless `--venv` points to an existing
GB10 environment. The checkout's branch can be used independently while the
script runs. The runner uses the existing shared GPU lock for the tools and
the caller controls the gateway.

The pinned baseline is `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. For each
selected branch, the runner starts with `HIBANA_RUN_GPU=1 pytest tests/unit tests/gpu`.
Speed and arithmetic branches then run the paired quick quality and speed
evaluation, followed by the head-to-head table. The two optional numerical
paths also run the lossy gate on their candidate checkout, with the option off
in its own baseline arm. The paired evaluation and head-to-head baseline
always run on pinned upstream main. A failed check stops that branch. The
runner continues the other selected branches and exits nonzero if any fail.

| Arm | Checks beyond the GPU suite |
|---|---|
| `stale-lock` | The suite uses a fresh Torch extension cache. |
| `qsa-split` | Flash-Next Fast and Fast with FP8 KV each get a new paired quick quality and speed run. The head-to-head table uses FP8 KV. |
| `w3-decode` | Flash-Next Fast paired evaluation and head-to-head. |
| `hyper-mix` | Flash-Next, CUDA mix enabled through 16 rows on the candidate, plus the lossy gate. |
| `mtp-qsa` | Flash-Next with the guide enabled on the candidate. The extra paired evaluation uses a 128K RULER v2 sample and times decode from a frozen 100K input. The standard speed and head-to-head workloads measure the short-context path. |
| `smooth-streaming` | Flash-Next with smooth streaming enabled on the candidate. |
| `cute-int8` | Flash-Next and Qwen 27B with int8 state in both arms. CuTe is enabled on the candidate, and both targets get the lossy gate. |

Use `--arm qsa-split`, or repeat `--arm` to select several branches. Add
`--dry-run` to print the commands and write a plan without starting them.
