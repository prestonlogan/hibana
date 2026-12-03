# Discrete GPU verification kit

Run the GB10 comparison first. Run the RTX PRO 6000 bring-up after the GB10 comparison passes. Run these on a machine with an exclusively reserved GPU, fresh output directories, and a non-production port. The commands start and stop only the kit's own containers. Set an HF token through the environment if the download needs one.

## Prepare the recipe and patch

From a checkout of the Hibana fork with the test-kit branch checked out:

```sh
KIT="$PWD/tools/port"
git fetch origin base/recipe-v1.5-rc port/sm120-discrete
git clone --branch goal/v15-speed-20261130 \
  https://github.com/prestonlogan/Qwen3.8-Flash-Next-Single-DGX-Spark-Ultrafast.git "$RECIPE"
git -C "$RECIPE" checkout --detach f87b8dc938de2b756e37cffe4085dc281fb060b7
"$KIT/export_patch.sh" --recipe "$RECIPE" --hibana "$PWD" --out "$OUT/export"
```

Set `RECIPE` to a checkout path and `OUT` to a new results root before running the commands. Export uses local Hibana refs when present and fetched fork refs otherwise. It reapplies the Dockerfile recipe patches in order, checks every grep, compares the reconstructed tree with the fork recipe base, and checks that `0029-sm120-discrete-gpu.patch` applies. The exported file and the log are in the requested directory.

## GB10 comparison

Build the unmodified recipe and then extend its engine image with the exported patch. These builds leave the recipe checkout clean.

```sh
docker build --platform linux/arm64 -t hibana:rc -f "$RECIPE/Dockerfile" "$RECIPE"
mkdir -p "$OUT/gb10-context"
cp "$OUT/export/0029-sm120-discrete-gpu.patch" "$OUT/gb10-context/"
cat > "$OUT/gb10-context/Dockerfile" <<'DOCKER'
FROM hibana:rc
COPY 0029-sm120-discrete-gpu.patch /tmp/0029-sm120-discrete-gpu.patch
RUN git apply /tmp/0029-sm120-discrete-gpu.patch && uv sync --frozen
ENV HIBANA_CUDA_ARCH=12.1a
DOCKER
docker build --platform linux/arm64 -t hibana:rc-port "$OUT/gb10-context"
"$KIT/gb10_ab.sh" --rc-image hibana:rc --port-image hibana:rc-port \
  --recipe "$RECIPE" --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" \
  --port 18889 --out "$OUT/gb10"
```

Set `HF_CACHE` and `DATA_DIR` to the same populated host directories for both arms. The caller holds the GPU reservation and stops any production workload before starting the kit. The script compares prose, code, a structured weather call and an exact 30,000-token prompt at temperature 0. It also compares the startup context, KV pages and state slots. Single-request decode is the median of five 512-output-token streams, measured after the first emission. A pass requires identical fixture output, identical pool sizes, and decode within 2% of the RC. Greedy fixture output includes completion token IDs where the endpoint exposes them and tool arguments without generated call IDs.

Each arm writes the server info, startup log, memory lines, fixture replies and timing runs. `ab.json` records each acceptance check. Shared host memory can change pool sizes between boots. A pool-size mismatch fails the comparison and the startup logs show what the planner saw.

## RTX PRO 6000 bring-up

Before starting, reserve enough disk for the recipe's pinned checkpoints, the container image and the build/JIT caches. Use a populated checkpoint cache if available. Set `HF_CACHE` and `DATA_DIR` to host paths. Start the idle guard in a separate terminal on the rented host. If a cold image build or checkpoint download will leave the GPU idle for more than 20 minutes, arm the guard after that preparation completes.

```sh
"$KIT/idle_watch.sh" --out "$OUT/rtx-idle" --minutes 20 --interval 30
```

The default stop command is `sudo -n shutdown -h now`. If stopping billing requires a provider command, pass that command with `--stop-command`. The guard needs valid zero-utilization readings across the entire interval. Any activity or read failure resets the timer. Stop the guard before reusing the host for a different task.

Then run the bring-up.

```sh
"$KIT/rtx_bringup.sh" --recipe "$RECIPE" --patch "$OUT/export/0029-sm120-discrete-gpu.patch" \
  --hf-cache "$HF_CACHE" --data-dir "$DATA_DIR" --port 18889 --out "$OUT/rtx"
```

Use `--pull-image registry/name:tag` in place of `--patch` to pull a prepared Linux amd64 image. The build applies the 28 recipe patches and 0029 before syncing the lock. The script checks there is one RTX PRO 6000 SM120 card, builds or pulls the image, downloads with the recipe script, runs the recipe smoke test, and records the startup pool plan.

A single GPU process then exercises the nine native/fallback routes on matched fixtures and records CUDA-event timings. This also covers the 27B fused MLP and Nemotron Mamba-2 gates, which a Flash-Next prompt alone cannot exercise. The script separately compares a fixed 4,096-token prefix and short greedy response with each setting applied before server capture. It restarts the test container between serving variants while reusing the GPU host and compiler caches. The exact QSA scorer pair uses the original QSA prefill backend. The other pairs use auto. Each pair compares output tokens and reports median stream emission intervals. The final single-request prose step reports the median of ten 512-token streams at each of temperature 0 and 1.0.

`RESULTS.md` is written incrementally when comparisons finish or a step fails. The kit stops on the first failing step, including a probe that did not enter its intended path. Later GPU steps are pending when it stops.

| Step | Estimated minutes on the reserved GPU |
|---|---:|
| GB10 RC and port server startup, two arms | 25 to 45 |
| GB10 fixed fixtures and paired decode timing | 5 to 15 |
| RTX identity check | Under 1 |
| RTX image build or pull and cold checkpoint download | 15 to 90, mostly idle GPU time |
| RTX initial boot and recipe smoke | 10 to 25 |
| RTX matched in-process kernel probes | 5 to 20 |
| RTX serving comparisons, one original-QSA control and nine fallback boots | 40 to 120 with warmed compiler cache |
| RTX final baseline boot and two prose timing runs | 5 to 15 |

Dry runs print the commands and decision points. Add `--dry-run` and use a separate output directory for each script. A dry run does not start containers, download models, execute GPU commands, or stop the host.
