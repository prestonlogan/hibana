# RTX PRO 6000 tuning sweep

Use an exclusively reserved RTX PRO 6000 with both Linux amd64 images built from the same recipe and populated model caches. Use the fixed SM120 port as the untuned image and the retune branch as the candidate. The kit handles only the containers it creates. Keep the serving port private and free.

Build the untuned image using the v1.5 fixes and SM120 recipe snippets in `tools/recipe-v15`. Once it is tagged `hibana:v15-port`, create the candidate from the same image with the added runtime changes.

```sh
git fetch origin port/sm120-on-v15 port/sm120-v15-retune
mkdir -p "$OUT/rtx-retune-image"
git diff --binary origin/port/sm120-on-v15 origin/port/sm120-v15-retune -- hibana/ \
  > "$OUT/rtx-retune-image/retune.patch"
test -s "$OUT/rtx-retune-image/retune.patch" || exit 1
cat > "$OUT/rtx-retune-image/Dockerfile" <<'DOCKER'
FROM hibana:v15-port
COPY retune.patch /tmp/retune.patch
RUN git apply --check /tmp/retune.patch && git apply /tmp/retune.patch
DOCKER
docker build --platform linux/amd64 -t hibana:v15-retune "$OUT/rtx-retune-image"
```

The candidate starts from its detected SM count. The JSON applied via `HIBANA_RTX_TUNING_FILE` can override `w3_scale`, per-shape `w3_splits` (keys are `N,K,rows`), `verify_attention` as `[minimum, maximum]` splits, `verify_norm_blocks`, and `qsa_splits`. The sweep also tries the draft step cost, draft length and MoE budget.

Use `--kit-dir` from a checkout of the GB10 fixes kit, which supplies the shared recipe server and fixed prompts.

```sh
tools/port/rtx_sweep.sh --kit-dir "$KIT" --recipe "$RECIPE" --hf-cache "$HF_CACHE" \
  --data-dir "$DATA_DIR" --untuned-image hibana:v15-port --candidate-image hibana:v15-retune \
  --port 18889 --out "$OUT/rtx-sweep"
```

Add `--dry-run` and a fresh output directory to print the baseline, initial candidate and coordinate grid. The timed run captures short and 30K-context greedy streams plus the fixed code and tool fixtures. A separate NVFP4 verify-attention probe exercises the 27B layout without loading a second model. A candidate must match all untuned greedy tokens and outputs and improve the geometric mean of the two decode rates and inverse verify time against both the untuned image and the current winner on all three paired repetitions. Repetitions run in each arm's server boot. The sweep stops after three passes in a row gain less than 3%. The latest winner is saved as `winning.json` and the loadable `winning-kernel-tuning.json`.

| Step | Estimated GPU minutes |
|---|---:|
| Untuned, scaled and optional compatible control boots | 15 to 60 |
| Each setting candidate, including the verify probe and three repetitions | 5 to 20 |
| One full coordinate pass, up to 24 candidates | 120 to 480 |
| Three full passes at plateau | 360 to 1,440 before cached settings are skipped |

The estimates depend on model and JIT caches. Keep the complete `RESULTS.md` and candidate evidence with the winning settings.
