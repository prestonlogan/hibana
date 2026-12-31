# NemoChonk-Nano-95B-A7B-Preview in Hibana

`hibana serve nemochonk` serves `mistralai/NemoChonk-Nano-95B-A7B-Preview` (revision `b1522905`) on one NVIDIA GB10 on
port `30009` (`nemochonk-95b` is an alias; service `hibana-nemochonk`). The checkpoint is pinned in
`hibana/model/nemochonk/config.py` (63.28 GB across four consolidated safetensors shards with `params.json`,
`tekken.json` and `consolidated.safetensors.index.json`). Settings: `TARGET_SETTINGS` and `nemochonk_defaults` in
[hibana/launch/settings.py](../hibana/launch/settings.py).

```bash
hibana fetch nemochonk --w3-only   # optional: pre-download & import the calibrated 3-bit copy
hibana serve nemochonk             # auto-downloads model + 3-bit copy on first launch
hibana serve nemochonk --exact
hibana chat nemochonk
```

## The model as served

72 sublayers (`hybrid_layer_pattern`) collapse into 40 decoder blocks (`hidden_size = 3072`, `vocab_size = 262,144`,
`max_position_embeddings = 1,048,576`, served up to `262,144`), connected by 3-stream wide residuals (`num_residuals = 3`,
`max_forget = 0.1`):

- **32 Gated Delta Product (GDP) blocks (`M`)**: `24` QK/V heads (`qk_head_dim = 128`, `v_head_dim = 64`),
  `num_householder = 3` Householder delta-rule updates per token, causal depthwise `conv1d` (`kernel = 4`,
  `conv_dim = 16,896`), `RMSNormGated` (`group_size = 64`, SiLU gate), all weights in BF16.
- **8 Sparse MQA NoPE attention blocks (`*`, blocks 3, 7, 12, 17, 22, 27, 32, 36)**: `16` query heads, `1` KV head,
  `head_dim = 256`, no positional encoding, MXFP8 (`float8_e4m3fn` with E8M0 block-32 scales) projections (`wq`, `wk`,
  `wv`, `wo`), and a 4-head Lightning Indexer (`head_dim = 128`, `topk = 2048`, MXFP8 `wq_b`, BF16 `wk`/`weights_proj`).
- **FFN across the 40 blocks**:
  - **4 dense Clamped-ReLU² FFNs (`-`, blocks 0, 1, 38, 39)**: `hidden_dim = 12,288`, `clamp_scale = 16.0`, MXFP8.
  - **28 Shortcut Latent MXFP4 MoE blocks (`E`)**: `512` non-gated routed experts (`intermediate = 4,096`, `latent = 768`,
    top `10`), `NORMALIZED_SIGMOID` routing with `score`-space `router_biases` and `routed_scale = 3.16`. The routed path
    reads the 3-stream shortcut from the block's entry before the mixer writes; the MXFP8 shared expert reads the
    post-mixer residual, and both sum into the FFN wide-residual write.
  - **8 mixer-only blocks (`none`, blocks 2, 6, 11, 16, 21, 26, 31, 35)**: mixer followed directly by another mixer.
- **Embeddings and output head**: untied `tok_embeddings.weight` (`BF16`) and `output.weight` (`[262144, 3072]`, FP32
  logits). `exact` keeps `output.weight` in BF16 (`1.61 GB`); `fast` and `throughput` serve calibrated 3-bit decode
  copies with MXFP8 prefill via `HIBANA_NEMOCHONK_LM_HEAD=w3` (`HIBANA_NEMOCHONK_LM_HEAD=fp8` selects MXFP8 only, `0.83 GB`).
- **In-checkpoint MTP head (`mtp_`)**: `mtp_linear` (`6144 -> 3072`, MXFP8) over normalized token embedding and target
  hidden state, followed by one single-stream decoder layer (`mtp_layers.0`: BF16 Sparse MQA + 132 B/tok FP8 indexer +
  Shortcut Latent MXFP4 MoE) sharing the target vocabulary head.

The consolidated loader ([hibana/weights/mistral.py](../hibana/weights/mistral.py)) streams one shard at a time and
calls `posix_fadvise(POSIX_FADV_DONTNEED)` immediately after each shard closes so page-cache growth stays bounded on
unified memory. With the 3-bit copies on, their files are read and checked on the read pool from the start of the load,
beside the trunk, in the order the attach takes them and at most `HIBANA_W3_READ_AHEAD_GIB` (6) GiB ahead of it
([operations](operations.md)).

## Package

| File | Role |
|---|---|
| `config.py` | pinned checkpoint, `hybrid_layer_pattern` parser, `params.json` validator, load peak estimate |
| `model.py` | `NemoChonk`: decoder blocks, `head_logits()` / `logits()`, `Mxfp8Linear` `output` option, `load_nemochonk()` |
| `wide_residual.py` | `WideResidualConnection`, `WideResidualReadout`, fused write + dual read + RMSNorm + MXFP8 quant |
| `gdp.py` | `NemoChonkGdp`: decode, verify, prefill, and `AcceptedState` commit for `num_householder = 3` |
| `attention.py` | `NemoChonkIndexer` (UE8M0 FP8 scoring, top-2048) and `NemoChonkAttention` (528 B/tok FP8 Sparse MQA) |
| `moe.py` | `NemoChonkDenseFfn` and `NemoChonkShortcutMoe` (MXFP4 experts + `route_budget` sharing) |
| `extras.py` | `NemoChonkExtras`: static graph page tables (`kv_indices`, `kv_indptr`, `row_seq`) for `dense` and `selecting` |
| `mtp.py` | `NemoChonkMtpHead`: BF16 Sparse MQA + FP8 indexer `page_aux` + single-stream Shortcut MoE |
| `tokenizer.py` | `TekkenTokenizer` (Tekken v15, `xgrammar` adapter) and `MistralChatTemplate` |
| `vision.py` | `PixtralVision`: optional Pixtral vision encoder (`HIBANA_VISION=1`) |

## State and caches

- **Target KV and indexer (`KvPool`)**: FP8 only (`HIBANA_KV_FORMAT=fp8`; `nvfp4` and simulated formats are rejected).
  Each full-attention token stores `528` bytes in `kv.k[lid]` (`[K0_e4m3(128)|K1_e4m3(128)|V0_e4m3(128)|V1_e4m3(128)|4x fp32 scales]`,
  with `kv.v[lid] = None`) and `132` bytes of UE8M0 FP8 indexer key in `kv.page_aux[f"idx.{lid}"]`, totaling
  `5,280 B/tok` across the 8 attention layers. Both `DecodeGraphs` and `VerifyGraphs` bypass FlashInfer workspaces and
  run native `dense` (`L <= 2048`) and `selecting` (`L > 2048`) CUDA graphs.
- **GDP recurrent state (`StatePool`)**: `fp32` only (`HIBANA_SSM_STATE=fp32`; `int8`/`int4`/`fp16_sr` are rejected).
  Each slot holds `[24, 64, 128]` FP32 `ssm` state (`24.0 MiB`) plus `[16896, 3]` BF16 `conv` state (`3.09 MiB`) across
  32 GDP layers. Speculative commits replay `gdp_commit` (`hibana/kernels/gdp.py`) bit-for-bit against verification.
- **MTP KV and SSD tier**: `NemoChonkMtpHead` allocates BF16 KV (`1,024 B/tok`) plus `132 B/tok` FP8 indexer `page_aux`
  (`idx.0`). `MtpProposer.stored_pages()` exports `draft.0.k`, `draft.0.v`, and `draft.paux.idx.0`, while `SsdTier`
  skips `None` target `v` pools, so cached prefixes past `2,048` tokens restore both target and MTP indexer state from
  SSD bit-for-bit.

## Native GB10 kernels

NemoChonk's native SM 12.1 kernels live in `hibana/kernels/` and `hibana/kernels/csrc/`:

- **Wide residuals (`wide_residual.cu`)**: fused write + dual read + RMSNorm + MXFP8 quantization.
- **GDP (`gdp.cu`, `gdp_prefill.py`)**: row-major fused causal `conv1d + SiLU + split`, decode/verify/commit recurrence (`num_householder = 3`), and chunked prefill with FP32 interior checkpoints.
- **Sparse MQA & DSA indexer (`dsa_indexer.cu`, `sparse_mqa.cu`)**: UE8M0 FP8 top-2048 indexer and direct-FP8 Sparse MQA decode/prefill.
- **MXFP8 / NF12 / W3 linear & MoE (`mxfp8.py`, `nf12.py`, `mxfp4_moe.cu`, `mxfp4_moe.py`, `w3_moe.py`, `w3_gemm.cu`)**: lossless 12-bit NF12 decode in `exact`, calibrated 3-bit (`W3-GPTQ`) decode/verify mixers, LM head, and per-expert routed MoE copies in `fast` and `throughput`, and MXFP8/MXFP4 prefill.

## Serving profiles and MTP

NemoChonk enables speculative decoding by default with its in-checkpoint MTP head (`HIBANA_PROPOSER=mtp`, `HIBANA_SPEC=6`
in `fast` and `throughput`, `HIBANA_SPEC=3` in `exact`) and, in every profile, a 2-bit shortlist draft head
(`HIBANA_DRAFT_HEAD=w2`, `HIBANA_DRAFT_HEAD_RESCORE=16`: rescoring the top 16 candidates against the target's `output`
rows in FP32; `HIBANA_DRAFT_HEAD=w3` with top-8 rescore is supported in all profiles). In `exact`, GDP decode and
verification use lossless 12-bit weight copies (`HIBANA_NEMOCHONK_TRUNK=nf12`, covering up to `nf12.MAX_ROWS=48` rows
via `kernels/nf12.py` while keeping BF16 copies for prefill and larger batches; `HIBANA_NEMOCHONK_TRUNK=bf16` is also supported).
In `fast` and `throughput`, `HIBANA_NEMOCHONK_TRUNK=fp8` runs MXFP8 prefill while `HIBANA_W3_DECODE=1` requires and serves
calibrated 3-bit (`W3-GPTQ`) copies for `<=64`-row decode/verify (auto-fetched and imported on first serve from
`shadowpa0327/NemoChonk-Nano-95B-A7B-W3-GPTQ`, ~36 GiB packed: all 40 mixers, all 28 routed MoE layers / 14,336 experts
with per-expert `lloyd`/`zero8` LUTs, and the LM head when `HIBANA_NEMOCHONK_LM_HEAD=w3`, with `HIBANA_NEMOCHONK_LM_HEAD=fp8`
keeping the MXFP8 LM head and latent MoE projections always kept on trunk precision). First-run import needs ~36 GB of
temporary free disk beside the download while packing (cleaned up once packed); you can trigger the download ahead of
time with `hibana fetch nemochonk` (or `hibana fetch nemochonk --w3-only`, or
`python -m hibana.weights.w3_checkpoint fetch --target nemochonk`) and confirm `3-bit copies: on (...)` in the startup
summary. Without the calibrated 3-bit checkpoint, `fast` and `throughput` refuse to start unless `--exact` or
`HIBANA_W3_DECODE=0` (FP8 trunk + MXFP4 experts) is set explicitly. Expert sharing (`HIBANA_MOE_KEEP=6`,
`HIBANA_MOE_BUDGET=24:128`) caps each decode/verify forward at `min(128, 24 x requests)` distinct experts across the 512
routed experts while keeping at least 6 guaranteed experts per token whenever the cap permits.
`RaggedVerifyGraphs` (`HIBANA_SPEC_POLICY=budget`) is not supported.

The profiles (`nemochonk_defaults` in [hibana/launch/settings.py](../hibana/launch/settings.py)):

| Profile | Settings |
|---|---|
| `exact` | `HIBANA_SPEC=3`, `HIBANA_DRAFT_HEAD=w2`, `HIBANA_MTP_SAMPLE=1`, `HIBANA_NEMOCHONK_TRUNK=nf12`, `HIBANA_MAX_BATCH=4`, `HIBANA_NEMOCHONK_LM_HEAD=bf16`, `HIBANA_ACCEPT_DEFAULT=off`, `HIBANA_ACCEPT_SOFT=0`, `HIBANA_DEVICE_ACCEPT=0`, `HIBANA_MOE_KEEP=0`, `HIBANA_MOE_BUDGET=0`, `HIBANA_SSM_STATE=fp32`, `HIBANA_KV_FORMAT=fp8`, `HIBANA_SSD=1` |
| `fast` | `HIBANA_SPEC=6`, `HIBANA_SPEC_DEPTHS=2:5,4:4`, `HIBANA_SPEC_STEP_COST=0.10`, `HIBANA_SPEC_ADAPTIVE_BATCH=8` (adaptive drafting up to 6 at batch 1, capped at 5 for batch 2 and 4 for batch 3-8), `HIBANA_DRAFT_HEAD=w2`, `HIBANA_DRAFT_HEAD_RESCORE=16`, `HIBANA_NEMOCHONK_LM_HEAD=w3`, `HIBANA_NEMOCHONK_TRUNK=fp8`, `HIBANA_W3_DECODE=1`, `HIBANA_DEVICE_ACCEPT=1`, `HIBANA_MTP_SAMPLE=1`, `HIBANA_ACCEPT_DEFAULT=2:0.5`, `HIBANA_ACCEPT_SOFT=0.25`, `HIBANA_ACCEPT_SOFT_GATE=3:2.0`, `HIBANA_MOE_KEEP=6`, `HIBANA_MOE_BUDGET=24:128`, `HIBANA_MAX_BATCH=4` |
| `throughput` | `fast` with `HIBANA_MAX_BATCH=16`, `HIBANA_SPEC_DEPTHS=2:5,4:4,8:4,16:3`, and `HIBANA_SPEC_ADAPTIVE_BATCH=16` (adaptive through batch 16, capped at 4 for batch 3-8 and 3 for batch 9-16) |

## The v1 engine

`HIBANA_ENGINE=v1 hibana serve nemochonk` runs the model's own engine
([hibana/v1/models/nemochonk](../hibana/v1/models/nemochonk/PORTS.md)) instead of the shared one described above. It serves one
profile, `matched`, and refuses the shared engine's trunk, 3-bit, expert-sharing and relaxed-acceptance settings.

- **Weights.** Prompt chunks read the published formats. Steps of a few rows a layer read smaller copies made at load:
  lossless ones, 8-bit groups with their own range for the recurrent projections, and a 2-bit first pass of the output
  head. That pass picks 256 tokens per row, their logits come from the BF16 rows, and every other token has probability
  0, so a sampling law that would keep more than 256 tokens is cut there. The output is
  close to the published weights' and not equal bit for bit, and a prompt row and a written row of the same text differ
  slightly.
- **Smaller copies (optional).** `HIBANA_NEMOCHONK_REQUANT_DIR` names a directory with `gdp5.safetensors` (5-bit GPTQ
  recurrent projections) and `mxfp6.safetensors` (6-bit GPTQ feed-forward and, in newer files, attention projections). The
  steps of up to 16 and 8 rows read them in place of the 8-bit ones; a matrix a file has no copy of keeps its 8-bit one.
  They are published under the model's license, 2.3 GB together:

  ```bash
  R=https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark/releases/download
  mkdir -p ~/nemochonk-copies
  curl -L -o ~/nemochonk-copies/gdp5.safetensors $R/v1.4.0/gdp5.safetensors
  curl -L -o ~/nemochonk-copies/mxfp6.safetensors $R/v1.5.0/mxfp6.safetensors
  HIBANA_ENGINE=v1 HIBANA_NEMOCHONK_REQUANT_DIR=~/nemochonk-copies hibana serve nemochonk
  ```
- **Recurrent state.** A slot's state is FP16 (`HIBANA_SSM_STATE=fp16_sr`), each store rounded up or down at random in
  proportion so small updates survive on average; equal states round alike, so a repeated prompt leaves the same one.
  Prompts compute in FP32. A round verifies from the committed state and then replays the accepted rows
  (`HIBANA_VERIFY_STATE=reconstruct`).
- **Drafts.** The MTP layer drafts 3 tokens for one request and 1 for more, at most 2 once a request
  passes 8,192 tokens; a single sampled request stops earlier when its drafts' joint probability falls. A single request that repeats its own text gets 8
  copied tokens instead. `HIBANA_SPEC_DEPTHS` replaces the depths; every draft is accepted by the exact rule.

### The uncensored checkpoint

```bash
hibana serve nemochonk --uncensored   # downloads its own 63 GB on first launch
```

This serves [synthetic0x/NemoChonk-Nano-95B-A7B-Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic),
the published model with 73 of its tensors edited so it seldom refuses a request. The edit is synthetic0x's, not
Mistral's, and stays under Mistral's license (`LICENSE.md` in both repositories). It runs on the v1 engine with the
same settings, port and API; `/v1/models` names the repository served. `HIBANA_NEMOCHONK_UNCENSORED=1` with
`HIBANA_ENGINE=v1` is the same choice for a config file, and `hibana fetch nemochonk --uncensored` only downloads.

The optional [smaller copies](#the-v1-engine) work here too, with this checkpoint's own 6-bit file (the launcher refuses
the other one's):

```bash
R=https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark/releases/download
mkdir -p ~/nemochonk-uncensored-copies
curl -L -o ~/nemochonk-uncensored-copies/gdp5.safetensors $R/v1.4.0/gdp5.safetensors
curl -L -o ~/nemochonk-uncensored-copies/mxfp6.safetensors $R/v1.5.0/mxfp6-uncensored.safetensors
HIBANA_NEMOCHONK_REQUANT_DIR=~/nemochonk-uncensored-copies hibana serve nemochonk --uncensored
```

## Tokenizer, chat format, and vision

`TekkenTokenizer` ([hibana/model/nemochonk/tokenizer.py](../hibana/model/nemochonk/tokenizer.py)) loads `tekken.json`
(Tekken v15, 262,144 vocab, 1,000 special tokens) without `transformers` or `mistral_common`, exposes a
`tokenizers.Tokenizer`-compatible adapter for `xgrammar` constrained generation ([hibana/engine/grammar.py](../hibana/engine/grammar.py)),
and pairs with `chat_format="mistral"` (`[SYSTEM_PROMPT]`, `[INST]`, `[/INST]`, `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`,
`[TOOL_RESULTS]`). `Target.text_tokens` (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`) are decoded
even when `Detokenizer` runs with `skip_special=True`, so real EOS (`</s>`, token ID `2`) is stripped by token ID while
parser tags are preserved for [hibana/api/parsers/mistral.py](../hibana/api/parsers/mistral.py) and literal `<s>`/`</s>`
text passes through untouched. `encode` keeps the ids of plain segments (the text between special tokens) of 256
characters or more, up to 16M characters, least recently used out; without `HIBANA_VISION=1` the server also finds
where the last chat message starts while encoding, so a conversation's next turn encodes only its new text.

With `HIBANA_VISION=1`, `PixtralVision` (`30` layers, `hidden = 2048`, `patch = 14`, `spatial_merge = 2`,
`max_image_size = 1540`) encodes images and [hibana/api/media.py](../hibana/api/media.py) expands image grids with
row breaks (`image_break = 12`, `image_end = 13`, `image_start = None`).
