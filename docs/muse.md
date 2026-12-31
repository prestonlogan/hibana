# Muse Glimmer 1.5 30B

`hibana serve muse` serves the text model of `meta-models/Muse-Glimmer-1.5-30B-NVFP4` on one Spark, on port 30012.
`muse-glimmer` is an alias. The checkpoint and its drafter are pinned in `hibana/model/muse/config.py` and downloaded by
the normal launcher.

```bash
hibana serve muse
hibana serve muse --throughput      # up to 16 requests together
hibana chat muse
```

It serves text only (the checkpoint's vision tower is not loaded) and drafts with Meta's DFlash2 draft. Every profile
serves the checkpoint's own weights and verifies every draft exactly; `exact` and `fast` decode up to 4 requests
together, `throughput` up to 16. `exact` keeps all K/V in BF16; `fast` and `throughput` keep the full layers' in NVFP4.
There are no 3-bit copies, the SSD tier is off in every profile, and constrained output is rejected
([API](api.md#constrained-output)).

## The model

A dense decoder of 52 layers: three sliding-window layers with RoPE, then one layer that attends everything and has no
positions, thirteen times. Hidden size 6,656, SwiGLU width 19,968, 32 query and 2 KV heads of 128, window 2,048.

- **Norms.** Each sublayer is normalized before and after; the stored weights are offsets from 1, except the final
  norm's. The embedding, the queries and the keys pass an RMS norm without weights.
- **Attention.** The scores are scaled by 3.87 / sqrt(128), and a sigmoid gate multiplies the output.
- **Logits** are multiplied by 0.196 and softcapped at 20.
- **Formats.** Meta trained the checkpoint for its formats: the FFN is NVFP4 in weights and activations; the attention
  projections, the embedding and the head are NVFP4 weights under BF16 activations; the full layers' K/V was trained in
  NVFP4 and the window layers' in BF16. A decode token reads 14.9 GB of weights.

## Package

| File | Contents |
|---|---|
| `config.py` | The pinned checkpoint and drafter, the geometry |
| `model.py` | Loading, the layer, the engine contract |
| `linear.py` | The weight-only NVFP4 projections |
| `attention.py` | The fused query, key, value and gate projection; attention in prefill and decode; an FP32 reference |
| `draft.py` | The DFlash2 draft on its packed NVFP4 weights |
| `kernels/muse.py` | The joined post- and pre-norms with the residual, and the output gate |
| `api/parsers/muse.py` | The reply parser |

## State

There is no recurrent state (`HIBANA_VERIFY_STATE=snapshots`). The 13 full layers keep every token's K/V in the KV
pool: in `exact` as BF16 (13,312 bytes a token; `HIBANA_KV_FORMAT=sim-bf16`, a BF16 pool whose writes are not rounded),
in `fast` and `throughput` as NVFP4 (3,744 bytes). The 39 window layers keep theirs in the sliding pool
(`cache/sliding_pool.py`), in BF16 whatever `HIBANA_KV_FORMAT` says (`Target.window_kv_bf16`): a running request holds
its last window there, a cached prefix's snapshot the window before it. `HIBANA_KV_FORMAT=fp8` is accepted but
unmeasured.

## Arithmetic

- **Weight-only products** (attention projections, head, the draft) run on FlashInfer's CuTe DSL BF16 x NVFP4 GEMM. Its
  tiles give the same bits, so `model/muse/linear.py` picks the fastest for the row count: 16 x 64 up to 16 rows, 32 x 64
  up to 64, 64 x 128 beyond. Prefill splits a chunk's products into pieces of at most 1,024 rows, 512 for the draft's
  input projection (`PRODUCT_ROWS`): whole, their activations fall out of the L2 cache and take 1.6 to 1.9 times as long.
- **FFN products** of up to 128 rows take a 64 x 64 tile, bit-identical to the default one; prefill uses the fused
  gate/up kernel (`kernels/mlp_fusion.py`) and a swept tactic for the down projection.
- **Attention** runs on FlashInfer's paged kernels in prefill and in decode's full layers, and on Inkling's window
  kernel in decode's window layers.

Against vLLM on 15,142 prompt tokens of code and documentation (log-probability of each token, and how often the two
agree on the likeliest one):

| Pair | Mean absolute difference | Mean difference | Same top token |
|---|---|---|---|
| Hibana and vLLM, both BF16 K/V | 0.145 | +0.002 ± 0.002 | 93.1% |
| Hibana and itself, embeddings perturbed by 2^-8 | 0.143 | -0.003 | 93.3% |
| Hibana, NVFP4 and BF16 K/V | 0.160 | +0.007 ± 0.002 | 92.6% |

So the two engines differ by as much as rounding noise at the input moves one of them; the model amplifies such noise.

Over infer-bench's core preset (770 answers in five tasks: code, MGSM, MMLU-Pro, RULER v2 at 32K, tool calls) `exact` gets
94.0% right, vLLM on the same checkpoint 93.4% and Meta's unquantized BF16 checkpoint on this engine 93.5%: no
difference beyond noise (`exact` against vLLM +0.6 points, 95% interval -0.5 to +1.8).

## The draft

Meta's draft has five sliding-window layers and a block of 16: the pending token and 15 drafts. It reads the target's
embeddings before their norm and the outputs of the target layers it names, and its logits take neither the multiplier
nor the softcap. `throughput` verifies 7 drafts from 8 requests on (`HIBANA_SPEC_DEPTHS=8:7,16:7`): past about 128 rows
the products are bound by compute, so a deep tail costs more than it returns.

[Adaptive verification](operations.md#adaptive-verification-dflash2) (`HIBANA_SPEC_POLICY=budget`) is available and off:
up to 128 rows a verified row costs about 0.2 ms of an 80 to 90 ms forward, so verifying fewer saves little. In
`throughput`, 512-token replies to 16 short prompts, total tokens/s, one run each (greedy / T = 1):

| Verification | 8 requests | 16 requests |
|---|---|---|
| Fixed, 7 drafts (the default) | 234.3 / 226.6 | 387.9 / 370.9 |
| Adaptive, up to 7 | 226.5 / 222.2 | 391.4 / 358.6 |
| Adaptive, up to 11 | 228.1 / 214.6 | 372.9 / 344.7 |

Past its 2,048-token window the draft reads the pages the target attends to most (HiDraft,
[operations](operations.md#settings)), ranked by the queries and keys of layer 27, the middle full layer. Its pages go to
`draft-pages/` under this target's SSD directory although the SSD tier is off. `HIBANA_HIDRAFT=0` keeps the window.
On NVIDIA SPEED-Bench (setup [below](#speed), an earlier weight-only kernel) it gives 1.06x the window's total tokens/s
over 18 cells, 0.93x to 1.45x a cell: the gain is in low-entropy replies, and four long prompts leave little decoding to
speed up. Geometric means over the three entropies:

| Requests | 8K | 16K | 32K |
|---|---|---|---|
| 1 | 1.14x | 1.13x | 1.03x |
| 4 | 1.07x | 1.02x | 0.97x |

Replies that copy from the prompt gain most: on RULER v2 one request decodes at 1.46 to 1.67 times the window's speed.

## Chat format

A reply is a sequence of messages, each to a recipient: those to itself are the reasoning, those to the user the
content, those to a tool the calls. The efforts are `low`, `medium`, `high` and `xhigh` (the default); `none` and
`minimal` ask for `low`, since the template cannot turn thinking off.

## Speed

NVIDIA SPEED-Bench's throughput prompts on one GB10: greedy, low effort, up to 1,024 tokens a reply, total tokens/s with the
prefills, one run each of 8 prompts a cell (16 at 8 requests, 32 at 16), Hibana / vLLM:

| Prompt | Requests | Low entropy | Mixed | High entropy | Geometric mean |
|---|---|---|---|---|---|
| 8K | 1 | 54.4 / 31.7 | 38.0 / 31.6 | 23.3 / 19.3 | 1.36x |
| 8K | 4 | 116.1 / 72.4 | 100.0 / 76.2 | 56.5 / 48.7 | 1.35x |
| 8K | 8 | 150.0 / 100.0 | 130.4 / 104.4 | 94.7 / 76.9 | 1.32x |
| 8K | 16 | 167.9 / 118.5 | 166.2 / 117.8 | 125.9 / 87.5 | 1.42x |
| 32K | 1 | 32.4 / 22.3 | 32.0 / 24.1 | 19.3 / 14.8 | 1.36x |
| 32K | 4 | 57.9 / 37.5 | 40.9 / 29.3 | 35.8 / 26.3 | 1.43x |

Hibana ran `exact` up to 4 requests and `throughput` above. vLLM served the same checkpoint, draft and rendered prompts with
BF16 K/V, 15 drafts up to 4 requests and 7 above, its weight-only products on b12x (the kernels it picks by default did not
load on the tested driver) and its default of 2,048 scheduled tokens a step.

A step prefills one request, so prompts that arrive together finish in turn. The rows at 8 and 16 requests predate this:
with 4 prompts of 7,400 tokens it brought the mean time to first token from 9.5 to 7.1 s (the first from 6.7 to 3.4 s),
with 8 from 17.0 to 13.7 s.
