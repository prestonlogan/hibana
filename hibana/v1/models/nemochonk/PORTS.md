# NemoChonk code layout

| Path inside this folder | Responsibility |
|---|---|
| `engine.py`, `round.py`, `graphs.py`, `depth.py` | v1 contract, speculative round, graph capture and drafts per round |
| `settings.py`, `profiles.py`, `chat.py` | Launch defaults and refusals, the `matched` profile and chat metadata |
| `draft/` | The MTP layer's drafting loop, its 2-bit shortlist head and drafts copied from the request's own text |
| `target/` | Checkpoint reading, layers, wide residual, page-table side inputs, vision tower and the MTP layer |
| `target/kernels/` | This model's kernels, with CUDA sources in `csrc/` |

## Which weights a step reads

Prompt chunks read the published formats. Steps of a few rows are bound by bytes read, so they read a copy.

| Weights | Published | Read by the writing steps |
|---|---|---|
| Recurrent projections, the experts' projection out of the latent | BF16 | 8-bit groups of 32 with their own range (the recurrent input projections 5-bit GPTQ with `HIBANA_NEMOCHONK_REQUANT_DIR`); the gate rows stay BF16 |
| Routed experts | MXFP4 | the same values, W2 stored by input neuron |
| Router, the projection into the latent, indexer keys | BF16 | lossless 11-bit or 12-bit |
| Shared expert, dense feed-forward, attention | MXFP8 | the same values, W2 by input neuron (6-bit GPTQ where the directory has a copy) |
| Output head | BF16 | a 2-bit pass over 2,048 of 3,072 columns picks 256 tokens per row, whose logits come from BF16; every other token gets `-inf` |
| MTP layer | BF16, MXFP8 and MXFP4 | 4-bit projections and a 2-bit head over 65,536 tokens; errors cost acceptance only |

The recurrent state is FP32 while a kernel computes and FP16 in its slot, rounded at random in proportion on every store.

## Shared modules

| Shared module | How NemoChonk uses it |
|---|---|
| `hibana/target.py`, `hibana/launch/`, `hibana/v1/registry.py` | Target pin, launch settings and engine lookup |
| `hibana/engine/executor.py`, `hibana/cache/` | Scheduling, pages, recurrent slots, prefix cache and SSD tier |
| `hibana/v1/runtime/acceptance.py` | Greedy and sampled acceptance, the latter on the output head's 256 candidates |
| `hibana/kernels/` | Prompt kernels (gated delta product, attention, MXFP8 and MXFP4 products), lossless 12-bit copies and 2-bit products |
| `hibana/weights/mistral.py`, `hibana/tokenizer.py`, `hibana/api/` | Checkpoint reader, tokenizer, templates, parsers and HTTP endpoints |
