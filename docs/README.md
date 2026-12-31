# Hibana documentation

Each page describes the code as it is; measurements and plans live in issues and pull requests. When a change alters
behavior, update its page in the same pull request (`python3 tools/check_links.py` after moving or deleting one).

| Page | Contents |
|---|---|
| [Operations](operations.md) | Prerequisites, launcher settings, serving profiles, traces, the SSD tier |
| [API](api.md) | Endpoints, request controls, tool calls, constrained output, Anthropic Messages |
| [Architecture](architecture.md) | Package layout, the seams the targets share, capability matrix |
| [Cache design](cache_design.md) | GPU pools, the radix prefix cache and the SSD tier |
| [Memory plan](memory_plan.md) | How startup sizes the KV and state pools around the host floor |
| [Interfaces](interfaces.md) | Request ownership, proposer lifecycle, device-resident acceptance, failure handling |
| [Flash-Next](flashnext.md) | Qwen3.8-Flash-Next: model, package, conventions, sparse attention, its MTP and DFlash2 drafts |
| [Nemotron](nemotron.md) | Nemotron 3.5 Super: the Mamba-2 and latent-MoE model as served, formats, its MTP draft |
| [Inkling 2 Mini](inkling.md) | The looped MoE model as served: layer visits, state, the decode kernels, chat format |
| [Qwen4-35B-A3B](qwen4.md) | Flash-Next's architecture at 35B: the geometry, tokenizer and template, drafters and profiles |
| [NemoChonk](nemochonk.md) | NemoChonk-Nano-95B: GDP, Sparse MQA, Shortcut Latent MoE, native SM121 kernels, MTP head |
| [Muse Glimmer](muse.md) | Muse Glimmer 1.5 30B: the dense sliding-window model as served, formats, its DFlash2 draft, speed |
| [Tensor parallel](tensor-parallel.md) | Two or four Sparks: setup, sharding, the RDMA all-reduce, limits |
| [Data parallel](data-parallel.md) | A copy on each Spark behind one endpoint: setup, cache-aware routing, limits |
| [3-bit calibration](w3-calibration.md) | Fitting and serving the calibrated 3-bit copies |
| [Evaluation](evaluation.md) | Measuring a build or a change, the lossy-change gate, nightly and weekly GB10 checks |
| [Profiling](../profiling/README.md) | In-process profilers |

[models.json](models.json) lists every served model for the website and other tools, newest first. `id` is the name
`hibana serve` takes; `download_gb` is the `model` with its default drafter, and its 3-bit copy `w3` (0 without one);
`images` is `yes`, `no` or `optional` (`HIBANA_VISION=1`); `sparks` are the counts it serves on; `first` is what to do
before serving it. `speed` is one request on one Spark on `fast`, in tokens a second, with vLLM's on the same `test`;
`quality` is the percent right on `fast` and on `exact`. Leave out what has not been measured.
