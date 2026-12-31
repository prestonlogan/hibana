<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hibana-logo-dark.svg">
    <img alt="Hibana" src="docs/assets/hibana-logo.svg" width="360">
  </picture>
</p>

<p align="center"><b>Tailored to the model. Tuned to the machine. Built for agents.</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.10469">Paper</a> ·
  <a href="https://sharar-project.github.io/blog/sharar-paper/">Blog post</a>
</p>

Hibana (formerly Sharar) runs open models on your own NVIDIA GB10 (DGX Spark) and serves them through OpenAI- and
Anthropic-compatible APIs, so Claude Code, opencode, aider or any OpenAI client can use them. It brings speculative
decoding, prefix caching (with an optional SSD tier for agent sessions) and a 262K context.

## Quick start

You need one DGX Spark (or another NVIDIA GB10 machine) with DGX OS and about 135 GB of free disk for this model.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # install uv, if you don't have it
git clone https://github.com/sharar-project/hibana && cd hibana
uv sync                                             # set up Python (about a minute)
uv run hibana serve nemotron                        # serve Nemotron 3.5 Super on http://127.0.0.1:30005
```

The first launch downloads the model and builds the GPU kernels; later launches start in under a minute. Ctrl-C
stops the server. In a second terminal:

```bash
uv run hibana chat              # chat in the terminal
uv run hibana launch claude     # Claude Code on the local model (also opencode, aider)
```

Any OpenAI client works against `http://127.0.0.1:30005/v1` and Anthropic clients against `http://127.0.0.1:30005`
([API](docs/api.md)).

## Models

Pick a model and run its command. Hibana downloads the publisher's checkpoint from Hugging Face at a pinned revision,
and for the Qwen models, Super and NemoChonk a calibrated 3-bit copy that the default `fast` profile decodes with.

<details>
<summary><h3><img src="https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.102.0/icons/qwen-color.svg" width="24" height="24" alt=""> Qwen3.8-Flash-Next</h3></summary>

Qwen's 125B mixture-of-experts model, on one Spark or two.

```bash
uv run hibana serve flashnext           # http://127.0.0.1:30004
uv run hibana serve flashnext --tp 2    # on two Sparks linked by their ConnectX ports
```

- **Download:** 186 GB, the model (135 GB) and its 3-bit copy (51 GB)
- **Input:** text, and images with `HIBANA_VISION=1` ([images](docs/api.md#images))
- **Draft:** its own MTP head, or the DFlash2 drafter on one Spark (`HIBANA_PROPOSER=dflash2`)
- **Checkpoints:** [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4),
  [3-bit copy](https://huggingface.co/yemara/Qwen3.8-Flash-Next-NVFP4-sharar-w3-qad)
- **More:** [Flash-Next](docs/flashnext.md), [tensor parallel](docs/tensor-parallel.md)

</details>

<details>
<summary><h3><img src="https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.102.0/icons/qwen-color.svg" width="24" height="24" alt=""> Qwen3.8-27B</h3></summary>

Qwen's 27B dense model, on one Spark or two.

```bash
uv run hibana serve 27b                 # http://127.0.0.1:30001
uv run hibana serve 27b --tp 2          # on two Sparks linked by their ConnectX ports
```

- **Download:** 36 GB, the model (26 GB) and its 3-bit copy (10 GB)
- **Input:** text, and images with `HIBANA_VISION=1` ([images](docs/api.md#images))
- **Draft:** the DFlash2 drafter ([incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2))
- **Checkpoints:** [RadixArk/Qwen3.8-27B-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4),
  [3-bit copy](https://huggingface.co/yemara/Qwen3.8-27B-NVFP4-sharar-w3)
- **More:** [operations](docs/operations.md), [tensor parallel](docs/tensor-parallel.md)

</details>

<details>
<summary><h3><img src="https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.102.0/icons/nvidia-color.svg" width="24" height="24" alt=""> Nemotron 3.5 Super</h3></summary>

NVIDIA's 120B mixture-of-experts model (12B active), a Mamba-2 hybrid that also reads images, on one Spark.

```bash
uv run hibana serve nemotron            # http://127.0.0.1:30005
```

- **Download:** 124 GB, the model (75 GB) and its 3-bit copy (49 GB)
- **Input:** text and images ([images](docs/api.md#images))
- **Draft:** its own MTP head
- **Checkpoints:** [nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4),
  [3-bit copy](https://huggingface.co/shadowpa0327/NVIDIA-Nemotron-3.5-Super-NVFP4-sharar-w3)
- **More:** [Nemotron](docs/nemotron.md)

</details>

<details>
<summary><h3><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/thinking-machines-dark.png"><img src="docs/assets/thinking-machines.png" height="24" alt=""></picture> Inkling 2 Mini</h3></summary>

Thinking Machines' 26B looped mixture-of-experts model (3.4B active; the middle layers run three passes a token), on
one Spark.

```bash
uv run hibana serve inkling             # http://127.0.0.1:30007
```

- **Download:** 20 GB
- **Input:** text
- **Draft:** [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), or its bundled DSpark drafter (`HIBANA_PROPOSER=dspark`)
- **Checkpoint:** [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **More:** [Inkling 2 Mini](docs/inkling.md)

</details>

<details>
<summary><h3><img src="https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.102.0/icons/qwen-color.svg" width="24" height="24" alt=""> Qwen4-35B-A3B</h3></summary>

Qwen's 35B mixture-of-experts model (3B active), on one Spark.

```bash
uv run hibana serve qwen4               # http://127.0.0.1:30008
```

- **Download:** 47 GB
- **Input:** text, and images with `HIBANA_VISION=1` ([images](docs/api.md#images))
- **Draft:** [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) in `exact` and `fast`, its own MTP head in `throughput` (`HIBANA_PROPOSER=dflash2` or `mtp` for either everywhere)
- **Checkpoint:** [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
- **More:** [Qwen4-35B-A3B](docs/qwen4.md)

</details>

<details>
<summary><h3><img src="https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@1.102.0/icons/mistral-color.svg" width="24" height="24" alt=""> NemoChonk-Nano-95B-A7B-Preview</h3></summary>

Mistral's 95B hybrid mixture-of-experts model (7B active, Gated Delta Product + Sparse MQA), on one Spark.

```bash
uv run hibana serve nemochonk           # http://127.0.0.1:30009 (auto-downloads model + 3-bit copy)
uv run hibana serve nemochonk --uncensored  # the same model edited to seldom refuse, on its v1 engine
uv run hibana fetch nemochonk --w3-only # optional: pre-download & import the 3-bit copy ahead of time
```

- **Download:** 99 GB, the model (63 GB) and its 3-bit copy (36 GB; first-time import needs ~36 GB of temporary free disk beside the download while packing, cleaned up afterwards)
- **3-bit copy note:** `fast` (default) and `throughput` require the calibrated 3-bit copy (`hibana serve nemochonk` fetches it automatically and prints `3-bit copies: on (...)` at startup; it refuses to start without it unless `--exact` or `HIBANA_W3_DECODE=0` is set)
- **Input:** text, and images with `HIBANA_VISION=1` ([images](docs/api.md#images))
- **Draft:** its own MTP head
- **Checkpoints:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
  [3-bit copy](https://huggingface.co/shadowpa0327/NemoChonk-Nano-95B-A7B-W3-GPTQ)
- **More:** [NemoChonk](docs/nemochonk.md)

</details>

<details>
<summary><h3>Muse Glimmer 1.5 30B</h3></summary>

Meta's 30B dense model, trained for NVFP4, on one Spark.

```bash
uv run hibana serve muse                # http://127.0.0.1:30012
```

- **Download:** 19 GB
- **Input:** text
- **Draft:** [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
- **Checkpoint:** [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
- **More:** [Muse Glimmer 1.5 30B](docs/muse.md)

</details>

Not sure which to pick? Side by side:

| Model | Size | Download | Sparks | Images | Command |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 125B MoE | 186 GB | 1 or 2 | with `HIBANA_VISION=1` | `hibana serve flashnext` |
| Qwen3.8-27B | 27B dense | 36 GB | 1 or 2 | with `HIBANA_VISION=1` | `hibana serve 27b` |
| Nemotron 3.5 Super | 120B MoE, 12B active | 124 GB | 1 | yes | `hibana serve nemotron` |
| Inkling 2 Mini | 26B looped MoE, 3.4B active | 20 GB | 1 | | `hibana serve inkling` |
| Qwen4-35B-A3B | 35B MoE, 3B active | 47 GB | 1 | with `HIBANA_VISION=1` | `hibana serve qwen4` |
| NemoChonk-Nano-95B-A7B-Preview | 95B MoE, 7B active | 99 GB | 1 | with `HIBANA_VISION=1` | `hibana serve nemochonk` |

## Requirements

- One NVIDIA GB10 (SM 12.1, a DGX Spark; two linked by their ConnectX ports for
  [tensor parallel](docs/tensor-parallel.md)), `aarch64`, about 128 GB unified memory. One Jetson AGX Thor (SM 11.0)
  also serves, on one device ([Thor](docs/operations.md#jetson-agx-thor)).
- NVIDIA driver 580 or newer and the CUDA 13 toolkit in `/usr/local/cuda` (DGX OS and JetPack 7 ship it; the kernels
  compile on first use, about 2.5 minutes once on a GB10).
- [uv](https://docs.astral.sh/uv/), which installs the tested Python 3.12.
- Disk for the model (above), plus 10 GiB that the download check keeps spare
  ([operations](docs/operations.md#prerequisites)).

## Commands

| | |
|---|---|
| `hibana serve <model>` | Serve a model in the foreground (`27b`, `flashnext`, `nemotron`, `inkling`, `qwen4`, `nemochonk`, `muse`) |
| `hibana fetch <model>` | Pre-download the pinned checkpoint and calibrated 3-bit copy without serving (`--w3-only` for just the 3-bit copy, `--exact` to skip it) |
| `hibana serve <model> --detach` | The same as a background service; `hibana stop`, `hibana logs -f` |
| `hibana serve <model> --exact` | Exact acceptance for benchmarks. [GLM-5.4](docs/tensor-parallel.md#glm-54) supports only `exact`. Other models default to `fast` and also support `--throughput`. |
| `hibana serve <model> --tp 2` | The Qwen models on two Sparks linked by their ConnectX ports ([tensor parallel](docs/tensor-parallel.md)) |
| `hibana serve <model> --dp N` | A copy of any model on each of N Sparks behind one endpoint ([data parallel](docs/data-parallel.md)) |
| `hibana status` | What is serving, with which settings |
| `hibana cache` | What is cached on the GPU and on the SSD tier (`$HIBANA_RESULTS/ssd/<target>`, up to `HIBANA_SSD_GIB`) |
| `hibana chat`, `hibana launch claude\|opencode\|aider\|show` | Use the serving model |

`hibana <command> --help` lists the options. Settings (cache and results locations, profiles, ports) are flags, then
`HIBANA_*` environment variables, then an optional `config/gb10.env` ([example](config/gb10.env.example),
[operations](docs/operations.md)).

For more details:

- [Operations](docs/operations.md): settings, serving profiles and the SSD tier
- [API](docs/api.md): endpoints, tool calls, images and constrained output
- [Tensor parallel](docs/tensor-parallel.md): serving on two Sparks
- Models: [Flash-Next](docs/flashnext.md), [Nemotron Super](docs/nemotron.md), [Inkling 2 Mini](docs/inkling.md), [Qwen4-35B-A3B](docs/qwen4.md), [NemoChonk](docs/nemochonk.md), [Muse Glimmer](docs/muse.md)
- [Evaluation](docs/evaluation.md): measuring quality and speed
- [All documentation](docs/README.md) and [contributing](CONTRIBUTING.md)

## Citation

If you use Hibana for your research, please cite our [paper](https://arxiv.org/abs/2611.10469):

```bibtex
@article{emara2026hibana,
  title={Hibana: Fast Agentic Inference on Unified-Memory Devices},
  author={Emara, Yahya and Chang, Chi-Chih and Fei, Anthony and AbouElhamayed, Ahmed F. and Chen, Chong-Yan and
          Chiang, Hung-Yueh and Wu, Kai-Chiang and Abdelfattah, Mohamed S.},
  journal={arXiv preprint arXiv:2611.10469},
  year={2026}
}
```

## Acknowledgment

Hibana learned the design and reused code from the following projects:
[SGLang](https://github.com/sgl-project/sglang), [vLLM](https://github.com/vllm-project/vllm),
[FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
[Mamba](https://github.com/state-spaces/mamba), [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d),
[llama.cpp](https://github.com/ggml-org/llama.cpp), [b12x](https://pypi.org/project/b12x/) and
[DFlash](https://github.com/z-lab/dflash). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists what came from where.

## License

[Apache License 2.0](LICENSE).
