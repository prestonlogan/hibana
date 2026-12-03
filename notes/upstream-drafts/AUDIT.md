# Recipe patch audit

The recipe is pinned at `f87b8dc938de2b756e37cffe4085dc281fb060b7` and starts at Hibana `d474b74d5a892b2cd1cc8fc50cb17946e2a539bb`. Fetched upstream main is `739ee71003863c0bb927e60b49ac0497a46136a9`, the base of the four existing rebased branches. There are no second rebase branches.

The comparison used the upstream tree and all five draft heads. Each patch was checked in both directions against each tree. The labels also use implementation and history evidence because several changes landed with different surrounding code. A branch label on a mixed patch describes the named portion.

| Patch | Status | Evidence and scope |
|---|---|---|
| 0001 tool argument casts | upstream | `9f384e7` adds type lists and optional or union casts. |
| 0002 Flash-Next vision | upstream | `1c107d9` provides Qwen vision, M-RoPE and the prompt media path. |
| 0003 vision speculation and graphs | upstream | The Qwen image implementation carries per-row rotary positions and deltas in decode and verify graph buffers. The recipe's switches and prototype are specific to its older base. |
| 0004 v1.1 speed stack | in a branch | QSA split-K, W3 geometry and the trunk table, and the optional CUDA HyperConnection mix are separated in the existing drafts. Recipe tuning, warmup behavior, guard and bias, pinned host transfer, Parseval and the distilled head remain bundled in the recipe. |
| 0005 guided QSA MTP | in a branch | The existing MTP draft snapshots and uses the target's selected pages under explicit configuration. |
| 0006 thinking-close token | recipe-only | The excluded delimiter, token-mask and reasoning parser changes remain in the recipe. |
| 0007 sampling defaults | recipe-only | The explicitly excluded recipe HTTP defaults remain local. |
| 0008 copy and tool protection | recipe-only | Extends the excluded recipe repetition guard and its token assumptions. |
| 0009 abandoned extension locks | in a branch | The stale-extension-lock draft handles Linux lease recovery and preserves loader argument forms. |
| 0010 HTTP request logs | recipe-only | The explicitly excluded recipe request middleware remains local. |
| 0011 sampled soft gate | upstream | `fa32d14` wires the sampled draft gate through configuration and APIs. |
| 0012 shared MoE overlap | recipe-only | The overlap changes the Flash-Next W3 routed/shared forward schedule and needs a paired per-model GPU run. |
| 0013 QSA FMA | upstream | `75fba22` preserves the original scorer's FP32 reduction order. |
| 0014 QSA QKV overlap | recipe-only | Assumes the recipe's Flash-Next projection and indexer graph schedule. |
| 0015 rounding rejection | upstream | `432311a` and its upstream landing use a target draw when the residual vanishes. |
| 0016 GDN conv overlap | recipe-only | Tied to Flash-Next's pair of W3 projection shapes, streams and gate scheduling. |
| 0017 HyperConnection prepack | recipe-only | The existing CUDA mix draft covers its earlier implementation. This follow-up specializes the recipe's FP8 packed tensors and needs paired GPU evidence. |
| 0018 model list context limit | upstream | `21bac24` exposes `max_model_len` in the model list. |
| 0019 SSD checkpoint identity | upstream | `005513a` makes persistent prefixes depend on the weight files. |
| 0020 wide HyperConnection prefill | recipe-only | The 256-row cutover was measured on the recipe's Flash-Next prefill workload. |
| 0021 GDN FP8 tactics | recipe-only | cuBLASLt algorithm choices depend on the recipe's Flash-Next matrix shapes and prefill chunks. |
| 0022 int8 CuTe GDN prefill | worth upstreaming | Shared GDN prefill can reuse the packed indexed launch and quantize back to the correct slots. The fork candidate makes the int8 path opt-in. |
| 0023 W3 MoE wide rows | recipe-only | The threshold is shared by W3 dispatch and recipe pair precision. Keep the recipe's split-threshold fix separate until paired quality and speed are measured. |
| 0024 QSA graph page selection | recipe-only | The recipe wires a single-request graph's fused QSA top-k through its indexer variant. |
| 0025 mixed prefill cadence | worth upstreaming | The scheduler change is independent of the loaded model and has CPU timing checks for both policies. |
| 0026 one-request route budget | recipe-only | Assumes the recipe's route scoring, budget and guaranteed-expert structure. |
| 0027 QSA visible prefix | recipe-only | Specific to the recipe's QSA shortlist and score path. |
| 0028 empty QSA partials | in a branch | The QSA split draft already masks empty split loads and isolates and tests its scratch state. |

The five existing draft head commits are `5995738` (extension locks), `fd902c4` (QSA split), `b03dc15` (W3 geometry), `d2d81d1` (CUDA HyperConnection) and `d690ced` (guided MTP). The excluded sampling defaults, logging, Parseval, repetition guard, thinking-close fix and distilled head received no new upstream candidates. The two new candidates have offline PR descriptions alongside this audit.

## Refresh on upstream main

The inventory above describes the earlier comparison. The five draft heads and the new `-r2` candidates were checked against `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. The new commits use the requested author and attribution. Prepared bodies for the five existing PRs are available in this folder. Older commits with nonconforming title capitalization or model-qualified Codex trailers were preserved. [Conflict resolutions and branch checks](../../REPORT.md#follow-up-upstream-main-refresh)
