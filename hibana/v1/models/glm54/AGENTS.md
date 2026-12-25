# GLM-5.4 (`hibana/v1/models/glm54`)

- **Topology:** Four DGX Sparks (GB10 SM121) in TP4 over a direct-cabled 2x200G RoCE v1 ring (`0-1-2-3-0`).
- **Boundaries:** Never use relative imports inside `hibana/v1/`. Never import another model engine or `hibana.proposers.*`; `draft/` owns DFlash2 completely.
- **Serving profile.** GLM-5.4 supports only `exact`. Adaptive DFlash2 verification preserves exact acceptance.
  Paired MLA, `grouped5` MoE, the `simt` router and `qkv_norm` overlap use `GLM54_PREFILL_FABRIC=both`,
  `GLM54_RDMA=fast` and `GLM54_PREFILL_BF16=2`. BF16 reduction can round differently from ordered accumulation.
- **Checks:** `pytest tests/unit/test_glm54_v1.py` validates v1 import boundaries, profiles, settings, adaptive width parsing, and prefill spans on CPU without GPUs.
