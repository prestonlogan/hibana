# NemoChonk (`hibana/v1/models/nemochonk`)

- **Topology:** one DGX Spark (GB10, SM 12.1).
- **Selection:** opt-in, `HIBANA_ENGINE=v1 hibana serve nemochonk`. Without it the shared engine serves the model.
- **Boundaries:** no relative imports, no `hibana.model.*`, `hibana.proposers.*` or other v1 model. `draft/` owns the
  drafter; `settings.py`, `profiles.py`, `chat.py` and `target/config.py` import no torch.
- **Serving profile:** only `matched`. Drafts are accepted by the target's own law, never relaxed. The writing steps read
  smaller copies of some weights ([PORTS.md](PORTS.md)), so the output is close to the published weights' and not equal
  to it bit for bit. A change to a copy or a kernel is measured against the reference build's own run-to-run KL, for
  prompts and for writing apart.
- **Checks:** `pytest tests/unit/test_nemochonk_v1.py` covers boundaries, settings, the layer plan, copied drafts and the
  captured depths on CPU.
