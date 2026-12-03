# v1.5 patch stack draft

- Make recipe settings available through EngineConfig and repair CPU-only test setup.
- Let the visible repetition guard preserve matching shared-prefix copies. Guard stops keep the existing `stop` reason by default. Set `HIBANA_REPORT_REPETITION_STOP=1` to distinguish them.
- Require at least 512 tokens for the long low-novelty thinking detector by default. A matching restatement is exempt from that detector.
- Honor explicit thinking budgets separately from total output length in Chat Completions and Messages.
- Give Flash-Next MoE pair rounding its own threshold. The default remains 256 rows. The W3 kernel's dispatch threshold is independent.
