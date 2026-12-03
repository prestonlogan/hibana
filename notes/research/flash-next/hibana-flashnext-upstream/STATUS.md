# Hibana upstream drafts and RTX PRO 6000 port

Can the four Flash-Next engine patches be carried forward as upstream drafts, and can the recipe's engine run on a discrete RTX PRO 6000?

State as of 2026-12-03 is paused at GPU validation.

Four upstream drafts cleared CPU checks. The RTX PRO 6000 fork draft now has scoped fallback controls, matching CPU-recorded GB10 plans and a separate GPU test-kit draft. The RC triage found one production setting-contract violation and 49 stale tests. GPU startup, output parity and decode speed remain open. [Delivery report](https://github.com/prestonlogan/hibana/blob/rebase-report/REPORT.md)

- [Experiment log](EXPERIMENTS.md)
- [Sources](SOURCES.md)
- [Upstream and fork revisions](../../../reference/upstream/hibana.md)
- [Related Flash-Next recipe optimization](https://github.com/prestonlogan/dgx-spark-notebook/tree/HEAD/research/flash-next/hibana-flashnext-fast)

The previous Spark work paused on 2026-11-30 during the first split-K timed trial. Main Fast completed at 108.44 decode tokens/s and Main Fast with FP8 KV completed at 114.99 decode tokens/s. These are earlier baseline results (reconstructed from the Codex chat). The result paths and restart commands are on the Spark at `/home/plogan/experiments/hibana-upstream-20261130/RESUME.md`. [Prior Codex chat](codex://threads/01a22d15-a3c5-7d51-87d3-88506a2d07ce)
