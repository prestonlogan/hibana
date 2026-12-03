# Findings

| Date | Question | Setup | Outcome | Evidence | Retest when | Tags |
|---|---|---|---|---|---|---|
| 2026-12-03 | Can the four Hibana speed patches be carried forward, and can the recipe engine plan pools on a discrete SM120 GPU? | Rebase and CPU suites, exact 28-patch recipe base, fake device and host memory inputs, locked Linux x86_64 package checks | Four CPU-checked upstream drafts. The fork port preserves four recorded GB10 pool and admission results. The test kit passed export and dry runs. The RC triage found one setting-contract violation and 49 stale tests. GPU validation is pending. | [Hibana status](research/flash-next/hibana-flashnext-upstream/STATUS.md) | User resumes GPU validation for matching outputs and speed on GB10, plus startup, pool fit and fallback parity on RTX PRO 6000 | hibana, flash-next, sm120, rtx pro 6000, cpu, memory planning |
