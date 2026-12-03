# Hibana

The Codex Cloud checkout is `/workspace/prestonlogan/hibana`. Its `origin` is [prestonlogan/hibana](https://github.com/prestonlogan/hibana) and its `upstream` is [sharar-project/hibana](https://github.com/sharar-project/hibana).

- Upstream `main` used for the four performance patches is `739ee71003863c0bb927e60b49ac0497a46136a9`. The four original patch tips and their draft PRs are in the [rebase report](https://github.com/prestonlogan/hibana/blob/rebase-report/REPORT.md#part-a-upstream-drafts).
- Recipe v1.5.0 RC pins Hibana at `d474b74d5a892b2cd1cc8fc50cb17946e2a539bb`. The 28 recipe patches are in single commit `e6ad1ff82fe17658de6547ce3e36e79be3e10c59` on `base/recipe-v1.5-rc`. [Fork recipe base](https://github.com/prestonlogan/hibana/tree/base/recipe-v1.5-rc)
- The fork carries the model-independent hardware, memory-planning, kernel-dispatch and x86_64 lock changes. [Port branch](https://github.com/prestonlogan/hibana/tree/port/sm120-discrete)

See the [project status](../../research/flash-next/hibana-flashnext-upstream/STATUS.md) for validation and the earlier Spark run.
