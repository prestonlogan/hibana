# perf(mtp): guide flashnext drafts with sparse attention pages

Fork branch `perf/mtp-qsa-guided-draft-rebased`.

CPU-checked at `f49b33e` against upstream main `0c4417e09d23b04eeeb49e51d7bd64c12dae308f`. GB10 verification is pending on this base.

## What and why

Set `HIBANA_MTP_QSA_GUIDE=1` to opt into guided draft attention. Flash-Next returns the selected verify-time pages from the configured layer, then MTP combines them with a recent context window above 65,536 tokens. Verify pages stay with their accepted batch.

## Checks run

- `python -m compileall -q hibana` passed.
- `bash tools/check.sh cpu -rs` reported 1,344 passed and 19 skipped.
- `git diff --check upstream/main...HEAD` and `python tools/check_links.py` passed.
- The Cloud executor interrupted the first run. I matched its completed progress to the collected test IDs and ran the remaining cases at the same tip. The totals cover both portions.

## Measurements

Run the GB10 suite, paired quick quality and speed, and head-to-head for short-context coverage. The extra paired evaluation exercises the guide with a 128K RULER sample and measures decode speed at 100K tokens using frozen inputs. Review draft acceptance in the server logs. [Spark command and output format](https://github.com/prestonlogan/hibana/blob/tools/upstream-gb10/tools/port/UPSTREAM-GB10.md)

## AI assistance

Claude Code assisted with the original change. Codex assisted with the update and CPU verification. A human must review the change and complete GB10 verification before marking it ready.
