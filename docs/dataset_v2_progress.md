# Dataset v2 progress — 2026-12-04

**Status: paused at a clean boundary after Task 2. No training, no Kaggle submission.**

Worktree: `C:\Users\Azelf\.local\share\opencode\worktree\852432\dataset-v2`
Branch: `dataset-v2` (created from master at `fb88f12`)

Plan: `docs/superpowers/plans/2026-12-04-dataset-upgrade.md`
Spec: `docs/superpowers/specs/2026-12-04-dataset-upgrade-design.md`
Ledger: `.superpowers/sdd/2026-12-04-dataset-upgrade/progress.md` (git-ignored scratch)

## Done

| Task | Deliverable | State |
|---|---|---|
| 1 | `configs/dataset_v2.json`, `scripts/dataset_v2_config.py` | complete, tests green |
| 2 | `scripts/fetch_general_v2.py`, `docs/data_sources_v2.md`, `data/general_v2/raw/all.jsonl` | complete, tests green |

Baseline before Task 1: `pytest tests/test_dataset.py -q` → **86 passed**.

Task 2 seed pass: 10,882 rows → 10,705 after dedup and licence filter.
Includes a `--skip-new` flag; running without it attempts the newer sources
(SmolTalk2 `no_think`, Tulu3 persona IF, CoCoNat, everyday/OASST2, Aya).
The first pass used the flag so the checkpoint is reproducible; re-running
without it is safe and updates the same file.

## Next (Task 3 onward, when resumed)

1. Task 3: `scripts/curate_general_v2.py` — select exactly 7,800 rows across
   the nine buckets, dedup and decontaminate against the 100 existing eval
   prompts. Run without `--skip-new` first so the newer sources are available.
2. Tasks 4–5: identity (1,300) and tools (2,400) chunks.
3. Task 6: 140-case held-out eval.
4. Task 7: assemble and validate 11,500 train rows.
5. Task 8: v2 benchmark harness + base baseline.
6. Task 9: regenerate Kaggle config/notebook, run all gates, no submission.
7. Task 10: update the brief, run order, Kaggle log and benchmark docs.
8. Task 11: show the user the final data sections and sample rows; wait for approval.

## Standing constraints

- No refusal rows and no compliance rows at all.
- No Kaggle submission without explicit user approval.
- Identity facts only in assistant turns; no persona in a system message.
- Every row ends with exactly one `<|im_end|>` and EOS.

## Runtime grounding decision

No full RAG will be built. Static knowledge comes from the weights; fresh facts
come from the existing search/fetch/notes/memory tools. A tiny local index is a
fallback only if measured failures demand it. This keeps the host simple and
avoids a vector store, embedding service and poisoning surface.

## Future upgrade (after v2 is measured)

The v3 capability design is written and awaiting approval:
`docs/superpowers/specs/2026-12-04-v3-capability-upgrade-design.md`.
It adds a 14,000-row rebalanced mix with a short-reasoning/verified-QA slice
and keeps the no-refusal rule. Runtime RAG/memory is the second half of the
"effective intelligence" plan.

## Open follow-ups captured separately

- Fix `memory_recall`/`memory_remember` gate mismatch before tool benchmarking
  (see `docs/research_2026-12-04_next_upgrades.md`).
- One research agent (compact reasoning data) failed on provider usage and
  should be re-run when capacity is available.
