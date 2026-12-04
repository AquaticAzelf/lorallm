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
| 2 | `scripts/fetch_general_v2.py`, `docs/data_sources_v2.md`, raw pool | complete, tests green |
| 3 | `scripts/curate_general_v2.py`, 7,800 general rows | complete |
| 4 | `scripts/generate_identity_v2.py`, 1,300 identity rows | complete |
| 5 | `scripts/generate_tools_v2.py`, 2,400 tool rows | complete |
| 6 | `scripts/build_eval_v2.py`, 140 eval cases | complete |
| 7 | `scripts/assemble_v2.py`, `scripts/validate_v2.py`, 11,500 train rows | complete, 12/12 gates |

Dataset review for approval: `docs/data_v2_review.md`.

Baseline before Task 1: `pytest tests/test_dataset.py -q` → **86 passed**.
After Task 7: `pytest tests -q` → **101 passed**.

## In progress (Tasks 8–11)

| Task | State |
|---|---|
| 8 | `harness/benchmark/eval_v2.py` implemented; base baseline running on GPU |
| 9 | complete: config, v2 notebook, static validation, input layout, and 200-step local smoke all green (loss 1.55 → 1.15) |
| 10 | complete: docs synced |
| 11 | user approved; v1 kernel ERRORed (`wrong dataset` pin); fixed + regression test added, 105 tests pass; version 2 awaiting resubmit approval — see `docs/v2_run_status.md` |

## Preflight status

- Kaggle account cleaned: 3 kernels and 3 datasets removed; lists empty.
- Static validation: `notebooks/kaggle_full_v2.ipynb` sha256 `e44271d90ed8`, ok.
- Local smoke: all six checks true (`template_parses`, `eos_present`, `loss_finite`, `loss_decreasing`, `no_oom`, `adapter_saved`).
- Test suite: **104 passed**.
- No Kaggle submission yet.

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
