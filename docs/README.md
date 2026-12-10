# Docs index — read in this order

## Current (authoritative)

1. `handoff_2026-12-10.md` — single current-state handoff. Start here after any compaction/new session.
2. `../AI_Companion_Project_Brief.md` — purpose, real limits, current approach.
3. `v9_4b_build_status.md` — live run log, gate results, kernel/dataset slugs.
4. `superpowers/specs/2026-12-09-v9-4b-pivot-design.md` — 4B pivot, gates G0–G7.
5. `superpowers/specs/2026-12-10-beat-nanbeige-campaign.md` — tactic tiers after G4.
6. `superpowers/specs/2026-12-09-improvement-roadmap-design.md` — long-term improvement order.
7. `code_review_2026-12-09.md` — independent review findings (loss-masking C1 etc.).

## Historical (do not treat as instructions)

Everything else under `docs/`: v1–v8 build statuses and benchmark verdicts/reports,
persona-era teacher evals, distillation research (`distillation_research.md`,
`distillation_plan_neon.md`), host-memory/pi-harness docs, older handoffs
(`handoff_2026-12-06/07/08.md` — superseded by the 2026-12-10 handoff), and
generated static-validation reports (`kaggle_full_*_static_report.json`, produced
by `scripts/validate_notebook.py`). The 2B line is frozen at tag `2b-line-freeze`.

Files are deliberately *not* moved/deleted yet: tests and builders byte-check
frozen artifacts by path. Archiving into subfolders is a separate, test-updating
change — do it after the next training gate, not during a compaction prep.
