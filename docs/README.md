# Docs index — read in this order

## Current (authoritative)

1. `handoff_2026-12-10.md` — single current-state handoff. Start here after any compaction/new session.
2. `../AI_Companion_Project_Brief.md` — purpose, real limits, current approach.
3. `v9_4b_build_status.md` — live run log, gate results, kernel/dataset slugs.
4. `superpowers/specs/2026-12-09-v9-4b-pivot-design.md` — 4B pivot, gates G0–G7.
5. `superpowers/specs/2026-12-10-beat-nanbeige-campaign.md` — tactic tiers after G4.
6. `superpowers/specs/2026-12-09-improvement-roadmap-design.md` — long-term improvement order.
7. `code_review_2026-12-09.md` — independent review findings (loss-masking C1 etc.).
8. `artificial_analysis_relevance.md` — what AA actually measures (v5.0.2) vs our training; gap priorities.
9. `project_summary_2026-12-11.md` — plain all-in summary (before/after compaction, subagent findings, right-path assessment).
10. `colab_runbook.md` — Kaggle (primary) + Colab (secondary) platforms: MCP bridge setup/verification, limits, rules, troubleshooting.
11. `neuron_self_modification_research_2026-12-11.md` — subagent neuron spike (rounds 1–3; Triad Tournament parked behind Tier-5).
12. `whole_structure_research_and_video_summary_2026-12-11.md` — folder-structure research + FolderPlan design (video section removed; see correction note inside).
13. `verification_audit_2026-12-11.md` + `final_brainstorm_monitoring_2026-12-11.md` — pre-launch verification (9 PASS/1 FAIL fixed) + monitoring checklist.

## Historical

`history_summary.md` — condensed pre-4B history (persona era, teacher/
distillation research, Pi harness, v8, freeze). Most of the pre-4B doc
set (old handoffs/statuses/verdicts, teacher evals, pi-harness and
distillation docs, pre-4B specs/plans) was **deleted 2026-12-11** at the
operator's request and is recoverable from git history / tag
`2b-line-freeze`. Load-bearing exceptions restored the same day after
test failures proved frozen tests read them: `run_order.md`,
`kaggle_preflight.md`, `data_sources.md`, and the generated
static-validation reports (regenerable via `scripts/validate_notebook.py`;
kept 4B reports included). Configs/notebooks/code paths (the actual
frozen artifacts) are untouched; full suite green after cleanup.
