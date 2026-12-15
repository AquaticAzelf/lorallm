# Pre-4B history — condensed summary (deleted docs recoverable from git history)

This file replaces the pre-4B doc set deleted on 2026-12-11 at the operator's
request (storage + relevance cleanup). Everything below is recoverable via
`git log` / the frozen tag `2b-line-freeze` (`17872e0`). It is history, not
instructions. Current state lives in `handoff_2026-12-10.md`.

## Persona era (v1–v7, 2B)

- Built a Kokomi-persona LoRA on Qwen 2B-class bases with a host harness
  (Pi) gating tool calls; iterated v1→v6. **v6 failed every persona gate.**
- The v7 persona run was **deleted from Kaggle on 2026-12-08** at the
  operator's request when the persona limit was lifted.
- Benchmark/verdict JSONs from this era (`benchmark_v*.json`,
  `benchmark_local_result.*`, `persona_probe.*`, verdict reports) were
  deleted in cleanup; conclusions above are their summary.

## Teacher evals + distillation research (Neon era)

- Paid-teacher (Neon) persona/teacher evals: teachers leaked identities and
  needed output filtering before any distillation use; evals only — no paid
  training data was ever generated (Kaggle Benchmarks credits are
  evaluation-only by operator rule).
- Managed/Vertex distillation **cannot train our student** (supported
  students are specific Qwen3/Gemma sizes; custom abliterated bases not
  expressible; paid). DIY response-based distillation is the only route.
- Evidence carried forward: SFT does not inject knowledge — distillation
  buys accuracy on verifiable tasks via reasoning patterns; reasoning-only
  distill pass@k converges to base at high k; self-distillation alone
  overfits (Kim et al. 2025). LR guidance conflicted (5e-5 control vs
  Unsloth 2e-4 start) → both arms exist in the 4B line (`v9_4b_masked_r16`
  control, `v9_4b_masked_lr2e4`).

## Pi harness era

- Host-memory orchestration + Pi harness designs (deleted) assumed a host
  process mediating memory/tools. **The harness was removed at the
  operator's request (2026-12-08)**; the model is served directly by
  llama.cpp with no harness. Tool behavior lives in the weights + grammar.

## v8 general 2B (Dec 2026-12-08/09)

- Direction change: general 2B, no persona, no role label, no harness.
  v8 trained; independent code review (condensed below; original deleted 2026-12-14)
  found: **C1 loss-masking** — v8 docs claimed assistant-only loss but the
  actual config was full-loss; staging staleness; held-out contamination.
  Fixes produced decontaminated `data/final_v8` (audit exit 0) and the
  masked-loss (`completion_only_loss`) design used by all v9+ arms.
- v9 masked 2B arms were prepared and **never launched** (`v9_masked_*`,
  `v9_r64`, `v9_lr2e4` — do not launch; byte-checked frozen artifacts).

## Freeze → 4B pivot

- 2B line frozen at tag `2b-line-freeze`. Operator lifted the 2B limit on
  2026-12-10 (~4B picked); pivot design + gates G0–G7 in
  `superpowers/specs/2026-12-09-v9-4b-pivot-design.md`; current state in
  `handoff_2026-12-10.md` and `v9_4b_build_status.md`.

## Deleted in 2026-12-11 cleanup (all in git history)

Old handoffs (12-06/07/08), v2–v8 build statuses, benchmark verdicts and
raw result JSONs, persona/teacher eval docs, distillation research/plan,
Pi/host-memory docs, run_order, data-source/review series, official_benchmark
outputs, pre-4B static-validation reports, and pre-4B superpowers
plans/specs except the three current design docs and the selfmod plan.
Kept: current handoff, this summary, 4B build status, code review, current
specs, 4B static reports (regenerable via `scripts/validate_notebook.py`).

## Condensed 2026-12-11 research/audit set (heavy compression 2026-12-14)

Originals deleted (git history): `neuron_self_modification_research`,
`verification_audit`, `final_brainstorm_monitoring`,
`whole_structure_research_and_video_summary`, `project_summary`,
`code_review_2026-12-09` (C1 loss-masking finding already above),
`folderplan_pilot_report` (pilot code lives in repo).

- **Neuron self-modification:** viral claim = Fan et al. Qwen3.5-27B
  self-edit (arXiv:2611.21885) + Takehi GPT-6→0.8B. Edits were
  decay-bias/projection/norm-scale, NOT neurons; gains = loop/
  truncation repair (thinking-off recovers 82–93%); Fan's Qwen3.5-4B
  broke itself (0%) and withdrew. Literal self-editing NO at 4B.
  Parked descendants: Triad Tournament breeding, N1 spectral grafting
  (#1 cheap screen vs general_ability), N2 LayerDial, N3 copy-move,
  de-SFT surgery, per-head decay ascent. Spike: `scripts/neuron_edit.py`
  (compile-checked only). All behind Tier decisions.
- **Verification audit (pre-Dec-12):** 9 PASS / 1 FAIL (stale doc lines,
  fixed). Grammar coupled-rule fix, frontier rerun/r64 readiness,
  Tier-5 pins all verified then.
- **Failure-mode brainstorm:** 16 ranked failure modes + monitoring
  checklist (quota math before launch, adapter-load guards, golden
  prompts). Standing rule: verify outputs before believing them.
- **Folder structure:** ~65% (unconfirmed) the 2026 folder-as-
  architecture movement (ICM arXiv:2603.16021). Trainable only as
  in-weights FolderPlan F1–F4 skill; CPU pilot PASS 400/400 verified
  (F1 scaffold 240 + F2 maintenance 160), training slot parked.
  Video section was mic garble ($0 spent, stripped).
- **Right-path assessment (2026-12-11):** direction sound; main risk =
  measurement debt (Tier-22 built ahead of Tier-5 measurement). Core
  path unchanged since; see handoff for current numbers.
- **Superseded specs/plans (deleted 2026-12-15, condensed):** improvement
  roadmap (sequential tiers G0–G7 — executed through Tier-8final),
  beat-Nanbeige campaign (distill/self-improve/DPO/GRPO tactics — only
  grammar/MTP deployment exps survived into current plan), selfmod
  verified-loop plan (selfgen pilot executed Dec‑10, 94 rows). Decisions
  that still bind live in handoff/build_status; originals in git history.
