# v7 Conversational Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native execution chosen by the operator).

**Goal:** Fix v6's clarification loop and tool regression while preserving v5's proven tool quality.

**Architecture:** Keep v5's entire tool slice and all shared chunks; rebuild only the identity chunk with v3-verbatim direct/continuity rows plus 600 pure-acknowledgment conversational rows. Validate with new gates that forbid question marks, fake turns, and tool JSON in conversational answers.

**Tech Stack:** Python, jsonl, pytest, existing render/config/notebook patterns.

**Spec:** `docs/superpowers/specs/2026-12-08-v7-conversational-fix-design.md`

## Global Constraints

- Persona and 2B base are the only real operator limits. No paid services without approval.
- Local build only — no Kaggle upload/kernel push in this plan.
- Never train on eval or probe. No lore, no refusal/compliance rows.
- Before GPU-intensive local work, tell the operator.

## Review Focus

- Clarification loop — conversational answers must contain no `?` and no "Tell me"; pinned by `test_v7_conversational_pure_acknowledgments`.
- Fake turns — no embedded `user`/`assistant`; pinned by `test_v7_no_fake_turns`.
- Tool regression — tool slice byte-identical to v5; pinned by `test_v7_tools_match_v5`.
- v3 restoration — direct/continuity verbatim; pinned by `test_v7_direct_continuity_verbatim`.
- Config/notebook drift — 12,800 rows / 1,600 steps and matching paths; pinned by `test_v7_kaggle_steps_and_paths`.

---

### Task 1: Config

- Create `configs/dataset_v7.json`, `scripts/dataset_v7_config.py`, `tests/test_dataset_v7.py`.
- Counts: general 3000, identity 2100, tools 4000, reasoning 1200, capability 1000, instruction 800, truthful 700, train 12800, eval 140. `identity_slices` same as v6; `tool_slices` same as v5. `train_seed` 20261209.
- Tests: config counts, slice sums, forbidden sections.
- Run RED (`ModuleNotFoundError`), implement, GREEN, commit `feat(v7): pin dataset config`.

### Task 2: Generators

- Create `scripts/generate_conversational_v7.py`, `scripts/generate_identity_v7.py`, `scripts/generate_tools_v7.py`.
- Conversational: 600 rows, pure acknowledgments only — answer bank with no `?`, no "Tell me", no tool JSON, no fake turns; prompt bank = near-miss memory/phrasing prompts; deterministic shuffle; fail closed.
- Identity: copy v6, swap conversational import to v7; v3 direct/continuity verbatim; correction/affirmation from v5.
- Tools: copy v5 generator with v7 config and `persona_v7/tools.jsonl` output; no canonical cut.
- Tests: conversational purity, identity verbatim, tools match v5.
- Run RED, implement, GREEN, commit `feat(v7): generators with pure acknowledgments`.

### Task 3: Assembly and gates

- Create `scripts/assemble_v6`-style `scripts/assemble_v7.py` (general/slices from v5, identity/tools from v7; eval from v5; probe regenerated).
- Create `scripts/validate_v7.py`: v5 gates plus `conversational_count` 600, `no_question_marks`, `no_fake_turns`, `no_tool_json_in_conversational`; direct/continuity verbatim.
- Tests: assembled counts, gates green.
- Run RED, implement, generate data, GREEN, commit `feat(v7): assembly and gates`.

### Task 4: Kaggle artifacts and harness

- Create `configs/kaggle_full_v7.json` (1600 steps), `scripts/kaggle_run_v7.py`, `configs/smoke_local_v7.json`, `scripts/build_full_notebook_v7.py`, `notebooks/kaggle_full_v7.ipynb`.
- Modify `scripts/validate_notebook.py` and `scripts/check_input_layout.py` for v7 profile; `harness/benchmark/eval_v2.py` for `--only v7`.
- Tests: steps/paths, notebook byte identity, harness accepts v7.
- Run static validation green, commit `feat(v7): Kaggle config notebook and harness`.

### Task 5: Final verification

- Run `python scripts/validate_v7.py`, `python -m pytest tests -q`, `python scripts/validate_notebook.py --profile v7`.
- Static report green. No smoke (GPU) and no Kaggle action without explicit go.
- Update `docs/v7_build_status.md`, commit, report.
