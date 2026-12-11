# FolderPlan CPU pilot — results (2026-12-11)

**Question:** can we build a "FolderPlan" data sector (teaching the model to
plan and maintain folder/file structures) with machine-checked rows, cheaply
enough to propose it as a parked training-tier candidate later?

**What was built:** `scripts/folderplan_pilot.py` — a deterministic CPU-only
generator (seed `20261211`, no GPU, no training). It makes two row kinds:

- **F1 Scaffold-from-spec (240 attempts):** the prompt is a short product
  spec listing the exact files, each function's signature and exact behavior,
  and which imports are allowed. The answer is a ```tree block with every
  path, then each file under a `### path` heading. Trees have 2–4 folders and
  3–7 small Python files (largest seen: 19 lines, well under the ~60-line
  design cap); imports only point downward between layers.
- **F2 Structure-maintenance edits (160 attempts):** the prompt shows a whole
  small project and one edit request (move a module to another folder, rename
  a module, or add a new module plus update one importer). The answer gives
  the new full tree plus only the new/changed files.

**How rows were checked (independently of the generator):** the generated
answer text is re-parsed from scratch. The verifier checks the path set
matches the ground truth exactly, every file compiles, all imports resolve
with no circular imports, and a generated spec-test file (plain asserts with
values computed in the generator) passes when actually executed in a fresh
temp folder (10 s timeout per row). For F2 it also applies the answer to a
temp copy of the original project and checks that nothing outside the edit
scope changed. Any failure rejects the row and counts the reason.

## Numbers

| Family | Attempts | Verified kept | Rejected |
|---|---|---|---|
| F1 scaffold-from-spec | 240 | 240 | 0 |
| F2 maintenance edits | 160 | 160 | 0 |
| **Total** | **400** | **400** | **0** |

- **Verified yield: 400/400 = 100%** (no generator fix rounds were needed;
  there were no rejections at all, so there is no "top rejection reason").
- **Ambiguous specs: 0** (every generated reference answer parsed cleanly;
  the checker could always decide pass/fail).
- **Contamination: 0 collisions** with `data/final_tier22/` (train/eval/
  general/probe first prompts, normalized), and 0 duplicate prompts inside
  the pilot itself. All 400 verified rows were written to
  `data/folderplan_pilot.jsonl`. A `parse_messages` sanity pass over all
  kept rows also passed.
- **Runtime:** 39.1 s to generate and verify all 400 rows on CPU
  (plus a few seconds to load reference prompts and write the file).

## Verdict against the pre-registered kill criteria

Kill if: verified yield < 70% after up to two fix rounds, **or** > 10% of
specs ambiguous, **or** any held-out overlap.

- Yield 100% (≥ 70%) — pass, on the first attempt, no fixes needed.
- Ambiguous 0% (≤ 10%) — pass.
- Held-out overlap: 0 rows collided, 0 rows dropped, kept set clean — pass.

**Pilot PASS: the sector is viable to propose as a parked tier candidate.**
No rows were merged into any tier dataset, and no validator config was
changed (standalone pilot output only). The training slot stays parked
behind the Tier-5 decision, as already planned; its own kill rule
(structure-slice gain < +10 pts vs control-1750, or custom eval drop > 2 pts)
still applies then.

Honest caveat: 100% yield says the *generator + verifier loop* is sound —
the reference answers are correct by construction and the checker proves it
by execution. It does not by itself prove the model will learn the skill;
that is what the parked training slot is for. One design note for that
later step: F1 prompts spell out exact signatures and allowed imports, which
is what makes the task unambiguous and checkable; a model trained on these
rows still has to learn the tree format, layering, and import discipline,
which is the skill being targeted.

## Files

- `scripts/folderplan_pilot.py` — generator + independent verifier
  (`--seed`/`--out` CLI, defaults `20261211` / `data/folderplan_pilot.jsonl`).
- `tests/test_folderplan_pilot.py` — 5 tests (family counts, determinism,
  sample F1 passes the verifier, corrupted F1 answers fail it, sample F2
  passes and out-of-scope answers fail). Result: **5 passed**.
- `data/folderplan_pilot.jsonl` — 400 kept rows (240 F1 + 160 F2).
- This report.
