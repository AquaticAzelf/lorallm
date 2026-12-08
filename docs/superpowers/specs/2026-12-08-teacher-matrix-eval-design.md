# Teacher matrix evaluation design — 2026-12-08

## Intent

Use Kaggle Benchmarks' free evaluation quota to compare candidate teacher models and
prompt styles on Kokomi's held-out gates, as input to a future distillation decision.
No training data is generated or harvested by this task.

## Design

- Task: `kokomi-teacher-matrix-eval` (`harness/benchmarks/kokomi_teacher_matrix_eval.py`).
- 18 held-out prompts: 6 continuity, 6 direct identity, 6 tool routing.
- Two prompt styles: persona only; persona + two few-shot examples.
- Models: gemini-4-neon, gemini-4-hydrogen, gemini-4-argon, gemini-3.8-flash,
  gemini-3.5-flash-lite.
- Gates: plain text, no questions, no "Tell me", no vendor identity, no fake turns;
  tool prompts require a valid JSON envelope with the expected tool name.
- Record per-model/per-style scores and token usage/cost.

## Constraints

Evaluation only. No general benchmarks. No paid services. Kaggle credits pay for
Benchmarks evaluations, not training-data generation.

## Result

`docs/neon_teacher_matrix_result.md`. Total quota used across all teacher evals:
$0.67 of $10 daily / $100 monthly.
