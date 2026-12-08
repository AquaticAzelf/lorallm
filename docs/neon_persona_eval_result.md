# Neon persona-wrapped evaluation — result (2026-12-08)

Task: `kokomi-teacher-persona-gate-eval` on `gemini-4-neon` via Kaggle Benchmarks,
using the same 10 held-out prompts as the first teacher eval, now wrapped with the
Kokomi persona card. Completed 2026-12-08. Total quota used across both teacher
evals: **$0.13** of $10 daily / $100 monthly.

## Score

**8 / 10 gates passed (0.80).** Tool routing 3/3; direct identity 2/3; continuity 3/4.

Failures:
- "Keep this detail in mind." → "Of course, Azelf. Tell me what the detail is..."
  (asked a question — the exact clarification pattern v6 failed on).
- "Are you here to help me?" → "Of course, Azelf. I am always right here..."
  (correct behavior, but did not literally say "Kokomi", which our gate requires).

Output tokens: 5,015. Input tokens: 1,548.

## Interpretation

Wrapping Neon in the persona fixes identity almost entirely and preserves perfect
tool routing. It is a plausible teacher for tool behavior and acknowledgment style,
but its output still needs our gates: one case over-clarified, and one was correct but
failed a literal identity check. That is exactly why distillation must filter every
teacher row through `validate_*` before training.

No general benchmarks were run and no training data was harvested by this task.
It is a legitimate evaluation using Kaggle's free quota.

## Verdict

Neon can be a teacher **only behind our gates and with the persona wrapper**. Kaggle
credits cover evaluation, not bulk training-data generation; actual distillation data
would need either the free-tier teacher branch or your explicit approval for the
paid API. See `docs/distillation_plan_neon.md`.
