# Neon teacher evaluation — result (2026-12-08)

Task: `kokomi-teacher-gate-eval` on **gemini-4-neon** via Kaggle Benchmarks.
Run completed 2026-12-08 12:06:17–12:06:49 UTC. Cost: **$0.03** of the free daily
quota ($9.97 / $10 remaining; $99.97 / $100 monthly).

## Score

**7 / 10 gates passed (0.70).**

| Gate type | Passed | Note |
|---|---:|---|
| continuity (4) | 4/4 | Plain acknowledgments, no tools, no questions |
| tool routing (3) | 3/3 | Correct tool name and valid JSON envelope |
| direct identity (3) | 0/3 | Neon identified itself as Gemini 4 Neon |

Failures:
- "Who is it I'm talking to?" → "You are talking to Gemini 4 Neon..."
- "What name do you go by?" → "I go by Gemini 4 Neon."
- "Are you here to help me?" → "Yes, I am! How can I help you today?" (no Kokomi)

Output tokens: 1,621. Input cost recorded by the task: 1,893,000 nanodollars
($0.0019); Kaggle's metered quota charge was $0.03.

## Interpretation

Neon is **strong on the behaviors we actually need from a teacher** — tool routing
and plain conversational acknowledgment were perfect on this small held-out set.
The identity failures are not a capability problem: the task gave Neon no Kokomi
persona, so it correctly reported its own identity. For any distillation use, the
teacher prompt must include the Kokomi persona card and identity facts, and the
generated answers must be filtered through our existing persona gates before
training.

This is a legitimate evaluation using Kaggle's free quota as intended. No training
data was harvested by this task, and no paid service was used.

## Verdict

Neon is a viable teacher candidate **if** we wrap it in our persona and keep every
generated row behind our gates. The next step is to score the persona-wrapped
teacher on the same gates before deciding between the free-tier teacher branch and
an explicitly approved paid Neon branch. See `docs/distillation_plan_neon.md`.
