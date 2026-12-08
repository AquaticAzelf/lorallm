# Distillation plan — teacher options without paid services unless approved

## Facts (verified 2026-12-08)

- **Gemini 4 Neon** (`gemini-4-neon`) is a top-tier model but **paid-tier only**:
  $3/M input, $15/M output (including thinking). Batch/Flex halve it to $1.50/$7.50.
  No free API tier. Google AI Pro/Ultra gives access in the AI Studio *UI*, not free
  programmatic API traffic.
- **Kaggle's $10/day / $100/month AI credits** are for **Kaggle Benchmarks
  evaluations only**. They are not a general API key and cannot pay for training
  runs or bulk training-data generation. A community "Kaggle Model Proxy" exists but
  is not an official path; I would not rely on it.
- Free-tier Gemini models on the Gemini API include **Gemini 4 Hydrogen** and
  **Gemini 3.5 Flash-Lite**. They are much weaker than Neon but still far stronger
  than a 2B student on our narrow tasks.
- Managed Vertex distillation does not support our exact student
  (`huihui-ai/Huihui-Qwen3.5-2B-abliterated`), so this must be DIY response-based
  distillation: teacher generates answers → we verify → we LoRA-train the 2B.

## Honest position

I will not call a paid teacher without explicit approval, because "no paid services"
is your one hard rule. Kaggle credits cannot substitute for it. So the plan has two
branches:

### Branch A — free teacher (no approval needed)

1. Use Gemini 4 Hydrogen or 3.5 Flash-Lite free tier via Google AI Studio.
2. Generate data only where a teacher helps: tool decision traces, error recovery,
   clarification hard negatives, and persona correction rebuttals.
3. Verify every generated record mechanically and against held-out gates; discard
   disagreements. Treat the teacher's output as data, not truth.
4. Merge verified rows into the next dataset version (v8) and benchmark normally.

### Branch B — Neon teacher (requires explicit paid approval)

1. Use the Gemini Batch API at 50% cost for offline generation; cache repeated
   prefixes (95% implicit discount) to control spend.
2. Set a hard token/cost budget *before* the job, with a per-task cost estimate.
3. Same verification and held-out filtering; no teacher output enters training
   without passing gates.
4. Student ceiling is the teacher; a teacher that is wrong on our task teaches the
   wrong behavior, so score the teacher on our held-out set first.

## What distillation can and cannot do

It can transfer behavior on narrow tasks (tool routing, recovery, style, correction)
from a much stronger model. It cannot give a 2B model the teacher's knowledge or
general reasoning. SFT does not inject knowledge; it makes existing ability more
reliable. So distillation is a *data-quality* tool for our gates, not a shortcut to
a frontier model.

## Current status (2026-12-08)

Teacher evaluations are DONE using Kaggle's free Benchmarks quota (evaluation only):
unwrapped Neon 7/10, persona-wrapped Neon 8/10, five-model matrix recorded. Total
quota used .67 of  daily. See docs/neon_teacher_eval_result.md,
docs/neon_persona_eval_result.md, docs/neon_teacher_matrix_result.md. No training
data was harvested, and no paid service was used.

Full research: docs/distillation_research.md. v7 is built locally but NOT submitted
or benchmarked, so there is no v7 adapter to distill into yet.

## Next action

After v7 is submitted and benchmarked, decide whether remaining gaps are behavioral
(distillation may help) or capacity-bound (it will not). Then choose the free-tier
teacher branch or request explicit paid Neon approval.
