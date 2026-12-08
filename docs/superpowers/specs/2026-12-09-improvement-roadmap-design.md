# Improvement roadmap for the 2B model — design (2026-12-09)

## Purpose

The project purpose is: **build the best general-purpose 2B model.** This roadmap
orders the ways to keep improving it, cheapest and most measurable first, each stage
gated against the previous one.

## Current state

- v8 is training on Kaggle: 13,100 train rows, 320-row behavior eval, 200-row
  general set, 120-row probe. It is the baseline for every later stage.
- Base: `huihui-ai/Huihui-Qwen3.5-2B-abliterated`, bf16 LoRA r16/alpha32 on a T4.
- No paid services. No host harness. Local card: RTX 3050 6 GB.

## Principles

- One change per stage. Never two levers in one run; we would not know which worked.
- Every stage is gated on the same held-out sets as v8. A stage that does not beat
  the previous checkpoint is discarded, even if it "feels" better.
- Keep every checkpoint. Selection is behavioral, not by loss.
- Stop when the marginal gain is smaller than the cost of the next stage.
- General ability is the target; behavior gates are guardrails that must not drop.

## Stages, in order

### Stage 0 — v8 baseline

- Benchmark v8 once it completes: behavior 320, general 200, probe 120.
- Record per-gate and per-area scores in `docs/v8_benchmark_verdict.md`.
- No merge or GGUF until this exists.

### Stage 1 — Data curation pass (cheapest lever)

- Hypothesis: most remaining failures are data problems, not capacity.
- Work: read the v8 failures, classify them (bad target, missing hard negative,
  ambiguous prompt, duplicate, contaminated), fix or add rows, deduplicate, hold out
  by phrasing.
- Gate: the same benchmark improves, behavior gates do not drop.
- Cost: no GPU beyond the benchmark.

### Stage 2 — Self-improvement loop (rejection sampling)

- Hypothesis: the model can learn from its own verified-correct outputs.
- Method: generate k answers per prompt; keep only ones a deterministic verifier
  confirms; retrain; repeat at most 3 rounds. Only on tasks with checkable answers
  (math, code, strict formats).
- Safeguards: one unique example per prompt per round, fresh held-out prompts,
  diversity check (no collapse to one template), no training on the eval sets.
- Gate: general set up by a real margin; behavior gates flat or better.
- Evidence: published 2B result, GSM8K 41.9% → 57.6% over four rounds with
  correctness pruning as the only selector.
- Cost: several T4 runs.

### Stage 3 — Continued pretraining with replay

- Hypothesis: general ability is limited by how little general text the weights
  have seen in our training; CPT is the biggest lever for breadth.
- Method: continued pretraining on a large, clean general corpus, with about 5%
  replay of original pretraining-style data to limit forgetting, then redo SFT on
  the v8 mix.
- Gate: general set up; v8 behavior gates not worse than Stage 0; perplexity on a
  held-out general text does not worsen.
- Cost: the largest stage; multiple T4 runs. Plan the token budget before running.

### Stage 4 — Preference tuning (DPO or KTO)

- Hypothesis: after SFT, pairwise preferences sharpen judgment beyond imitation.
- Pairs: verifier-labeled (chosen correct, rejected wrong) or model-generated
  negatives; keep the NLL term if regularization is needed.
- Gate: general set improves; behavior gates flat; no verbosity inflation.
- Cost: one T4 run.

### Stage 5 — RL with verifiable rewards (only if stages 1–4 plateau)

- Hypothesis: reward-driven search beats imitation on verifiable tasks.
- Method: GRPO-style on math/code with a strict verifier. Start only if the
  baseline already solves some prompts; zero the KL term on uninformative prompts.
- Gate: general set improves on the verifiable areas; behavior gates flat.
- Cost: high; needs careful reward design.

### Stage 6 — Teacher distillation (last)

- Hypothesis: only remaining behavior gaps that our own data cannot express.
- Only with a free-tier teacher, or explicit paid approval. Generated rows must pass
  the mechanical gates and the learnability filter.
- Gate: behavior gates improve; general set flat.
- Cost: days of generation on free tiers; see `docs/distillation_research.md`.

## Ordering rationale

Data fixes are cheap and usually most of the gap. Self-improvement is free at
inference time and needs only a verifier. CPT is the biggest but most expensive
lever. Preference tuning and RL give smaller marginal returns at this scale.
Distillation transfers behavior, not knowledge, and costs days of teacher calls.

## Resources

- Kaggle T4 (~30 GPU hours/week), all checkpoints kept.
- Local 3050 for inference and benchmark only; announce before GPU work.
- No paid services.

## Anti-goals

- Chasing public leaderboards instead of our measured sets.
- Stacking several changes in one run.
- Training on held-out rows.
- Running a stage without a written gate and verdict.
- Distilling before we know which behavior is actually broken.

## Decision points

After each stage: record the verdict, then either continue to the next stage,
repeat the stage with a fix, or stop if the gain is not worth the cost.
