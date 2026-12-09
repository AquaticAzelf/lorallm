# Improvement roadmap for the 2B model — design (2026-12-09, rev 2)

## Purpose

The project purpose is: **build the best general-purpose 2B model.** This roadmap
orders the ways to keep improving it, cheapest and most measurable first, each stage
gated against the previous one.

Rev 2 folds in an independent review that did 24 web searches on small-model
post-training before judging rev 1. Sources are cited where a decision depends on
evidence.

## Current state

- v8 has trained COMPLETE on Kaggle (13,100 train rows, 320-row behavior eval,
  200-row general set, 120-row probe). Its first benchmark used a corrupted
  prompt and is invalid; a fixed-prompt re-run and tool-collapse probe are in
  progress. It is the baseline for every later stage once measured validly.
  See `docs/code_review_2026-12-09.md`.
- Base: `huihui-ai/Huihui-Qwen3.5-2B-abliterated`, LoRA r16/alpha32 on a T4.
- No paid services. No host harness. Local card: RTX 3050 6 GB.

## Principles

- One change per stage, never two levers in one run.
- Every stage is gated on the same held-out sets as v8. A stage that does not beat
  the previous checkpoint is discarded.
- Keep every checkpoint. Selection is behavioral, not by loss.
- Stop when the marginal gain is smaller than the cost of the next stage.
- General ability is the target; behavior gates are guardrails that must not drop.

## Stage 0 — baseline and measurement substrate (do first)

The current gates are underpowered: with n=200, the 95% interval is about ±7pp.
Before any new stage:

- Benchmark v8 and the **untrained base** on the identical prompts, so headroom is
  identifiable.
- Add **paired bootstrap** over the same prompts and report effect size with a CI.
- Pre-register a **minimum detectable effect** per stage; anything smaller is noise.
- Run a **contamination audit** on every held-out set: n-gram overlap plus embedding
  near-duplicate at a strict threshold. Repeat after every synthetic-data stage.
  (A 55-study review reports 6–40% benchmark inflation from contamination.)
- Evaluate gates in the **deployment format** too: Q4 GGUF with Q8 KV, and at least
  one Q4 KV arm at the target context. 4-bit weights can cost up to 59% on
  long-context tasks while 8-bit costs ~0.8%; KV precision is often more damaging
  than weight quantization.

## Stage 0.5 — capacity sanity and free wins

Before blaming data, test the adapter:

- Same data, LoRA **r16 vs r32 vs r64**, and LR **5e-5 vs 2e-4**, selected
  behaviorally. A 2026 SFT sweep found a rank plateau at 64 with r8/16
  under-capacity; until this runs, "most failures are data" is untested.
- **EMA/BEMA inside each run, and a soup of the top-k checkpoints** (or merged LoRA
  adapters) before selection. Zero inference cost, documented gains.
- Dtype note (resolved in the v9 design §E): the T4 is Turing (SM 7.5) with no
  native BF16 tensor cores, but Unsloth warns Qwen3.5 FP16 is unsupported and
  falls back to FP32. Keep BF16 and record the speed cost; do not switch to
  FP16 for this architecture.

## Stage 1 — Data curation and mixture ablation

- Hypothesis: most remaining failures are data problems, not capacity.
- Work: classify v8 failures (bad target, missing hard negative, ambiguous prompt,
  duplicate, contaminated), fix or add rows, deduplicate, hold out by phrasing.
- Add a small **mixture/selection ablation** (2–3 domain weights, or top-10%
  selection) instead of only adding rows. DoReMi-style weight tuning with a small
  proxy model and selection methods reaching full-data quality with ~10% of the data
  are documented.
- Gate: the same benchmark improves, behavior gates do not drop.

## Stage 2 — Continued pretraining with replay (then redo SFT)

- Hypothesis: breadth is limited by how little general text the weights saw.
- **Write the token budget first.** At ~1.5–2M tokens/hour on a T4, a month of
  30 h/week is well under 1B tokens against a base that saw trillions. Small models
  also forget the most. Scope CPT to a targeted domain or style, with LR re-warm and
  decay, a KL anchor to the base, and ~5% replay (5% compute-equivalent replay closes
  most of the forgetting gap).
- After CPT, **re-run SFT and every later stage**. Do not carry Stage 3 gains
  forward past CPT.
- Gate: general set up; v8 behavior gates not worse; held-out perplexity not worse.

## Stage 3 — Self-improvement loop (rejection sampling)

- Precondition: pass@k > 0 on the subset before starting.
- Method: generate k answers per prompt; keep only ones a deterministic verifier
  confirms; retrain; at most 3 rounds, at most 2 if diversity drops past a pre-set
  threshold. Keep at least 50% original data in every round. Re-grade with an
  independent verifier.
- Safeguards from the evidence: iterative self-training loses diversity and OOD
  generalization; exploration decays across rounds. A published 2B result improved
  GSM8K 41.9% → 57.6%, but that is a best case, not the expected effect.
- Gate: general set up by more than the pre-registered MDE; behavior gates flat.

## Stage 4 — Preference tuning (DPO or KTO)

- Pairs: verifier-labeled (chosen correct, rejected wrong), **length-matched**.
  Use length-normalized DPO and keep an SFT NLL anchor.
- Warning from a controlled 2026 study: at 1.5B, SFT beat DPO, KTO, IPO and SimPO;
  the ranking inverted at 7B. This stage may be net-negative at 2B. Gate hard.
- Gate: general set improves with length-controlled win rate; behavior gates flat;
  no verbosity inflation.

## Stage 5 — RL with verifiable rewards (only if stages 1–4 plateau)

- Protocol before anything else: tune the prompt format (few-shot), filter prompts
  to an intermediate pass rate so groups have non-zero advantage variance, and add a
  **random-reward control arm**.
- Regrade all reported gains with an independent grader. A benchmark gain is not
  evidence the reward works: randomly assigned rewards still improved a 7B math
  model by 21.4pp vs 29.1pp for ground truth, and a position-confounded reward drove
  a 1.5B model from ~67% to ~26% unbiased accuracy.
- Gate: general set improves on verifiable areas; behavior gates flat.

## Stage 6 — Teacher distillation (last)

- Only with a free-tier teacher, or explicit paid approval.
- Score the teacher on our own held-out gate before generating. Cap teacher CoT
  length and mix short and long traces: 3B students often do not benefit from long
  teacher CoT. A task-unaware teacher can degrade a student by up to 40%.
- Generated rows must pass the mechanical gates and the learnability filter.
- Gate: behavior gates improve; general set flat.

## Parallel track — inference-time scaling (deployment policy)

Independent of training, and the best capability per GPU hour at 2B:

- For verifiable tasks (math, code, strict formats), use best-of-N or rejection
  sampling with a verifier, or weighted voting. Compute-optimal test-time scaling
  lets a 3B model beat a 405B on MATH-500, and a 0.5B beat GPT-4o.
- Choose N per prompt by a compute-optimal rule; rejection sampling vs best-of-N
  depends on the verifier's ROC.
- Measure on the existing held-out sets. This doubles as the deployment policy.

## Ordering rationale

Measurement first, because every keep/discard decision depends on it. Capacity
sanity before blaming data. Data fixes are cheap. CPT is the biggest but most
expensive lever, and it invalidates later stages, so later stages are re-run after
it. Preference tuning and RL give smaller marginal returns at this scale.
Distillation transfers behavior, not knowledge, and costs days of teacher calls.

## Resources

- Kaggle T4 (~30 GPU hours/week), all checkpoints kept.
- Local 3050 for inference and benchmark only; announce before GPU work.
- No paid services.

## Anti-goals

- Chasing public leaderboards instead of our measured sets.
- Stacking several changes in one run.
- Training on held-out rows.
- Running a stage without a written gate, MDE, and verdict.
- Distilling before we know which behavior is actually broken.
- Trusting a reward or verifier without a control arm.

## Decision points

After each stage: record the verdict, then continue, repeat with a fix, or stop if
the gain is not worth the cost.
