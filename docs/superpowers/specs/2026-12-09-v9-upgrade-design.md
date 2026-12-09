# v9 upgrade design (2026-12-09, draft)

## Purpose

Next version after v8: same general 2B model, with the upgrades the improvement
roadmap and the v8 review call for. Every change is gated on the same held-out
sets; nothing is kept without a measured win.

## Baseline

v8 checkpoint chosen by the Kaggle gate ranking (checkpoint-1400 preliminary;
the first benchmark used a corrupted prompt, and a fixed-prompt probe still
shows `tool_valid` at 0 — see `docs/code_review_2026-12-09.md`). No v9 arm
launches until the pre-v9 fixes there land, including the loss-masking
decision: v8 did not use assistant-only loss despite the docs, so a masked
r16 control arm is required if masking changes.

## Planned changes

### A. Capacity arms (GPU, 2 Kaggle runs)

- The review found r16 may be under-capacity (a 2026 sweep plateaus at r64).
- Two controlled arms on the same v8 data: **r64 at 5e-5** and **r16 at 2e-4**.
- If both win, combine them in a third run.
- Gate: behavior gates and general set beat the v8 baseline.

### B. Checkpoint soup (free)

- `scripts/soup_adapters.py` averages the top-k adapters from one run.
- Evaluate the soup against the single best checkpoint; keep only if better.

### C. Held-out fixes (CPU)

- The contamination audit found answer templates reused between train and
  held-out sets. Rewrite the affected eval/general rows with distinct answers.
- Re-run `scripts/audit_contamination.py` until only warnings remain.

### D. Data mixture ablation (GPU)

- One run with general weights +10% and tool weights -10%, one the reverse,
  only if A/B leave headroom.

### E. Dtype

- The T4 has no native BF16, but Unsloth warns that Qwen3.5 does not support
  FP16 either (it falls back to FP32). Keep BF16 and record the speed cost;
  do not switch to FP16 for this architecture.

### F. Deployment-format gates (GPU, local)

- Score the chosen model in bf16 and in Q4 GGUF with Q8 KV at the target
  context. Literature reports up to 59% long-context loss from 4-bit weights,
  so a bf16-only pass is not evidence the shipped model works.

### G. Inference-time scaling (GPU, local)

- For the general set's verifiable rows (math, code, exact formats), compare
  pass@1 with best-of-N using the expected answer as the verifier.
- This is a deployment policy, not training; it costs only GPU time.

## Order

1. v8 benchmark and verdict.
2. A + B (capacity arms, then soup).
3. C and E (cheap fixes) folded into the next data build.
4. D only if headroom remains.
5. F and G on the chosen deployment artifact.

## Gates

Same eight behavior gates plus the general set, with a pre-registered minimum
detectable effect. A stage that does not clear it is discarded and recorded.

## Non-goals

- No 4B, no MoE, no new harness.
- No paid services.
- No stacking several changes in one run.
