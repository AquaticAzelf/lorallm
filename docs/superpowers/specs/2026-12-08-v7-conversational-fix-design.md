# v7 design — pure acknowledgments, v5 tools restored

## Why

v6 failed every gate. Actual outputs showed "Remember this" → "What do you need?",
fake embedded `user`/`assistant` turns, and tool_valid 0.444 after cutting canonical
tool rows. Research confirms the mechanism: question-shaped conversational targets
teach over-clarification, and hard negatives are essential to learn the boundary
between genuine ambiguity and resolvable references.

## Real limits

Only the persona and the 2B base (PC). Paid services need explicit approval. v7 is a
local build; no Kaggle submission without approval.

## Approach

Start from **v5's proven data**, change only the identity slice:

| Section | v5 | v7 |
|---|---:|---:|
| general | 3000 | 3000 (unchanged) |
| identity | 1500 | 2100 (+600 conversational, corrected) |
| tools | 4000 | 4000 (v5 exactly — do not cut) |
| reasoning/capability/instruction/truthful | 1200/1000/800/700 | unchanged |
| train | 12200 | 12800 |

- Keep v5's tool generator/config exactly (canonical 2600, no_tool 100).
- Keep v3's direct/continuity rows verbatim (as v6 did).
- Replace v6's 600 conversational rows with **pure acknowledgments**: no `?`, no
  "Tell me...", no tool JSON, no fake turns. Answers like "I'll keep that in mind.",
  "I'll remember that.", "I'm here.", "I've noted that."
- Add hard negatives: prompts that look tool-ish but must get a text acknowledgment
  (e.g. "Keep this in mind for later.", "I'll tell you more tomorrow."). These are
  the same 600 rows; the point is the *answer form*, not new prompts.
- New gates before submission: conversational answers contain no `?`, no
  `user`/`assistant` fake turns, no tool JSON; tool_valid and stop floors as before.

Targets: direct >=0.85, continuity >=0.90, tool_valid >=0.90, stop_ok >=0.95.
Steps: ceil(12800/16)*2 = 1600.

## Files

Copy the v6 pattern with v7 names: config module, conversational/identity/tools
generators, assembly, validation, tests, Kaggle config/runner/notebook profile,
benchmark harness support. Validation reports all v5 gates plus the new
conversational gates.

## Distillation plan (separate, not in v7)

Neon is paid-only: $3/M input, $15/M output, Batch 50% off. Kaggle AI credits only
work inside Kaggle Benchmarks evaluations, not for training data generation. Free
options: Gemini 4 Hydrogen / 3.5 Flash-Lite free tier as teacher, or Neon only with
explicit paid approval. Response-based distillation pipeline: curate prompts →
teacher generates answers → verify against held-out gates → LoRA-train 2B → benchmark.
No managed Vertex distillation supports our exact student, so it must be DIY.

## Verification

Local gates, full suite, static notebook validation. Smoke and Kaggle run only after
explicit go (smoke is GPU-intensive on the operator's PC).
