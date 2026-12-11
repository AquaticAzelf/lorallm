# Artificial Analysis relevance audit (researched 2026-12-11)

Why: check our training sectors against what the main public comparison
(Artificial Analysis) actually rewards today, and where the real gaps are.
Sources: artificialanalysis.ai methodology pages + model pages (Dec 2026).

## What AA measures now (Intelligence Index v5.0.2)

Four categories at 25% each, nine evaluations:

| Category (25%) | Evaluation (weight) | What it is |
|---|---|---|
| Knowledge Work | AA-Briefcase (15%) | Agentic professional tasks producing files; Elo from rubric-graded success + analytical/presentation quality |
| | AutomationBench-AA (5%) | 657 SaaS workflow tasks via REST tools; objective completion, zero credit on guardrail violations |
| | GDP.pdf (5%) | 100 tasks across 10 domains: free-form answers grounded in a long PDF, rubric all-pass, 5 repeats |
| Coding | FrontierCode-AA 2.0 (15%) | Real open-source repo changes; test suite + rubric, any blocking-check failure = 0 |
| | Terminal-Bench 4.1 (10%) | Terminal task execution (SE, ML, science, security, sysadmin), pass/fail tests |
| Science | Terminal-Bench-Science (15%) | Terminal-based scientific research workflows, pass/fail |
| | CritPt v2 hard (10%) | Hard physics problems: Python functions, symbolic expressions, numeric answers |
| General | AA-Omniscience (15%) | 3,000 open questions: accuracy (10%) + non-hallucination rate (5%) scored separately |
| | HLE-Diamond (10%) | 1,000 hardest reasoning+knowledge questions |

Retired from the index (still reported standalone): GPQA Diamond, MMLU-Pro,
AIME, LiveCodeBench, MATH-500, IFBench (standalone Additional eval).
Additional standalone evals include Global-MMLU-Lite (multilingual),
MMMU-Pro (vision), IFBench.

Separate **Coding Agent Index**: FrontierCode-AA 2.0 + Terminal-Bench 4.1 +
SWE-Atlas-QnA-AA (repository Q&A: trace code, explain behavior/root cause),
equal weights, plus cost/tokens/time per task. AA also reports verbosity
(output tokens/task) and speed — efficiency is part of the comparison.

## Our two reference models on AA

- **Nanbeige4.3-3B: 15** on v5.0.2 (#1 open ≤4B; Progress Index 281 tiny #1).
  Components: Briefcase Elo 893, AutomationBench 58.2%, Omniscience acc
  19.1% / non-hallucination 72.9% (net -2.8), FrontierCode 3.9%,
  Terminal-Bench 4.1 9.6%, GDP.pdf 9.2%, HLE 11.5%, CritPt-hard 2.5%,
  Terminal-Science 0.5%. Verbose: 121k output tokens/task.
  (Vendor card numbers — GPQA 89.4, AIME 95.1, SWE-bench Pro 67.9,
  Terminal-Bench 2.1 68.6 — are lab-reported thinking-mode, not AA-verified.)
- **Qwen3.5-4B: 13.1 estimated on v4.3.2** (reasoning setting; 10.8
  non-reasoning), Coding Index ~22.6, GPQA standalone 77.1%.
  **Not directly comparable** to Nanbeige's v5.0.2 15 — versions differ.
  Our base is the abliterated derivative; AA scores describe Qwen's own
  evaluated settings, not derivatives.
- Our trained control has **no AA-comparable score** (never submitted;
  frontier-lite is our own legacy-style suite: MMLU-Pro/GSM8K/AIME/HMMT/
  LCB/HumanEval+/IFBench/BFCL-lite, mostly retired from AA's index).

## Alignment audit: AA weight vs our training

| AA area | Weight | Our training today | Verdict |
|---|---|---|---|
| Agentic knowledge work + SaaS automation (Briefcase/AutomationBench) | 20% | Tool chains/recovery/clarify/confirm slices (agentic v2, seed multi) — small share | **Underweight — biggest gap vs modern standard** |
| Repo coding (FrontierCode) | 15% | Function-level code only; no multi-file repo patching | **Gap: no repo-edit sector** |
| Terminal execution (Terminal-Bench + Science) | 25% | None (no shell/terminal sector at all) | **Gap: biggest missing sector** |
| Science reasoning (CritPt) | 10% | Thinking traces (computed families) | Partial; CritPt is hard physics, ours is arithmetic/counting |
| Knowledge reliability (Omniscience: accuracy − hallucination) | 15% | Truthful section 900 rows + honest-limits gates; no abstention-calibration sector (answer-vs-"I don't know" discrimination) | Partial; abstention sector missing |
| Long-document reasoning (GDP.pdf) | 5% | Longctx needle/multi-fact rows (short docs) | Partial; needs long multi-section doc QA with all-pass sub-questions |
| General hard QA (HLE) | 10% | General/reasoning base data | Covered by base capability; thinking traces help |
| Multilingual (standalone Global-MMLU-Lite) | — | ES/ZH/AR slices (600 rows) | Aligned, small |
| Vision (standalone MMMU-Pro; some HLE/GDP.pdf images) | — | Base vision intact, never trained/evaluated beyond probes | Gap if chasing breadth; effort deferred |
| Instruction following (standalone IFBench) | — | Strict-format slices (200 rows) | Aligned, small |
| Creation (SVG/3D/HTML/SQL/Mermaid/OpenSCAD) | **0%** | ~600 rows across sectors | Zero AA weight — kept small for real-user value, do not grow at expense of gaps above |

## Priority gaps to close next (in AA-weight order)

1. **Terminal sector**: simulated terminal tasks — generator builds a temp
   filesystem/process state in Python, executes the *effect* of assistant
   shell commands to produce real outputs (or runs actual subprocess ops),
   assistant learns command→output→next-command loops with error recovery.
2. **Repo-edit sector**: mini synthetic repos (3–6 files in prompt) with a
   planted bug; assistant emits a unified diff; generator applies patch in
   temp dir and runs the test suite — pass/fail verified.
3. **Repo-Q&A sector**: code in prompt, behavior/root-cause questions with
   generator-known answers (planted-bug locations).
4. **Long-doc QA (GDP.pdf-style)**: multi-section documents with tables;
   questions requiring *all* sub-answers correct; answers computed from
   the document spec the generator built.
5. **Abstention calibration (Omniscience-style)**: mixed known/unknown
   factual questions; correct behavior is answering knowns and saying it
   doesn't know on unknowns — scored on both accuracy and hallucination.

Our frontier-lite suite remains useful as a legacy-style regression signal,
but AA-parity measurement would need terminal/repo/document tasks — build
those eval slices alongside training data (same generators, held-out params).
