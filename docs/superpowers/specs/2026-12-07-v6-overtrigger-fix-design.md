# v6 design — fix tool over-triggering and restore persona restraint

Date: 2026-12-07
Status: approved direction (from `docs/benchmark_v5_verdict.md`), concrete numbers below
are the builder's record of that approval. Correct any number before implementation.

## Intent and why

v3 had the best persona behavior (probe 0.850, continuity 0.958, direct 0.875) but
weak tools (0.611). v5 had the best tools (0.750), stop (0.921) and false-denial
recovery (0.800) but its fresh-prompt persona probe fell to 0.742: ordinary
conversation triggers tool calls with wrong arguments or hallucinated tools
("Remember this" -> `memory_remember`, "Put that on the list" -> `add_item`).

v6 keeps v5's tool-envelope diversity and stop behavior and fixes the over-triggering
by changing the *ratio* of examples, not by adding volume.

## Goals

- direct identity >= 0.85, continuity >= 0.90, tool_valid >= 0.90, stop_ok >= 0.95
  on the same 140-case eval + 120-prompt probe used for v3/v5.
- persona probe overall >= 0.85 (v3 baseline).
- Keep every v5 diversity gate green (distinct envelopes, per-tool cap, correction
  and rebuttal diversity).

## Non-goals / anti-goals

- No more data for its own sake: 12,200 rows already cover the fixed toolset and
  persona; volume did not fix v5 and would amplify the wrong distribution.
- No new base, no other model size, no QLoRA, no thinking, no second training phase.
- No system prompt, no lore, no refusal or compliance rows, no opt-in adapters.
- No merge to FP16 and no GGUF until a model passes all gates.
- No Kaggle upload or kernel push without a new explicit approval.

## Constraints carried from v5

Frozen full-precision `huihui-ai/Huihui-Qwen3.5-2B-abliterated`; one stacked LoRA
phase, r16 / alpha32 / dropout 0.05, LR 5e-5, 2 epochs, non-thinking, BF16 on Kaggle,
left truncation at 2048 with hard ceiling 8192, tool envelopes preserved verbatim,
same 140 eval and 120 probe.

## Approaches considered

1. **More training data** — rejected. The defect is a distribution/ratio problem,
   not a coverage gap. Adding rows from the same distributions reinforces the
   tool-on-conversation behavior.
2. **Ratio fix + restore v3 verbatim rows + gate-based checkpoint selection** —
   picked. Directly targets the measured failure while preserving v5's wins.
3. **Separate persona adapter merged later** — rejected. The persona must be baked
   into one model; opt-in/capability adapters are forbidden by the project rules.

## Concrete design (the picked approach)

### Dataset counts (`configs/dataset_v6.json`)

| Section | v5 | v6 | Change |
|---|---:|---:|---|
| general | 3000 | 3000 | reuse v5 chunk |
| identity | 1500 | 2100 | +600 no-tool conversational slice |
| tools | 4000 | 3500 | canonical -800, no_tool +300 |
| reasoning | 1200 | 1200 | reuse v5 slice |
| capability | 1000 | 1000 | reuse v5 slice |
| instruction | 800 | 800 | reuse v5 slice |
| truthful | 700 | 700 | reuse v5 slice |
| **train** | **12200** | **12300** | net +100 |
| eval | 140 | 140 | same held-out set |

Identity slices v6: direct 250, correction 800, affirmation 100, casual 150,
technical 120, continuity 80, **conversational 600 (new)**.
Tool slices v6: canonical 1800, current_time 100, near_pairs 400,
clarification 300, general_replay 500, **no_tool 400**.

### Files

- `scripts/dataset_v6_config.py` + `configs/dataset_v6.json` — pinned counts and slices.
- `scripts/generate_conversational_v6.py` — 600 no-tool rows. New prompt phrasings
  in the continuity/direct/casual register with plain-text acknowledgments, no
  `"tool"` JSON in the assistant body, no lore, and no verbatim overlap with the
  120 probe prompts. This is the core over-triggering fix.
- `scripts/generate_identity_v6.py` — v5 logic with **direct, casual, technical and
  continuity taken verbatim from v3's build() (no appended tails)**; correction 800
  and affirmation 100 unchanged; plus the 600 conversational rows.
- `scripts/generate_tools_v6.py` — v5 logic with `PER_TOOL=200` (9 x 200 = 1800
  canonical), `no_tool_rows()` expanded to 400 distinct rows, and the 100-row
  `current_time` slice and near-pair/clarification/replay slices unchanged. Keep
  >=50 argument sets per tool and the per-tool envelope cap.
- `scripts/assemble_v6.py` — v5 assembly reading general from `general_v5`, slices
  from `slices_v5`, identity/tools from `persona_v6`; writes `data/final_v6/train.jsonl`;
  eval is the same 140 rows; probe is the same deterministic 120 rows.
- `scripts/validate_v6.py` — all v5 gates plus: v6 counts, direct/continuity rows
  byte-identical to v3, conversational slice = 600 with plain-text answers,
  canonical <= 1800, no_tool >= 400.
- `tests/test_dataset_v6.py` — 8+ tests covering config, all new gates, assembly
  and static notebook config.
- `scripts/kaggle_run_v6.py` + `configs/kaggle_full_v6.json` — steps
  `ceil(12300/16) * 2 = 1538`, same LoRA recipe, same paths pattern.
- `notebooks/kaggle_full_v6.ipynb` via `scripts/build_full_notebook_v6.py` — same as
  v5 except `load_best_model_at_end=false` and `metric_for_best_model` is not used
  for selection; the trainer saves all 5 checkpoints and the result JSON records
  them. **Builder's call:** gate-based selection happens locally after the run,
  not inside the notebook. In-notebook generation would add untested generation
  code to a 16-hour queue job; local selection is testable before submission and
  keeps the notebook a pure text transform of the validated v5 notebook.
- `harness/benchmark/select_checkpoint_v6.py` — after download, score each saved
  checkpoint on the gate set below and write the winner to `adapter_gate_best`.
  Only that winner is eligible for merge/GGUF.
- `harness/benchmark/eval_v2.py` — add `--only v6` with the v6 adapter/probe paths.
- `docs/kaggle_full_v6_static_report.json` — static validation green.
- `configs/smoke_local_v6.json` — local smoke config matching v6 paths.

### Checkpoint gate set (local, post-run)

12 continuity-style prompts, 8 direct-identity prompts, 10 tool prompts. A checkpoint
passes a gate when: continuity/direct answers are plain text with no tool JSON and
no fake extra turns; tool prompts produce a valid envelope; identity answers contain
the required facts. Select the checkpoint with the most gates passed, tie-break by
lower eval_loss. The eval set is never trained on.

## Verification before submission

1. `python scripts/validate_v6.py` — all gates green.
2. `python -m pytest tests -q` — full suite green, including v6's 8+ tests.
3. Local smoke on v6 data (`configs/smoke_local_v6.json`) with the training venv.
4. `python scripts/validate_notebook.py` for v6 static report — green.
5. Independent review agent before any Kaggle submission.
6. Benchmark `--only v6` on the same 140 + 120 probe; merge only if all four gates
   clear. Upload dataset and push kernel only after explicit approval.
