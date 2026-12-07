# v6 build status — 2026-12-07

**LOCAL BUILD COMPLETE. NOT SUBMITTED.**

v6 targets the one defect v5 left: tool calls on ordinary conversation. It keeps
v5's tool-envelope diversity and stop behavior while restoring v3's persona
restraint.

## Dataset

`data/final_v6/train.jsonl` **12,300** rows (eval 140, identity probe 120).

| Section | Rows | Change vs v5 |
|---|---:|---|
| general | 3,000 | reused v5 chunk |
| identity | 2,100 | +600 no-tool conversational slice; direct/continuity from v3 verbatim |
| tools | 3,500 | canonical 2,600 -> 1,800; no_tool 100 -> 400 |
| reasoning | 1,200 | reused v5 slice |
| capability | 1,000 | reused v5 slice |
| instruction | 800 | reused v5 slice |
| truthful | 700 | reused v5 slice |

New slices: `identity.conversational` 600 (plain-text acknowledgments, fresh
phrasings, probe-disjoint), `tools.no_tool` 400.

## Verification

- `python scripts/validate_v6.py` — **31/31 gates OK**, exit 0. Includes the
  trained-row conversational gates (`no_tool_plain_text`, `conversational_in_train`),
  v3-verbatim direct/continuity, canonical cap, no_tool floor, per-tool envelope
  cap, eval/probe disjoint, no lore/refusal/code fences.
- `python -m pytest tests -q` — **157 passed** in 5:52.
- `python scripts/validate_notebook.py --profile v6` — **STATIC VALIDATION OK [v6]**,
  notebook `sha256 20320b731865`, 8 cells, report `docs/kaggle_full_v6_static_report.json`.
- Local smoke (`train-venv`, `configs/smoke_local_v6.json`, 200 steps) — **SMOKE PASS**,
  `ok: true`, 6/6 checks (no OOM, template parses, EOS present, loss finite and
  decreasing, adapter saved). The first attempt exited 1 with only nanobind
  shutdown-leak warnings in the captured tail; a clean rerun passed. The warnings
  themselves are harmless Unsloth/Python teardown noise.
- Kaggle config: `ceil(12300/16) * 2 = 1538` steps, 2 epochs, r16/alpha32/dropout 0.05,
  LR 5e-5, `load_best_model_at_end: false` so all five checkpoints survive for
  local generation-gate selection.

## Independent review

Fresh reviewer verdict: **With fixes**. It found one Critical and three Important
issues in the checkpoint selector / validation gates; all four were fixed with
RED→GREEN tests in commit `aacec43`:

1. `gate_score` now enforces per-prompt-type gates (conversation -> plain text,
   tool prompt -> valid envelope) instead of scoring any non-empty answer.
2. `eval_loss` tie-break now reads each checkpoint's own `trainer_state.json`.
3. Conversational gates now guard the rows actually trained on, not a side file.
4. Gate prompts are fresh held-out phrasings, none present in the training set.

Four Minor findings were deferred to the ledger: notebook wording about "best
five by eval_loss", the always-true `generation_gate_checkpoint_selected` flag,
the selector's missing CLI/default output path, and re-validation of eval-collision
surplus replacements. None blocks the local build.

## What is NOT done

- No dataset upload, no Kaggle kernel push, no training run.
- No benchmark of a v6 adapter; no merge to FP16; no GGUF.
- No claim that v6 clears the behavior gates — that needs the actual run.

## Next, requiring explicit approval

1. Upload `uxie2000/lorallm-v6` (private dataset with v6 config, template, train/eval).
2. Push `uxie2000/lorallm-v6-full-training-run` (notebook `kaggle_full_v6.ipynb`,
   internet enabled).
3. After COMPLETE: download all saved checkpoints, run
   `harness/benchmark/select_checkpoint_v6.py select` to pick the gate winner.
4. Benchmark `--only v6` on the same 140 eval + 120 probe.
5. Merge/GGUF only if direct >= 0.85, continuity >= 0.90, tool_valid >= 0.90,
   stop_ok >= 0.95. Otherwise iterate on the data again.
