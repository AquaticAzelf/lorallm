# v7 build status

**SUBMITTED. KERNEL `uxie2000/lorallm-v7-full-training-run` IS QUEUED.**

- Dataset: `uxie2000/lorallm-v7` (private, `ready`; nested layout verified:
  config, chat template, 12,800 train rows, 140 eval rows).
- Kernel: https://www.kaggle.com/code/uxie2000/lorallm-v7-full-training-run
  — pushed 2026-12-08 12:41, status `QUEUED`.
- Metadata verified from Kaggle: internet on, GPU T4, dataset attached.
- Notebook sha256 `6c52500b7c59` with all reviewer fixes.

v7 targets v6's two concrete failures: clarification-style conversational answers
and the canonical tool cut that broke envelopes.

## Dataset

`data/final_v7/train.jsonl` **12,800** rows (eval 140, probe 120).

| Section | Rows | Change vs v6 |
|---|---:|---|
| general | 3,000 | unchanged |
| identity | 2,100 | 600 conversational rows replaced with pure acknowledgments |
| tools | 4,000 | v5 tool slice restored (canonical 2,600, no_tool 100) |
| reasoning/capability/instruction/truthful | 1,200/1,000/800/700 | unchanged |

New gates: `no_question_marks` and `no_fake_turns` on the trained conversational
slice. v3 direct/continuity rows stay verbatim. v5 tool rows are byte-identical.

Training: 1,600 steps, 2 epochs, r16/alpha32/dropout 0.05, LR 5e-5, all checkpoints
kept for local generation-gate selection.

## Verification

- `scripts/validate_v7.py`: all gates green, including new conversational gates.
- `tests/test_dataset_v7.py`: **22 passed** (purity, verbatim, tool equality, assembly, gates).
- `scripts/validate_notebook.py --profile v7`: OK, `sha256 6c52500b7c59`.
- Full suite: **182 passed** in 4:17 (`pytest tests -q`).
- No local GPU smoke was run; dataset and kernel were submitted after explicit go.

## Next

1. Wait for the kernel to reach `COMPLETE`.
2. Download all checkpoints, gate-select the winner, benchmark `--only v7`.
3. Announce before any GPU-intensive local work.
4. Merge only if direct >=0.85, continuity >=0.90, tool_valid >=0.90, stop_ok >=0.95.
