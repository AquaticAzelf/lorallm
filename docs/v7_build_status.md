# v7 build status

**LOCAL BUILD COMPLETE. NOT SUBMITTED TO KAGGLE.**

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
- `tests/test_dataset_v7.py`: 18 passed (purity, verbatim, tool equality, assembly).
- `scripts/validate_notebook.py --profile v7`: OK, `sha256 7fa5ab38ea4e`.
- Full suite: see most recent run result in `.superpowers/v7-full-suite.log`.
- No smoke (GPU) and no Kaggle submission without explicit go.

## Next

1. Announce before any GPU-intensive local work.
2. Local smoke with `configs/smoke_local_v7.json`.
3. Upload `uxie2000/lorallm-v7` and push `uxie2000/lorallm-v7-full-training-run`
   only after explicit approval.
4. After COMPLETE: gate-select checkpoint, benchmark `--only v7`, merge only if
   direct >=0.85, continuity >=0.90, tool_valid >=0.90, stop_ok >=0.95.
