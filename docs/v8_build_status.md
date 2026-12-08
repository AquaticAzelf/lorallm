# v8 build status

**SUBMITTED. KERNEL `uxie2000/lorallm-v8-full-training-run` IS RUNNING.**

- Dataset: `uxie2000/lorallm-v8` (private, `ready`): config, chat template,
  13,100 train rows, 320 eval rows.
- Kernel: https://www.kaggle.com/code/uxie2000/lorallm-v8-full-training-run
  — pushed 2026-12-08, T4 GPU, internet on, dataset attached.
- Notebook: `notebooks/kaggle_full_v8.ipynb` (built by
  `scripts/build_full_notebook_v8.py`; static validation OK,
  `sha256 e5d263b7e3ea`).
- Config: `configs/kaggle_full_v8.json`; 1,638 steps (13,100 rows, batch 16,
  2 epochs), checkpoint/eval every 200 steps, all checkpoints kept for
  behavioral selection.

## Dataset

- `configs/dataset_v8.json`: general 4,500, tools 3,000, reasoning 2,000,
  capability 1,500, instruction 1,200, truthful 900 = 13,100 train.
- Eval 320 (40 per behavior gate), general set 200 (20 per area), probe 120.
- `scripts/validate_v8.py`: PASS (one warning: 183 first prompts repeat in
  train, inherited from v7; full row texts are unique).
- `tests/test_dataset_v8.py`: 8 passed.

## Next

1. Wait for the kernel to reach `COMPLETE`.
2. Download output, gate-select a checkpoint, benchmark `--only v8`.
3. Merge FP16 master, build Q4 GGUF, deploy.
4. Merge only if the behavior gates and the general set meet their targets.
