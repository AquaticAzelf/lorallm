# V4 build status — 2026-12-06

**Built, validated, smoked and SUBMITTED. Kernel is QUEUED.**

- Kernel: `uxie2000/lorallm-v4-full-training-run`
  https://www.kaggle.com/code/uxie2000/lorallm-v4-full-training-run
- Dataset: `uxie2000/lorallm-v4` (private), nested layout verified.
- Config: 1,838 steps, 2 epochs, 16-bit LoRA r16/α32/dropout 0.05, LR 5e-5.
- Notebook sha256 `0bc64d957368`, static validation ok, internet enabled.
- Smoke: `ok: true`, six checks true, loss 1.63 → 0.81.
- Monitor: `aut_2464284a6001JHT9KEHOqpEfOm` (every 20 min, downloads on COMPLETE).

## Built

- `configs/dataset_v4.json` + `scripts/dataset_v4_config.py`
- `scripts/generate_identity_v4.py` (correction 1,200 of identity 1,800)
- `scripts/generate_tools_v4.py` (3,500, canonical-only, 250 per real tool)
- `scripts/assemble_v4.py` (14,700) + `scripts/validate_v4.py` (15 gates)
- `scripts/kaggle_run_v4.py` + `configs/kaggle_full_v4.json` (1,838 steps, 2 epochs)
- `scripts/build_full_notebook_v4.py` + `notebooks/kaggle_full_v4.ipynb`
  (static validation ok, sha256 `0bc64d957368`)
- `configs/smoke_local_v4.json`
- `scripts/check_input_layout.py` + `scripts/validate_notebook.py` gained `v4` profiles
- `tests/test_dataset_v4.py` (7 tests incl. notebook-cell execution)

## Data

- `data/final_v4/train.jsonl` 14,700 · `eval.jsonl` 140 · `identity_probe.jsonl` 120
- Sections: general 4,900 · identity 1,800 · tools 3,500 · reasoning 1,600 ·
  capability 1,100 · instruction 900 · truthful 900
- Review: `docs/data_v4_review.md`; samples: `docs/data_v4_samples.md`

## Status

- 15/15 data gates, 7/7 v4 tests, full suite 126 passed.
- Notebook static validation ok, sha256 `0bc64d957368`.
- Local smoke: `ok: true`, six checks true, loss 1.63 → 0.81.
- Kaggle inputs staged at `C:\Users\Azelf\AppData\Local\Temp\opencode\kaggle-v4`
  with `enable_internet: true` (the v2/v3 pip failure is fixed).
- Kaggle: **submitted and QUEUED** (version 1). v2 and v3 kernels remain COMPLETE
  as fallbacks.
