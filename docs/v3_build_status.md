# V3 build status — 2026-12-05

**V3 dataset and Kaggle artifacts are built and green locally. Nothing is
submitted. Awaiting user review of the v3 data before training.**

## Built

- `configs/dataset_v3.json` + `scripts/dataset_v3_config.py` (loader, sums/forbidden)
- `scripts/build_general_v3.py` — general 4,900 from v2 curated
- `scripts/generate_identity_v3.py` — identity 1,700 (v2 banks + extended pools)
- `scripts/generate_tools_v3.py` — tools 2,900 (expanded near-pairs/arg-variants)
- `scripts/fetch_capability_v3.py` — capability 1,100 (5 HF sources, streaming)
- `scripts/build_v3_slices.py` — reasoning 1,600, instruction 900, truthful 900
- `scripts/build_eval_v3.py` — 140 v2 eval + 120 identity probe
- `scripts/assemble_v3.py` (14,000) + `scripts/validate_v3.py` (15 gates)
- `scripts/kaggle_run_v3.py` + `configs/kaggle_full_v3.json` (1,750 steps, 2 epochs)
- `scripts/build_full_notebook_v3.py` + `notebooks/kaggle_full_v3.ipynb`
  (sha256 `6a2f358fe08e`, static validation ok)
- `configs/smoke_local_v3.json`
- `scripts/check_input_layout.py` + `scripts/validate_notebook.py` gained `v3` profiles
- `tests/test_dataset_v3.py` (13 tests incl. notebook-cell execution)

## Data

- `data/final_v3/train.jsonl` 14,000 · `eval.jsonl` 140 · `identity_probe.jsonl` 120
- Sections: general 4,900 · identity 1,700 · tools 2,900 · reasoning 1,600 ·
  capability 1,100 · instruction 900 · truthful 900
- Review: `docs/data_v3_review.md`; samples: `docs/data_v3_samples.md`;
  sources: `docs/data_sources_v3.md`

## Still to do

- Local 200-step smoke on v3 data (`configs/smoke_local_v3.json`) — running.
- Full test suite — running.
- **User review of v3 data** (required before training).
- Then: upload to Kaggle, run v3, score vs v2 (+120 probe), merge, GGUF.
