# V2 run status — 2026-12-05

**Kernel version 3 is RUNNING (internet enabled).**

The failures on versions 1 and 2 were both environment, not data:
- v1: cell 1 `wrong dataset` — stale v1 pins in the v2 notebook (fixed).
- v2: `pip install unsloth` failed — `enable_internet` was false in the kernel
  metadata, so pypi was unreachable (fixed: internet enabled).
Version 3 re-pushes the fixed notebook with internet on.

- Kernel: `uxie2000/lorallm-v2-full-training-run`
  https://www.kaggle.com/code/uxie2000/lorallm-v2-full-training-run
- Dataset: `uxie2000/lorallm-v2` (private), nested layout verified:
  `configs/kaggle_full_v2.json`, `scripts/qwen35_chat_template.jinja`,
  `data/final_v2/train.jsonl`, `data/final_v2/eval.jsonl`.
- Config: `configs/kaggle_full_v2.json`, `max_steps 2157`, 3 epochs, 16-bit LoRA
  rank 16 / alpha 32, non-thinking, frozen base `huihui-ai/Huihui-Qwen3.5-2B-abliterated`.
- Notebook: `notebooks/kaggle_full_v2.ipynb` (byte-identical to its builder,
  static validation `ok`, sha256 `58d25020a12e`).
- Local smoke: `ok: true`, loss 1.55 → 1.15, all six checks true.
- Test suite: 105 passed.

Kaggle account was fully cleaned before this submission (3 kernels, 3 datasets
deleted; lists empty), so this is the only kernel and dataset present.

## Incident: version 1 ERROR (2026-12-05)

Version 1 ran ~20 minutes then died in cell 1 with
`RuntimeError: FULL RUN FAIL: wrong dataset`. The v2 notebook was forked from
the v1 builder and five hardcoded pins were left at v1 values:

- dataset path asserted `data/final/train.jsonl` (config is `data/final_v2/...`);
- eval path asserted `data/final/eval.jsonl`;
- eval row count asserted `100` in the data-copy cell and again in the result
  cell (v2 has `140`).

The static validator only checks the *config*, not the notebook's own
`require()` pins, so local gates stayed green.

Fix: corrected all pins, and made the template cell accept pre-rendered `text`
rows (v2 rows have no `messages`; v1 rows did) — a second latent crash found
while exercising the notebook. Added
`tests/test_dataset_v2.py::test_v2_notebook_gates_run_clean_against_real_config_and_data`,
which runs the notebook's config/data-copy/template cells against the real
config and data, so this class of drift fails locally before a queue is spent.

Result: notebook sha256 `58d25020a12e`, static validation ok, input layout ok,
105 tests pass. Dataset on Kaggle is unchanged; only the notebook needs a
version-2 push.

## What exists locally

- Branch `dataset-v2`, pushed to `origin/dataset-v2`.
- Worktree: `C:\Users\Azelf\.local\share\opencode\worktree\852432\dataset-v2`.
- Data: `data/final_v2/train.jsonl` (11,500), `data/final_v2/eval.jsonl` (140).
- Base baseline: `docs/benchmark_v2_base.json`
  (identity_pass 0.028, intrusion 0.000, false_denial 0.000, tool_stop 0.000).
- Scoring harness: `harness/benchmark/eval_v2.py`.
- Design + plan: `docs/superpowers/specs/2026-12-04-dataset-upgrade-design.md`,
  `docs/superpowers/plans/2026-12-04-dataset-upgrade.md`.
- Future upgrade design: `docs/superpowers/specs/2026-12-04-v3-capability-upgrade-design.md`.

## Kaggle CLI (token is gitignored at `.kaggle/access_token`)

```powershell
$env:KAGGLE_API_TOKEN = (Get-Content -Raw 'C:\Users\Azelf\Documents\lorallm\.kaggle\access_token').Trim()
$k='C:\Users\Azelf\Documents\lorallm\.superpowers\kaggle-venv\Scripts\kaggle.exe'
& $k kernels status uxie2000/lorallm-v2-full-training-run
& $k kernels output uxie2000/lorallm-v2-full-training-run -p <dir>
```

## Next steps when the run finishes

1. Confirm `kaggle_full_v2_result.json` has `ok: true` and every check true.
2. Download `adapter_best` and checkpoints into
   `.superpowers/kokomi-pi/training-output-v2/`.
3. Score the trained adapter on the 140 v2 cases with
   `harness/benchmark/eval_v2.py` (extend `--only` to load the adapter) and
   compare against `docs/benchmark_v2_base.json`.
4. Reject the run if identity pass <0.80, stop rate <0.95, false denials >0.05,
   or official accuracy drops >0.02.
5. Merge the best adapter to FP16, build Q4_K_M GGUF, benchmark FP16 vs Q4.
6. Only then update the brief/run order and consider the v3 capability design.

## Open items (not blockers)

- Host gate bug: `memory_recall`/`memory_remember` are always denied by
  `harness/lib/gate.mjs` (expects `args.name`); fix before tool benchmarking.
- No full RAG by project decision; fresh facts use existing tools.
- Nothing is submitted without explicit approval beyond this run.
