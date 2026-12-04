# V2 run status — 2026-12-04

**Kernel status: `KernelWorkerStatus.QUEUED` (submitted, waiting for GPU).**

- Kernel: `uxie2000/lorallm-v2-full-training-run`
  https://www.kaggle.com/code/uxie2000/lorallm-v2-full-training-run
- Dataset: `uxie2000/lorallm-v2` (private), nested layout verified:
  `configs/kaggle_full_v2.json`, `scripts/qwen35_chat_template.jinja`,
  `data/final_v2/train.jsonl`, `data/final_v2/eval.jsonl`.
- Config: `configs/kaggle_full_v2.json`, `max_steps 2157`, 3 epochs, 16-bit LoRA
  rank 16 / alpha 32, non-thinking, frozen base `huihui-ai/Huihui-Qwen3.5-2B-abliterated`.
- Notebook: `notebooks/kaggle_full_v2.ipynb` (byte-identical to its builder,
  static validation `ok`, sha256 `e44271d90ed8`).
- Local smoke: `ok: true`, loss 1.55 → 1.15, all six checks true.
- Test suite: 104 passed.

Kaggle account was fully cleaned before this submission (3 kernels, 3 datasets
deleted; lists empty), so this is the only kernel and dataset present.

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
