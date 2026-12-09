# v8 build status

**2B LINE FROZEN 2026-12-09 (tag `2b-line-freeze` at `17872e0`). Superseded by
the 4B pivot — see `docs/v9_4b_build_status.md`.**

TRAINING COMPLETE. BENCHMARK INVALID — RE-RUNNING WITH FIXED PROMPT.

- Run: `uxie2000/lorallm-v8-full-training-run` COMPLETE, `ok: true`, 1,638 steps.
  Output downloaded to `.superpowers/kaggle-v8-output`.
- Checkpoints kept: 400, 1200, 1400, 1600, 1638; final adapter saved.
- Loss 1.948 -> 0.935 (min 0.790).
- The T4 reported `bf16_supported: False`; the run still completed in bfloat16.
  Future runs should consider FP16 with loss scaling.
- Contamination audit (`scripts/audit_contamination.py`): no held-out prompt
  leakage; 16 eval and 20 general answers reuse train templates exactly (a
  test-validity issue for v9, not prompt contamination).
- Local scoring on the RTX 3050 is not practical: BF16 + layer offload runs at
  roughly 1 token/s (about 4.5 h for one checkpoint, ~22 h for five), so the run
  was stopped. Checkpoint 400 partial: eval 0.578, general 0.375, probe 0.875.
  Scoring moves to the Kaggle T4 kernel `uxie2000/lorallm-v8-benchmark`.
- **First Kaggle benchmark (`lorallm-v8-benchmark`, COMPLETE) is INVALID.**
  Its prompt used zero-width-space-corrupted think tags
  (`<\u200bthink>\n\n\u200b`) instead of the training format
  (`<think>\n\n</think>\n\n`), so `tool_valid` scored 0.000 for both adapter
  and base and all other gates were depressed. Preliminary (broken-prompt)
  adapter at checkpoint-1400: eval 0.634, general 0.390, probe 0.958 vs base
  0.441 / 0.245 / 0.875. Treat only as a same-broken-condition comparison.
- Benchmark fixed in `scripts/benchmark_v8.py` (commit `b21f6e6`) with a
  regression test asserting the prompt is an exact prefix of a real train row.
  A probe kernel (`uxie2000/lorallm-v8-benchmark-probe`, checkpoint-1400,
  tool_valid + stop_ok) is QUEUED to validate the fix before a full re-run.
- **Probe COMPLETE, still anomalous:** with the corrected prompt,
  `tool_valid` = 0.000 (n=40) and `stop_ok` = 0.800. Tool prompts elicit the
  error-recovery template plus fake turns, although canonical train rows
  always teach JSON first (verified 2,000/2,000). Root cause unknown.
  Probe2 (`uxie2000/lorallm-v8-probe2-tool-diagnostic`, closed/open/no-think
  variants, raw generation) is QUEUED to isolate it.
- **Codebase review 2026-12-09:** `docs/code_review_2026-12-09.md`. Critical:
  training did not use assistant-only loss despite docs (saved SFTConfig shows
  `assistant_only_loss=False`); benchmark staging can go stale; held-out sets
  are partly templated/contaminated. Do not launch v9 arms until the pre-v9
  fixes there land.

Historical submission details:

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
