# v9_4b build status

**G1 + G2 COMPLETE (PASS). G3 NEXT.**

- Operator lifted the 2B-only restriction on 2026-12-09 and picked 4B as the
  main model size.
- Base pick (conditional): `huihui-ai/Huihui-Qwen3.5-4B-abliterated`, flip
  target official `Qwen/Qwen3.5-4B`. Design:
  `docs/superpowers/specs/2026-12-09-v9-4b-pivot-design.md`.
- G0 identity checks DONE (CPU): tokenizers token-ID identical 2B↔4B on 250
  sampled rows; templates render-identical under explicit
  `enable_thinking=false` (differ only when undefined — deployment must use
  our pinned template + explicit false); config/EOS match the 2B lineage.
- 2B line frozen at `17872e0` (tag `2b-line-freeze`): v8 trained, v9 masked
  2B arms prepared but never launched.
- Still open: probe2 (`uxie2000/lorallm-v8-probe2-tool-diagnostic`) QUEUED —
  the 2B `tool_valid = 0` anomaly under the corrected prompt is unresolved
  and is a G3 halt condition at 4B too.

## Progress

- G1 CPU prep DONE (commit `0624e06`): `v9_4b_masked_{r16,r64,lr2e4}`
  configs/notebooks (1,750 steps), `v9_4b_preflight` smoke (25 steps, peak
  memory + steps/sec prints), base-only benchmark notebook, validator/layout/
  staging updates, benchmark BASE fail-loud, masked-tokenizer tests re-pointed
  at the 4B snapshot and passing against it.
- Training dataset `uxie2000/lorallm-v8-4b` created via
  `scripts/stage_kaggle_dataset.py` (8 files, manifest-verified, `ready`).
- G2 smoke kernel `uxie2000/lorallm-v9-4b-preflight`: COMPLETE, `ok: true`.
  Peak CUDA memory 9.30 GB (no OOM, no FP32 blowup on T4), 25 steps in
  240.7s (9.6 s/step -> ~4.7h projected per 1,750-step arm), trainable
  21,233,664 params (1.95x the 2B r16 count of 10,911,744), loss finite and
  decreasing (1.690 -> 1.172 over the logged points). G2 PASS.
- Probe2 (`lorallm-v8-probe2-tool-diagnostic`): DELETED 2026-12-09 while
  still QUEUED. It diagnosed a frozen 2B artifact on pre-fix data; the G3
  stock-4B benchmark tests the same halt condition (`tool_valid` ~0) on the
  actual shipped model/data, so probe2 could not change any decision.

## Next (gated, in order)

G3 stock-base benchmark (custom held-out sets + frontier-lite suite, see
`docs/code_review_2026-12-09.md` follow-ups) -> G4 masked control -> G5
capacity arms -> G6 soup -> G7 deployment gates. No full arm launches until
G3 passes. Frontier-lite suite implemented (`scripts/frontier_lite.py`, 841 items —
643 when GPQA skips gated; ~45-75 min per checkpoint on T4): MMLU-Pro
subset 180, GPQA Diamond full 198 (gated — needs HF terms acceptance or
drop, never mirror; runner records skipped_gated), GSM8K canary 60,
AIME 2026 + HMMT Feb 2026 (63), LiveCodeBench latest-60, HumanEval+ 80,
IFBench 100, BFCL-lite prompt-mode 100 (40+30+30). Custom-gates G3 kernel
(`lorallm-v9-4b-benchmark`) and frontier kernel
(`lorallm-v9-4b-frontier-lite`, dataset v2) both RUNNING concurrently.
