# v9_4b build status

**G1 COMPLETE. G2 SMOKE QUEUED ON KAGGLE.**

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
- G2 smoke kernel `uxie2000/lorallm-v9-4b-preflight`: QUEUED.
- Probe2 (`uxie2000/lorallm-v8-probe2-tool-diagnostic`): still QUEUED.

## Next (gated, in order)

G2 smoke verdict (OOM? peak VRAM, sec/step, trainable count) -> G3
stock-base benchmark -> G4 masked control -> G5 capacity arms -> G6 soup ->
G7 deployment gates. No full arm launches until G2/G3 pass.
