# v9_4b build status

**PIVOT DESIGN COMPLETE. NOTHING LAUNCHED.**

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

## Next (gated, in order)

G1 CPU prep (builder/configs/validators/staging fixes) -> G2 Kaggle smoke
(~25 steps, memory/step-time/trainable-count) -> G3 stock-base benchmark ->
G4 masked control -> G5 capacity arms -> G6 soup -> G7 deployment gates.
No Kaggle launch without the previous gate passing.
