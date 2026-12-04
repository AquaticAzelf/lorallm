# V3 build + run status — 2026-12-05

**V3 is BUILT, SMOKED and SUBMITTED. Kernel version 2 is RUNNING (internet on).**

- Kernel: `uxie2000/lorallm-v3-full-training-run`
  https://www.kaggle.com/code/uxie2000/lorallm-v3-full-training-run
- Dataset: `uxie2000/lorallm-v3` (private), nested layout verified:
  `configs/kaggle_full_v3.json`, `scripts/qwen35_chat_template.jinja`,
  `data/final_v3/train.jsonl`, `data/final_v3/eval.jsonl`.
- Config: `configs/kaggle_full_v3.json` — 1,750 steps, 2 epochs, 16-bit LoRA
  r16/α32/dropout 0.05, LR 5e-5, non-thinking, frozen base.
- Notebook: `notebooks/kaggle_full_v3.ipynb` (byte-identical to its builder,
  static validation ok, sha256 `6a2f358fe08e`).
- Local smoke: `ok: true`, all six checks true, loss 1.44 → 0.94.
- Data: 14,000 train / 140 eval / 120 identity probe; 15/15 validation gates.

## Data mix

general 4,900 · identity 1,700 · tools 2,900 · reasoning 1,600 · capability 1,100
(WebInstruct 400, natural_reasoning 350, SmolTalk2 science 150 no-MCQ, Tulu3 100,
GSM8K 100) · instruction 900 · truthful 900.

## Monitor

Automation `aut_242996856001StcAqw8e4YU4fa` checks the v3 kernel every 20 minutes,
appends to `C:\Users\Azelf\Documents\lorallm\.superpowers\kaggle-v3-monitor.log`,
and downloads output to `.superpowers\kaggle-v3-output` on COMPLETE.

## Next steps when the run finishes

1. Confirm `kaggle_full_v3_result.json` is `ok: true`, all checks true.
2. Score v3 on the 140 eval + 120 identity probe; compare to v2 (and to
   `docs/benchmark_v2_base.json`).
3. Reject if identity <0.90, tool schema <0.97, general gate drops >2 points, or
   stop behavior <0.95.
4. Merge best adapter to FP16; build Q4_K_M GGUF; benchmark FP16 vs Q4.

## Notes

- CC-BY-NC-4.0 (natural_reasoning) is private/non-commercial only; not
  redistributed.
- No Kaggle submission happens without explicit approval; v2 and v3 are the only
  kernels in the account.
