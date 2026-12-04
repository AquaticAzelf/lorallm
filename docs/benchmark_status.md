# Benchmark status — 2026-12-04/05

## Kaggle result (verified)

Full run `uxie2000/lorallm-2073-step-full-training-run` = **COMPLETE**.
`.superpowers/kokomi-pi/training-output/kaggle_full_result.json`:
`ok: true`, 2,073 steps, GPU Tesla T4, all 10 checks true (adapter saved,
best checkpoint loaded, BF16 flag recorded, EOS present, eval never trained,
GPU detected, loss finite/decreasing, no OOM, template parses).
Best checkpoint = **2050** (eval_loss 1.26479), final = 2073.

Artifacts copied locally to `.superpowers/kokomi-pi/training-output/`:
`adapter_best/`, `trainer/checkpoint-1900..2073/`, `kaggle_full_result.json`.

## Local held-out comparison — DONE (100 cases)

Per-category cross-entropy, FP16 base + LoRA loaded with Unsloth layout.
Files: `docs/benchmark_local_result.{base,adapter_best,checkpoint_2050,checkpoint_2073}.json`

| category | base | ckpt 2050 | adapter_best | ckpt 2073 |
|---|---:|---:|---:|---:|
| ALL | 2.4758 | 1.4859 | 1.4859 | 1.4860 |
| general | 1.6601 | 1.1523 | 1.1523 | 1.1523 |
| identity | 3.0237 | 1.8935 | 1.8935 | 1.8931 |
| memory | 3.4164 | 1.6727 | 1.6727 | 1.6729 |
| tool_calls | 2.7560 | 0.6713 | 0.6713 | 0.6713 |
| affection | 2.8426 | 1.8718 | 1.8718 | 1.8715 |
| casual | 2.8864 | 1.9096 | 1.9096 | 1.9097 |
| research | 2.9191 | 1.9662 | 1.9662 | 1.9658 |
| corrections | 2.8427 | 1.5861 | 1.5861 | 1.5865 |
| documents | 2.8706 | 1.9280 | 1.9280 | 1.9286 |
| ambiguous | 2.7848 | 1.7874 | 1.7874 | 1.7879 |

Verdict: clear improvement everywhere, no regression. Tool calling improved
most (2.76 -> 0.67). Best checkpoint 2050, adapter_best, and final 2073 are
effectively identical, so checkpoint selection is stable.

Generated samples (10 rows): base claims to be Qwen3.5; adapter does not,
mentions Azelf 3x, emits a valid `{"tool": ..., "arguments": ...}` envelope
where base emits none. Samples:
`docs/benchmark_local_result.{base,adapter_best}.samples.json`.

## Official tasks — RUNNING (background `sh_240ac7968001b9DmQlFUYP0fqz`)

1. Merged best adapter into FP16 at `.superpowers/kokomi-pi/merged-fp16`
   (done, 4.4 GB `model.safetensors`).
2. `harness/benchmark/run_official.ps1` — lm_eval 0.4.13, `--limit 100`,
   tasks: 5 MMLU subjects + arc_easy, hellaswag, winogrande; base vs merged.
   Uses `lm_eval run` subcommand and `--device cuda:0` separately (0.4.x API).
   Outputs under `docs/official_benchmark/{base,merged}`.

Smoke test passed: ARC-Easy 10 examples, acc 0.80 on base.

## Important fixes already made

- Adapter must be loaded with Unsloth module layout + `get_peft_model` +
  `set_peft_model_state_dict`; plain `AutoModelForCausalLM` +
  `PeftModel.from_pretrained` silently leaves the adapter unapplied
  (identical losses).
- Text encoding must use `getattr(tok, "tokenizer", tok)`; the Qwen3.5 vision
  processor treats positional text as images.
- Loss computed manually (logits.float() + cross_entropy) to avoid Unsloth's
  fused-loss autocast crash.
- Load **exactly one** FP16 model per process. Loading base then a second copy
  on the 6 GB card forces layers onto the meta device -> NaN loss and `!!!!`
  output. Runner now asserts `meta_params == 0` before evaluating.
- Early NaN/`!!!!` files were overwritten by clean full runs.

## V2 dataset baseline (2026-12-04)

The v2 training set is built and validated on branch `dataset-v2`: 11,500
train / 140 held-out eval, 12/12 gates, 101 tests. The v2 scoring harness
(`harness/benchmark/eval_v2.py`) and the base baseline are done. Base baseline
on the 140 v2 cases: identity_pass 0.028, intrusion 0.000, false_denial 0.000,
tool_stop 0.000, tool_calls 0.000. The base fails identity and emits no tool
envelopes, as expected; the trained v2 adapter must beat these. Raw baseline:
`docs/benchmark_v2_base.json`. The old v1 100-case numbers in
`docs/benchmark_final_report.md` stay as historical record.

## No Kaggle action

Nothing further submitted without explicit user approval.
