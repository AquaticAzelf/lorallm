# Benchmark status — 2026-12-04/05

## Kaggle result (verified)

Full run `uxie2000/lorallm-2073-step-full-training-run` = **COMPLETE**.
`docs/../.superpowers/kokomi-pi/training-output/kaggle_full_result.json`:
`ok: true`, 2,073 steps, GPU Tesla T4, all 10 checks true (adapter saved,
best checkpoint loaded, BF16 flag recorded, EOS present, eval never trained,
GPU detected, loss finite/decreasing, no OOM, template parses).
Best checkpoint = **2050** (eval_loss 1.26479), final = 2073.

Artifacts copied locally to `.superpowers/kokomi-pi/training-output/`:
`adapter_best/`, `trainer/checkpoint-1900..2073/`, `kaggle_full_result.json`.

## Running now (background shell `sh_24005ac4a001WCT11UdkZ54pJz`)

`harness/benchmark/run_local_benchmark.py --generate --limit 10`
- 10-row smoke of the corrected comparison harness.
- Variants: base, adapter_best, checkpoint_2050, checkpoint_2073.
- Per-category cross-entropy (manual CE, avoids Unsloth fused-loss autocast bug)
  plus 30 generated samples per variant.
- Writes `docs/benchmark_local_result.json` (overwrites the earlier invalid
  run where the adapter was not applied).
- Expected: a few minutes. If it passes, rerun **without** `--limit` for all
  100 held-out cases (previous full run took ~15 min).

## Update: smoke verified adapter is applied

10-row smoke results: base ALL 2.5973, checkpoint_2050 ALL 1.4707.
adapter_best and checkpoint_2073 returned NaN in the combined process due to
GPU offload/meta-device issues, not bad weights (checked: 0 NaN/Inf tensors).
Fix: run each variant in its own process with `--only <variant>`.

Base full 100 results (`docs/benchmark_local_result.base.json`): ALL 2.4758;
general 1.6601; identity 3.0237; memory 3.4164; tool_calls 2.7560;
affection 2.8426; casual 2.8864; research 2.9191; corrections 2.8427;
documents 2.8706; ambiguous 2.7848.

Now running in background (`sh_24041ddd60011elCUoLfJTRjOZ`): full 100-case
runs for checkpoint_2050, adapter_best, checkpoint_2073, separately.

## Then (after GPU is free)

1. `harness/benchmark/merge_adapter.py` — merge best adapter into local FP16
   copy at `.superpowers/kokomi-pi/merged-fp16` (~2-3 min).
2. `harness/benchmark/run_official.ps1` — lm_eval 0.4.13 tasks
   `mmlu,arc_easy,hellaswag,winogrande`, `--limit 100`, base vs merged adapter
   (~15-30 min plus dataset downloads). Outputs under `docs/official_benchmark/`.

## Important fixes already made

- Adapter must be loaded with Unsloth module layout + `get_peft_model` +
  `set_peft_model_state_dict`; plain `AutoModelForCausalLM` + `PeftModel.from_pretrained`
  silently leaves the adapter unapplied (identical losses).
- Text encoding must use `getattr(tok, "tokenizer", tok)`; the Qwen3.5 vision
  processor treats positional text as images.
- Do not claim benchmark results until `docs/benchmark_local_result.json` shows
  base and adapter losses differ.

## No Kaggle action

Nothing further submitted without explicit user approval.
