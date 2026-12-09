# 4B pivot design — v9_4b (2026-12-09)

## Decision

The operator lifted the 2B-only restriction and picked 4B as the main model size.
The 2B line (v8 trained, v9 masked arms prepared at commit `17872e0`) is frozen:
nothing in it launches. This design covers the rebound: retrain the same recipe
(decontaminated v8 data, masked loss) on a ~4B base, gated at every step.

## Base selection (research-backed, conditional)

**Pick: `huihui-ai/Huihui-Qwen3.5-4B-abliterated`** — same hybrid architecture,
tokenizer family, non-think fine-tune, and text-only processing as the working
2B base. **Flip target: `Qwen/Qwen3.5-4B` official** if the abliterated build
loses ≥5pp on general gates or ≥5pp on tool accuracy in the stock-base gate
(G3), or if weight-renaming breaks loading (G2). Dense Qwen3-4B-Instruct-2507
is the training-risk hedge (fails the 32K deployment target on arithmetic).
Gemma 4 E4B rejected (5.0GB+ GGUF, 17GB bf16 LoRA > T4, PLE traps).

Key numbers (primary sources; see research notes in git history):

- Params: 4.54B checkpoint (official 4.66B minus MTP 0.12B); text LoRA loads
  the 4.21B language model. Apache-2.0.
- Benchmarks (official cards): 4B vs 2B — MMLU-Pro 79.1 vs 66.5 (thinking),
  GPQA 76.2 vs 51.6, IFEval 89.8 vs 78.6, GSM8K 85.3 vs 59.0 (base tables).
- Training: Unsloth guide lists Qwen3.5-4B bf16 LoRA at ~10GB VRAM (2B: 5GB,
  9B: 22GB) — fits a Kaggle T4 (16GB). Step time plan 2.2–2.6× the 2B run.
- Deployment (Q4_K_M ≈2.8GB abliterated / 3.01GB official, Q8 KV mandatory):
  32K ≈4.0–4.5GB total (comfortable), 64K stretch, 128K no. Q5_K_M is the
  recommended shipping quant at 32K if the memory log confirms headroom.
  Measured family speed: ~32 tok/s at Q8_0 on a 3050-class card.

## G0 — artifact identity (DONE 2026-12-09, CPU)

- Tokenizer: 2B vs 4B token-ID identical on 250 sampled rows (vocab 248,077,
  EOS `<|im_end|>` 248046 both). Dataset text transfers unchanged.
- 4B `config.json`: vocab 248,320, 32 layers, hidden 2560, tied embeddings,
  ctx 262,144 — same eos_token_id quirk (248044) as 2B. No action.
- Template: 4B ships `chat_template.jinja` as a separate file (7,756 bytes vs
  our pinned 7,755). The only semantic difference is the generation-prompt
  condition: ours emits the closed empty think block when `enable_thinking`
  is true/undefined-negated differently — concretely, renders are identical
  when `enable_thinking` is passed explicitly (true or false), and differ only
  when it is **undefined** (ours: closed, theirs: open).
  **Deployment discipline (mandatory):** always serve with our pinned template
  (`--chat-template-file`) and explicit `enable_thinking=false`. Never let a
  GGUF-embedded template decide.
- Tensor-header diff (A vs official B) NOT done; the G2 smoke load covers it
  empirically (renamed-weight loading failure would surface there).

## Naming (no collisions with frozen 2B arms)

- Arms: `v9_4b_masked_r16` (control), `v9_4b_masked_r64`, `v9_4b_masked_lr2e4`
- Builder: `scripts/build_full_notebook_v9_4b_masked.py` (new; frozen
  `build_full_notebook_v9_masked.py` untouched). New builder transforms must
  assert ≥1 hit per replacement — no silent no-ops.
- Kaggle dataset: `uxie2000/lorallm-v8-4b` (staged via
  `scripts/stage_kaggle_dataset.py`, manifest-verified).

## Gates (nothing launches until the previous gate passes)

- **G1 CPU preparation.** Builder + 3 configs/notebooks; validate_notebook
  profiles/pins; check_input_layout entries; stage script bakes
  `scripts/masked_dataset.py` into training pins; benchmark BASE fails loud
  without env; benchmark notebook pins aligned (transformers 5.17.0, trl
  1.15.0, peft 0.22.0, unsloth 2026.11.12) and manifest required (not optional);
  masked-tokenizer tests re-pointed at the 4B snapshot and *run*, not skipped.
- **G2 Kaggle smoke (T4, ~25 steps).** Real masked path end-to-end.
  Pass: no OOM at batch 2 (pre-approved fallback micro-batch 1×16, same
  effective batch/steps), finite loss, trainable count in the expected band
  (~1.5–2× the 2B r16 figure), peak VRAM and sec/step recorded → projected
  arm hours vs the ~30 GPU-h/week quota computed before any full run.
  This gate also resolves the T4 FP32-forcing risk (4B FP32 weights would be
  16.8GB > T4; the 16-bit storage path must hold in practice).
- **G3 Stock-base benchmark.** Untuned 4B base on the full held-out sets
  (320/200/120) on T4, manifest-verified. Pass: benchmark path proven at 4B;
  A-vs-B flip check if official is also run; **if `tool_valid` is again ~0
  for the untrained base, halt — the scorer/prompt (probe anomaly) is the
  suspect, not training**, and no training quota is spent until diagnosed.
- **G4 Masked control (r16, 5e-5, 1,750 steps).** Pass: beats stock 4B base
  by more than the pre-registered MDE, no behavior gate regresses below base.
- **G5 Capacity arms, sequential:** r64, then LR 2e-4 (lora_alpha stays 32 in
  both — recorded confound). Combining wins needs a fourth approved run.
- **G6 Soup.** Within winning arm only, top-k checkpoint average; keep only
  if better than best single by >MDE.
- **G7 Deployment.** Build the missing merge/export tooling (code review I1):
  merge on T4/CPU → BF16 master scored on Kaggle → Q4/Q5 GGUF scored locally
  at 32K with Q8 KV, our template, explicit `enable_thinking=false`, measured
  fit + tok/s. Ship only what fits with headroom.

## Risks retained from the 2B line

- Probe anomaly unresolved: 2B checkpoint-1400 scores `tool_valid` 0.000 even
  with the corrected prompt (error-template output). G3 exists partly to catch
  whether this is scorer/prompt or training before 4B training spend.
- Held-out sets, even decontaminated, remain templated (code = expression
  evaluation, long_context ~170 tokens). Scores are same-prompt relative
  evidence with CIs/MDE, not general-ability claims.
- Checkpoint disk/download at 4B: adapter-only staging (already in
  `stage_kaggle_dataset.py`); r64 five-checkpoint pool is ~2.4–3.1GB on
  Kaggle disk — download adapter files only.

## Non-goals

- No 9B/MoE, no paid services, no harness, no persona.
- No launching frozen 2B arms.
- No stacking changes: base, loss, and capacity are separated by the control
  arm (attribution within-4B only; 4B-vs-v8 comparisons confound base+loss
  and must be labelled as such).
