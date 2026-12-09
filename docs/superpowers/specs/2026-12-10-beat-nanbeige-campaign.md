# Beat-Nanbeige campaign — tactic stack (2026-12-10)

## Objective and honest victory definition

Target to beat: **stock Nanbeige4.3-3B** (looped transformer, 4.17B total,
AA Intelligence Index 15, highest open-weights under 20B).

Victory is defined in the regime we ship in, measured head-to-head:

1. **Our behavior gates** (320 eval + probe): trained Qwen4B must beat stock
   Nanbeige on tool_valid (with grammar, syntactic validity is structural),
   error_recovery, multi_part, honest_limits, stop_ok.
2. **Deployment on the operator's RTX 3050 6GB:** 32K context fit, tok/s,
   and tool-call latency. Qwen3.5-4B KV is 32 KiB/token vs Nanbeige
   176 KiB/token — at 32K/Q8-KV that's ~0.6GB vs ~2.9GB.
3. **Frontier-lite (non-thinking, greedy):** minimize the gap to stock
   Nanbeige; win where tactics allow (formats, tools, verifiable subsets
   with RL/TTS). Raw thinking-mode lab numbers (GPQA 89.4, AIME 95.1) are
   NOT promised — no free-compute recipe credibly closes a base-model
   distillation+RL gap of that size, and claiming otherwise would be lying
   with our own gates. Every tier below is gated by paired comparison
   (McNemar/bootstrap) against the previous tier, never by vibes.

Fallback system option if capability tiers plateau: ship trained Qwen4B
as the tool/context model + stock Nanbeige GGUF for hard reasoning
(manual switch, no harness). That combination beats either alone in its
regime.

## Tactic stack (ordered, each gated)

### Tier 0 — Masked SFT control (RUNNING)

`v9_4b_masked_r16` on Kaggle (smoke-proven: 9.3GB peak, 9.6 s/step).
Gate: beats stock Qwen4B base (custom eval 0.375 / general 0.210 floor)
by >MDE on custom gates + frontier-lite paired comparison vs Nanbeige N1/N2.

### Tier 1 — Capacity + optimizer A/Bs (prepared, launch after Tier 0)

- r64 arm and LR 2e-4 arm (already built, frozen names `v9_4b_masked_*`).
- LoRA+ (lr_B = 4-8x lr_A param groups) combined with rsLoRA r128: one new
  arm `v9_4b_masked_loraplus_r128`, builder pattern like masked arms.
  Gate: >= +1pt semantic paired win vs control, or parity in <=60% steps.

### Tier 2 — Nanbeige-as-teacher distillation (the big lever available)

Use stock Nanbeige4.3-3B (open weights, Apache-2.0) as a *free local teacher*
on Kaggle T4: generate answers for (a) our 13,100 prompts, (b) verifiable
math/code/MCQ prompts with known answers. Keep only outputs that pass our
mechanical gates / exact verifiers; train Qwen on the verified traces
(non-thinking outputs to match deployment). Prerequisite: N1 load probe +
N3-style LoRA smoke is NOT needed for the teacher (inference only), but
dataset re-render is not needed either — teacher consumes our prompts
rendered in *its* template, student trains on *our* ChatML renders of the
same (user, verified-answer) pairs.
Gate: frontier-lite + custom gates paired win vs Tier 0/1 winner.

### Tier 3 — Self-improvement (rejection sampling)

Generate k answers from the current Qwen with verifiers on hard verifiable
prompts; keep verified-correct; retrain. <=3 rounds, >=50% original data,
diversity check. Gate: >MDE on general/frontier verifiable subsets.

### Tier 4 — Preference tuning (DPO, length-normalized)

Pairs mined from Tiers 2-3 (chosen verified, rejected sampled-wrong),
matched length, SFT NLL anchor. Gate: length-controlled paired win,
no verbosity inflation. (Evidence warning: at 1.5B SFT beat DPO in one
controlled study — gate hard, discard if negative.)

### Tier 5 — RLVR/GRPO pilot (LoRA, short completions)

Unsloth GRPO path for Qwen3.5 (verify text-only rollout path first).
Reward = semantic only (tool exact-match, arg F1, math/code pass), since
grammar (Tier D) absorbs format reward. ~300 steps, 2-8 GPU-h.
Gate: verifiable subsets up >MDE, behavior gates flat, random-reward
control arm required before claiming RL caused gains.

### Deployment stack (parallel, no training GPU)

- **Grammar-constrained tool decoding** in llama.cpp (JSON-schema->GBNF):
  tool_valid syntactic ~100% for supported schema subset. Bench Exp A:
  unconstrained vs grammar on held-out tool prompts (semantic accuracy
  must not drop >0.5pt, tok/s hit <=20%).
- **MTP graft:** stitch official Qwen3.5-4B `mtp.*` tensors into the merged
  abliterated fine-tune, `--spec-type draft-mtp` in llama.cpp. Speed only
  (lossless), bench acceptance/speedup on 3050 (Exp B). If graft fails,
  official-base SFT run is the fallback noted in the pivot design.
- **Adaptive verifier retry:** validate tool calls programmatically;
  resample/repair <=2 times only on failure (not always-on self-consistency).
- **Quant ladder:** Q5_K_M (imatrix, domain-calibrated) ship target at 32K;
  Q4_K_M if memory demands. Gate each quant on the same held-out sets.
- **Prefix-cache discipline:** `-np 1`, volatile content last, Q8 KV mandatory.

### Rejected with evidence (do not revisit without new evidence)

- Full fine-tuning resident on T4: 64GB of states for 4B — arithmetic impossible;
  offloaded variant deferred unless a capacity gap is proven.
- Looped retrofit of Qwen: no Gated-DeltaNet implementation, no llama.cpp path,
  looped 1.7B still trails dense 4B in the literature. (Nanbeige IS the looped
  model — adopt-or-distill from it, don't retrofit.)
- Diffusion LM adaptation: >=55 GPU-h and quality collapse at few steps.
- Embeddings `modules_to_save`: 635M tied params, no evidence needed.
- Always-on self-consistency N=5: latency + harm rate on 6GB card.

## Sequencing / quota

Tier 0 (~5h) -> Tier 1 arms (2x~5h, sequential) -> Tier 2 generation
(~2-4h) + retrain (~5h) -> Tier 3 (~5h/round) -> Tier 4 (~3h) -> Tier 5
pilot (2-8h). Deployment exps run on the operator PC between Kaggle runs
(announce first). Total campaign is multi-week at ~30 GPU-h/week; each
tier stops if its gate fails, and the best-so-far checkpoint is always
the shippable artifact.
