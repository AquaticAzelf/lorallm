# v9_4b build status

**Gates G0–G4 complete; Tier-8final COMPLETE ok:true (see tail).**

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

## Candidate watch: Nanbeige4.3-3B (2026-12-10)

Released 2026-12-08/09. Looped Transformer (22 layers x `num_loops=2`), 3B
non-embedding / 4.17B total (untied 166k vocab embeddings), Apache-2.0,
524K context claimed, text-only. Independent AA score: Intelligence Index
15 — highest open-weights model under 20B total parameters (median tiny
class: 4). Lab-reported thinking-mode: GPQA 89.4, AIME 2026 95.1, HMMT
82.8, LiveCodeBench 80.2; non-thinking mode still leads ≤4B thinking
baselines on the lab subset. Built with on-policy distillation from its
33B sibling between SFT and RL.

Blockers before any pivot: (1) custom `NanbeigeForCausalLM` (auto_map,
trust_remote_code) — Unsloth/TRL training support unproven; (2) KV cache
176 KiB/token f16 (32K = 5.5 GiB f16, 2.92 GiB Q8) — on 6GB the realistic
context is 16K@Q8-KV or 32K@Q4-KV with Q4_K_M weights (2.60 GiB);
(3) looped compute ~2 passes/token, no published tok/s; (4) tokenizer/
template/tool-format completely different — dataset re-render required;
(5) EN/ZH only evaluated; lab benchmarks one day old.

Evaluation gates: N1 load test on T4 via transformers (custom code) +
native-template generation. v1/v2 probe runs: model loads under BOTH
transformers and Unsloth (load_ok true, 4.3s), but generation crashed on
every item in probe code (`BatchEncoding.shape` — slow-tokenizer return
type, not a dict subclass). Fixed in `e57b3ac` with regression test;
probe v3 RUNNING. N2 stock frontier-lite subset vs Qwen3.5-4B stock
with paired comparison; N3 20-step LoRA smoke. Pivot only if N1+N3 pass AND
N2 shows a large paired win (non-thinking). Qwen3.5-4B path (smoke-proven)
remains the fallback.

## Candidate watch: Loyal 6GB (2026-12-16)

27B ternary (Qwen3.8-27B base, TQ1_0 decoder 5.13GB + Q3_K head + Q2_K embeds =
6.16GB GGUF), Apache-2.0, claimed 262K ctx, thinking + tool calls, first
checkpoint (still training). Vendor-reported: BFCL v4 75.0 / IFBench 75.9 /
tau3-bench 84.2 vs its 16-bit base 70.8/71.0/72.8 (tau2 run used weights
expanded to BF16 — not pure GGUF runtime). Caveats: weights ALONE are 6.16GB,
so NOT fully resident on a 6GB GPU (card admits lowering ctx / partial
offload); needs PATCHED llama.cpp (rotated basis) — not stock b13145.
Not trainable by us (27B ternary QAT far beyond Kaggle T4). Optional
post-Dec-19: Kaggle T4 messy/frontier comparator (~2 GPU-h; 16GB VRAM fits
weights+KV). Watch only; 4B plan unchanged (trainable + truly resident).

## Next (gated, in order)

G3 custom-gates stock-base benchmark COMPLETE (`lorallm-v9-4b-benchmark`):
eval 0.375, general 0.210, probe 0.767; tool_valid 0.000 (stock base invents
page contents instead of emitting envelopes — the format SFT must teach),
stop_ok 1.000, no_tool_restraint 1.000. Benchmark path proven at 4B.
G3 frontier-lite COMPLETE (stock base, non-thinking greedy, wall 3.56h —
HF generation on T4 is far slower than the ~1h estimate): MMLU-Pro 0.394
(35% unparseable), GPQA skipped_gated, GSM8K 0.267 (truncation-dominated),
AIME 2026 0.100, HMMT 0.000, LiveCodeBench 0.183, HumanEval+ 0.488,
IFBench strict 0.130, BFCL-lite 0.640 (irrelevance 0/30). The abliterated
stock base is weak non-thinking; training has large headroom.
G4 masked control training COMPLETE (`lorallm-v9-4b-masked-r16`, ok,
1,750 steps, loss 1.823 -> 0.554, checkpoints 200/1200/1400/1600/1750).
Control ranking COMPLETE: winner checkpoint-1750 (weighted 0.523, plateau
from 1400). Full winner vs stock floor: eval 0.631 vs 0.375, general 0.425
vs 0.210, probe 0.925 vs 0.767. Weak spots: tool_valid 0.300 (JSON shape
learned, tool names invented per tool — e.g. `fetch_url_contents`,
`memory_remember_fact`), error_recovery 0.400 (often emits a fresh envelope
instead of the error sentence), general_ability eval 0.025 (fake-turn loops
+ refusal leakage on short arithmetic), multi_part 1.000 is scorer-keyword
inflation (canned recitation) — do not celebrate it. Tier-1 r64 arm COMPLETE (`lorallm-v9-4b-masked-r64`, ok, 1,750 steps, loss
1.824 -> 0.558; ranking COMPLETE 2026-12-12 (tie, no win) — GPU quota exhausted 2026-12-10:
32.74h used of 30h, refresh 2026-12-12T00:00Z). Frontier-lite on control
winner (`lorallm-v9-4b-frontier-control`) COMPLETE 2026-12-10 but **INVALID**:
its scores are byte-identical to stock on all 8 benchmarks (217/643, all 40
sample outputs identical) because the transformers-first loader silently
failed to load the Unsloth-trained adapter (PEFT "missing adapter keys"
warning; checkpoint keys carry `language_model`, no `.default`; B stayed
zero-init). ~3.9 GPU-h spent re-measuring stock. Loader fixed in
`scripts/frontier_lite.py` (Unsloth-first when an adapter is present,
missing-key warnings raise, `_assert_adapter_loaded` lora_B guard, optional
`--load-4bit`); local 4-bit smoke on the RTX 3050 PASS (peak 4.16GB, adapter
emits the proper `search_web` envelope vs base prose). Rerun bf16 on Kaggle
after the 2026-12-12 quota reset with restaged scripts; output downloaded to
`.superpowers/kaggle-v9-4b-frontier-control-output/`. CPU prep during the outage:
`scripts/merge_adapter.py` (streaming tensor-wise merger, verified) and
`scripts/tool_grammar.py` (JSON-schema + GBNF for constrained tool
decoding). Local backup of the full Qwen3.5-4B-abliterated snapshot
(9.1 GB) completed 2026-12-10. Frontier-seed pilot
(`data/seed_frontier_v1.jsonl`, 240 rows, zero held-out overlap, verified)
is merged into the Tier-2 data build (`scripts/build_v9_4b_data.py`):
`data/final_v9_4b/` train = 14,090 rows (990 seed accepted, 0 collisions),
masked examples 15,650 -> 1,958 steps at batch 16. Parameterized
`validate_v8.py --config configs/dataset_v9_4b.json --data-dir
data/final_v9_4b` PASS (seed multi_part envelope exception), contamination
audit vs merged train exit 0. Frontier-on-control COMPLETE but invalid; see
loader-bug note above — rerun queued after quota reset. CPU prep during outage also
added `scripts/merge_adapter.py` + `scripts/tool_grammar.py` (verified).
Self-generation pilot COMPLETE 2026-12-10 (local RTX 3050 4-bit, announced;
plan `docs/superpowers/plans/2026-12-10-selfmod-verified-loop-plan.md`,
script `scripts/selfgen_pilot.py`): 240 fresh tool prompts (24/tool, known
intended envelopes) from checkpoint-1750 -> **94 kept rows** in
`data/selfgen_v1.jsonl` passing strict schema + argument grounding, 0
train/held-out collisions (independent re-check clean). Per-tool keeps:
memory_remember 19/24, web_fetch 15, find_text 14, current_time 10,
read_url_content 10, notes_read 8, search_web 8, notes_write 6,
memory_recall 4, summarize_url_content **0/24**. Rejects dominated by
invented tool names (`note_read`, `memory_check`, `fetch_url`, ...) and
34 non-JSON. Verifier deliberately NOT loosened (operator quality bar):
weak/zero tools get assistant-authored seed rows next, self-gen keeps are
consolidation data for a future tier. Teacher loop next: no cmake/MSVC
locally — prebuilt llama.cpp Windows binary needed before Nanbeige N1.
Seed-v3 + Tier-3 COMPLETE 2026-12-10: three assistant-authored slices
(750 rows: summarize 250, memory/notes 250, search/read/current_time 250;
central re-check 0 problems/0 overlap) merged by
`scripts/build_tier3_data.py` into `data/final_tier3/` train = 14,934
(844 extra accepted, 0 collisions), masked 16,494 -> 2,062 steps;
Deployment/teacher/creation history (condensed 2026-12-14; details in git log):
- Teacher loop local N1 PASS (llama.cpp b13145 + Nanbeige Q4_K_M sha256 verified);
  teacher pilots 114 math/code + 45 thinking + 56/84 strict-format kept (verifiers
  never loosened; weekday/compound-interest teacher-weak, brute verifier catches).
- Tiers 2-22 built sequentially (frontier seeds, selfgen 94 strict rows, seed-v3 750,
  teacher, longctx 160, multilingual es/zh/ar 750, multi-turn 143, programmatic IF 144,
  thinking/code v2-v3, SVG/Three.js/OpenSCAD, SQL/Mermaid, HTML/agentic, terminal/repo
  executed rows, long-doc QA+abstention, frontend) — every tier validator PASS +
  contamination audit 0; Tier-22 = 17,753 rows / 2,518 steps (arm queued). Full
  per-tier builder scripts in scripts/build_tier*_data.py.
- Deployment proof: control merged Q5_K_M GGUF 2.88GB; 32K Q8-KV 4,376MiB, 24-39 tok/s;
  16K/32K needles correct; 128K PROVEN (124,611 prompt tok, 50% depth, server
  thinking-off; attempts 1-2 inconclusive by design). Grammar coupled per-tool GBNF
  (dropped-limit bug fixed, live proof). Self-consistency voting REJECTED (7/16 vs 9/16).
  Strata/Basalt rejected (MoE caching; Basalt Blackwell-only).
- Colab: bridge verified 2026-12-11 (T4 probe PASS, smoke PASS, 10-step LoRA rehearsal
  PASS float32-fallback); inference FIXED (free prior models, copy frontier generate).
- Results recap: control frontier VALID 221/643; r64 tie, no win; Tier-5 ckpt-1800
  eval .772/general .570/tool_valid .600/error_recovery .900 + frontier 259/643;
  Tier-6b ckpt-2158 eval .641/general .445/tool_valid .675/error_recovery .325.
  Messy-check DONE locally (3050): Tier-5 27/30, Tier-6b 26/30 — generality
  holds. Tier-6b frontier VALID 231/643=.359 (GSM8K .117@9/60 parsed =
  format dilution; MMLU-Pro parse up). Tier-7b COMPLETE, winner ckpt-2200
  (eval .806, error_recovery 1.000, tool_valid .750); frontier RUNNING.
  Tier-7b frontier VALID 237/643=.369 (GSM8K 30/60 parsed, partial restore).
  Tier-8final all-stack on OFFICIAL Qwen base (Tier-22 minus audit-bad/extras +
  repairs; 16,845 rows / 2,414 steps) TRAINED COMPLETE ok:true 2026-12-15 (finished
  over quota; checkpoints 200/2000/2200/2400/2414). Adapters-only download, ranking
  inputs staged + dataset READY (18 files verified) + ranking pack ready (official
  base); push ranking kernel at 2026-12-19 refresh (quota 0.00h at completion).
- **Tier-8final++ ranking COMPLETE 2026-12-21:** winner **checkpoint-2544**
  (screen tie .625 with 2400; then 2200/2000 .614, 200 .500); full: eval **.781**
  (tool_valid .750, error_recovery 1.000, general_ability .250, honest_limits
  .525, identity .750, stop_ok 1.000), general .480, probe .875. vs Tier-8final
  (.744/.800/.125/.700, probe .808): eval/general_ability/probe up, tool_valid
  slightly down. Messy (decider for math hole) + frontier pending; quota 0.47h,
  refresh 2026-12-26.
- **PAUSE DECISION 2026-12-21 (operator exams): Tier-8final SELECTED as best.**
  ++ NOT promoted: tool_valid regression (.750 < .800), frontier unmeasured,
  messy unmeasured — fails promotion rule (frontier ≥293 AND messy math fixed).
  ++ retained on Kaggle only as documented negative result; local ++ deleted.
  Project paused; resume via handoff Next-launches.
- **Tier-8final ranking COMPLETE 2026-12-20:** winner **checkpoint-2400** (screen:
  2400 .642 > 2414/2200 .636 > 2000 .585 > 200 .574); full: eval **.744**
  (tool_valid .800, error_recovery 1.000, honest_limits .700, identity .675,
  stop_ok .850), general .500, probe .808. vs Tier-7b (.806/.505/.750/1.000) /
  Tier-5 (.772/.570/.600/.900): tool_valid best, eval between; general_ability
  slice .125 weak. Frontier-lite VALID **293/643 = .456 BEST EVER** (BFCL .94,
  **GSM8K .950 @60/60 parsed**, HumanEval+ .637, MMLU-Pro .328 @90/180 parsed,
  IFBench .14, LCB .25; GPQA skipped_gated). Messy (merged Q5_K_M via llama.cpp,
  local): **20/30** — all 8 multi_step_math failed, other categories perfect/near.
  Caveat: messy ran on quantized GGUF vs prior bf16-HF sessions; frontier bf16
  GSM .950 says format intact — messy-math slice is the open question.
  **Tier-8final++ training COMPLETE ok:true 2026-12-21** (2,544 steps, official
  base; checkpoints 200/2000/2200/2400/2544). Ranking inputs staged + dataset READY;
  **++ ranking kernel PUSHED 2026-12-21 QUEUED** (quota 2.58h left, refresh Dec-26 —
  frontier may wait for refresh). Promotion vs Tier-8final: frontier ≥293 AND messy
  math fixed (messy is the decider).
  Benchmark rule: lite paired for
  decisions, full-size once on winner (GPQA excluded gated).

G3 frontier-lite (RUNNING) -> G4 masked control (`lorallm-v9-4b-masked-r16`
QUEUED 2026-12-10) -> G5 capacity arms -> G6 soup -> G7 deployment gates.
Beat-Nanbeige tactic stack: `docs/superpowers/specs/2026-12-10-beat-nanbeige-campaign.md`
(distill-from-Nanbeige, self-improvement, DPO, GRPO pilot, grammar/MTP
deployment exps). Frontier-lite
suite implemented (`scripts/frontier_lite.py`, 841 items —
643 when GPQA skips gated; ~45-75 min per checkpoint on T4): MMLU-Pro
subset 180, GPQA Diamond full 198 (gated — needs HF terms acceptance or
drop, never mirror; runner records skipped_gated), GSM8K canary 60,
AIME 2026 + HMMT Feb 2026 (63), LiveCodeBench latest-60, HumanEval+ 80,
IFBench 100, BFCL-lite prompt-mode 100 (40+30+30). Custom-gates G3 kernel
(`lorallm-v9-4b-benchmark`) and frontier kernel
(`lorallm-v9-4b-frontier-lite`, dataset v2) both RUNNING concurrently.
