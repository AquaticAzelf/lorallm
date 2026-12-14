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
1.824 -> 0.558; ranking not yet run — GPU quota exhausted 2026-12-10:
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
validator PASS, audit exit 0. Teacher loop LOCAL N1 PASS: llama.cpp
b13145 prebuilt CUDA in `.superpowers/tools/` (gitignored) +
`Nanbeige/Nanbeige4.3-3B-Q4_K_M.gguf` (sha256 verified
`13e6af49...67d8`); llama-server on the RTX 3050 ~24.5 tok/s, card
settings (non-thinking, temp 0.6/top_p 0.95/top_k 20, FA on, KV q5_1).
Teacher pilot (`scripts/teacher_pilot.py`): 116 programmatic verifiable
tasks (80 math computed answers, 36 code with executable tests) ->
**114 kept** (math 78/80, code 36/36) in `data/teacher_pilot_v1.jsonl`.
Tier-4 (`scripts/build_tier4_data.py`): train = 15,023 (+89 accepted,
25 duplicate-prompt variants skipped — code variants share prompt text;
future variants must embed distinct examples), masked 16,583 ->
**2,074 steps**; validator PASS, audit exit 0. Quality bar held
throughout: no verifier was loosened to raise keep rates.
Tier-4 training arm derived + static-validated 2026-12-10:
`scripts/build_tier4_arm.py` -> `v9_4b_masked_tier4` (from r16 control:
final_tier4 data, 16,583 masked examples, 2,074 steps, `--check` in sync);
validator profiles added (`validate_notebook` + `check_input_layout`,
planned Kaggle dataset `lorallm-v9-4b-tier4`) and
`validate_notebook.py --profile v9_4b_masked_tier4` STATIC VALIDATION OK.
Remaining Dec-12 launch prep: stage the tier4 dataset to Kaggle
(layout-profile files), then kernel launch after frontier rerun + r64 ranking.
Coverage audit (operator-directed 2026-12-10, sectors never worked on):
THINKING — was completely unworked (all training empty-think, all evals
non-thinking). Local smoke: control-1750 thinking NOT suppressed (traces,
correct math, more concise than stock; both fail counting by enumeration).
Frontier runner now has `--thinking` (open-think render, larger caps).
Teacher thinking pilot: 54 brute-verified hard problems -> 45 kept traces
(canonical verified finals; digit_sum teacher systematically error-prone,
brute verifier catches it). STRICT-FORMAT (IFBench-style): was unworked
(stock 0.130); teacher pilot 56/84 constraint-verified rows (exact-word-count
1/12 — teacher cannot count, verifier holds). Tier-5 (`scripts/build_tier5_data.py`):
train 15,117 (+94 accepted, 7 collisions), masked 16,677 -> 2,086 steps,
validator PASS (parser extended for real think blocks), audit 0; Tier-5 arm
`v9_4b_masked_tier5` derived + STATIC VALIDATION OK (dataset slug
`lorallm-v9-4b-tier5`). STILL NEVER WORKED: long-context — NOW WORKED at data level: needle probe at ~3.4K tokens both
models 3/3 depths correct (local HF/Unsloth OOMs at 8K prefill; llama.cpp
GGUF probe queued with G7), 160 programmatic retrieval rows
(`scripts/longctx_pilot.py`, answers by construction) merged into Tier-6
(`data/final_tier6/`, 15,277 rows, 2,106 steps, PASS/audit 0; Tier-6 arm
derivation deliberately queued until Tier-5 dual-regime results land —
no stacking untested changes), vision/VL
(text-only LoRA; vision tower untouched and unevaluated — eval-only for now),
multilingual — NOW WORKED: 150 Spanish + 150 Chinese authored rows (general
QA with recomputed arithmetic + tool envelopes in-language, subagent
checkers PASS, central re-check clean) and general multi-turn memory — NOW
WORKED: 143 programmatic conversations (preference recall/update, entity
tracking, corrections; answers by construction). Both merged into Tier-7
(`data/final_tier7/`, 15,720 rows, masked 17,606 -> 2,202 steps, validator
PASS with narrow multi_turn_memory tag allowance, audit 0; arm derivation
queued behind Tier-5 results). Vision/VL probed locally 2026-12-10: base
snapshot is multimodal (Qwen3_5ForConditionalGeneration + 641MB mmproj);
4-bit local probe both models correct on synthetic shapes/number image
(base: red circle + blue rectangle + 42; control+adapter: circle + square
+ 42 — adapter loads cleanly on the multimodal wrapper, 128 lora_B, guard
PASS). Deployment G7 must retain vision tower + mmproj in the merged GGUF.
Programmatic IF v2 (`scripts/programmatic_if.py`): 144 rows correct by
construction (exact-word-count family the teacher scored 1/12 on), Tier-8
(`data/final_tier8/`, 15,864 rows, 2,220 steps, PASS/audit 0; arm queued).
Thinking-v2 + code-v2 (2026-12-11): 60/72 traces kept (work_together 0/8
fraction-format), 40/48 harder code kept (flatten_dict/group_by_length 0/4);
Tier-9 (`data/final_tier9/`, 15,928 rows, +64 accepted / 36 dup-prompt
skipped, 2,228 steps, PASS/audit 0; arm queued). Kaggle staging DONE
2026-12-11 (dataset ops need no GPU quota): `lorallm-v9-4b-tier5` and
`lorallm-v9-4b-tier4` created READY with verified filelists;
`lorallm-v9-4b-benchmark-inputs` new latest version with patched
frontier_lite (Unsloth-first guard + --thinking). Uploads require
`--dir-mode zip` (plain create silently skips subfolders — caught and
re-uploaded). Staging bug fixed: training pins now read data paths from
the run config instead of hardcoding final_v8.
Inference-engine check (2026-12-11): Strata/Basalt are MoE-expert-caching
engines (hot experts in VRAM, rest in RAM) — large gains (up to ~3.8x decode,
~4x prefill in AtomicChat Nov-2026 tests) only when big MoE models don't fit
VRAM; Basalt additionally requires NVIDIA Blackwell (RTX 50-series), so it
cannot run on the operator's RTX 3050 at all. For our dense 4B at Q5_K_M
(2.88GB, fully resident), independent Nov-2026 comparisons put llama.cpp
first for single-user local use (185 vs vLLM 150 tok/s on Llama-3.1-8B/H100);
vLLM/SGLang/TensorRT-LLM win only under multi-user server concurrency.
Remaining speed levers for our deployment are in-engine: speculative/MTP
decoding (Exp B graft queued) and prefill batch tuning.
Deployment proof (2026-12-11, real-PC principle): control-1750 merged via
`scripts/merge_adapter.py` (723 tensors, 128 merged, scale 2.0), converted
with llama.cpp b13145 `convert_hf_to_gguf.py` to F16 GGUF (7.85GB) and
quantized Q5_K_M (2.88GB). llama-server on the RTX 3050: 4,376MiB VRAM used
at `-c 32768` Q8-KV (fits 6GB with desktop), generation 24-39 tok/s, prompt
eval ~1,535 tok/s, 16K-token needle at 50% depth CORRECT (20,080 prompt
tokens). Known gaps recorded honestly: tool envelope initially dropped `limit` under
grammar too — root cause found by isolation test: our GBNF had independent
tool-name/arguments alternations allowing cross-tool argument shapes.
Fixed to per-tool coupled `-call` rules (single-line; multi-line rules
fail llama.cpp parse), regression test added, and re-proven live:
llama-cli + merged Q5 GGUF now emits the complete envelope with
`"limit": 2` under grammar (Exp A mini-proof PASS);
thinking-mode counting loops to cap with empty final (trace discipline
weak on enumeration). Self-controlled thinking probe: easy prompts
self-limit (137-169 char traces), but tool prompt under open-think burned
384 tokens narrating instead of calling — external (harness) thinking
control is primary per operator direction (agentic users drive budgets);
self-control training is secondary.
Creation sectors (Qwen-SVG paradigm adopted as representation, weights
unpublished so nothing to adopt directly): SVG code rows 134 kept
(XML-parsed, chart heights independently re-verified — one review flag
traced to a checker regex matching `y=260`, data confirmed correct),
Three.js rows 44 kept (node --check), thinking-tool rows 88 kept (short
plan trace + validated envelope). Tier-10 (`data/final_tier10/`, 15,928 ->
16,194 rows, masked 18,080 -> 2,260 steps, PASS/audit 0; arm queued).
Review sweep: 122 tests green across builders/pilots/frontier/staging.
Full suite 2026-12-11 (recount): 484 passed, 1 failed
(`test_constructed_mpl`, matplotlib missing in venv — pre-existing env
issue), 2 skipped. Earlier same-day count was 421 passed/2 skipped.
Kaggle TPU check (2026-12-11, operator question): free TPU v3-8/v5e-8 still
offered, separate 20h/week pool, 128GB HBM, 9h sessions — but identity
verification (Persona, since Jan 2026) gates it and our Unsloth/CUDA stack
needs a JAX/torch_xla port; deferred as a post-launch spike (full-FT memory
feasibility is the attraction). Frontend expansion (2026-12-11, operator-directed): 59 structurally +
JS-syntax verified page rows (hero/pricing/form/gallery/nav/FAQ);
Tier-22 (17,753 rows, 2,518 steps, PASS/audit 0; arm queued).
Agentic v3 + self-thinking v2 (2026-12-11): 45 chains/recovery/clarify/
confirm rows + 23 self-sampled verified traces; Tier-21 (17,694 rows,
2,510 steps, PASS/audit 0; arm queued). Terminal v2 + repo v2 (2026-12-11): 22 + 62
rows (parametrized repo tests now unique per row); Tier-20 (17,626 rows,
2,490 steps, PASS/audit 0; arm queued).
Long-doc QA + abstention (AA gaps GDP.pdf/Omniscience, 2026-12-11): 115 rows
— programmatic annual-report documents with computed answerable questions,
absent-fact abstentions (absence asserted in-generator) and mixed
calibration; Tier-19 (17,542 rows, 2,476 steps, PASS/audit 0; arm queued).
Terminal sector (AA-gap #1, 2026-12-11): 58 rows with commands executed
for real in generator fixtures (Git Bash), including live error recovery;
Tier-17 (`data/final_tier17/`, 17,402 rows, 2,458 steps, PASS/audit 0;
arm queued). Next AA gaps queued: repo-edit, repo-Q&A, long-doc QA,
abstention calibration (`docs/artificial_analysis_relevance.md`).
Self-consistency experiment (merged GGUF, 16 hard items, greedy vs
majority-of-4 sampled thinking traces): greedy 9/16, majority 7/16,
pass@4 9/16, mean sample 18/64 — voting amplifies correlated systematic
errors (digit-sum boundary, weekday), so test-time voting is NOT adopted.
Code-delegation rows (47, execution-verified) are the preferred route for
enumeration-type problems. Tier-16 composition: tools 29%, general 35%,
reasoning 14%, capability 9%, instruction 8%, truthful 5% — core data
still dominates; every overnight sector slice is <3% of train.
Overnight part 3: teacher SVG pilot 17/65 spec-verified (charts 0/25 —
teacher geometry rarely matches spec, verifier rejects; shapes 17/40);
teacher code v3 33/44 execution-verified (graph algorithms; group_anagrams
0/4 and shortest_path 0/4 — exact-match verifier rejects valid alternative
orderings, conservative by design). Tier-15 (`data/final_tier15/`, 17,253
rows, +26 accepted/24 dup-prompt skipped, masked 19,271 -> 2,410 steps,
PASS/audit 0; arm queued). 32K needle verified correct at 90% depth
(32,655 prompt tokens, llama.cpp merged GGUF); 128K later proven at
124,611 prompt tokens (see attempts below).
Overnight autonomous run (2026-12-11, operator asleep, GPU granted):
SQL pilot 33 rows (execution-verified vs reference results), Mermaid 72,
SVG v2 117 (pie/scatter/flowchart/landscape, geometry computed +
independent re-check incl. one checker false-positive traced to `y=260`
regex match, data confirmed correct), Three.js v2 20 (solar/terrain/
particles, node-checked), multilingual v2 es+zh 300 (subagent-authored,
own checkers PASS, central re-check clean), thinking v3 34/64 traces kept
(weekday 1/8, compound_interest 1/8 — teacher arithmetic weakness caught
by brute verifiers), longctx-XL 40 rows staged NOT merged (exceed 2048
window; future 4K/8K-seq arm). Tier-11 (`data/final_tier11/`, 16,768 rows,
+574 accepted/2 collisions, masked 18,654 -> 2,332 steps, PASS/audit 0;
arm queued behind Tier-5 dual-regime results). Remaining adoptable
code-as-creation sectors queued: HTML widgets, matplotlib charts,
OpenSCAD/Blender-style scripts, agentic multi-step sequences v2.
Overnight part 2 (2026-12-11): HTML widgets 29 rows (structural+JS-syntax
verified; prompt-template dedup limits count), agentic two-step tool
sequences 66 rows (grounded synthesis by construction), self-thinking
rejection sampling from merged GGUF 9/16 traces verified (probability 3/3,
weekday 0/3 — self and teacher both weak there). Tier-12
(`data/final_tier12/`, 16,872 rows, masked 18,890 -> 2,362 steps, PASS/
audit 0; arm queued). 128K-context needle attempts: (1) server allocates
128K Q8-KV at 5,599MiB VRAM (fits) but the ~112K-token prompt request
timed out; (2) 2026-12-11 llama-cli retry INCONCLUSIVE by test design
(24-token cap + thinking left on in raw prompt: model reached only
"I need to scan the text for a..." then stopped, no answer; fit in memory
at 5,485MiB with no OOM but prompt read only ~34.8 tok/s at 128K on this
setup); (3) 2026-12-11 server-endpoint retry PASS (llama-server chat,
thinking off, -np 1, -c 131072, Q8-KV, Q5 GGUF): correct passcode at 50%
depth, usage prompt_tokens=124,611 completion_tokens=10. The
124,611-token retrieval is now the longest proven. Matplotlib unavailable in both venvs (no
pip) — chart sector stays SVG-based for now. OpenSCAD sector: 69 parametric
rows (structural verification only — no OpenSCAD binary locally, weaker
than render-verified sectors, recorded as such) -> Tier-13 (16,941 rows,
2,370 steps, PASS/audit 0; arm queued). Grammar bugfix proven live:
coupled per-tool GBNF rules force complete envelopes incl. `limit`. Tier-5 arm must pass
dual-regime gates: non-thinking primary unchanged + thinking subset paired win.
Neuron self-modification spike (2026-12-11, subagent research only, no GPU):
viral claim identified as Fan et al. 27B self-edit + Takehi GPT-6 editing
0.8B; edits were decay-bias/direction-projection/norm-scale, not neurons.
Verdict real-mechanism/inflated-result (thinking-off recovers 82-93% of
gain; Fan 4B broke itself 0% and withdrew). Literal self-editing NO for our
4B; filtered P1 decay-bias / P2 contrast-projection / P3 verified neuron
scaling PARKED behind Tier-5 decision (report:
`docs/neuron_self_modification_research_2026-12-11.md`). Rounds 2-3
(operator-directed): Triad Tournament flagship (v2 causal-mining deltas),
N1 spectral grafting ranked #1 cheap screen, N2 LayerDial, spike prototype
`scripts/neuron_edit.py`; all parked behind Tier-5. Folder-structure spike
(2026-12-11): identification ~65% folder-as-architecture (unconfirmed);
FolderPlan F1-F4 in-weights skill design + CPU-pilot kill criteria parked
behind Tier-5; video premise was mic garble ($0 spent, downloads cleaned,
video section stripped). Plain all-in summary:
`docs/project_summary_2026-12-11.md`. Colab platform (2026-12-11,
operator decision): Kaggle primary + Colab secondary from now on;
colab-mcp bridge connected + T4/BF16 runtime probe PASS via MCP in the
operator's browser session; smoke notebook committed (`2159b53`);
runbook `docs/colab_runbook.md`. Full Colab smoke via MCP PASS
(T4 14.6GB, transformers 5.2.0 + Unsloth import OK, config/tokenizer load
OK, `COLAB SMOKE PASS ... lora=SKIPPED`). Deep LoRA cell via MCP PASS as
mechanics rehearsal (10 steps loss 1.836→0.312, peak 9.79GB; Unsloth fell
back to float32 on Colab T4 — Kaggle remains exact-BF16 home; Colab
inference initially garbled from leftover training model VRAM, FIXED by
freeing all models/trainer + copying frontier generate_texts exactly →
sane generation). Frontier rerun LAUNCHED 2026-12-12 07:24 local
(`uxie2000/lorallm-v9-4b-frontier-control-rerun` — title slug, not the
metadata `control2` id; RUNNING at launch, patched-loader dataset READY,
non-thinking only as pushed). r64 ranking also LAUNCHED 2026-12-12 07:54
local concurrently at operator direction while the operator was out
(both kernels RUNNING at launch check). Both COMPLETE 2026-12-12:
frontier rerun VALID (adapter loaded; total 221/643 = 0.344 vs stock
217/643 = 0.337; BFCL 0.82 vs 0.64, GSM8K 0.05 parse-collapse at 6/60
parsed — `####` final-line format regression, rest flat) and r64
ranking (tie ckpt-200 = ckpt-1750 at 0.5341 limit-8 weighted; full
winner ckpt-200 eval 0.659/general 0.385/probe 0.917/tool_valid 0.225 —
no proven r64 win vs r16). Tier-5 v1 failed fast after queue wait on a
stale executable row-count pin (`13100` instead of Tier-5 `15117`); fixed
the Tier-4/Tier-5 arm builders + tests, regenerated both notebooks, and
Tier-5 v2 was RUNNING at 2026-12-13 00:16 local
(`uxie2000/lorallm-v9-4b-masked-tier5`; v2 COMPLETE 2026-12-13 ok:true,
checkpoints 200/1600/1800/2000/2086; ranking inputs staged and ranking
kernel COMPLETE 2026-12-13: winner checkpoint-1800 (eval 0.772,
general 0.570, probe 0.917, tool_valid 0.600, error_recovery 0.900 —
clear wins over control); frontier-lite on ckpt-1800 COMPLETE VALID
2026-12-13: total 259/643 = 0.403 vs control 0.344 vs stock 0.337
(BFCL 0.93, GSM8K 0.65@45/60 parsed — format fixed, MMLU-Pro 0.35
parse-down, IFBench flat) — Tier-5 best on both rulers. Tier-6b built
(Tier-6 long-context 160 + 423 verified MCQ/strict extras from Tier-5
measurements; 15,700 rows, validator PASS, audit 0), arm derived +
static-validated, dataset staged, training v2 QUEUED then RUNNING
2026-12-14, COMPLETE ok:true (2,158 steps); ranking kernel RUNNING;
r16
fresh from base, 2,086 steps, dataset READY). Dec-12
Kaggle queue otherwise unchanged. Benchmark decision (operator 2026-12-11): hybrid —
lite paired frontier runs for checkpoint decisions (Wilson margins),
full-size non-gated suite once on the final winner for reporting (GPQA
excluded, gated); full-for-every-checkpoint rejected on quota math
(~15–25 GPU-h per checkpoint full-size vs 30h/week). FolderPlan CPU pilot (2026-12-11): PASS 400/400
verified (F1 scaffold 240 + F2 maintenance 160, 39s CPU generation),
0 ambiguous specs, 0 contamination collisions vs Tier-22 splits — sector
viable as parked tier candidate behind Tier-5 (`scripts/folderplan_pilot.py`,
`data/folderplan_pilot.jsonl` gitignored, report
`docs/folderplan_pilot_report_2026-12-11.md`).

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
