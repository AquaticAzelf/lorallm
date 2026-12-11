# Project summary — 2026-12-11 (plain summary, all-in)

**Goal:** the best all-around general-purpose local ~4B model people can actually
run on their own PC — reasoning/thinking, agentic tool use, code, math,
knowledge, languages, long context, vision, creation, conversation — verified
by our own gates plus frontier-lite benchmarks, shipping only if gates pass.
**This doc supersedes the mic-garbled "video summary" premise** (operator
correction 2026-12-11: plain summary was requested; no video was generated).

## TL;DR — are we on the right path?

**Core path: yes.** Real-PC constraints honored, gates never weakened, invalid
results caught and discarded, deployment proven end-to-end (merged Q5 GGUF,
32K VRAM fit, grammar-forced tool envelopes), data built only from
execution/brute-verified sectors with contamination audits. **Main risk is
measurement debt, not direction:** Tier-22 data (17,753 rows) is built many
sectors ahead of the next measurement, Kaggle quota is the scarce resource,
and the Dec-12 queue (frontier rerun → r64 ranking → Tier-5) is now overdue
relative to prep. Staying on the right path = executing that queue in order
tomorrow, deriving each next arm only from its measurements, and keeping the
neuron/folder experiments parked behind Tier-5 as designed.

Hard limits (unchanged throughout): ~4B max; fully resident in 6GB VRAM at
32K context (Q8 KV mandatory), Q5_K_M ship target; LoRA-only training on
Kaggle T4 (merged to full weights for deployment — full FT needs ~32–64GB,
impossible on T4/local); no paid services without explicit approval; no
persona/invented identity (generic words allowed); model-only via llama.cpp,
pinned template, `enable_thinking=false` by default; vision tower + mmproj
retained in deployment GGUF; never train on benchmark items.

## Before compaction (project history to 2026-12-11 evening, HEAD `83fb270`)

- **2B line frozen** at tag `2b-line-freeze` (`17872e0`); v2–v6 none shippable;
  v7 persona run deleted; frozen 2B `v9_masked_*` arms never launch.
- **4B pivot:** base `huihui-ai/Huihui-Qwen3.5-4B-abliterated` (conditional;
  flip to official `Qwen/Qwen3.5-4B` if gates fail). G0 identity PASS
  (2B↔4B tokenizers token-ID identical, 250 rows). G2 smoke PASS (peak
  9.30GB, 9.6 s/step). Stock floors: custom eval 0.375 / general 0.210 /
  probe 0.767 / tool_valid 0; frontier-lite MMLU-Pro 0.394, GSM8K 0.267,
  AIME26 0.100, HMMT 0.000, LCB 0.183, HumanEval+ 0.488, IFBench 0.130,
  BFCL-lite 0.640, GPQA skipped_gated.
- **Masked control r16 trained** (1,750 steps, loss 1.823→0.554; masked loss
  is intentional for v9+, `completion_only_loss=True`): checkpoint-1750
  eval 0.631, general 0.425, probe 0.925, tool_valid 0.300 (invented tool
  names), error_recovery 0.400, general_ability 0.025. **r64 arm trained**
  (loss 1.824→0.558); LR arm built, not trained.
- **Frontier-on-control invalidated:** adapter silently not loaded in that
  kernel (all scores byte-identical to stock). Loader fixed
  (`scripts/frontier_lite.py`: Unsloth-first + `_assert_adapter_loaded`
  lora_B guard), local 4-bit smoke PASS (peak 4.16GB). Rerun owed Dec-12.
- **Data:** base 13,100 train rows → tiers 2–22, every tier validator PASS +
  contamination audit 0, held-out sets always byte-identical copies. Current
  full stack **Tier-22: 17,753 train rows, 20,138 masked examples → 2,518
  steps** (`data/final_tier22/`). Sectors added along the way: frontier
  seeds, self-gen, teacher (math/code/thinking), programmatic
  tools/agentic chains, terminal + repo tasks (executed), frontend pages,
  SVG/Three.js/OpenSCAD/charts, SQL/Mermaid, multilingual es/zh, long-doc QA
  + abstention, long-context retrieval, self-sampled/canvas traces — all
  execution- or brute-verified. Longctx-XL rows staged, excluded (future
  4K/8K-sequence arm). Tier arms derive sequentially from measurements only.
- **Deployment proven:** control merged (`scripts/merge_adapter.py`) →
  Q5_K_M GGUF 2.88GB; llama-server RTX 3050: 4,376MiB VRAM at `-c 32768`
  Q8-KV, 24–39 tok/s, ~1,535 tok/s prompt eval; 16K needle correct, 32K
  needle correct at 90% depth (32,655 tokens). **Grammar bug fixed:** GBNF
  coupled per-tool rules (independent alternations had dropped required
  keys like `limit`); proven live forcing a complete envelope.
- **Thinking:** externally (harness) controlled by default (agentic users
  drive budgets; self-controlled thinking fails tool prompts by narrating).
  Control thinking retained locally; frontier runner has `--thinking` mode.
- **Vision:** probes PASS (base+control); adapter loads on multimodal
  wrapper; training not started (eval-only gap), tower must be retained.
- **AA compass (not target):** Intelligence Index v5.0.2 is 50% agentic
  execution; Nanbeige4.3-3B = 15 (#1 open ≤4B), Qwen3.5-4B = 13.1 on older
  v4.3.2 (not comparable). Train general skills AA measures; never chase
  AA items. Strata/Basalt (MoE caching, Basalt Blackwell-only) rejected for
  dense-4B-on-6GB; remaining speed levers: speculative/MTP (Exp B queued).
  Self-consistency voting rejected by measurement (7/16 vs greedy 9/16).
- **Repo hygiene:** storage cleaned 33.4GB → 54.5GB free; 84 pre-4B docs
  condensed to `docs/history_summary.md` (recoverable via git); identity
  rule relaxed to middle ground (no persona claims, generic words allowed).
- **Kaggle:** quota exhausted 33.18h/30h, **resets 2026-12-12 06:00 local**
  (00:00Z). Datasets READY: tier4, tier5, control1750-inputs, r64-inputs,
  benchmark-inputs (patched loader). Kernel dirs prepared, not pushed:
  `.superpowers/kernel-frontier-rerun`, `.superpowers/kernel-r64-ranking`.
  Local HF backup of base (~9.1GB) is the hedge vs Dec-9 US bills (TRACE/SAFE
  AI — not law / likely excludes 4B anyway).

## After compaction (2026-12-11 evening session, HEAD `83fb270` → `3102c88` + this doc)

Operator parked production work to wait for quota reset, then ran two
subagent research spikes. No training, GPU benchmarks, or Kaggle launches
occurred. Commits this session: `93aac9e` (neuron round 1),
`3102c88` (neuron rounds 2–3).

### Subagent findings 1 — neuron self-modification (committed, parked)

Full report: `docs/neuron_self_modification_research_2026-12-11.md` (§§1–10);
spike prototype `scripts/neuron_edit.py` (compile-checked only, NOT shipping).

- **Identification:** two Nov-2026 papers merged in social summaries —
  Fan et al. (arXiv:2611.21885): Qwen3.5-27B rewrote its own weights via
  Python session, best gated session +6.6 pts on 490 held-out math problems;
  Takehi et al. (MIT): GPT-6 Astra edited Qwen3.5-0.8B (+40 MATH-500).
  **No successful edit touched an individual "neuron"** — decay-bias shifts,
  rank-one direction projections, norm scales, outlier clipping.
- **Hype verdict: real mechanism, inflated result.** Paired-seed gains are
  genuine but are loop/truncation repair (thinking-off recovers 82–93%;
  finished-answer accuracy unchanged; no new capability detected).
  "Emerges at scale" confounded. **Fan's own Qwen3.5-4B broke itself (0%)
  and withdrew** — literal self-editing is NO for our size (operator rule:
  subagent may not end at NO; every killed idea gets a mutated descendant).
- **Round-2 invention — Triad Tournament (flagship):** breed offspring by
  triplet-allele crossover over 1,024 mined MLP neuron triads (gate+up+down
  kept coherent), inheriting each locus from base or merged control-1750
  (rare zero/×2 mutations); fitness = freshly generated brute-verified tool
  prompts + general_ability guardrail, paired seeds, reserved splits,
  sham-locus controls (Fan's missing control). Winner ≤7.86M exact-copy
  values → Q5_K_M-safe. Targets tool_valid 0.300. Census motive: LoRA Δ is
  diffuse (top-256 triads = 0.3% of mass). Kill: best bred ≤ control+5 or
  ≤ sham+3 on reserved set, or guardrail drop >3 pts (~2–3 GPU-h/gen).
- **Round-3 infos → Tournament v2 + new ranking:** intruder-dimensions
  (arXiv:2410.21228: scaling top intruder λ=0.3 cuts LoRA forgetting ~33%
  at ~0.1% task cost) → **N1 Spectral Grafting = updated #1 cheap screen**
  (dose-response on LoRA-Δ singular components vs general_ability 0.025);
  bootstrap-rsi replication (Fan dt edit transfers to 4B +4.9 but noisy →
  128-prompt selection batches); Attribution Patching (R²=0.27 vs true
  patching → two-stage AtP→patching-confirmation mining). Also designed:
  N2 LayerDial (per-layer base↔control interpolation, 32 scalars), N3
  copy-move triad duplication, de-SFT surgery, per-head decay ascent.
  Tournament now ranks #3, entered only after coarse Δ-space screens.
- **All PARKED behind Tier-5** (operator-approved): designs now, launches
  sequenced frontier rerun → r64 ranking → Tier-5, then screens on the
  winning merged checkpoint only.

### Subagent findings 2 — folder structure (this doc's companion, uncommitted at click-time)

Full report: `docs/whole_structure_research_and_video_summary_2026-12-11.md`
Jobs 1/1b stand; its video section was removed (see Cleanup).

- **Identification (~65% confidence, unconfirmed):** the 2026
  folder-as-architecture movement — ICM paper *"Folder Structure as Agent
  Architecture"* (arXiv:2603.16021) + "Folder Is the Agent" essays/frameworks
  (Every.to, ThinkWork, Qontext) + viral videos: numbered folders + markdown
  routing files replace agent frameworks; a lead/manager agent writes the
  structure/subtask files, workers operate inside folders. Runner-up (~15%):
  filesystem-memory management-agent paper (arXiv:2607.26637). The
  "she / OpenAI / Broadcom" dictation fragment found **no primary source**
  (Sarah Friar talks tested, no folders) — treated as mic garble merging
  fragments. Holonic/whole-rack readings <5%.
- **Hype audit:** real niche (context scoping, inspectability, zero-framework
  sequential workflows), inflated as "future of AI computing" (ICM's own
  limits concede concurrency/branching don't fit; taxonomy maintenance is
  relocated, not solved — agents' self-built taxonomies degrade at scale).
- **Trainability verdict:** folder structure as *runtime infrastructure*
  bends our model-only rule (nobody loads folders for a GGUF). As a *skill
  in the weights* it is fully trainable — and independently measured weak:
  NL2Repo strongest agents ~40% pass, agents default to monolithic 1–3-file
  structures, dependency control 4.3% (Needle-in-the-Repo).
- **Design (not built): "FolderPlan" sector F1–F4** — scaffold-from-spec
  (~40%), structure-maintenance edits (~30%), folder-routing/grounding
  (~20%), manager-artifact plan→execute→verify rows (~10%); all
  execution/structural-oracle verified, contaminated-audit clean.
  **Cheapest first step is a CPU-only pilot** (~400 F1/F2 rows) with
  pre-registered kill criteria (<70% verified yield after two fix rounds,
  >10% ambiguous specs, or any held-out overlap → stop). Training slot
  (~400–800 rows) parked behind Tier-5; kill if structure-slice gain <+10
  pts vs control-1750 on same slice or custom eval drops >2 pts.

### Colab platform established (2026-12-11, operator decision)

Kaggle + Google Colab are now the two official cloud platforms (runbook:
`docs/colab_runbook.md`; smoke notebook `notebooks/colab_smoke.ipynb`,
committed `2159b53`). Verified live via the official `colab-mcp` bridge
(global OpenCode config, `uvx`): connection opened (`true`), notebook tools
unlocked, and a runtime probe cell **PASS**ed in the operator's browser
session — Tesla T4, torch 2.14.1+cu130, CUDA available, BF16 supported.
Full smoke run via MCP also **PASS** (install: transformers 5.2.0 +
Unsloth OK; config `Qwen3_5Config` 2560/32/9216; tokenizer vocab 248077;
final line `COLAB SMOKE PASS ... lora=SKIPPED (flag off)`). The optional
deep LoRA cell was then run via MCP and also **PASS**ed as a mechanics
rehearsal (10 steps, loss 1.836→0.312, peak 9.79GB, trainable 21,233,664 =
exact Kaggle G2 count) — with the caveat that Unsloth fell back to float32
on the Colab T4 (no BF16 detected), so Kaggle remains the exact-BF16 home.
Hand-rolled Colab inference attempts initially garbled (leftover training
model hogging VRAM → CPU offload); fixed same night by freeing all prior
models/trainer, verifying 13.19GB free, loading once, and copying the
proven Kaggle `generate_texts` method exactly — sane generation after.
Division of labor: Kaggle stays primary for the Dec-12 queue and all
multi-hour training/benchmarks; Colab (free tier: GPU not guaranteed,
≤12h sessions, idle disconnects, can be cut under load) is for smoke tests
and short screens only, with outputs downloaded immediately. No Kaggle/HF
tokens in notebooks; Colab never holds the only copy of anything.

### Mic/video error + cleanup (2026-12-11, operator correction)

The operator's dictated message garbled "plain summary" into "video
editing / video summary" (said twice in the transcript). Main agent acted
on the literal transcript: subagent wrote a 7-segment video script;
`tools.generate_video` rejected all 7 clips instantly (paid model, empty
balance — **$0 spent, nothing generated**); a local fallback (pip install
pillow/imageio into `.superpowers/pylibs`) was **interrupted by the
operator before rendering**. Cleanup done and verified: `PIL/` +
`pillow-13.0.0.dist-info` deleted from pylibs (imageio never landed),
`pip cache remove pillow` → 0 files, `.superpowers/video-summary/` deleted,
video section stripped from the folder-structure doc (correction note left
in its place), pre-existing pylibs contents untouched. Lesson recorded:
confirm before acting on garbled high-cost instructions.

## What's on the table now (in order)

1. **Dec-12 Kaggle queue (06:00 local reset):** (a) frontier rerun on
   control-1750 with patched loader + paired `--thinking` subset vs stock;
   (b) r64 checkpoint ranking; (c) Tier-5 vs LR-arm decision/launch
   (`v9_4b_masked_tier5`, 2,086 steps, dataset READY; Tier-4 fallback).
   Colab smoke install/config cells ran via MCP 2026-12-11: PASS (see
   Colab paragraph; no Kaggle quota used); queue order unchanged.
   Benchmark decision (operator): lite paired runs decide checkpoints;
   full-size non-gated suite runs once on the final winner for reporting
   (GPQA excluded, gated) — see handoff G7.
2. **Dual-regime gates** on the winner (non-thinking primary must not
   regress; thinking subset must win pairwise). Derive Tier-6+ arms only
   from these measurements — no stacking.
3. **G7 deployment** when a winner exists: merge → GGUF retaining vision
   tower + mmproj → grammar Exp A, MTP graft Exp B, quant ladder @32K/Q8-KV.
4. **Parked experiments (designed, launch-ready, behind Tier-5):** N1
   spectral-grafting Phase-0 screen (~1–2 GPU-h) first, then Triad
   Tournament gen-1 (~2–3 GPU-h) with causally screened loci; FolderPlan
   CPU pilot DONE 2026-12-11 PASS (400/400 verified, 0 ambiguous, 0
   collisions vs Tier-22; `scripts/folderplan_pilot.py`), training slot
   only after Tier-5. Neither displaces queue items 1–3.
5. **Standing gaps:** GPQA gated (HF terms + token via Kaggle secrets, or
   drop — never mirror); vision training undesigned (eval-only);
   >2048-token training (XL rows staged); 128K retrieval PROVEN
   2026-12-11 (124,611 prompt tokens, needle at 50% depth, server-endpoint
   thinking-off PASS — earlier timeout/mis-set attempts inconclusive);
   full test recount done 2026-12-11: 484 passed,
   1 failed (matplotlib-in-venv env issue), 2 skipped — see
   `docs/verification_audit_2026-12-11.md` (9 PASS / 1 doc FAIL, stale lines
   since fixed; monitoring: `docs/final_brainstorm_monitoring_2026-12-11.md`).

## Right-path assessment (honest)

**Right:** constraints-first design (6GB/32K/Q5 are proven, not hoped);
verification culture caught the silent-adapter invalid run, the grammar
key-drop bug, and teacher arithmetic errors before they shipped; data
sectors are executed-not-asserted; deployment and training use disjoint
real machines honestly (T4 for training, 3050 for serving); experiments
kill criteria are pre-registered, including sham/random controls the viral
papers lacked; spikes stay parked and labeled.

**Watch items:** (1) *Prep > measurement* — Tier-22 was built across many
sessions while Tier-5 remains untrained; more sectors now add risk of
dilution/regression that only the Dec-12 measurements can price. (2)
*Free-generation tool_valid (0.300) is masked at deployment by grammar* —
frontier BFCL free-gen remains the honest exposure. (3) *general_ability
0.025* is the worst custom slice and is what N1 spectral grafting targets —
a cheap, well-evidenced first screen, correctly ranked above the flagship
invention. (4) *Folder-structure identification is unconfirmed* — treat
FolderPlan as "structure-planning skill" (externally measured weakness,
trainable under our rules) rather than as endorsement of the movement's
thesis. (5) Two designs (Triad Tournament, FolderPlan) must not become
reasons to delay the boring queue: frontier rerun first.

**Bottom line:** direction sound, discipline intact, one wasted video
detour ($0, cleaned). Tomorrow's three launches convert months of prep
into the measurements every parked idea is waiting on.
