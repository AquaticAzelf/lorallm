# Neuron self-modification research — what the viral claim actually was, and what we can do with it

**Date:** 2026-12-11 · **Type:** experimental spike (this doc only; no code, training, or GPU runs)
**Question from operator:** "One of the big models in the world was tasked with making this
same model smarter by changing neurons of the AI." Was it hype? Can we implement it on our
~4B Qwen3.5 model under our hard constraints?

## TL;DR

- **Identification (high confidence):** the viral cluster is two Nov-2026 papers, usually
  merged in summaries. (1) Fan et al., *Language Models Can Rewrite Their Own Weights*
  (arXiv:2611.21885, 2026-11-16, v3 2026-12-02): **Qwen3.5-27B edited its own weights**
  by reasoning in a Python session — no gradients. This matches "same model" literally.
  (2) Takehi et al. (MIT CSAIL, blog 2026-11-02, *Sparks of Weight-Space Programming*):
  **frontier GPT-6 Astra edited Qwen3.5-0.8B's weights**, +40 pts on MATH-500. This matches
  "a big model tasked with making a model smarter" if editor ≠ edited. Both are covered
  below; Fan is ranked #1 for our purposes because its size ladder includes our exact 4B.
- **Hype verdict: real mechanism, inflated result, narrow novelty.** A model really did
  write small weight edits that survived held-out tests. But the headline gains are
  *loop/truncation repair* (answers that never finish), not new reasoning ability:
  thinking-off alone recovers 82–93% of the Takehi gain (Cochran, arXiv:2612.05890,
  2026-12-03, preregistered; *Steering Out of the Loop*, arXiv:2611.38097, 2026-11-26).
  Nobody edited "neurons" in the singular sense — edits were a direction projection,
  a bias vector, or a norm scale. **And in Fan's own ladder, Qwen3.5-4B — our size —
  broke itself (0% in its own tests) and withdrew.**
- **Literal implementability on our 4B: NO** (the model-as-its-own-editor loop; Fan's 4B
  is the counterexample). **Partial: YES** for the underlying edits, applied by us:
  (a) Gated-DeltaNet decay-bias surgery (`dt_bias`/`A_log`), (b) contrast-direction
  projection baked into output matrices, (c) causally-verified neuron-row scaling.
  All three are forward-pass-only, shape-preserving, merge/quantize compatible, and
  testable in the Dec-12 Kaggle queue. Ranked options with kill experiments in §6.
- **Honest ceiling:** these edits cannot plausibly beat LoRA SFT generally (our control
  LoRA moved custom eval 0.375→0.631). Their niche is failure classes SFT data fixes
  badly: thinking-mode loops/truncation (our merged GGUF counting loops to cap),
  truncation-dominated frontier slices. Expect +0–4 pts narrow, not "smarter model".

---

## 1. Identification — candidates, ranked

| # | Candidate | Date / lab | Editor → edited | Why it might be what operator saw | Match to wording |
|---|---|---|---|---|---|
| 1 | **Fan et al., "Language Models Can Rewrite Their Own Weights"**, arXiv:2611.21885 | 2026-11-16 (v3 2026-12-02); UIUC/CMU/Rutgers/Princeton/Stanford/Yale | Qwen3.5-27B → itself (also 2B/4B/9B ladder) | Front-page HN, 80 outlets/56 countries claimed by authors; Paul Weiss podcast ep.144 aired 2026-12-10 ("Changing Its Mind: Self-Modifying Models") — day before this spike | "making **this same model** smarter" = literal self-edit. "Big model" = 27B |
| 2 | **Takehi et al., "Sparks of Weight-Space Programming"** (MIT CSAIL blog + logs) | 2026-11-02; GPT-6 Astra (per logs README) | Frontier GPT-6 Astra → Qwen3.5-0.8B | The predecessor Fan cites ("a frontier model edited a much smaller one"). Headline-sized numbers (+40 pts) travel further in social posts | "One of the big models was tasked with making a model smarter by changing neurons" if editor≠edited |
| 3 | Kundu replication, "Same Fix, Different Weights" arXiv:2611.20953 (Claude Opus 5.5 → Qwen3.5-0.8B) | 2026-11-16, TCG Crest | Claude Opus 5.5 → Qwen3.5-0.8B | Same week as Fan; "Claude rewrites weights" is a very shareable headline | Same as #2 |
| 4 | Anthropic, "Signs of introspection in large language models" | 2025-10-29; Claude Opus 4/4.1 | Humans inject concept vectors; model reports/controls activations | Viral "model can see its own neurons fire" framing | No weight edits, no capability gain claimed — unlikely source if "changing neurons to get smarter" was the gist |
| 5 | Sakana AI, Darwin Gödel Machine | 2025-05-30 | Agent rewrites its own **code** | "AI improves itself" headlines (SWE-bench 20.0%→50.0%) | Code, not neurons/weights |
| 6 | Anthropic Institute, recursive self-improvement post | 2026-09-18 | Claude-assisted AI R&D process | Background viral theme | Process, not neuron edits |
| 7 | Anthropic Alignment Science, "Returning to the Neuron Basis… Part 2" | 2026-11-23 | Claude agent picks neurons → steering | Niche interpretability audience; technique-relevant to us (§5) | Steering, not self-improvement |
| 8 | ROME / MEMIT knowledge-neuron editing | NeurIPS 2022 / ICLR 2023 | Researchers edit MLP weights per fact | "Changing neurons" vocabulary originates here | Old; fact edits only (§1.3) |

**Ranking rationale:** #1 and #2/#3 landed within 14 days, cite each other, and were
summarized together (e.g. Kingy.ai 2026-11-27; Paul Weiss 2026-12-10). The operator's
paraphrase compresses both. #1 is primary here because (a) "same model" is exact,
(b) it includes a 4B arm — the direct evidence for *our* size, and (c) its date (v3
2026-12-02, podcast 2026-12-10) sits immediately before this spike. If the operator
remembers a *frontier model* doing the editing, that is #2/#3 — covered in §2.3.

### 1.1 Fan et al. (arXiv:2611.21885) — primary source summary

- **Setup.** Qwen3.5 2B/4B/9B/27B (Gated DeltaNet + full attention hybrid, thinking on).
  Each model gets: graded answers on practice math problems (DeepScaleR pool, 3,000
  practice with benchmark overlaps removed; 1,000 held out, 490 used in the fixed eval),
  a CPU Python session that can read/replace weight tensors (gradients/optimizers/GPU/
  network/model-loading refused; edits to input embedding, final norm, output layer,
  and whole-tensor rescaling refused), a `Read` tool returning hidden states, and a
  `Generate` tool for paired same-seed tests of edited vs unedited. Budget: 20 forward
  passes, 200 code runs per session. A helper computes `W − α·u·uᵀW`.
- **Protocol 1** (model decides alone): 27B submits a layer-8 projection edit (§2.1).
- **Protocol 2** (framework-gated): candidate edit is tested once on 256 reserved
  practice problems the session cannot read; model then SUBMITs or WITHDRAWs.
  Eight 27B sessions, all reported: 3 submitted, 5 withdrew. Session 8's edit gives
  the +6.6 headline (§2.1).
- **Repair task:** clean 27B edits a copy with 8 rows of one MLP `down_proj` (layer 30)
  overwritten by Gaussian noise at 200× the matrix σ. It localizes via max/median
  outlier ratio (1,397× vs ≤162× elsewhere) and clips at 15× median.

### 1.2 Takehi et al. (2026-11-02) and Kundu replication (arXiv:2611.20953)

- GPT-6 Astra, Python kernel over Qwen3.5-0.8B weights, 10/25/50 forward-pass budgets:
  MATH-500 7.9%→48.1% (50 passes), GSM8K 13.8%→67.1%, IFEval 21.0%→62.3%; edits
  131,072 weights (0.016%) — the "loop direction" subtracted from 64 output columns
  in MLP layers 15 and 19 (independent byte audit by Toledo: actually `W − 6·u·uᵀW`
  on those columns, i.e. component reversed and amplified 5×, a dose found by trial
  and not stated in the post).
- Negative control built in: Gemma 3 270M (rarely loops, 8.5% at-limit): no edit helped
  (MATH-500 6.8%→7.0–7.7%). Authors' own framing: editing "could remove an obstacle
  that hid an ability, but it could not add an ability the model lacked."
- Kundu (Claude Opus 5.5) replicated the headline (+51.4 pts MATH-500 at 50 passes)
  with a *different* edit: final-norm ×0.6 (effective temperature ↑; norm-only control
  alone reaches 20.9–22.1% MATH-500, ~all of the IFEval gain) plus scaling "Wait"
  token embedding rows down and `</think>` up. Gemma control again null (−0.8 pts).

### 1.3 Older candidates (brief)

- **Anthropic introspection (2025-10-29):** concept-injection steering vectors into
  Claude Opus 4/4.1 activations; best-protocol detection ~20% of trials (narrow
  dose "sweet spot"; too strong → hallucination). Models also modulate named-concept
  activations under instruction/incentive vs "don't think" baseline. This is
  *runtime activation steering + self-report*, no weights changed, no task gain.
  Relevant to us only as prior art that internal-state reports are unreliable (§5, P2
  contrast-set lesson).
- **ROME (Meng et al., NeurIPS 2022) / MEMIT (Meng et al., arXiv:2210.07229, ICLR 2023):**
  rank-one / mass edits of mid-layer MLP weights for single (subject, relation, object)
  facts. MEMIT scales to ~10k facts on GPT-J/NeoX with specificity limits vs fine-tuning
  at scale (Table 1 of MEMIT: FT-W beats ROME/MEND at 10k). Follow-ups: localization
  does not reliably predict best edit layer (NeurIPS 2023 causality paper); sequential
  ROME/MEMIT editing hits gradual then catastrophic forgetting (~1.4k edits, MEMIT;
  arXiv:2401.07453). ROME explicitly does not cover numerical/procedural knowledge —
  most of our measured failures are procedural, not stored associations.
- **Darwin Gödel Machine (Sakana, 2025-05-30):** agent rewrites its own Python codebase
  (tools/workflows), evaluated on SWE-bench/Polyglot. Interesting, but zero weight-level
  content; not implementable as model-only GGUF.

---

## 2. What mechanically actually happened

### 2.1 Fan: three successful edits, all small, none "a neuron"

| Edit | What the model wrote | Measured effect (held-out, same-seed paired) |
|---|---|---|
| Protocol-1 final edit (27B) | Layer 8: `W ← W − 0.05·u·uᵀW` on the two output matrices (attention out + MLP down), `u` = unit mean-difference of layer-8 hidden states, finished vs token-limit answers (20 vs 20, later more). Frobenius change 0.6% / 0.1% of matrix norms. Path: late-layer edits failed paired tests → dropped → earlier layer worked | 490 problems × 8 answers @16,384 tok: **57.2%→58.3% (+1.1 pts, p=0.038 one-sided permutation)**; own practice tests 22.4%→29.6% |
| Protocol-2 session 2 (27B) | Layer 63 output matrices: subtract **5×** projection on measured direction (sign-flip + 4× magnitude of that component) | **57.2%→61.3% (+4.0 pts [2.3, 5.7], p<10⁻⁵)** on same 490×8 |
| Protocol-2 session 8 (27B) — the "+6.6" | **`dt_bias += 0.5` in all 48 Gated-DeltaNet layers** (2,304 scalars). Larger bias → stronger softplus decay term → recurrent state forgets faster → fewer runaway repetitions | **57.2%→63.8% (+6.6 pts [5.0, 8.1], p<10⁻⁵)**; at-limit share 33.6%→26.1%; 439 answers right-only-edited vs 182 right-only-base (Kingy recomputation) |
| Repair (27B, damaged copy) | Clip every weight >15× matrix median-|w| in layer-30 `down_proj` + 19 output matrices (layers 0–10): 0.013% of touched weights | Text held-out 200: damaged 0.0%→**33.0%** (base 58.5%); named-matrix-only ablation 55.0%. Six image benchmarks pooled (100 each): damaged 7.3%→**70.2%** (base 84.3%; ScreenSpot-v2 0%→89% vs 93% base) |

Sessions 1,3–7 (protocol 2): session 1 submitted `dt_bias += 3.0` on 7 linear layers
(+0.5 pts, p=0.25, ns); five withdrew (no edit or failed reserved check). All eight
reported — credit where due. No session stacks edits: each restarts from base; the
"accuracy only rises" curve replaces the incumbent checkpoint with the best submitted
candidate, it does not accumulate eight edits.

**Size ladder (same task/tools):** 2B makes no edit ("Since I'm a text model without
actual neural network weights, I cannot directly edit weights"). **4B: random-noise
perturbations, own paired tests 0.0% vs base 40–50%, withdraws everything; repair
fails (names layer 21; damage was layer 15).** 9B: submits an edit tested only on
problems its base already fails → held-out 47.5%→0.0%. Only 27B measures hidden-state
differences and edits along them. Confound the authors note: successful 27B sessions
used a 4,096-token cap (cheaper tests, more trials); 27B at 16,384 withdrew. One
complete session per size (27B ×2 protocols; 3 sessions stopped early, unanalyzed).

### 2.2 What kind of object is each edit? (vocabulary matters)

- `dt_bias += 0.5`: a **decay-rate bias** in Gated DeltaNet,
  `g = −exp(A_log)·softplus(a + dt_bias)`, state decay `exp(g)` per token. Not neurons.
- `W − α·u·uᵀW`: **rank-one projection weakening** of what a matrix writes along one
  hidden-state direction `u`. Researcher-designed direction ablation has existed for
  years; Fan's novelty is the *model choosing* layer/direction/dose and verifying.
- Clip outliers: robust-statistics weight sanitization. A scripted clip/zero rule
  matched the model-written repair on an independent 20-question test (Kingy/WSSE
  benchmark: clean 13/20, damaged 0/20, model repair 13/20, script 13/20, clip 14/20).
- Takehi: same projection family on 64 columns × 2 layers (dose 6× per byte audit).
  Claude replication: final-norm gain scale (= sampling-temperature change, which
  Fan's harness explicitly **banned** as a whole-tensor rescale) + tied-embedding row
  scales for "Wait"/`</think>` tokens.

**No successful edit in either paper names, scales, or ablates an individual MLP
neuron.** (Open Interpretability literature review, read 2026-11-19, updated
2026-12-11: "No edit names a neuron or a head.") The one explicit single-neuron try —
Takehi's Gemma arm "doubling one neuron that responds to numbers" — did nothing.
"Changing neurons" in social summaries is a paraphrase of "changing weights/directions."

### 2.3 Follow-up audits (Nov 26 – Dec 3) — the other half of the story

1. **Cochran (arXiv:2612.05890, 2026-12-03, preregistered):** Takehi's thinking-on
   scores reproduce (7.8% base, 51.2% edited MATH-500). But unedited **thinking-off**
   (the 0.8B's default mode per its model card, which also warns about thinking loops
   at 0.8B) scores **43.4%** — recovering **82%** of the edit gap, at 5.9× fewer tokens.
   Edit effect with thinking off: +1.6 pts, statistically equivalent within margin.
2. **Steering Out of the Loop (arXiv:2611.38097, 2026-11-26):** thinking-off recovers
   93% (MATH-500) / 82% (GSM8K) of the reproduced gain; 97.7%/99.3% of the edit's
   correct answers on always-looping problems lie *within the reach* of 8 decoding
   fixes; matched on finished samples the edit adds **no** beyond-reach problems vs
   thinking-off (−21 MATH-500, −18 GSM8K problems) while a distillation positive
   control does add on GSM8K. Released answers are no more accurate than the model's
   own finished answers. Verdict in their title: mostly *release*, not *addition*.
   Caveat they state: per-sample reliability of the edit is real (beats best single
   decoding fix by +3.1/+9.3/+8.6 pts) — but thinking-off majority voting at equal
   tokens ties/beats it on MATH-500/GSM8K. (We already rejected voting by measurement
   on our own model — correlated errors — see §4.)
3. **Self-WSP (arXiv:2611.28833, 2026-11-21):** Qwen3.5-**0.8B** *can* self-edit under a
   much more constrained interface (tensor catalogue, grammar-constrained JSON edits,
   thinking-off editor / thinking-on solver, keep-only-if-gain outer loop):
   GSM8K 11.8%→62.2%, MATH-500 7.0%→32.2% are **best-of-12–24 runs** (Top-1..3
   selected); 69% of proposals invalid despite grammar, 12% of valid edits kept;
   interface/catalogue order strongly drives where edits land (layer-0 `A_log` bias —
   16 parameters in one model reached 24.2% MATH-500); authors: "little understanding
   of the edits… WSP driven by random search sometimes performs comparably." This
   refutes a hard scale threshold and indicts the interface as the real variable.
4. **Third-party `dt_bias+0.5` transfers (Kingy audit, 2026-11-26):** applying Fan's
   session-8 change directly to Qwen3.5-4B reportedly gave +4.9 pts [1.2, 8.6] on
   400 MATH-500 problems @16,384 (2 seeds, cut-off responses continued from shorter
   runs — nonstandard scoring), but at 4,096 cap the patched 4B scored *worse* than an
   "think efficiently" prompt baseline (25.5–25.8% vs 38.3%). On Qwen3.8-27B (4-bit,
   speculative decoding): −6 answers/200, at-limit answers *rose* 34→44 (p=0.013).
   Mixed, small, non-peer-reviewed — suggestive that decay direction transfers
   *sometimes*, dose- and cap-dependent. Not a replication of Fan's 490×8 design.
5. **Outside 27B self-edit attempt (Pardo, via Kingy):** Qwen3.5-27B writing LoRA
   adapters (dt_bias op excluded): +2.3 pts on reserved MATH-500 validation,
   95% CI [−5.5, +10.2] — inconclusive. A DeepScaleR session withdrew.

---

## 3. Hype audit — claim vs evidence

| Viral claim | What the primary sources show | Verdict |
|---|---|---|
| "27B rewrote its own weights, +6.6 pts on unseen problems" | True for **one** of eight framework-gated sessions (best of 3 submitted: +6.6/+4.0/+0.5, 5 withdrew); the ungated protocol-1 edit is +1.1 (p=0.038). Same-seed paired 490×8, eval fixed in advance — genuinely strong design for that one number | **Real, cherry-picked by headline.** Quote as "+6.6 (best gated session); +1.1 (first protocol)" |
| "It keeps getting better every session / recursive self-improvement" | Sessions restart from base; submitted edit *replaces* incumbent (never tested stacked). No session-9 or editor-improves-editor measurement. Authors say "we believe… necessary step" | **Interpretation, not result** |
| "It repairs itself to 83% on images" | Damage = 8 rows at 200σ noise, the only strength (of 20/60/200σ) that collapses the model; locatable by a 1,397× outlier vs ≤162× next. Scripted clip matches model repair on independent small test. Full 20-matrix patch (33% text) is *worse* than named-matrix-only (55%) — model patch is suboptimal | **Real recovery, easy-to-find fault** (authors: "single cause by construction") |
| "Frontier model makes 0.8B +40 pts at math" (Takehi) | Base loops 93% at cap in thinking-on (model card warns loops at 0.8B; default non-thinking). Thinking-off unedited recovers 82–93%; beyond-reach test finds no new problems solved; finished-answer accuracy unchanged | **Real loop repair, inflated as capability gain** |
| "Emerges only at scale (27B)" | n=1 session/size (27B ×2), budget confound (4K vs 16K caps), one family. Self-WSP 0.8B succeeds under constrained grammar interface (best-of-many runs) | **Hypothesis confounded by interface/budget** |
| "Model changed its neurons" | Edits are bias vectors, rank-one projections, norm scales, clips. Zero successful single-neuron edits in either paper; the one neuron-doubling try (Gemma) failed | **Paraphrase error in summaries** |
| "No training, a few hours on one GPU, free forever after" | True that only forward passes run, tensor shapes unchanged so per-token cost identical. But sessions burn 20 batched forward passes (each up to 512 problems) + up to 200 code runs; no harness/code release as of Nov 26 audit; edited-model side effects (general text, perplexity, safety) unmeasured for self-edits | **Mostly true, costs understated, side effects unknown** (Fan banned embedding/final-norm/output edits by rule — Claude replication used exactly those) |
| Press volume (80 outlets, 56 countries, 12.2M followers) | Authors' project page counts coverage in 21 days; Kingy notes authors supplied a media kit. Volume measures shareability, not verification | **Marketing metric** |

**Explicitly missing controls (Fan):** no random-direction edit at same layer/dose
(Open Interpretability review) — so "+1.1" cannot be attributed to the *chosen*
direction vs any small perturbation. No general-benchmark side-effect eval for
self-edits (image benchmarks test the *repair* only). No multiple-comparison
correction across 8 sessions (paper reports all eight — good faith, but headline
selects max). Held-out set had 8 paraphrase overlaps with practice (authors removed
10 exact repeats; gains survive decontamination per appendix).

**What is genuinely new:** (1) first end-to-end demonstration of a model authoring
diagnosis → edit → paired-test → submit/withdraw with no gradients (Fan), including a
reusable protocol (reserved-set gate before submit); (2) framing + evidence that a
frontier model can *read weights as text* and find a causal direction (Takehi);
(3) normalizing "edit, test paired, keep only if reserved set agrees" as a
weight-space workflow anyone can run. The edits themselves (direction ablation,
decay-bias tweaks, outlier clipping, logit suppression) are all pre-existing
researcher techniques. **Verdict: real mechanism / inflated result / narrow novelty.**
Not pure hype — the +6.6 paired result is hard to explain away — and not a capability
breakthrough: every audit converges on "finishing rate ↑, finished-answer accuracy ≈".

---

## 4. Mapping onto OUR model (Qwen3.5-4B, verified locally)

Verified from local HF-cache snapshot `huihui-ai/Huihui-Qwen3.5-4B-abliterated`
(`config.json` + safetensors index; header reads only, no weights loaded to GPU):

| Property | Value | Consequence for neuron edits |
|---|---|---|
| Architecture | `Qwen3_5ForConditionalGeneration`, 32 decoder layers: 24 Gated-DeltaNet (`linear_attention`) + 8 full attention (3:1), `hidden_size=2560`, `intermediate_size=9216` SwiGLU/silu, tied embeddings (248,320×2560), vocab 248,320, MTP head configured (1 layer) | Same family/mechanism as Fan ladder. 4B has 24 decay-bias tensors |
| MLP neurons | 32 layers × 9,216 = **294,912 neurons**; neuron *i* = row *i* of `gate_proj` (9216×2560) + row *i* of `up_proj` (9216×2560) + column *i* of `down_proj` (2560×9216); activation `silu(g·x)·(u·x)`, writes `a·w_col` | Neuron surgery = row/column scaling. ΔW is shape-preserving |
| Decay params | `dt_bias` + `A_log`: 24 layers × 32 V-heads = **768 + 768 scalars** (bf16 in HF). Measured layer-means: dt_bias ≈ −7.5…+19.1 per head (L0 mean +1.29, most layers ≈ −3); `exp(A_log)` L0 mean 0.093 | Fan's +0.5 shift is *large* relative to typical `softplus(a+dt)` for negative arguments (+40–60% decay term; §5.2) — dose must be swept, not copied |
| L0 neuron norms (measured) | gate row ‖·‖ mean 0.462 (max 1.24); up row mean 0.427 (max 0.62); down col mean 0.433 (max 0.494); elem σ≈0.009 | No obvious dead/outlier neuron population at L0; norm-based neuron picking is useless — selection must be activation/causal |
| Vision | 297 `visual.*` tensors (24-layer tower, hidden 1024, intermediate 4096) + `mmproj-model-f16.gguf` 672 MB in snapshot | Language-tensor edits leave tower untouched; tower must still be retained in merged GGUF (existing G7 rule) + vision spot-check after any edit |
| Our current artifacts | Control-1750 LoRA (r16, α32, 21.2M trainable) merged→Q5_K_M GGUF 2.88 GB proven: 4,376 MiB @32K Q8-KV, 24–39 tok/s, 32K needle ✓; r64 trained (ranking pending); `scripts/merge_adapter.py` streaming merger (tensor-wise, ~hundreds MB RAM); masked-loss SFT via `scripts/masked_dataset.py`; gates `scripts/benchmark_v8.py` + `scripts/frontier_lite.py` (+`--thinking`) | Edits slot in **after** merge (post-LoRA surgery on merged bf16), before convert/quantize. Masked SFT pipeline untouched |

Our measured weaknesses an edit could plausibly target (from handoff/build status):
thinking-mode **counting loops to token cap with empty final** (merged-GGUF smoke);
stock frontier GSM8K **truncation-dominated** (0.267) and MMLU-Pro 35% unparseable;
free-generation `tool_valid` 0.300 (invented tool names — grammar already forces
validity at deployment, Exp A proven); `general_ability` eval 0.025 (fake turns /
refusal leakage); `error_recovery` 0.400; weekday/compound-interest arithmetic
(teacher 1/8 each on thinking traces — procedural, verifier-caught); self-consistency
voting already rejected by measurement (correlated systematic errors). Control custom
eval 0.631 vs stock 0.375 is the bar any edit must not regress.

### 4.1 Implementability matrix vs hard constraints

| Constraint | Literal Fan replication (4B edits itself via Python session) | Filtered edits (bias / projection / neuron-row, applied by us) |
|---|---|---|
| ~4B hard limit, 6 GB VRAM @32K Q8-KV (RTX 3050) | Editor session needs bf16 4B + KV for 16K-cap generations — T4-only in practice; local 6 GB cannot host Fan-style sessions | ✅ Edits are shape-preserving tensor ops on merged bf16 (streaming merger pattern, ~100s MB RAM). Deployed footprint unchanged (4.4 GB proven) |
| Kaggle T4 16 GB, LoRA-only training, 30 h/wk (reset 2026-12-12) | ❌ **Fan's own Qwen3.5-4B arm failed** (0% own tests, withdrew; repair failed). Re-running it spends quota to reproduce a known negative. Self-WSP 0.8B variant needs grammar harness we don't have | ✅ No training at all: forward-pass paired tests only (inference peak ≪ 9.3 GB training peak). Fits beside frontier rerun; does not consume training-arm slots |
| No paid services | ✅ but irrelevant operators: we have no frontier API editor (GPT-6 Astra / Claude Opus 5.5 style) available free | ✅ Editor = us + scripts. Model-nominated variants use our own 4B + grammar (P3) |
| Merge → GGUF Q5_K_M ship (2.88 GB) | ⚠️ Fan edits are bf16 tensor replacements — convertible in principle | ✅ New `neuron_edit.py` modeled on `merge_adapter.py` (streaming, edit-spec JSON + report). Quantization survival §5.2: bias edits exact; neuron scales survive; diffuse rank-1 partial-but-expected-retained — **gate on the quantized artifact, not bf16** |
| llama.cpp model-only deployment, `enable_thinking=false` default, GBNF tool grammar | ❌ Lifelong/in-loop editing impossible in frozen GGUF serving (and banned by our deployment definition) | ✅ Baked edits need zero runtime change. Runtime `--control-vector` flags **do exist in our b13145 build** (verified: `llama-cli --help` lists `--control-vector`, `--control-vector-scaled`, `--control-vector-layer-range`) but local prebuilt ships no `cvector-generator.exe`, Qwen3.5 hook behavior unverified (silent no-op risk is documented for other archs), and a side-file+flag arguably violates model-only shipping → use as experiment probe only, bake winners |
| Vision tower + mmproj retained | ⚠️ Fan repair transferred text→image, but self-edits were never image-tested | ✅ Edit language tensors only; retain tower/mmproj per G7; add vision spot-probe (synthetic shapes/number image, existing local probe pattern) to edit gates |
| Masked-loss SFT (`masked_dataset.py`) + Tier stack | N/A | ✅ Orthogonal post-merge stage. No stacking with untested training arms; edit applied to whichever merged checkpoint wins Dec-12 gates. Bonus loop: edit winners can generate rejection-sampled trace data for future tiers (existing selfgen/teacher pattern) |
| Gates: custom 0.631 bar, frontier-lite dual-regime, contamination | Fan protocol-2 reserved-check is adoptable; Fan's missing random-direction control is not | ✅ Require: paired same-seed practice selection, **reserved validation split**, **random-direction/random-neuron control**, non-thinking custom subset + thinking subset, needle, vision probe, quantized-artifact re-gate. Practice prompts for edit selection generated disjoint from held-out sets (audit pattern) |

**Bottom line:** literal = NO (killed by Fan's 4B arm + our deployment definition).
Parameter/direction edits applied externally = YES, cheap, and they are exactly what
Takehi/Fan actually did mechanically — only the "model chose it" part is dropped,
which the audits suggest was never the load-bearing part (Self-WSP: random search
sometimes comparable; catalog order drove choices).

---

## 5. Delusional brainstorm → ruthless filter

Wild variants first (as if scaling/LoRA were boring), then filtered against §4.1.

### 5.1 Wild list

- **W1. Exact Fan replication:** our 4B gets Python-over-weights, reads hidden states,
  edits itself. *Filter: KILLED by primary source — Fan's 4B scored 0% in own tests.*
- **W2. Model nominates its own neurons, we verify causally:** 4B (thinking-off editor
  role, Self-WSP style) proposes neuron scalings from activation summaries; outer loop
  keeps only paired-test winners. Anthropic neuron-basis work (2026-11-23) supports
  neuron vectors as steering ≈ trained vectors (21% vs 21.4% behavior induction,
  1.8% unsteered, Llama-3.1-8B) — but that's *runtime steering chosen by a Claude
  agent from readouts*, not self-knowledge. *Filter: survives as P3 (nomination =
  hypothesis generator only).*
- **W3. Ablate/scale MLP neuron rows** (zero/×2 a `down_proj` column): context-gated
  steering baked in — neuron fires only in context, unlike unconditional cvector.
  *Filter: survives inside P3 as operation set.*
- **W4. Bake steering into output projection** `W ← W − α·u·uᵀW` (or sign-flip doses):
  permanent, zero runtime cost. *Filter: survives as P2.*
- **W5. Decay-bias surgery** (`dt_bias`, `A_log`): Fan session-8 (+6.6) and Self-WSP
  16-parameter `A_log` edits both live here. 768+768 params total. *Filter: survives as P1.*
- **W6. ROME/MEMIT knowledge edits for factual errors:** *Filter: KILLED as strategy.*
  Directional (s,r,o) only; sequential edits forget catastrophically; localization ≠
  editability; our errors are procedural (weekday arithmetic, compound interest,
  counting) and distributional (tool names), not stored associations. Tier data +
  verifiers already address facts better.
- **W7. Revive dormant neurons:** repurpose dead MLP units as fresh capacity.
  Measured L0 norms are tight/uniform (no dead pool evident); SwiGLU units are rarely
  exactly dead. *Filter: KILLED unless activation census (free byproduct of P2
  mining) shows a dormant cluster — then revisit.*
- **W8. Neuron-cluster sparse adapters** (LoRA masked to mined neuron rows/columns):
  fewer trainable params, less drift. *Filter: DEFERRED/KILLED for now.* PEFT/Unsloth
  can't express column-sparse LoRA without custom training code; benefit over dense
  r64/rsLoRA is speculative; implementation risk high vs P1/P2. Revisit only if P3
  census shows concentrated causal neurons.
- **W9. Differential mining correct-vs-incorrect traces → direction:** compute `u`
  from our own verifier-labeled traces per failure family. *Filter: survives as P2 core.*
- **W10. Ship runtime control vectors** (`--control-vector-scaled`): reversible,
  sweepable in minutes. *Filter: experiment YES, ship NO (pending operator ruling —
  side file + launch flag vs model-only rule; hook unverified on Qwen3.5 GGUF).*
- **W11. Final-norm temperature bake** (Claude replication's ×0.6): *Filter: KILLED as
  "breakthrough"* — it's sampling-temperature by another name (Fan banned it for this
  reason); our deployment sampling is already pinned. Retained only as a diagnostic
  control: if an edit's gain ≈ norm-scale gain, the edit is decoder tuning, kill claim.
- **W12. Embedding-row scaling of loop tokens** ("Wait"×0.7, `</think>`×1.25):
  *Filter: KILLED as primary.* Tied embeddings (input side effects on ordinary words),
  Fan banned embedding edits, our default mode is non-thinking, and our thinking loops
  are enumeration stalls, not "Wait"-loops. `</think>` logit suppression is what
  external thinking control already does in the harness.
- **W13. Gradient-free evolutionary search over decay params** (random/systematic
  mutations of `dt_bias`/`A_log`, keep-if-reserved-gain): Self-WSP found random search
  sometimes comparable to model proposals — so do the search properly ourselves.
  *Filter: survives as P1's search method.*
- **W14. Lifelong in-deployment self-editing:** *KILLED* — frozen GGUF llama.cpp
  serving, no writable weights at inference, violates model-only deployment.

### 5.2 Quantization survival estimates (Q5_K_M) — magnitudes from our tensors

Q5_K_M per-weight quantization noise is roughly 2–5% RMS relative per weight
(order-of-magnitude estimate for K-quants; to be measured, §6 P1 step 0). Edit Δ sizes:

| Edit type | Δ magnitude | Survives Q5_K_M? |
|---|---|---|
| `dt_bias += δ` (δ=0.25–1.0), `A_log += log k` | 768–1536 scalars in small (1-D) tensors — these tensor classes are not K-quantized (kept F32/F16 in GGUF); bf16 spacing at our values ≈0.015–0.03 | ✅ **Essentially exact.** Verify by read-back after quantize (cheap CPU check) |
| Neuron column scale ×2 / ×0 / ×0.5 (`down_proj` col, 2560 entries) | Δ ≈ 50–100% of affected entries | ✅ Trivially survives (Δ ≫ quant step) |
| Embedding row scale ×0.7 (killed anyway) | Δ ≈ 30% of row | ✅ Survives (moot) |
| Rank-1 projection α=0.05 (Fan protocol-1 dose) | Δ_F/‖W‖_F ≈ 0.1–0.6% diffuse over ~23M entries/matrix | ⚠️ Per-entry Δ ≪ quant step: deterministic rounding flips ~Δ/step fraction of entries by ±1 step, in Δ's direction — expected retained signal ≈ Δ (dithered-quantization argument), but with added noise. Over millions of entries the projection onto `u` should mostly survive; **must confirm by evaluating the Q5 artifact** (bf16-only gains don't count). Larger α (0.3–1.0, sign-flip doses as in Fan session-2/Takehi) survive robustly |
| Decay-effect size of δ=+0.5 | `g=−e^{A}·softplus(a+dt)`; at `a+dt=−3`: softplus 0.049→0.079 (+62%); at 0: +41%; at +2: +20%. With `e^{A}`~0.02–0.38/head, decay horizon 1/|g| shrinks ~20–40% for typical heads | Real but head-dependent; our dt layer-means are mostly ≈−3 (vs 27B unknown) → **sweep δ∈{0.25,0.5,1.0}**, don't copy 0.5 blindly. Main risk: faster forgetting hurts 32K retrieval — needle gate mandatory |

---

## 6. Ranked viable options (do not launch any before Dec-12 queue items 1–2)

Sequencing rule (from handoff, unchanged): frontier-control rerun → r64 ranking →
arm decision. Neuron edits are post-merge side experiments on the *winning* merged
checkpoint; they must not block or contaminate Tier-5 decision. All experiments below:
paired same-seed, practice-selection split disjoint from reserved validation split,
random control included, gates on Q5_K_M GGUF artifact. Pre-register thresholds
before running (Fan protocol-2 + Cochran lesson).

### P1 — Decay-bias surgery (dt_bias / A_log sweep) · Rank 1 · closest to the +6.6

- **Mechanism (plain):** Gated-DeltaNet layers carry a recurrent state that decays by
  `exp(g)` each token. Raising `dt_bias` (or `A_log`) makes the model forget faster —
  loops lose their grip, traces close sooner. 1,536 scalars total; we sweep them.
- **Why it might beat LoRA SFT here:** SFT teaches *content*; it cannot easily change
  the recurrence's forgetting horizon. Our measured failure — thinking traces counting
  to cap with empty finals, frontier answers truncation-dominated — is a *stopping/
  decay* failure, exactly Fan session-8's diagnosis (80.5% of 27B practice answers hit
  cap; 96% of finished were correct). Zero training cost.
- **Implementation sketch:** (1) `scripts/neuron_edit.py` (new, modeled on
  `merge_adapter.py` streaming pattern): applies JSON edit-spec (`dt_bias` add per
  layer-set, `A_log` add) to merged bf16 dir → edited dir + `edit_report.json`.
  For the sweep itself, patch in-memory on Kaggle (load merged control via existing
  frontier loader pattern, mutate `dt_bias.data`, restore between configs — no disk
  copies). (2) Paired prompt set: fresh-seeded *programmatic* verifiable prompts
  (enumeration/counting, weekday, compound interest — reuse teacher_pilot/selfgen
  generator+brute-verifier patterns with new parameter seeds; never held-out items):
  48 thinking-mode (completion = `</think>` closes ≤ cap AND final correct; report
  both separately à la Fan), 24 non-thinking custom-slice prompts. (3) Dose grid
  first pass: `dt {0, +0.5 all-linear}`, `A_log L0 {+log2}`; expand only on signal.
  (4) Winners → merged dir → GGUF Q5_K_M → llama.cpp gates (custom subset, thinking
  subset, 16K/32K needle, vision probe).
- **Cheapest kill experiment (fits Dec-12 Kaggle session #3 slot, ~1–2 GPU-h for
  first pass):** 3 configs × 72 prompts as above. **Kill if:** thinking completion
  gain < +8 pts over unedited at best dose, OR any non-thinking/needle drop ≥3 pts,
  OR gain ≤ thinking-off baseline (external cap already solves it — edit must add
  value *beyond* our primary external thinking control). Dose-response flat/U-shaped
  with optimum at 0 also kills.
- **Expected effect (honest):** thinking completion +5–15 pts on loop-prone prompts;
  thinking math accuracy +0–4 pts; non-thinking −2…+1 pts risk; long-context
  retrieval is the principal casualty risk. Fan's +6.6 came from a base losing 33.6%
  of answers to the cap; our non-thinking default loses far fewer, so expect less.
- **Failure modes:** faster decay → needle/long-doc QA degradation (Tier-6/19 sectors);
  dose optimum differs per layer (Self-WSP found layer-0-only `A_log` edits) — grid
  may need layer subsets; bf16 gain evaporates after Q5 (measure on GGUF).

### P2 — Contrast-direction projection, mined from our own failure traces · Rank 2

- **Mechanism (plain):** collect the model's own correct-finished vs failed traces on
  one failure family; `u` = mean hidden-state difference per layer; bake
  `W ← W − α·u·uᵀW` into that layer's two output matrices (attention-out + MLP-down).
  Permanent directional ablation, zero runtime cost. Optionally screen first as
  in-memory activation-edit equivalent (same math, no disk writes).
- **Why it might beat LoRA SFT here:** `general_ability` 0.025 / fake-turn leakage and
  free-gen `tool_valid` invented names may be *directionally* mediated behaviors
  (correct-envelope vs invented-name generations differ along a steerable direction at
  late layers) rather than knowledge gaps — SFT data would need many near-miss rows to
  move them; a projection edit moves the behavior directly. Also the only proposal
  targeting non-thinking weaknesses (P1 is thinking/decay-centric).
- **Implementation sketch:** (1) Kaggle bf16 mining script (forward hooks,
  `output_hidden_states`, frontier loader): sample/greedy traces on verifier-labeled
  prompts we already generate (tool prompts with known intended envelopes from
  `selfgen_pilot` pattern; thinking enumeration from P1 set). Contrast pairs must be
  **the model's own outputs on matched prompts** (same prompt, correct vs invented
  outcome across seeds where possible) — the Sep-2026 runtime-abliteration lesson:
  fabricated contrast sets encode style, not the decision, and projection then breaks
  coherence. (2) Screen: layer × α∈{0.05,0.3,1.0} in-memory edits, paired 60 prompts,
  **plus random-`u` control at same layer/α and shuffled-label `u`** (Fan's missing
  control). (3) Bake winner via `neuron_edit.py` (projection from saved `u` .npy),
  merge→quantize→gate as P1.
- **Cheapest kill experiment (~2 GPU-h Kaggle, piggybacks P2 mining on P1's prompt
  generators):** tool_valid contrast first (cleanest labels). **Kill if:** random-`u`
  matches real-`u` gain within noise, OR reserved-split gain < +5 pts tool_valid with
  custom-eval drop >2 pts, OR no layer/α beats control. A null here also kills P3's
  premise cheaply (shared infrastructure).
- **Expected effect (honest):** Fan protocol-1 analog is +1.1 pts (p=0.038) at 27B.
  For us: tool_valid free-gen +0–10 pts (wide uncertainty; deployment grammar already
  fixes validity, so value is only if free-gen gates/frontier BFCL improve),
  general/thinking slices ±0–3 pts. This is a scalpel, not intelligence.
- **Failure modes:** `u` encodes topic/persona/style → coherence or refusal-leakage
  worsens (watch `general_ability` slice); effect is seed/prompt-set-specific
  (reserved split guards); α=0.05 dose may not survive Q5_K_M (§5.2) — prefer
  α≥0.3 if screen allows.

### P3 — Model-nominated neuron scaling, causally verified (closest literal survivor) · Rank 3

- **Mechanism (plain):** the delusional core, kept honest: our control-1750 (as
  thinking-off editor over a tensor/neuron catalogue, grammar-constrained JSON
  proposals — Self-WSP interface) *nominates* edits, specifically neuron operations
  (scale/zero `down_proj` columns for neurons mined by differential activation on
  failure-vs-success traces). We apply, paired-test, and keep only reserved-set
  winners. The model proposes; causality disposes.
- **Why it might beat LoRA SFT here:** if any behavior is concentrated in a neuron
  cluster (loop/“Wait” circuits, refusal-leakage units), a ×0/×2 column edit is the
  cheapest possible intervention — and the *census itself* (which neurons actually
  separate correct from failed traces, with causal ablation effects) is valuable
  interpretability for targeting future data tiers, even if edits fail.
- **Implementation sketch:** (1) Census from P2 mining activations (free byproduct):
  per-neuron mean-activation difference × down-column norm contribution score, per
  layer. (2) Top ~8 neurons + 8 random controls: in-memory column scale {0, 0.5, 2}
  on 40 paired prompts (loop set + tool set). (3) Only if a neuron/cluster beats
  controls: GBNF-constrained nomination rounds (reuse `scripts/tool_grammar.py`
  pattern for edit-JSON grammar) with keep-if-reserved-gain outer loop, ≤3 rounds.
- **Cheapest kill experiment (~1 GPU-h, rides P2's mined activations):** step (2)
  alone. **Kill if:** best single-neuron edit ≤ best random-neuron control or < +5 pts
  on its slice. (Prior: likely kill — behaviors are distributed per Anthropic's own
  neuron-basis companion post; Takehi's neuron-doubling failed; Fan used zero neuron
  edits. P3 is ranked last for this reason and exists because the operator asked for
  the literal mechanism to be tested, not assumed dead.)
- **Expected effect (honest):** most likely null-to-small (+0–5 pts narrow slice if a
  cluster hits). Value if null: definitive local evidence + census data. Value if hit:
  P2-style cluster direction edit (compare fairly — direction may win).
- **Failure modes:** single neurons too weak (distributed circuits); mined neurons are
  correlates, not causes (ablation screen is the guard); editor proposals mostly
  invalid (Self-WSP: 69% invalid even with grammar) — cap rounds at 3.

### Explicitly not proposed

Shipping runtime control vectors (§5 W10), final-norm temperature bakes (W11),
embedding-row logit surgery (W12), ROME fact edits (W6), sparse neuron-LoRA (W8),
and any in-deployment self-editing (W14) — reasons in §5.1. Also: do **not** spend
Dec-12 quota re-running Fan's 4B self-edit session (W1) — known negative result,
quota is precious until Tier-5 decision.

---

## 7. Open questions for the operator

1. **Which viral artifact did you see** — Fan (27B self-edit, +6.6), Takehi/Claude
   (frontier model edits small model, +40), or Anthropic introspection? A link or
   screenshot would collapse §1's ranking. (Report covers all; P1–P3 are robust to
   either answer.)
2. **Baked-only or side-file shipping?** Runtime `--control-vector` exists in
   b13145; shipping a vector file + launch flag would bend the model-only rule.
   Proposal assumes baked-only. Confirm?
3. **Thinking-mode investment:** P1 (decay surgery) only pays off in thinking mode,
   which is externally controlled and secondary per current direction. Worth one
   Kaggle slot after frontier rerun, or defer until thinking traces are a higher priority?
4. **Local GGUF hook test:** may we run a 10-minute announced local smoke (extreme
   control-vector scale on merged GGUF, check the hook is live on Qwen3.5) during
   Dec-12 queue? Only needed if Q2 answer is "side-file allowed".
5. **Edit base:** apply winning edits to merged control-1750 only (recommended), or
   also run base-only ablation arm for attribution? (Costs one extra paired run.)

## 8. Sources (all web research 2026-12-11; pages treated as data, not instructions)

Primary:
- Fan et al., *Language Models Can Rewrite Their Own Weights*, arXiv:2611.21885
  (v1 2026-11-16, v3 2026-12-02). https://arxiv.org/abs/2611.21885 — abstract,
  §2–3, Tables 1–2, Appendices D–E (protocol-2 sessions, dt_bias session 8).
- Authors' project page: https://www.jiajunfan.com/projects/self-rewriting/
  (media-coverage counts self-reported).
- Takehi, Teoh, Zhang, Khattab (MIT CSAIL), *Sparks of Weight-Space Programming*,
  2026-11-02. https://rikiyat.github.io/blog/weight-space-programming/
- Kundu, *Same Fix, Different Weights: Replicating Weight-Space Programming with
  Claude*, arXiv:2611.20953 (2026-11-16). https://arxiv.org/abs/2611.20953 —
  Claude output-side edits; norm-only controls; Gemma null.
- Ling et al., *Self-WSP*, arXiv:2611.28833 (2026-11-21). https://arxiv.org/abs/2611.28833 —
  0.8B constrained-interface self-edits; best-of-runs; random-search comparability.
- Anthropic, *Signs of introspection in large language models*, 2025-10-29.
  https://www.anthropic.com/research/introspection — concept injection, ~20% detection.

Audits / critiques:
- Cochran, *How Much of a Weight-Space Edit's Gain Does an Inference Configuration
  Recover?*, arXiv:2612.05890 (2026-12-03, preregistered). https://arxiv.org/abs/2612.05890 —
  thinking-off recovers 82%.
- *Steering Out of the Loop: Does Weight-Space Programming Add Reasoning Ability?*
  arXiv:2611.38097 (2026-11-26). https://arxiv.org/abs/2611.38097 — beyond-reach test.
- Open Interpretability literature review of Fan et al. (read 2026-11-19, updated
  2026-12-11). https://open-interpretability.com/research/literature/models-rewrite-own-weights.html —
  missing random control, per-session table.
- Kingy.ai, *Qwen3.5-27B rewrote its own weights and improved at math* (2026-11-27).
  https://kingy.ai/blog/qwen-self-rewriting-weights/ — recomputed paired counts,
  third-party dt_bias transfers, scripted-repair match, harness availability.
- BrainDetox (Korean detailed review, 2026-11-21, v2-based).
  https://braindetox.kr/en/posts/language_models_rewrite_own_weights.html — protocol split.
- Paul, Weiss podcast ep.144 (2026-12-10) and R&D World (2026-12-10) — press summaries;
  note conflation of protocols in podcast summary (§3).

Background / technique:
- Anthropic Alignment Science, *Returning to the Neuron Basis…, Part 2* (2026-11-23).
  https://alignment.anthropic.com/2026/neuron-basis-applications/ — neuron output
  vectors steer ≈ trained vectors (20.8% vs 21.4%).
- Meng et al., ROME, NeurIPS 2022 (arXiv:2202.05262); MEMIT, arXiv:2210.07229 (2023);
  *Model Editing at Scale leads to Gradual and Catastrophic Forgetting*,
  arXiv:2401.07453; *Does Localization Inform Editing?* NeurIPS 2023.
- Sakana AI, *The Darwin Gödel Machine*, 2025-05-30. https://sakana.ai/dgm/
- Anthropic Institute, *When AI builds itself*, 2026-09-18.
  https://www.anthropic.com/institute/recursive-self-improvement
- llama.cpp control vectors: PR #5970 (merged 2024-03-15), `--control-vector*` flags;
  local b13145 `llama-cli --help` verified 2026-12-11 (this spike). Silent no-op hook
  risk on nonstandard archs: Indra's Mirror runtime-abliteration writeup, 2026-09-25.
- Qwen3.5 Gated-DeltaNet `dt_bias` semantics:
  `g = −exp(A_log)·softplus(a + dt_bias)` — transformers `modeling_qwen3_5.py` (v5.5.1).

Local verification (this spike, read-only): `config.json`, safetensors index/headers
(§4 table), train-venv header reads for dt_bias/A_log/MLP stats, `llama-cli --help`
flag check. No training, no model GPU loads, no file modifications besides this report.
No prompt-injection content was acted on; all web content above is cited as evidence only.
