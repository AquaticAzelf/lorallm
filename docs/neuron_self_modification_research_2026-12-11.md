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
  > **Round-2 correction (operator, 2026-12-11):** "NO" above is the verdict on *Fan's
  > exact protocol only* (4B as its own unsupervised editor), not on neuron-level
  > intervention on our 4B. Round 1's P1–P3 filtered Fan/Takehi edits; §9 below supersedes
  > that framing with our own invented breakthrough protocol designed around Fan's
  > failure causes. Read §9 as the operative conclusion.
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

## 9. Round 2 — the operator's correction: our own breakthrough

Operator correction, verbatim in substance: Fan's 4B self-edit failing (0%, withdrew)
is evidence about **one protocol** — a 4B model as its own unsupervised editor — not a
verdict that neuron-level intervention on our 4B is dead, and not a place to stop.
Round-1 P1–P3 were filtered versions of Fan/Takehi edits. This section invents our own
protocol, diagnoses Fan's failure causes, and designs around each one. Round-1 sections
stand as the audit trail; §9 is the operative design.

### 9.0 Why Fan's 4B loop failed — five causes, five design answers

| # | Failure cause (evidence) | Design answer in our protocol |
|---|---|---|
| 1 | **Editor reasoning quality.** Fan's 4B/9B proposed random-noise perturbations (`randn*0.01`) and guessed again after failed tests; only 27B measured hidden-state differences. A 4B is a weak unsupervised scientist, but a fine pattern-completer | Model never writes raw code or picks doses. At most it *nominates/ranks loci* from mined summaries via GBNF-constrained JSON (a completion task). Locus mining itself is done by scripts (Δ-census + activations), so the protocol works even if nomination is worthless — nomination is an optional prior, never load-bearing |
| 2 | **Unverifiable self-judgment.** Selection rested on the model's own paired-test reading. 9B tested only on problems its base already failed (no downside visible) and shipped a 47.5%→0% edit. Self-report is not a fitness function | Fitness is **external brute-force verifiers on generated prompts** (strict envelope/schema + grounding match; programmatic arithmetic answers) plus disjoint reserved splits. Model self-report is ignored by construction — it cannot enter selection |
| 3 | **Unconstrained edit space.** Any tensor × any Python: astronomically large for a weak editor (Self-WSP: 69% of even grammar-constrained 0.8B proposals invalid) | Genome restricted *a priori* to K mined neuron-triplet loci × 2–4 discrete alleles (§9.2). Every genome is legal, bounded (≤0.2% of weights differ), and revertible per locus |
| 4 | **Budget mismatch.** 16,384-token tests → few, slow, noisy trials (27B only succeeded when it dropped to a 4,096 cap and tested more) | Short generated prompts (≤512 completion tokens), greedy paired seeds (common random numbers across offspring), batched forward passes only. One fitness eval ≈ 1–2 min on T4 |
| 5 | **No causal grounding / editor=solver contamination.** Guessed edits; the edited weights also degrade the editor's next proposal | Every kept allele passed a paired causal test against both parents; sham genomes (random loci, identical budget) control winner's-curse. Editor weights are frozen; offspring never propose |

New empirical grounding for the design (round-2 local runs, CPU-light):
control-1750's LoRA targeted **only** `q/k/v/o/gate/up/down` projections
(adapter_config regex; GDN `in_proj_*`/`out_proj`, `dt_bias`, `A_log` untouched), so
base and merged-control differ in exactly 128 tensors, and their decay parameters are
identical. A per-neuron Δ census of the r16 adapter (Gram-trick exact norms,
`scripts/neuron_edit.py census`, verified against an independent inline computation)
shows LoRA Δ mass is **diffuse**: mean triad Δ-norm 0.0128, max 0.066; the top-256 of
294,912 triads hold **0.3%** of Δ mass, top-1% per layer holds ~2%. Consequence: ranking
neurons by Δ size alone is useless. Loci must be mined by **activation-weighted Δ**
(Δ-norm × how much the neuron fires on failure traces) and **activation differences**
between correct and failed traces — then screened causally. That mining is step 1 of
the flagship.

### 9.1 FLAGSHIP — the Triad Tournament (triplet-allele breeding with verifier fitness)

**Plain-language mechanism.** Take the two checkpoints we already own — base and
merged control-1750 (r64 joins as a third donor once ranked). They differ only where
LoRA wrote. For 1,024 specific MLP neurons ("triads": a neuron's gate row + up row +
down column, kept coherent), each parent checkpoint carries a different allele.
Breed offspring genomes: per locus, inherit the triad from base or from control
(uniform crossover), with rare mutation alleles (zero the down-column, or double it).
Evaluate each offspring's *weights* — built in memory by swapping cached triad rows,
no disk copies — on freshly generated, brute-force-verifiable prompts the model has
never seen, paired on identical seeds. Keep the alleles that win; recombine; repeat
for a few generations. The winning genome is baked to disk once through the streaming
edit-applier, quantized, and put through the normal gates. Nobody asks the model
whether the edit is good. The verifier decides.

**Why this could beat LoRA SFT on `tool_valid` (0.300, invented tool names).**
Dense LoRA moved everything at once (rank-16 Δ smeared over all 9216 neurons/layer —
measured diffuse above) and never causally evaluated which loci help canonical tool
names vs which cause invented synonyms or general_ability leakage (0.025). SFT data
can only push gradients; it cannot subtract its own side-effects locus-by-locus.
Breeding can: loci whose control allele produces invented names get outcrossed to the
base allele while loci carrying canonical-envelope behavior are retained — in
combinations gradient training never tried. Fitness is the exact strict verifier
(schema + argument grounding, the `selfgen_pilot` standard) on unlimited generated
prompts with known intended envelopes, so selection pressure targets the measured
weakness directly rather than hoping data mixes generalize to it.

**Division of labor (the invention's core):** miner scripts propose loci → optional
4B nomination prior (GBNF JSON ranking of mined locus summaries; control checkpoint,
thinking-off, frozen) → tournament applies genomes → brute verifiers + reserved
splits select → streaming applier bakes only the final winner. The 4B succeeds at the
one sub-role it is demonstrably capable of (pattern ranking over a tiny catalogue);
causality, judgment, and arithmetic are entirely external. This is the direct
structural answer to Fan causes 1, 2, 5.

**Step-by-step protocol (existing assets only):**
0. *Donors (have):* base bf16 snapshot (local HF cache); merged control-1750 bf16
   (`.superpowers/merged-control1750/`); r64 merged via `scripts/merge_adapter.py`
   after Dec-12 ranking (third allele source, optional phase 2).
1. *Mining (Kaggle bf16, forward-only, ~1 GPU-h):* generate traces on generated
   prompt sets with the frontier-loader pattern (Unsloth-first + lora_B guard):
   tool prompts (intended envelope known; label correct-canonical vs invented-name
   by strict verifier) and guardrail short-answer prompts. Record per-layer
   hidden states + MLP activations. Score every triad by (a) activation-weighted Δ:
   ‖Δtriad‖ × mean|a| on failed traces; (b) |mean a(correct) − mean a(failed)|;
   (c) ‖Δtriad‖ alone. Take the union of top loci per score, cap 64/layer →
   **K=1,024 loci** (kill-pass uses top-512). Optional: control-1750 ranks the
   mined summaries via GBNF JSON (`scripts/tool_grammar.py` pattern) — used only to
   order mutation sampling, never to select.
2. *Donor row cache (CPU RAM):* per donor, slice the K triads from safetensors:
   1,024 × (2560+2560+2560) × 2 B ≈ **15.7 MB per donor**. Trivial.
3. *Tournament (Kaggle bf16, in-memory):* load merged control once. Genome =
   K alleles ∈ {C(control), B(base)} + 2% mutation alleles {Z: down-col=0,
   D: down-col×2}. Population 16: parents = all-C (=control), all-B (=base),
   14 crossover/mutation offspring. Apply genome by row-swaps into the resident
   weights (restore between evals). Fitness batch: 96 generated tool prompts
   (greedy, pinned template, `enable_thinking=false`, same prompt/seed set for
   every offspring) scored by strict verifier → tool_valid_strict; guardrail
   batch: 48 generated short general/no-tool prompts. Fitness =
   tool_valid_strict − max(0, guardrail_drop_vs_control). Elites (top 4) recombine
   (uniform per-locus crossover + 1% mutation) for 3 generations. **Reserved
   validation** (fresh generator seeds, disjoint from every selection batch)
   scores only generation elites — selection never sees it.
4. *Bake + ship gates:* winner genome → edit-spec JSON (`transplant_triad` ops,
   donor=base) → `scripts/neuron_edit.py apply` on merged-control bf16 (streaming,
   `merge_adapter.py` pattern) → llama.cpp convert → Q5_K_M → full gates:
   custom slices, frontier-lite thinking subset, 16K/32K needle, vision probe,
   GGUF tool-grammar proof. Ship only as a *new candidate checkpoint* beside the
   Tier-5 winner; dual-regime gate decides.

**Exact edit objects / counts (Qwen3.5-4B):** one locus = triad (gate row 2,560 +
up row 2,560 + down col 2,560 = 7,680 values). K=1,024 → winner differs from control
in ≤7.86M values (0.20% of ~4B), all of them *exact row copies* from base (or
zero/×2 mutations on ≤2% of loci). No other tensors touched; vision tower, GDN,
embeddings, norms untouched. Quantization: transplanted rows are ordinary bf16
weights — Q5_K_M treats them exactly like native rows, and locus differences vs
control are O(weight magnitude), not epsilon deltas, so survival is not in question
(in stark contrast to α=0.05 diffuse projections, round-1 §5.2). Verify on the
quantized artifact anyway (existing rule).

**Cheapest kill experiment (pre-registered; ONE generation kill-pass, ~2–3 GPU-h
in the post-Tier-5 parking slot, §9.4):** K=512 mined loci; population = {control,
base} + 12 bred offspring + **12 sham offspring** (same K/population, loci drawn
randomly outside the mined set, same crossover/mutation rates). Common paired
96 tool + 48 guardrail generated prompts for selection; disjoint reserved
96+48 for validation.
- **Kill criteria (fixed before running):** abandon the tournament if (i) best
  bred offspring's *reserved* tool_valid ≤ control's reserved tool_valid + 5 pts, OR
  (ii) best bred ≤ best sham + 3 pts on reserved set (mining carries no signal), OR
  (iii) any offspring beating control on tool also drops guardrail >3 pts.
- **Continue criterion:** ≥+5 pts reserved tool_valid over control AND ≥+3 pts over
  best sham AND guardrail within 3 pts → run generations 2–3 at K=1,024.

**Expected effect (honest):** if tool-name behavior is locus-separable,
free-generation tool_valid 0.300 → +5–15 pts with guardrail intact; if Δ/activation
diffuseness (measured) extends to *causal* diffuseness, null result — the sham arm
detects that cleanly in one generation, which is the point. Deployment impact is
bounded regardless: GBNF grammar already forces valid envelopes (Exp A proven), so
the prize is free-generation gates/BFCL-style robustness and possibly general_ability
relief, not basic validity. No effect on weekday arithmetic is claimed for this
flagship (separate slice, Alternative 2's neighborhood).

**Failure modes:** epistasis (locus interactions make crossover destructive — elite
recombination + few generations mitigate; gen-1 kill-pass bounds cost); winner's
curse over 24 genomes × 96 prompts (paired seeds + reserved set + sham); generator
distribution ≠ frontier BFCL distribution (finalists spot-checked on frontier-lite
BFCL subset before any ship decision); activation mining on greedy traces may miss
sampled-mode loci (mining uses sampled traces too, ≥2 seeds/prompt).

### 9.2 Alternative 1 — activation-weighted one-shot revert dose-response ("de-SFT surgery")

The flagship's cheap premise test, run *before* it, on the `general_ability` 0.025
leakage slice. Rank triads by activation-weighted Δ computed on leakage traces
(control generations with fake turns/refusal words on generated short-answer prompts
where base answers cleanly). Revert the top {128, 512, 2,048} triads from control to
their base alleles in one shot (no generations, no crossover), each dose paired
against a same-size random-triad sham on 64 generated leakage prompts + 64 tool
guardrail prompts. **Kill if:** no dose reaches leakage-slice ≥0.127 (5× the 0.025
floor) without tool slice dropping >3 pts, or sham matches the best dose. If it
passes, its locus ranking seeds the flagship and the dose itself is a shippable
candidate. Honest prior: measured Δ diffuseness says pure Δ-ranking fails; the
activation weighting is the mutant that gives it a chance. Edit size: ≤2,048 triads
= ≤15.7M values. Bake via the same `transplant_triad` applier; quantization-safe
for the same exact-row reason.

### 9.3 Alternative 2 — per-head decay coordinate ascent (mutated descendant of the uniform sweep)

Round-1 P1 copied Fan's uniform `dt_bias += 0.5`; the mutant here is **greedy
per-head** surgery on the 768 GDN heads (24 layers × 32 V-heads — parameters LoRA
never touched, identical in base and control). Restrict to the 64 heads whose
decay-gate activations most separate loop-cut from finished-correct thinking traces
(generated enumeration/weekday/compound prompts, brute-verified completion).
Coordinate pass: per flagged head, trial `dt_bias += 0.25` (and `A_log += log 1.5`
as second allele); keep only if paired thinking-completion improves on the selection
batch **and** a synthetic 3.4K-token retrieval probe (generated needle, 3 depths)
does not regress — retention is in the fitness from the start, which Fan's protocol
lacked. ≤128 scalars change. **Kill if:** reserved completion gain <+8 pts over
control, or retrieval drops at any depth, or kept-head count = 0. This targets the
thinking-loop weakness directly; it is *not* the flagship because it is one greedy
pass over a researcher-known parameter class — included because it is independently
cheap (~half the flagship kill-pass cost) and its head-ranking byproduct feeds
flagship locus mining (GDN-head loci are a phase-2 genome extension).

### 9.4 Killed → mutated-descendant ledger (nothing ends at a veto)

| Wild idea | Why the naive form dies | Mutated descendant that survived |
|---|---|---|
| Vision-tower conscription for text | Text tokens never route through the tower; shapes mismatch (1024/4096 vs 2560/9216) | Vision tower retained untouched; repurposed as a *negative-control slice* in every gate (any vision regression = off-target damage alarm). Donor-row cache idea (small exact row copies in RAM) carried into flagship mechanics |
| Dormant-neuron resurrection | Scaling a neuron that never fires (a≈0) changes nothing; no dormant pool evident in L0 norms | Dormant loci enter flagship as **mutation sandbox alleles** (Z/D trials on low-activation loci are nearly free experiments); activation census (firing-rate per triad) is a byproduct of mining either way |
| Final-norm / temperature bake | Sampling trick, not capability (Fan banned it); deployment sampling already pinned | Retained only as *diagnostic control*: flag any candidate whose gain is reproduced by norm-scaling alone |
| ROME/MEMIT fact edits | Directional facts only; sequential forgetting; localization≠editability | Locus-unit discipline kept (coherent triads), fact-assertions replaced by *behavior fitness* on generated verifier prompts |
| Sparse neuron-LoRA | Needs custom training code in PEFT/Unsloth; speculative vs dense r64 | Breeding achieves post-hoc sparsity with zero training-code changes (row swaps + existing streaming writer) |
| Exact Fan self-edit loop | 4B arm failed (0%, withdrew); editor quality + self-judgment causes (§9.0) | Role-split Triad Tournament: scripts mine, 4B optionally nominates, verifiers judge |
| Uniform dt_bias sweep (round-1 P1) | Copies Fan's dose; no retention eval; dose is scale/head-dependent | Alternative 2: per-head greedy ascent with retrieval-penalized fitness |

### 9.5 Prototype + Dec-12 queue parking (nothing displaced)

Prototype drafted this round (throwaway spike, main-agent review before any use):
**`scripts/neuron_edit.py`** — streaming edit-spec applier (`transplant_triad`,
`scale_triad`, `zero_triad`, `add_dt_bias`, `add_a_log`, `project_out`) modeled on
`merge_adapter.py`, plus the Gram-trick Δ-census. Verified CPU-light: census
reproduces the §9.0 numbers exactly (mean 0.01276, top-256 share 0.0030); `--dry-run`
spec validation against `.superpowers/merged-control1750` passes (4 tensors / 3 ops
for the smoke spec). No existing script was modified; no weights were written.

Queue parking (operator-approved: designs now, launches sequenced): Dec-12 order
unchanged — (1) frontier-control rerun, (2) r64 ranking, (3) Tier-5 decision.
After (3), in order: **Alt-1 dose screen** (~1–2 GPU-h, doubles as flagship premise
test) → **flagship gen-1 kill-pass** (~2–3 GPU-h, §9.1 criteria) → generations 2–3
only on pass → Alt-2 only if thinking-loop slice remains a priority after Tier-5's
dual-regime readings. Every stage gates on the Q5_K_M artifact; every selection uses
generated prompts with fresh seeds, never benchmark items, never held-out eval sets.

## 10. Round 3 — more infos, more brainstorming

Adjacent literature hunt (2026-12-11 web research) + local spectral census. Every
item below earns its place by changing a design decision; items that change nothing
say so explicitly.

### 10.0 Infos table: source · finding · design consequence

| Source (date) | What it actually showed | Concrete consequence for us |
|---|---|---|
| WiSE-FT (Wortsman et al., 2022, arXiv:2109.01903) | Interpolating base↔fine-tuned weights (shared init) often beats *both* endpoints under shift while preserving target accuracy; linear mode connectivity holds for same-init fine-tunes | Add **Phase-0 global-α dose** {0.7, 0.85} to the entry screens (30-min in-memory lerp eval). Same-init lineage of base/control/r64 licenses crossover premise |
| Model soups (Wortsman et al., 2022, arXiv:2203.05482) | Greedy soup (sort by val, keep ingredient only if held-out improves) ≥ best single model; "learned soup" needs all models resident | Elite-selection discipline already matches greedy soup; a souped donor (r16+r64 average) is a candidate 4th allele source later. No learned-soup gradients |
| Task arithmetic (Ilharco et al., 2023, arXiv:2212.04089) | Negating a task vector τ=ft−pre drops target-task performance with little control-task change; λ set on held-out | New mutation class **anti-alleles** (winner genome loci at lerp α=−1, i.e. 2·base−control rows), capped ≤5% of loci (variant V6) |
| Cross-task linearity (2024, arXiv:2402.03660) | For same-init fine-tunes, interpolated model's *features* ≈ interpolation of features, layer by layer | Raises confidence offspring are sane mixtures, not off-manifold chimeras. No design change beyond confidence |
| Ties-merging (Yadav et al., 2023, arXiv:2306.01708) | Merging task vectors: trim small Δ entries + elect sign by majority, else interference | **Triad-coherent inheritance beats elementwise averaging** (our design already); if we ever soup donors, trim first. No change to breeding |
| Safe crossover (2020, GECCO) + neuron transplantation (2025, arXiv:2502.06849) | Naive crossover across different inits destroys offspring (permutation/competing conventions); transplanted independently-trained neurons collapse past ~1/3 replacement, need fine-tune recovery | Our donors share lineage ⇒ indices correspond, no alignment machinery needed. But adopt **divergence cap: gen-1 offspring ≤25% loci from the non-elite parent** + elite anchoring (delta D3) |
| Attribution patching / EAP (Syed et al., BlackboxNLP 2024, arXiv:2310.10348) + AtP* (DeepMind, 2024, arXiv:2403.00745) | Gradient-based attribution ranks circuit components in O(1) fwd+bwd passes, beats ACDC search; but true-vs-approx correlation only R²=0.27 and scores overestimate ~2× | Mining v2 becomes **two-stage: AtP prefilter → activation-patching causal confirm** of top-128 (delta D1). Activation-diff alone is retired as primary miner |
| Intruder dimensions (Shuttleworth et al., arXiv:2410.21228, NeurIPS 2025) | LoRA creates singular directions orthogonal to pretrained ones ("intruders"); forgetting localizes there (ρ=0.97 with intruder count); scaling top intruder λ=0.3 cuts forgetting 33% at −0.1% task; scaling a *non-intruder* component instead *increases* forgetting | Motivates **spectral grafting (N1)** targeting our general_ability 0.025 slice, with mandatory random-component control. Our α=2r (r16) is the favorable regime per their sweep |
| ESSA (EMNLP 2026) + ES-at-scale (2026, arXiv:2509.24372) + Sparse-MeZO (NeurIPS 2025) | CMA-ES over *only LoRA singular values* (vectors frozen, ~O(r)/matrix), inference-only, matches/beats LoRA-GRPO post-SFT; ZO noise hurts large weights most → perturb small subsets | Precedent + optimizer guidance: spectral genome is viable, but continuous CMA-ES in ~2k dims burns evals; we use **discrete tournament alleles** (λ∈{0,0.3,0.5,0.7,1,1.5} on top-4 components). Evolve Δ-space coefficients, never absolute weights |
| Surgical FT + Fisher layer ranking (2023, arXiv:2310.17041); LoRA learns less/forgets less (Biderman et al. 2024) | Task info often localized in few layers (top-5-layer tuning ≈ full for many tasks, not holistic reasoning); MLP modules drive most LoRA gains | Justifies **LayerDial genome (N2)** and MLP-triad primacy; FIM-style per-layer scores folded into locus caps. Expect coarse ceiling on reasoning slices |
| Qwen3.5 SAEs exist (Decode Research, 2026, HF `decoderesearch/qwen-3.5-saes`; Neuronpedia) | Matryoshka BatchTopK SAEs (65k latents) for Qwen3.5-4B at layers 3/15/27 only, base + instruct variants | Bounded use only: SAE feature activation-diff as an extra mining prior *at those 3 layers* (V7). Not an edit unit — resid-stream features ≠ triad loci, 29/32 layers uncovered. Explicitly does not change flagship structure |
| SelfWrite (arXiv:2611.29513, 2026-11-22) | Qwen3.8-27B programs low-rank edits (rank≤64, ‖Δ‖/‖W‖≤0.1), hidden-gate strict-positive acceptance, 5 gens: test +1.45 avg@4. Needs 8-GPU node | Gate/screen/test discipline independently validated — unchanged. Confirms editor-scale caveat; our external-fitness tournament is the 4B-feasible analogue |
| bootstrap-rsi (ArtificialZeng, preregistered, fetched 2026-12-11) | Fan's dt edit on official Qwen3.5-4B: +4.9 [1.2,8.6] @16K, **random-sign control −8.5** (direction carries info), 196/197 changed answers are truncated↔correct (completion-only ceiling); at 4K a one-sentence prompt (+13.1) crushes the edit (+0.5); recursive 8B/14B chains: **no compounding**, edits kept on 40-problem reserved checks whose noise (±1–2 problems; seed self-diff 1.5–1.75 pts/400) exceeds the signal | Three hard consequences: (i) selection batches ≥96–128 paired prompts (delta D4 — 40 is noise); (ii) thresholds ≥+5 pts reserved (already); (iii) completion-only edits are capped — Alt-2/per-head must beat the *external-control comparator*, not just base |
| Edits Without Abilities (arXiv:2611.39858, 2026-11-29) | Frontier-agent edits on a VLM: real closed-form wins (CER −46%) but failures instruct: optimizing a scored proxy under token limits *hurt* private accuracy; token suppression hands mass to next-wrong alternative; teacher-forced checks overstate quality; gains shrink held-out; agent commits early to 1–2 edit families | Free-generation fitness only (already); **population diversity/islands** across locus-score families (delta D5); token-suppression alleles stay excluded; reserved+frontier double-checks stay mandatory |
| Local spectral census (round 3, this repo) | Control-1750 Δ spectrum per MLP matrix: top-1 component = **66.5% mean energy** (median 65.4%), top-4 = 83.7%; late layers (29–31) most concentrated (87–93%) | Spectral genome is small: top-4 components × 128 matrices = 512 loci max. Late-layer concentration informs LayerDial priors. `neuron_edit.py spectral` reproduces these numbers |

Explicitly unchanged by (A): donor lineage (same abliterated snapshot for base/
control/r64/Tier-5 — alignment machinery unnecessary); triad-coherent inheritance
(Ties lesson supports it); bake-to-Q5-artifact gating; Dec-12 sequencing. GDN
loci remain synthetic-only for breeding (LoRA never touched GDN tensors, so base/
control/r64 carry identical GDN weights — no donor variance to breed; Alt-2's
coordinate ascent is the right tool there).

### 10.1 Flagship design deltas (Triad Tournament v2)

- **D1 Mining v2 (two-stage causal):** AtP prefilter — logit-difference metric
  (canonical tool-name first token vs model's invented alternative) with one
  fwd+bwd pass per prompt batch (short seqs, grad-checkpointing, Kaggle bf16) —
  then activation-patching confirmation of the top-128 triads; survivors join the
  activation-weighted-Δ union (K=512 kill-pass / 1,024 full). Rationale: EAP
  ranking quality + AtP approximation error (R²=0.27) demands the confirm stage.
- **D2 Alignment diagnostic:** per-locus base-vs-control activation correlation on
  mining traces; loci with corr <0.3 excluded (functional drift makes the allele
  comparison meaningless there). Cheap insurance from the safe-crossover lesson.
- **D3 Divergence cap:** gen-1 offspring differ from their elite parent at ≤25%
  of loci (transplant-collapse lesson); cap relaxes to 50% in gen 3 if fitness
  is monotone. Elite anchoring: population always contains both parents verbatim.
- **D4 Batch size up:** selection batches 128 tool + 64 guardrail prompts, 2 seeds
  paired (bootstrap-rsi: 40-problem checks keep noise; seed self-diff ~1.5 pts/400
  → at 128 paired prompts demand ≥+5 reserved pts, SE≈2–3 pts paired).
- **D5 Population diversity (islands):** offspring families seeded from different
  locus-score sources (AtP-top, activation×Δ-top, model-nominated) maintained as
  sub-populations until gen 2 (Edits-Without-Abilities early-commitment lesson).
- **D6 Three-donor phase 2:** alleles ∈ {B, C, R} once r64 is merged (Dec-12
  ranking → `merge_adapter.py`); Tier-5 winner can replace R later. Donor row
  cache ≈47 MB total.
- **D7 Pareto option (gen ≥2):** maintain non-dominated front over
  (tool_valid, guardrail, weekday-family completion) instead of scalarized
  fitness; knee-point selection by frontier-lite subset. Weekday slice enters
  fitness only here, never as sole objective (completion-ceiling caution).

### 10.2 Brand-new mechanisms (not in §5.1/§9.4)

**N1 — Spectral grafting of the LoRA delta (intruder-aware component scaling).**
*Mechanism:* the merged control differs from base by Δ=B@A (rank≤16) in 128
matrices, and that Δ is spectrally concentrated (top-1 ≈66% energy). Instead of
editing neurons or weights directly, scale Δ's singular components:
`W = W_base + Σ λ_j σ_j u_j v_jᵀ`, λ per component ∈{0,0.3,0.5,0.7,1,1.5}.
V0 is a global dose curve on the top-1 component everywhere (128 scalars);
v1 breeds per-matrix top-4 λs in the tournament machinery. *Target:*
general_ability 0.025 forgetting/leakage — intruder-dimension evidence says
scaling the top intruder down cuts forgetting ~33% at ~0.1% task cost, while
scaling a random component *worsens* forgetting (our discriminating control).
*Kill experiment (one Kaggle session, ~1–2 GPU-h, Phase-0 slot):* λ_top1 ∈
{1.0, 0.7, 0.5, 0.3} global + random-component λ=0.5 control, in-memory component
recomputation per dose; 128 generated tool + 64 generated general prompts,
reserved fresh seeds for verdict. **Kill/modify-if:** no dose gives general
slice ≥+10 pts vs control with tool drop ≤2 pts, or random-component matches
top-1 (then intruder identification via base-subspace alignment — randomized
top-64 SVD of W_base per matrix — becomes required before any v1). *Q5
survival:* recomposed weights are ordinary bf16 rows; component edits are
O(Δ) magnitude, not epsilon — survives like transplanted rows; gate on GGUF.
*Queue:* Phase-0, first slot after Tier-5 decision (see ranking §10.4).

**N2 — LayerDial (per-layer WiSE coefficients by greedy verifier ascent).**
*Mechanism:* genome = 32 coefficients α_L∈[0,1] interpolating base↔control
per layer (all tensors in the layer lerped in memory). Greedy coordinate pass
from α=1: per layer trial α=0.7, keep if paired fitness (tool − guardrail
penalty) improves; one refinement pass at 0.85/0.55 around kept moves.
*Target:* general_ability leakage + tool_valid jointly, at layer granularity
(surgical-FT/FIM evidence that task info localizes by layer). *Kill
experiment (~1 GPU-h):* greedy pass vs sham (random α vector, matched mean
|1−α|); reserved-set verdict. **Kill-if:** evolved α gains <+5 pts tool or
<+10 pts general on reserved set, or sham within 3 pts of evolved. *Edits:*
32 scalars; resulting weights ordinary bf16 → Q5-safe. *Queue:* Phase-0 with
N1 (same eval batches can serve both — shared prompt sets, sequential configs).

**N3 — Copy-move duplication (clone a causal triad into a dormant slot).**
*Mechanism:* take a triad with confirmed causal effect (from D1 screen), copy
its gate/up rows + down column into the lowest-activation triad slot in the
same layer (duplication, not scaling — materially different from §9.4's dormant
scaling), optionally at 0.5 dosage via down-col lerp. Creates a redundant second
unit for the behavior; tournament fitness decides. *Target:* robustness of the
tool-name behavior (redundancy against quantization/seed variance). *Kill
experiment (bundled, no separate slot):* 8 clones vs 8 sham clones (random
donor triad → random low-activation slot) enter flagship gen-2 as mutation
alleles; **standalone promotion killed-if** best clone ≤ best sham on reserved
set. *Q5:* copied rows exact → safe. *Queue:* gen-2 mutation class inside the
flagship; zero marginal launch cost.

### 10.3 Stress test: what (A) changed in confidence

**Confidence raised:** same-init interpolation/crossover safety (WiSE-FT, soups,
CTL linearity); gate discipline independently replicated twice (SelfWrite,
bootstrap-rsi preregistrations); inference-only evolution over Δ coefficients
has direct precedent (ESSA) and our Δ spectrum is concentrated enough (top-4 =
84%) for a small spectral genome; directionality at 4B is real where measured
properly (random-sign control −8.5 pts).

**Confidence lowered:** intruder results suggest the cheapest wins may live in
Δ-spectrum space (N1) rather than triad-locus space — breeding may be the more
expensive route to the same effect; transplant-collapse and early-commitment
warnings bound crossover aggressiveness; completion-ceiling results cap all
thinking-loop edits (Alt-2) below prompt/external-control comparators.

**Single most likely flagship failure mode now:** *noise selection under diffuse,
epistatic causality* — mined loci individually near-null, 24 offspring × 128
prompts selecting lucky genomes (the bootstrap-rsi chain kept edits on exactly
such noise). **Cheap patch (adopted as D1+D3+D4 and Phase-0 ordering):** causal
AtP+patching pre-screen shrinks loci to confirmed-causal ones before any
breeding; divergence cap keeps offspring near the elite manifold; Phase-0
coarse screens (global α, spectral dose, LayerDial greedy — one shared session)
run *first*: if no Δ-space manipulation at any granularity moves reserved
fitness, the gen-1 kill-pass still runs (locus-specific effects can hide from
coarse screens) but with the pre-registered bar unchanged — the tournament must
beat its sham, not just its parents.

### 10.4 Updated ranking — all live options

Execution order after Tier-5 decision (flagship kill-pass criteria unchanged):

| Rank | Option | Target slice | Cheapest kill experiment | Why here |
|---|---|---|---|---|
| 1 | **N1 Spectral grafting dose-response** | general_ability 0.025 | λ_top1 dose curve + random-component control, 1 session | Strongest external evidence (intruder scaling), no mining needed, our Δ top-1 = 66% energy |
| 2 | **Phase-0 coarse bundle** (global WiSE α + LayerDial greedy, N2) | general + tool | α doses / 32-trial greedy, shared batches with rank 1 | Premise test for all Δ-space surgery at ~1 h; LayerDial may itself ship |
| 3 | **Triad Tournament flagship v2** (D1–D7) | tool_valid 0.300 | Gen-1 kill-pass vs sham (§9.1, amended batches) | Highest upside; enters only with causal-screened loci and divergence cap |
| 4 | **De-SFT surgery** (Alt-1, §9.2) | general_ability leakage | Activation-weighted revert dose vs sham | Cheap; partially redundant with N1 — run if N1's proxy (top-1 Δ) fails but intruder logic still points at loci |
| 5 | **Per-head decay ascent** (Alt-2, §9.3) | thinking completion | 64-head greedy + needle penalty | Completion-only ceiling + prompt comparator cap its value; still the only direct loop-targeted option |
| 6 | P2 direction projection (round 1) | tool/thinking slices | — | Demoted: superseded by AtP mining + tournament; retained as diagnostic control |
| 7 | P1 uniform dt sweep (round 1) | thinking completion | — | Subsumed by rank 5 (uniform dose kept as one arm there) |
| 8 | P3 standalone nomination (round 1) | — | — | Subsumed as tournament nomination prior (D5 island source) |

Copy-move duplication (N3) is unranked standalone: a gen-2 mutation allele
inside rank 3, promoted only on sham-beating evidence.

### 10.5 Prototype changes this round (`scripts/neuron_edit.py`, spike)

- **`spectral` subcommand** (`census_delta_spectrum`): per-matrix Δ singular
  spectrum via QR trick. Verified: reproduces the inline census exactly
  (top-1 mean 0.6650, top-4 mean 0.8366, 96 matrices).
- **`lerp_triad` op**: donor/current interpolation per triad part
  (α=1 current, 0 donor allele, −1 anti-mirror) — backs LayerDial-at-locus
  granularity and anti-alleles (V6).
- **`scale_delta_components` op**: bakes N1 — reconstructs Δ components from
  adapter factors (`_delta_components`), rescales chosen λ_j onto the base
  tensor. Verified numerically: reconstruction of L8 `down_proj` Δ matches
  scale·B@A at relative error 6e-7. Dry-run spec validation passes for both
  new ops (4 tensors / 2 ops smoke spec).
- **`census_by_activation` stub**: named, loudly-failing placeholder for the
  Kaggle-side AtP+patching miner (D1) so specs cannot silently fall back to
  delta-only ranks.
- Not done (deliberately): full `apply` write-out remains unrun locally (9 GB
  streaming write belongs to the Kaggle/main-agent stage); no existing script
  modified; no commits.

