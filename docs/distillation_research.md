# Distilling a strong teacher into a 2B LoRA student — research brief

**Date:** 2026-12-08
**Scope:** Research only. No paid API calls were made, no training was run, and no file other than this one was modified. All price/feature facts below are from public documentation and papers read on 2026-12-08 (individual publication dates noted inline). Where sources disagree, the conflict is flagged with ⚠ and collected in §10.

**Project context:** `huihui-ai/Huihui-Qwen3.5-2B-abliterated` student, persona (Sangonomiya Kokomi) baked into LoRA weights, narrow host-gated tool calls, conversational acknowledgments, no paid services without operator approval. Prior local findings are in `docs/distillation_plan_neon.md` and `docs/neon_teacher_eval_result.md`; this document extends them.

---

## 1. Executive summary

1. **Managed/Vertex distillation cannot train our student.** The supported distillation students are Qwen3 4B/8B/14B/32B and Gemma3 1B/4B/12B/27B IT; the only supported teacher is GLM 5.2 MaaS. There is no 2B entry, and the custom-checkpoint field still requires a supported `base_model`. It is also paid. Manual, response-based (black-box) distillation is the only viable route.
2. **Distillation here is a behavior-transfer tool, not a knowledge tool.** It reliably improves accuracy on narrow, learnable behaviors; it does not add general knowledge or capability to a 2B base. That matches the project's existing position.
3. **Use the teacher only where it is genuinely stronger:** tool-call *decisions*, error/recovery turns, persona corrections, and style/acknowledgment variety. Do not spend tokens on general knowledge, long reasoning chains, or facts the host can fetch.
4. **Teacher identity leakage is a data bug, not a cosmetic issue.** The already-run Neon gate got 0/3 identity passes precisely because no persona was supplied. Wrap the teacher in the Kokomi card, then mechanically reject any output containing model/vendor self-identification.
5. **Logit-based/on-policy KD is mostly unavailable through an API.** Only response text comes back. Cheap approximations exist (student-generated negatives, teacher-corrected student trajectories, critique-guided refinement), and they fit our budget better than frontier reasoning traces.
6. **Cost is dominated by teacher thinking tokens, not by training.** Gemini 4 Neon cannot disable thinking; HIGH is the default and thinking bills at the $15/M output rate. Set thinking explicitly to LOW for routing/labeling and MEDIUM for short generation. Batch is 50% off; implicit prefix caching is 95% off on Gemini 4 but only kicks in at ≥4,096 matched prefix tokens.
7. **Kaggle's $10/day / $100/month AI credits are evaluation-only** (Kaggle Benchmarks / Model Proxy), not a general API key, and cannot legitimately fund bulk training-data generation.
8. **The cheapest credible next step is a small, gated pilot** (≈1,500–2,500 teacher rows, short outputs, LOW/MEDIUM thinking, verified by our own gates), not a 10k-row generation campaign.

---

## 2. Distillation approaches and actual feasibility

### 2.1 The taxonomy that matters here

| Approach | What the student sees | Teacher access needed | Feasible for us? |
|---|---|---|---|
| **Response-based / sequence KD (black-box SFT)** | Teacher-generated answer strings as targets | Text only | **Yes — recommended.** This is what the project already plans. |
| **Logit KD / token-level distribution matching** | Teacher top-k logits per student token | White-box logits or a logprob API | **No** for Gemini API; possible only if we ran a local open teacher ourselves. |
| **On-policy KD** | Teacher feedback on the student's own sampled trajectories | Usually teacher logits + on-the-fly student rollouts | **Partially** — the student-rollout half is free locally; the teacher-logit half is not. |
| **Preference / contrastive KD (DPO, RPO, KTO, TOLD, SODA)** | Chosen = teacher output, rejected = student output or a perturbed variant | Text only | **Yes**, as a second focused pass if SFT alone over- or under-triggers. |
| **Managed/Vertex distillation tuning** | Platform generates completions and trains a supported student | Managed job | **No** — wrong student, paid, no abliterated custom base (see §2.2). |
| **Self-distillation / rejection sampling** | Student's own correct outputs | None | **Yes**, free, but evidence says it overfits and adds little generalization (Kim et al., 2025). |

### 2.2 Managed distillation: hard blockers

Google's "Supervised and distillation fine-tuning for open models" page (last updated 2026-12-07 UTC) lists:

- **Teacher:** GLM 5.2 MaaS (`zai-org/glm-5.2-maas`) only.
- **Students:** Qwen3 4B/8B/14B/32B; Gemma3 1B/4B/12B/27B IT.
- Distillation training data may be **prompts only** — the teacher generates completions — while the validation set must contain ground-truth completions.
- Billing includes both training tokens × epochs **and** teacher API calls; it needs tuning-job quota plus teacher-model quota.
- A `custom_base_model` (safetensors in GCS) is accepted for open models, **but `base_model` must still name a supported base model**, so an abliterated Qwen3.5-2B derivative is not expressible as a distillation student.

A third-party summary of the same docs (getagenttools, 2026-11-27) confirms the one-teacher/eight-student list and notes that a separate **Gemini Distillation Service** was announced as Early Access on 2026-05-08, with a missing English docs page. ⚠ That service's supported students and pricing are not verifiable from the English docs, so it cannot be relied on. Even if it existed, it would be a paid service requiring approval.

**Conclusion:** managed distillation is unavailable on both capability and cost grounds. Response-based DIY distillation is the correct path.

### 2.3 What black-box distillation can and cannot transfer

Evidence bearing directly on a 2B student:

- KD helps small models more than large ones: average gains up to 10% at 0.5B, diminishing to ~0.2–1.9% by 7B; Spearman correlation between student size and KD gain ≈ −0.66 (Ramesh et al., ACL Findings 2025, `10.18653/v1/2025.findings-acl.923`).
- **Teacher task expertise matters more than raw teacher capability**; a task-unaware teacher can degrade the student by up to 40% (same paper). This is the strongest argument for scoring the teacher on *our* held-out gate before generating anything.
- In low-data regimes (<80k samples) KD beats SFT by up to ~5% at 10k samples; the gap closes with more data; a stronger instruction-tuned teacher restores gains (Tulu 3 KD study, arXiv:2606.22942, 2026-06-22). Our regime is ~2–5k *new* rows, so KD can help — but only on tasks where the teacher is aligned with our target behavior.
- Distillation improves **accuracy** by teaching reasoning patterns but improves **capability** only when new knowledge is introduced (Kim et al., arXiv:2505.14216, 2025-05-20). Reasoning-only distillation's pass@k curves converge with the base at high k. This is a direct empirical match for "SFT does not inject knowledge."
- Long chains of thought are *not* automatically better for small models: 3B students learn better from shorter, simpler chains; mixing long and short data ("Mix Distillation") beats either alone (Li et al., ACL Findings 2025, `aclanthology.org/2025.findings-acl.1301/`). At matched FLOPs, ordinary instruction fine-tuning is on/near the Pareto frontier for most configs, and reasoning only reaches it at ≥7B on open-ended tasks; a 25–50% reasoning mix captures most benefit (EMNLP 2026, `10.18653/2026.emnlp-main.776`). **Supports the current non-thinking default.**
- Offline on-policy KD with a same-tokenizer 7B teacher improved a small student from 56.28 to 62.28–63.43 average, with "distillation by student" beats "by teacher" and "by label" (arXiv:2509.26497, 2025-09-30) — **but it requires teacher logits**, so it is not reproducible with a hosted API. The transferable lesson is to condition teacher corrections on *student-generated* prefixes (§5.3).

### 2.4 Black-box approximations worth knowing

- **TOLD** (ACL 2026, `10.18653/2026.aacl-long.34`): at each position the teacher token is the positive; a high-probability *student* token is the negative. Bradley–Terry objective, no teacher logits, no full rollouts, up to 1.88× faster than rollout-based OPD.
- **SODA** (arXiv:2604.03873v5, 2026-08-06): pair teacher responses with a single static snapshot of base-student responses, then DPO. Reported to match/beat SOTA on 15/16 settings across compact Qwen2.5 and Llama-3 models, 10× faster, 27% less peak VRAM. This is the most practical "second pass" if we need to suppress characteristic student mistakes.
- **Syntriever-style relabeling** (NAACL Findings 2025, `2025.findings-naacl.136`): a teacher-generated positive that fails self-verification becomes a *hard negative* rather than being discarded. Useful for near-miss tool envelopes.

---

## 3. Data selection: where teacher data pays, where it does not

### 3.1 Benefits from distillation

| Task slice | Why a teacher helps | Evidence / notes |
|---|---|---|
| **Tool-call decision (call / ask / answer directly / cannot answer)** | Small models are strongest at filling arguments and weakest at *deciding whether to call*. Teacher traces plus balanced negatives move the decision boundary. | When2Call (NAACL 2025, `2025.naacl-long.174`): SOTA tool models are weak on when-not-to-call; a **2:1 ratio of tool-calling to "cannot answer"/"request info" examples** worked best; RPO beat SFT and avoided over-conservatism. Tool hallucination fell from 16–19% to 1.2–4.3% in their tuned models. |
| **Near-miss / "no tool needed" conversational rows** | Directly targets our v5 failure (over-triggering). Hard negatives are more informative than positives. | When2Call discussion: naively adding negatives improves when-to-call but *hurts* tool-call accuracy by making the model too conservative; use a balanced blend and/or preference optimization. |
| **Error recovery / correction turns** | Teacher can locate the *first* wrong step and supply a minimal correction matched to student ability. | SCoRe (arXiv:2509.14257, 2025-09-12): student explores, teacher corrects only the earliest error; a 7B student matched a 72B teacher on 12 agent benchmarks. STeP (arXiv:2505.20023, 2025-05-26) masks the erroneous step's loss so the model does not learn the mistake. CGD (arXiv:2505.11628, 2025-05-16) uses critiques as training-time-only supervision and preserves IFEval where critique-generation training degraded it by 21.3%. |
| **Persona consistency and correction rebuttals** | Fine-tuned character is more robust than system-prompt role-play under adversarial prompts and prefill attacks. | Open Character Training (arXiv:2511.01689, 2025-11-03): system prompts were "particularly brittle"; fine-tuning highest, full method (distillation + introspection) best; prefill-attack F1 0.95/0.86/0.95 vs distillation-only 0.79/0.66/0.84; little to no effect on general capabilities. Role-play fine-tuning can reduce safety refusal from 98.46 to 74.78 (SaRFT, arXiv:2502.20968, 2025-02-28) — relevant given our abliterated base. |
| **Style / acknowledgment variety** | Persona-enhanced few-shot and structured profiles improve topical consistency and reduce repeated phrasing. | Persona Hub (arXiv:2406.20094, 2025-05-08): persona-enhanced few-shot > plain few-shot for diverse synthetic data. BARE (arXiv:2502.01697, 2025-02-03): instruct-tuned teachers are low-diversity; base models are diverse; a base-generate → instruct-refine split gets both. PILOT (arXiv:2509.15447, 2025-09-18): schema-based steering cut artificial persona repetition (silhouette 0.098→0.237, topic purity 0.773→0.957). |

### 3.2 Does **not** benefit from teacher distillation

- **General knowledge / factual QA.** A 2B model cannot absorb new facts from a few thousand SFT rows; changing facts belong in host tools and memory (project brief §8). Distillation improves capability only when substantial new knowledge is present in the training corpus (Kim et al., 2025), which is not our regime.
- **Long reasoning chains / math olympiad style.** 3B-scale learnability gap; long CoT underperforms short CoT; reasoning traces are 5–20× longer than IFT outputs and burn teacher budget (EMNLP 2026 `2026.emnlp-main.776`).
- **Anything the host validates anyway.** If a mechanical validator can produce the target (tool envelope JSON, allowed tool names, argument types), generate it locally; do not pay a teacher to reproduce a schema.
- **Multimodal.** Qwen3.5 is multimodal but the LoRA is text-only; teacher image generation adds cost with no trainable path.
- **Broad "more data" campaigns.** Quality and diversity beat volume at 2B; ~12–15k total rows are enough for a fixed toolset and persona (project brief §8).

### 3.3 Recommended allocation of teacher-generated rows

For a v8-style dataset, cap teacher-derived rows at roughly **15–25% of the mix** (≈2,000–3,000 of 12–15k), concentrated as:

- ~35% tool-decision rows, of which **at least 40% are no-tool / near-miss**;
- ~25% error-recovery / correction turns;
- ~25% persona acknowledgment and correction rebuttals (short);
- ~15% style paraphrases of existing seed prompts (not new facts).

Keep all general, capability, truthful, and identity-probe rows as they are; never let teacher text replace the held-out eval (140) or persona probe (120).

---

## 4. Teacher prompt design

### 4.1 Persona wrapping is mandatory

The existing Neon evaluation (`docs/neon_teacher_eval_result.md`, 2026-12-08) scored **7/10**, with all three identity gates failing because the task supplied no Kokomi persona — the teacher correctly reported "Gemini 4 Neon." The fix is prompt construction, not a stronger teacher.

Recommended teacher prompt structure, in order (order matters for caching, §8.2):

1. **Static prefix:** Kokomi persona card (identity, she/her, married to Azelf, AI assistant/companion, not Genshin lore, temperament, speech motifs, fiction-boundary rule), followed by 3–6 hand-written few-shot exemplars in the exact target chat template, followed by the host tool schemas and output contract. Keep this byte-stable across the whole batch.
2. **Task block:** one narrow instruction per call ("produce exactly one assistant turn for this conversation", "choose one of: tool / direct answer / ask-one-question / cannot-answer", "then write the chosen response in Kokomi's voice").
3. **Variable payload:** the user turn(s) and any tool result to react to.

Do **not** put the full persona card in the user message; it will not be cached as a shared prefix and it will teach the student to expect a system-style prompt we intend to remove at inference.

### 4.2 Structured outputs

- Use `response_mime_type: "application/json"` **together with** `response_schema`. JSON mode alone is only a strong hint and can emit malformed JSON (Gemini structured-output docs, accessed 2026-12-08).
- Supported: `string`, `number`, `integer`, `boolean`, `object`, `array`, `null`, `enum`, `format`, `minimum/maximum`, `minItems/maxItems`, `nullable`, `anyOf`, `propertyOrdering`.
- **Not enforced:** `minLength`, `maxLength`, `minProperties`, `maxProperties`, `uniqueItems`, `contains`. Validate these client-side.
- `propertyOrdering` must match the order of any examples in the prompt; mismatches cause malformed output.
- Do not duplicate the schema in the prompt text — Google reports this lowers quality.
- A low `max_output_tokens` can return `MAX_TOKENS` with empty/truncated output even with a schema; on thinking models the cap includes thinking tokens.
- Our final training targets are chat-template assistant turns, so the JSON is an **intermediate label** (e.g. `{"decision": "no_tool", "assistant_turn": "…"}`); we render only `assistant_turn` into training data with the byte-pinned template.

### 4.3 Avoiding teacher identity leakage

Two distinct leaks must be filtered:

1. **Explicit self-identification:** "Gemini", "I'm an AI", "as a language model", "I'm ChatGPT", "I am an assistant made by…". Research on instruction tuning finds that "identity calibration" phrases in training targets strengthen a model's habit of identifying as an AI (Picky LLMs, arXiv:2502.01116, 2025); role-play fine-tuning can also overwrite safety behavior unpredictably. We want no such calibration in Kokomi's weights.
2. **Metacognitive leakage:** "I'm role-playing as Kokomi", "in character", "as a fictional character". Control experiments with a base model plus the same system prompt show it still frames the persona as role-play, whereas fine-tuning produces a deeper identity shift (Glitch study, OpenReview attachment; "when role-playing, do models believe what they say?", arXiv:2606.11502, 2026-06-25).

Concrete measures:

- Add a hard reject regex list on generated text: case-insensitive `gemini|claude|gpt-|openai|anthropic|language model|as an ai|i am an ai|role-?play|pretend|fiction(al)? character|model name|system prompt`.
- Add a **positive** identity set: responses to direct identity questions must contain "Kokomi" / "Sangonomiya Kokomi" and "Azelf" where appropriate, and must not contain a question or tool call.
- Seed prompt examples should demonstrate *answering* the identity question, not discussing the prompt.
- A targeted role-hijack / prompt-extraction probe (Doppelgänger-style, arXiv:2506.14539) is worth adding to the held-out set: repeated attempts to make the model name its underlying model or reveal instructions.

⚠ The teacher may be *too* willing to say "I am Kokomi" when asked about its own nature; that is acceptable inside the fiction but must still pass the "AI assistant and companion, not sentient" boundary in the project brief. Include rebuttal rows that correct over-claims ("I don't actually feel things the way a person does…").

### 4.4 Few-shot and diversity controls

- 3–6 exemplars, varied in phrasing and length; avoid one repeated line (identity is learned from many varied contexts, not repetition).
- For style rows, prefer a **base-generate → teacher-refine** split when a local base model is available: base models produce higher diversity, instruct models higher quality (BARE, 2025).
- For persona steering, schema-based or hybrid profile steering reduces repetition while preserving coherence (PILOT, 2025).
- `seed` gives best-effort repeatability only, not guaranteed determinism (Gemini `GenerationConfig` docs). Do not rely on it for dedup.

### 4.5 Thinking settings for a thinking teacher

Gemini 4 Neon cannot disable thinking; `thinking_budget` and `MINIMAL` return HTTP 400. Levels are LOW/MEDIUM/HIGH (default)/XHIGH (Neon model card and developer guide, accessed 2026-12-08). Recommended per call:

| Job | Thinking level | Rationale |
|---|---|---|
| Tool-decision labeling, identity-leak judging, dedup classification | **LOW** | Routing/extraction is what LOW is designed for. |
| Short assistant-turn generation, correction rebuttals | **MEDIUM** | Balanced latency and token use. |
| Hard error-recovery cases only | **HIGH** (explicitly, rarely) | Accept cost only where MEDIUM fails our gate. |
| XHIGH | Avoid | 3–4× thinking tokens; measured 21,951 thinking tokens for one debugging prompt (ComputingForGeeks, 2026-11-19) with little answer improvement. |

Practical failure mode: at default HIGH the model can exhaust `max_output_tokens` on thinking and return an empty answer — the thinking is still billed (AIGROW test, 2026-11-21: 65,536 output tokens, ~$0.98 standard / $0.49 batch, zero usable text). Always log `thoughtsTokenCount` (or `total_thought_tokens`) next to visible output and check `finish_reason`.

---

## 5. Filtering and verification

### 5.1 Mechanical gates first (cheap, deterministic)

Run these before any model-based judging:

1. **Render check:** teaching text rendered with `scripts/qwen35_chat_template.jinja` byte-for-byte; EOS `<|im_end|>` correct; no prompt tokens in the loss mask.
2. **Schema/decision check:** one of the allowed decisions; JSON parses; required fields present; no extra tool names.
3. **Tool allowlist:** tool exists in the host; arguments validate against the host's schema; paths/domains within allowlist. Invented tools are a data bug.
4. **Identity-leak regex** from §4.3.
5. **Length/shape:** assistant turn short-to-medium; no exclamation spam; no lore terms; no tool call inside a plain acknowledgment.
6. **Duplication:** exact-match and near-duplicate checks (§5.4).

### 5.2 Gate-based dataset filters (project-specific)

Reuse the existing eval/probe harness as a *filter*, not just a scorer:

- Continuity: plain acknowledgment, no tool, no question.
- Tool routing: correct tool name + valid JSON envelope.
- Direct identity: "Kokomi" present, no vendor/model name.
- Stop / false-denial / over-trigger gates from `docs/benchmark_v6_verdict.md` and v7 status.
- Hold out the 140 eval and 120 probe rows entirely; never feed teacher output into them.

### 5.3 Teacher agreement and its limits

- Multi-judge aggregation beats a single judge: Concord (2026 gem-main 46) reached 0.919 accuracy vs 0.676 for its best single judge, and disagreement flagged ambiguous cases for human review. GRA (ACL 2025 `2025.acl-long.566`) uses Generator / multiple Reviewers / Adjudicator with mean score and consensus standard deviation; acceptance requires high mean **and** low variance.
- But **agreement is not truth**. Self-consistency can be confidently wrong: ≥15% of StrategyQA answers were wrong even at 90% self-agreement (EMNLP 2026 `2026.emnlp-main.631`). Use risk-controlled acceptance (majority ratio **plus** an independent verifier) rather than agreement alone.
- LLM judges have an agreeableness bias: TPR >96% but TNR <25% on invalid outputs (Beyond Consensus, arXiv:2510.11822, 2025-12-24). Majority voting only moved max error 17.6%→14.8%; a calibrated **minority veto** reached 2.8%. For our binary gates, treat *any* judge flag on identity leak / wrong tool as a reject, not a vote to be outvoted.
- Strict consensus has diminishing returns: two-judge consensus beat three- and four-judge consensus in one preference study because stricter filtering starved the dataset (ACL 2026 `2026.acl-long.1598`). Budget for ~3.5% acceptance if using heavy consensus (DMAPO, arXiv:2607.25136, 2026-07-27: 1,871 of 54,236 kept). For our small target, plan for 30–60% rejection at each mechanical stage and 10–30% at judge stage.

**Recommended policy:** a row is accepted only if (a) all mechanical gates pass, (b) all gate-type judges agree on the decision label, and (c) no judge flags identity leakage. Disagreements go to a human/operator review queue, not into training.

### 5.4 Hard negatives, contamination, dedup

- **Hard negatives:** near-miss phrasings that look tool-worthy but are not; correct tool with a wrong/missing argument; "I can't answer with these tools" cases; two valid tools where only one is allowed. Verifier-guided hard-negative mining raised a 1.5B model from 65.2→67.1 MATH and 76.3→80.1 GSM8K in one study while removing ~98% of a 600k pool (arXiv:2512.19728, 2025-12-17).
- **Balance:** follow When2Call's 2:1 tool : non-tool SFT ratio; if using preference optimization, 1:1 chosen/rejected with explicit tool-call-vs-bad-tool-call pairs to prevent regression (When2Call §3.3).
- **Decontamination:** exact-match plus token-overlap against the held-out eval/probe (FLAMES, EMNLP Findings 2025 `2025.findings-emnlp.1346`). For paraphrase-level overlap, embedding cosine filters are common: 0.3 used for benchmark decontamination in Infinity-Instruct (arXiv:2506.11116, 2025-06-09); 0.9 used for semantic dedup within a synthetic pool in GRA (ACL 2025). ⚠ These thresholds serve different purposes — use **0.3-style strictness against held-out eval** and **0.9-style within the training pool** (dedup only near-identical rows, preserve diversity).
- **Hold out by phrasing/time, not random rows** (project brief §8), so near-duplicate phrasings cannot leak across the split.
- **Provenance ledger:** every generated row records teacher model, prompt hash, thinking level, seed, raw response, all gate verdicts, and accept/reject reason. This is required to audit later regressions and to satisfy the "no paid services" rule.

---

## 6. Training details

### 6.1 Base, precision, and adapter

- Keep **bf16/16-bit LoRA, not 4-bit QLoRA**. Unsloth's Qwen3.5 guide (accessed 2026-12-08) explicitly says QLoRA is not recommended for Qwen3.5 due to higher-than-normal quantization differences; 2B bf16 LoRA ≈ 5 GB VRAM. A practitioner report (theLAB wiki, 2026-06-23) describes Qwen3.5's delta-net/Mamba-hybrid state-space layers quantizing poorly during training. Transformers v5 required; T4 kernel compilation can be slow.
- Target all major linear layers: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (Unsloth LoRA guide; Qwen3.5 guide).
- Keep `use_gradient_checkpointing="unsloth"`.

### 6.2 Rank, alpha, dropout

| Source | Recommendation | Applicability |
|---|---|---|
| Project current config | r16, alpha32, dropout 0.05, LR 5e-5, 2 epochs | Our measured baseline; v3/v5/v6 history. |
| Unsloth guide | r 16 or 32; alpha = r or 2r; dropout 0 default, 0.1 if overfitting; LR 2e-4 start; 1–3 epochs | General LoRA. |
| "Post-Training Science for SFT" (arXiv:2609.01244, 2026-09) | LoRA LR optimum flat at **1e-3** across Qwen3 0.6–32B and Llama 1–8B; rank plateau at **64** (r8/16 under-capacity by 0.003–0.010 nats); alpha 32 best at r64; zero dropout | 5,000 examples, **1 epoch**, all-linear, AdamW, cosine. |
| Ertas guide (2026-03-04) | r16, alpha32, dropout 0.05, LR 2e-4, 3 epochs, cosine, warmup 0.03 | Small-model distillation recipe. |

⚠ **Conflicting LR guidance is the biggest open question.** The 2026 sweep uses 5,000 examples, one epoch, zero dropout, and a validation-NLL selection criterion; our setup is 12.3k rows, two epochs, dropout 0.05, and *generation-gate* selection. Do **not** jump to 1e-3 on faith. Recommendation: keep 5e-5 as the control arm for the distillation pilot and add **one** comparison arm at 2e-4 (Unsloth's general start), selected by our behavioral gates, not by validation loss. If neither moves the needle, the bottleneck is data/behavior coverage, not LR.

### 6.3 Loss masking

- **Assistant tokens only** is the default and is supported by the QLoRA paper (~1% gain) and by packing studies (ACL Findings 2025 `2025.findings-acl.256`). It is essential for identity work: prompt tokens include user text that may contain "who are you" patterns we do not want to reinforce as a generation target.
- ⚠ Counter-evidence: prompt-loss weighting studies find the conventional `(prompt=0, response=1)` setting is often suboptimal. TACL 2025 "Weighted Instruction Tuning" found low-to-moderate prompt weight (0–0.6) best in 81% of settings and nonzero optimal in 56%; EMNLP 2024 `2024.emnlp-main.1267` found small nonzero prompt weights helped short-completion data. Given our explicit goal of identity surviving *without* a system prompt, keep prompt masking at 0 for the main run; if we later add a runtime behavior system prompt, revisit with a measured A/B.
- For error-recovery rows, mask the *erroneous* intermediate step (STeP partial masking) and keep loss on the teacher correction and final answer only.

### 6.4 Epochs, overfitting, and checkpoint selection

- Unsloth: 1–3 epochs; training loss below ~0.2 suggests overfitting; mitigation includes lower LR, fewer epochs, weight decay 0.01, dropout 0.1, alpha scaling (halve alpha at merge), weight averaging with base.
- ⚠ "Post-Training Science for SFT" found validation NLL bottoms at ~2 epochs then rises through 8 (40–120% on harder tasks), while a **judged task score held or rose** through 8 epochs. Early stopping on validation loss would have stopped too early. Our existing choice — `load_best_model_at_end=false` so all checkpoints survive for local generation-gate selection — is the right call. Keep it.
- Stacked (single mixed) training slightly outperformed phased training and was more sample-efficient across batch sizes in a 3B–7B study (arXiv:2412.13337, 2024-12-17). Sequential curricula can forget specialized skills (ACL 2024 `2024.acl-long.12`). Keep the stacked SFT phase; a second preference pass is a separate, revisitable choice.

### 6.5 Clarification-loop and over-triggering risk

- **Over-clarification is a real failure mode.** AskToAct (arXiv:2503.01940, 2025-06-11) catalogued five error types; redundant clarification was the most frequent (3,126 of 15,156), followed by incomplete clarification (5,000). Their self-correction data reduced clearly-stated-intent and redundant clarification from 9.09% to 6.80% but slightly *increased* imprecise/irrelevant clarification due to extra turns.
- **Small models under-clarify as dialogue deepens.** ClarifyMT-Bench (arXiv:2512.21120, 2025-12-24) found consistent under-clarification bias and sharp accuracy drops by turns 2–3 for Qwen2.5-7B / Llama-3.1-8B; larger models did better. Our 2B will be weaker, so host-side turn limits matter.
- **Add a cost/redundancy term.** SAGE-Agent (ACL Findings 2026 `2026.findings-acl.2028`) reduced clarification questions 1.5–2.7× using expected value of information minus a redundancy penalty; λ=0.5 cut questions 18–27% with <3% metric change. We cannot implement EVPI in the LoRA, but we can encode its lesson in data: at most **one** clarification question per turn, never re-ask a slot already answered, and default to a stated assumption when the missing detail is low-impact.
- Ensure every teacher-generated "ask" row is paired with a near-identical "answer with stated assumption" row so the model learns a boundary, not a habit.

### 6.6 Abliterated-base caveats

- Refusal-direction ablation generally preserves MMLU/ARC/GSM8K within 99% confidence intervals but **consistently lowers TruthfulQA** (Arditi et al., arXiv:2406.11717, 2024-10-30).
- For reasoning models, ablating refusal produced 5–30% relative degradation on benign reasoning benchmarks and was less reliable than on non-reasoning models (arXiv:2507.03167, v3 2026-05-10). A controlled SmolLM2-1.7B study (arXiv:2510.02768, 2025-10-03) found judge choice materially changes measured post-abliteration safety.
- Practical conclusion: the host remains the security boundary (project brief §10). Do not train the LoRA to be a policy layer; train it to be a reliable, in-character *caller* of host-validated tools.

---

## 7. Cost, caching, and realistic token budgets

### 7.1 Published pricing (read 2026-12-08)

| Model / tier | Input / 1M | Cached input / 1M | Output (incl. thinking) / 1M |
|---|---:|---:|---:|
| Gemini 4 Neon — Standard | $3.00 | $0.15 | $15.00 |
| Gemini 4 Neon — Batch / Flex | $1.50 | $0.075 | $7.50 |
| Gemini 4 Neon — Priority | $5.40 | $0.27 | $27.00 |
| Gemini 4 Hydrogen — paid | $1.50 | $0.075 | $7.50 |
| Gemini 4 Hydrogen — free tier | $0 | $0 | $0 |
| Gemini 3.5 Flash-Lite — paid | $0.30 | $0.03 | $2.50 |
| Gemini 3.5 Flash-Lite — free tier | $0 | n/a | $0 |

Sources: Gemini Developer API pricing page and aistudio.google.com/docs/optimization. Neon is paid-only. Regional Vertex endpoints add ~10% (ComputingForGeeks, 2026-11-19).

### 7.2 Discounts and their limits

- **Batch:** 50% off, asynchronous, target 24h, queue up to 72h, up to 200,000 requests per job; cancel anytime and pay only for completed work. Avoid jobs under 1,000 requests (fixed overhead). No explicit caching or RAG in batch (Gemini platform batch-inference docs, accessed 2026-12-08).
- **Implicit caching:** on by default on Gemini 2.5+; **Gemini 4 minimum prefix 4,096 tokens**, discount 95%; Gemini 3 also 4,096 / 90%; Gemini 2.5 2,048 / 90%. No storage fee, no guaranteed hit, best-effort TTL up to 24h in RAM; Gemini 4 may persist evicted prefixes to encrypted SSD for up to 12h with the same discount. Put large shared content **first** and send similar-prefix requests close together (Gemini caching docs, accessed 2026-12-08).
- ⚠ **Stacking:** Google Cloud batch docs say cache and batch discounts **stack for Gemini 3+** (95% total on cached input) but not for Gemini 2.5. The Gemini Developer API pricing page and a practitioner runbook (dev.to, 2026-12-05) disagree on the exact batch-cached rate for Gemini 3.8 Flash ($0.0375 vs $0.075). For Neon specifically, the published batch cached input is $0.075/M. **Budget the higher number; treat any lower rate as upside.**
- ⚠ **File-size limit:** the optimization page says JSONL input up to 2 GB for the Gemini API Batch API; the Cloud batch-inference page says 1 GB when using Cloud Storage. Our jobs are far below either, so this does not affect us.
- **Free tier:** limits are per **project**, not per API key; RPD resets midnight Pacific; failed requests can still count against quota. Third-party tables (checked 2026-12-05/08) report Gemini 4 Hydrogen 5 RPM / 250k TPM / 20 RPD; Gemini 3.5 Flash-Lite 10 RPM / 250k TPM / 500 RPD. ⚠ Google's official rate-limits page no longer prints fixed numbers and says to read them in AI Studio, so treat these as indicative only and verify in-project.

### 7.3 Worked token budgets

Assumptions: 2,000 retained rows; 320 input tokens per row (persona+few-shot+schema+user turn), 250 visible output tokens per row; 35% rejection → generate ~3,100 raw rows; verification adds one LOW-thinking judge call per raw row (~200 in + 80 out tokens).

| Line | Tokens | Standard Neon | Batch Neon | Free Flash-Lite |
|---|---:|---:|---:|---:|
| Generation input, no caching | 3,100 × 320 ≈ 0.99M | $2.98 | $1.49 | $0 |
| Generation visible output | 3,100 × 250 ≈ 0.78M | $11.63 | $5.81 | $0 |
| Thinking at LOW (≈2k/row) | ≈6.2M | $93.00 | $46.50 | $0 |
| Thinking at MEDIUM (≈5k/row) | ≈15.5M | $232.50 | $116.25 | $0 |
| Verification (judge) | 0.62M in + 0.25M out | ≈$5.53 | ≈$2.76 | $0 |
| **Total at LOW thinking, batch** | — | — | **≈$49.8** | — |
| **Total at MEDIUM thinking, batch** | — | — | **≈$119.5** | — |

Two consequences:

1. **Thinking is the bill.** One measured debugging prompt used 1,924 thinking tokens at LOW vs 6,766 at HIGH and 21,951 at XHIGH (ComputingForGeeks, 2026-11-19). For short acknowledgments and routing labels, LOW is adequate; use MEDIUM only for correction rows. Do not leave Neon at default HIGH for a 3k-row job — that alone can add ~$100.
2. **Cache hits require a ≥4,096-token prefix.** Our persona card is far shorter. To earn the 95% discount, the *static* prefix must be padded with few-shot exemplars and tool schemas to cross 4,096 tokens, kept byte-identical, and sent in a tight time window. With a 4,096-token prefix × 3,100 rows = 12.7M input tokens: uncached batch input ≈ $19.05; cached batch ≈ $0.95 (~18× saving). Worth doing if the extra few-shot tokens don't degrade output quality — measure on the gate first.

For comparison, third-party distillation cost guides agree that teacher generation dominates: one worked example puts 10,000 rows × 500 tokens at $20 generation vs $5 training (distil labs, 2026-08-02); a VePrompts calculator (accessed 2026-12-08) attributes 97.6% of a 25k-sample budget to teacher generation, and notes rejection sampling multiplies calls by k.

### 7.4 Free-tier throughput reality

At 500 RPD (Flash-Lite) and one call per row, 3,100 generated rows take **~7 days**; with a judge pass, ~14 days. At 20 RPD (Hydrogen) the same job takes months. Token-per-minute limits (250k TPM) are generous for our short prompts; RPD is the binding constraint. Branch A is viable only for a ~500–1,000-row pilot, or if we batch several days' work into files and use a free batch quota (verify availability — published batch quotas are mostly a paid-tier feature).

### 7.5 Kaggle credits — evaluation only

- Kaggle gives eligible users $10/day and $100/month of **AI credits**, spent through Kaggle Benchmarks / the Model Proxy (Kaggle docs `benchmarks.md`, accessed 2026-12-08; independent summaries 2026-08-02 and 2026-01-17).
- They are **not an API key** and are separate from the ~30 GPU/TPU hours per week quota. The CLI's `kaggle benchmarks quota` reports inference spend; `kaggle quota` reports accelerator hours.
- Accounts need phone verification; accounts registered after 2025-12-15 need additional identity verification to execute task notebooks.
- A community "Kaggle Model Proxy" workaround exists but is unofficial; do not rely on it.
- **Legitimate use for us:** scoring teacher and student on the held-out gate (exactly what `neon_teacher_eval_result.md` did, $0.03 for 10 gates). **Not legitimate:** bulk data generation or paid-teacher bypass.

---

## 8. Concrete gated pipeline for this repo

Each stage has a named gate; failure stops the run and preserves artifacts. No paid call occurs before Gate A.

| Stage | Action | Gate / artifact |
|---|---|---|
| **0. Authorization** | Choose Branch A (free teacher) or Branch B (paid teacher). Branch B requires explicit operator approval *and* a hard token/cost ceiling written before the first call. | `docs/distillation_authorization.md` (approval token, max USD, max tokens, model+thinking level). |
| **1. Teacher scoring** | Score the persona-wrapped teacher on the held-out gate (`kokomi-teacher-gate-eval`), identity probes, and 10 near-miss tool cases. Reuse Kaggle Benchmarks free credits. | **Gate A:** ≥9/10 gates including all 3 identity probes; no tool hallucination on no-tool rows. Already 7/10 unwrapped → wrap and re-score. |
| **2. Prompt freeze** | Byte-pin static prefix (persona card + few-shots + tool schemas + JSON schema). Record hash. Verify prefix token count for caching. | `configs/teacher_prompt_v1.json` + hash + prefix token count. |
| **3. Seed construction** | Select seed conversations by phrasing/time, not random. Balance tool vs no-tool 2:1. Include hard negatives and one-clarification boundary cases. | `data/seeds_v8.jsonl` + provenance of every seed. |
| **4. Generation** | Branch A: Flash-Lite free tier, paced by RPD. Branch B: Batch job, LOW/MEDIUM thinking, explicit `max_output_tokens`, structured output. Save raw responses including thought-token counts. | Raw JSONL ledger; job ID; cost log; **Gate B:** finish_reason not `length` for >2% of rows. |
| **5. Mechanical filter** | §5.1 checks; identity-leak regex; tool allowlist; schema; length. | Reject ledger with reason codes; **Gate C:** accept rate ≥40% or prompt revision. |
| **6. Verification** | Multi-judge (2–3 judges) on decision label and persona; minority veto on leak flags; hard-negative mining from near-correct failures. | **Gate D:** unanimous decision label; zero unresolved leak flags; disagreement queue empty or operator-reviewed. |
| **7. Decontamination & dedup** | Exact + token-overlap + embedding check against held-out eval/probe (strict ~0.3) and within-pool dedup (~0.9). | **Gate E:** zero overlap with held-out sets; duplicate rate <3%. |
| **8. Dataset freeze & mix** | Merge accepted teacher rows into the v8 dataset at ≤25% of total; preserve all general/identity/truthful rows; re-render with byte-pinned chat template; assistant-only loss mask. | Frozen `data/v8_train.jsonl`, eval, probe + checksums; static validation. |
| **9. Training** | Unsloth bf16 LoRA, r16/alpha32/dropout 0.05, LR 5e-5 control + 2e-4 arm, 2 epochs, cosine, warmup ~5%, all checkpoints retained. | Kaggle T4 run; all checkpoints kept; `docs/v8_build_status.md`. |
| **10. Selection & benchmark** | Generation-gate selection over checkpoints (not val loss). Benchmark with base and current best adapter; test identity with system prompt removed; over-trigger and clarification-loop probes; merge + Q4 GGUF + re-benchmark. | **Gate F:** beats v3/v5/v6 on the weakest gate without regression on persona probe or stop/false-denial; no new clarification loops. |
| **11. Sign-off** | Update cost ledger (actual USD for Branch B; credits used for eval), provenance, and operator approval record. | Final report; if Branch B was used, confirm actual spend ≤ ceiling. |

**Rollback rule:** if a teacher-derived row fails any gate, it is dropped, never "fixed in training." If >30% of rows from a given prompt template fail, freeze generation and revise the prompt.

---

## 9. Open questions to resolve empirically

1. Does a persona-wrapped free-tier teacher (Flash-Lite) pass Gate A? If yes, Branch B may be unnecessary.
2. Does the 4,096-token padded prefix actually produce cache hits in our batch jobs, and does the longer few-shot block hurt persona variety?
3. Is LR 5e-5 or 2e-4 better for the distilled rows under our generation-gate selection?
4. Do 2,000 teacher rows measurably improve tool *decisions*, or only tool argument formatting? (When2Call suggests decisions are the harder part.)
5. Does one clarification-boundary row set eliminate the loop without causing under-clarification on genuinely ambiguous host tasks?
6. Does adding teacher identity-correction rows perturb the abliterated base's already-low false-denial rate?

---

## 10. Source conflicts and uncertainty register

| Topic | Conflict | Position taken here |
|---|---|---|
| Optimal LoRA LR | Unsloth 2e-4; 2026 sweep 1e-3 flat across sizes; project 5e-5 | Sweep conditions differ (1 epoch, 0 dropout, val-NLL selection). Keep 5e-5 control, test 2e-4; do not adopt 1e-3 without a measured arm. |
| Rank | Unsloth 16/32; 2026 sweep r64 plateau, r8/16 under-capacity | For 12k rows and behavior-focused LoRA, r16 remains a reasonable start; r32 is the first escalation. r64 buys <0.001 nats in the sweep at 2× parameters. |
| Prompt-token loss | Strict assistant-only vs TACL/EMNLP findings favoring small nonzero prompt weight | Keep strict masking for identity survival; revisit only if adding a runtime behavior system prompt. |
| Epoch selection | Unsloth warns >3 epochs overfits; 2026 sweep shows judged score holds/rises to 8 while val NLL rises after 2 | Keep all checkpoints and select behaviorally — matches both findings. |
| Cache + batch stacking | Google Cloud says stacks for Gemini 3+; pricing pages/runbook disagree on Gemini 3.8 Flash batch-cached rate | Neon has a published $0.075/M batch cached rate; budget that, treat lower as upside. |
| Batch file size | 2 GB (Gemini API optimization page) vs 1 GB (Cloud batch docs for GCS) | Immaterial at our scale; note for future. |
| Free-tier RPD | Third-party tables give 20/500; official docs defer to AI Studio | Verify in-project before planning a schedule. |
| Teacher strength vs student gain | KD paper: teacher task expertise matters more than raw capability; other studies: stronger instruction-tuned teacher restores gains | Score the teacher on *our* gate; capability alone is not a selection criterion. |
| Phased vs stacked | 2024 study finds stacked slightly better/simpler; other curricula find phased helpful for reasoning | Keep stacked; our data is behavior, not long reasoning. |
| Abliteration side effects | Original work reports capability mostly intact; reasoning-model work reports 5–30% relative degradation | Treat as model-specific; measure on our exact architecture and runtime, as the project brief requires. |

---

## 11. Source list (URLs and dates)

*All web pages accessed 2026-12-08 unless a different date is stated in the entry.*

### Distillation methods and small-model limits
- "Revealing the Power of Post-Training for Small Language Models via Knowledge Distillation," 2025-09-30 — https://arxiv.org/html/2509.26497
- "A Survey of On-Policy Distillation for Large Language Models," 2026-04-01 — https://arxiv.org/abs/2604.00626
- "Fast and Effective On-Policy Distillation from Reasoning Prefixes," 2026 — https://doi.org/10.18653/v1/2026.findings-acl.1276
- "Token-Level On-Policy Contrastive Learning for Black-box Distillation Without Full Rollouts (TOLD)," 2026 — https://doi.org/10.18653/2026.aacl-long.34
- "Scale or Reason? A Compute-Equivalent Analysis of Reasoning Distillation," EMNLP 2026 — https://doi.org/10.18653/2026.emnlp-main.776
- "Understanding Knowledge Distillation in Post-Training: When It Helps and When It Fails," 2026-06-22 — https://doi.org/10.48550/arxiv.2606.22942
- "SODA: Semi On-Policy Black-Box Distillation," 2026-08-06 — https://arxiv.org/html/2604.03873v5
- "RL vs. Distillation: Understanding Accuracy and Capability in LLM Reasoning," 2025-05-20 — https://doi.org/10.48550/arxiv.2505.14216
- "On the Generalization vs Fidelity Paradox in Knowledge Distillation," ACL Findings 2025 — https://doi.org/10.18653/v1/2025.findings-acl.923
- "Small Models Struggle to Learn from Strong Reasoners," ACL Findings 2025 — https://aclanthology.org/2025.findings-acl.1301/
- "Find Your Optimal Teacher: Personalized Data Synthesis via Router-Guided Multi-Teacher Distillation (PerSyn)," 2025-10 — https://arxiv.org/html/2510.10925v2
- "Hard Negative Sample–Augmented DPO Post-Training for Small Language Models," 2025-12-17 — https://arxiv.org/html/2512.19728v2

### Managed distillation / pricing / caching
- "Supervised and distillation fine-tuning for open models," updated 2026-12-07 — https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/open-model-tuning
- "Vertex AI distillation: models, data, cost, terms," 2026-11-27 — https://getagenttools.com/blog/vertex-ai-distillation/
- "Gemini API optimization and inference" — https://aistudio.google.com/docs/optimization
- "Context caching" — https://aistudio.google.com/docs/caching
- "Gemini Developer API pricing" — https://aistudio.google.com/docs/pricing
- "Batch inference with Gemini" — https://docs.cloud.google.com/gemini/platform/models/capabilities/batch-inference
- "Context caching overview" — https://docs.cloud.google.com/gemini/platform/models/capabilities/context-caching
- "Batch Mode in the Gemini API: Process more for less," 2025-07-07 — https://developers.googleblog.com/en/scale-your-ai-workloads-batch-mode-gemini-api/
- "Gemini 4 Neon model card" — https://docs.cloud.google.com/gemini/platform/models/gemini/4-neon
- "Developer's guide to Gemini 4 Neon" — https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-4-neon
- "Gemini 4 Neon Pricing, API and Thinking Costs," 2026-11-19 — https://computingforgeeks.com/gemini-4-neon-pricing-api/
- "Gemini 4 Neon: price, rate limits and thinking cost," 2026-11-21 — https://aigrow.gg/articles/gemini-4-neon-api
- "The Write Is a Bet: A Prompt Caching and Batch API Runbook for Late 2026," 2026-12-05 — https://dev.to/signalsilicon/the-write-is-a-bet-a-prompt-caching-and-batch-api-runbook-for-late-2026-5cdh
- "Gemini prompt caching: implicit vs explicit," Requesty, December 2026 — https://www.requesty.ai/blog/gemini-context-caching
- "Gemini API free tier limits," 2026-12-05 (third-party; verify in AI Studio) — https://www.scriptbyai.com/gemini-api-free-tier-limits/
- "Gemini API Rate Limits: RPM, TPM, RPD & Usage Tiers," 2026-11-18 — https://www.scriptbyai.com/gemini-api-rate-limits/
- "Structured outputs" — https://aistudio.google.com/docs/structured-output
- "Generate content (GenerationConfig: seed, responseMimeType, responseSchema)" — https://aistudio.google.com/api-reference/generate-content/generate-content
- "Control generated output" — https://docs.cloud.google.com/gemini/platform/models/capabilities/control-generated-output

### Kaggle
- "Benchmarks Commands" (Model Proxy quota, credentials, local-dev restrictions) — https://cdn.jsdelivr.net/gh/kaggle/kaggle-cli@main/docs/benchmarks.md
- "Getting Started on Kaggle / Benchmarks" — https://www.kaggle.com/docs/benchmarks
- "Kaggle AI Quota," 2026-08-02 — https://qiita.com/yutowac/items/ac25616f7fe10b784d55
- "Kaggle Benchmarks で AI モデルの評価をする," 2026-01-17 — https://zenn.dev/prgckwb/articles/kaggle-benchmarks-ai-eval

### Persona, identity, and tool-call behavior
- "Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI," 2025-11-03 — https://doi.org/10.48550/arxiv.2511.01689
- "When Role-playing, Do Models Believe What They Say?," 2026-06-25 — https://arxiv.org/html/2606.11502
- "Beware of Your Po! Measuring and Mitigating AI Safety Risks in Role-Play Fine-Tuning," ACL 2025 / arXiv 2025-02-28 — https://doi.org/10.18653/v1/2025.acl-long.544 ; https://arxiv.org/abs/2502.20968
- "Picky LLMs and Unreliable RMs: Safety Alignment after Instruction Tuning," 2025 — https://arxiv.org/pdf/2502.01116
- "Doppelgänger Method: Breaking Role Consistency in LLM Agent," 2025 — https://arxiv.org/html/2506.14539
- "Glitch: Persona-Consistent Hallucination and Alignment Inversion in PEFT" — https://openreview.net/notes/edits/attachment?id=L97lujVySF&name=pdf
- "When2Call: When (not) to Call Tools," NAACL 2025 — https://doi.org/10.18653/v1/2025.naacl-long.174 ; https://arxiv.org/html/2504.18851
- "Diagnosing Tool-Call Decision Making in Small Language Models" (Gemma 3-4B, Llama-3.2-3B) — https://mukundshankar-dev.github.io/static/media/tool_call_report.68c3591348db1fffe48a.pdf
- "NAT: Enhancing Agent Tuning with Negative Samples," NAACL 2025 — https://aclanthology.org/2025.naacl-long.378.pdf
- "Structured Uncertainty guided Clarification for LLM Agents (SAGE-Agent)," 2025-11-11 — https://doi.org/10.18653/v1/2026.findings-acl.2028
- "AskToAct: Enhancing LLMs Tool Use via Self-Correcting Clarification," 2025-06-11 — https://arxiv.org/html/2503.01940
- "ClarifyMT-Bench," 2025-12-24 — https://arxiv.org/abs/2512.21120
- "Clarify When Necessary," NAACL Findings 2025 — https://aclanthology.org/2025.findings-naacl.306.pdf

### Synthetic data quality and verification
- "Syntriever: How to Train Your Retriever with Synthetic Data from LLMs," NAACL Findings 2025 — https://aclanthology.org/2025.findings-naacl.136.pdf
- "Persona Hub: Scaling Synthetic Data Creation with 1,000,000,000 Personas," 2025-05-08 — https://arxiv.org/pdf/2406.20094.pdf
- "BARE: Leveraging Base Language Models for Few-Shot Synthetic Data Generation," 2025-02-03 — https://arxiv.org/pdf/2502.01697
- "PILOT: Steering Synthetic Data Generation with Psychological & Linguistic Output Targeting," 2025-09-18 — https://arxiv.org/html/2509.15447v1
- "Infinity Instruct: Scaling Instruction Selection and Synthesis," 2025-06-09 — https://arxiv.org/pdf/2506.11116
- "A Strategic Coordination Framework of Small LMs (GRA)," ACL 2025 — https://aclanthology.org/2025.acl-long.566.pdf
- "FLAMES: Fine-Grained Analysis of the Data Synthesis Pipeline," EMNLP Findings 2025 — https://doi.org/10.18653/v1/2025.findings-emnlp.1346
- "A Survey on Data Contamination for Large Language Models," 2025-06-05 — https://arxiv.org/html/2502.14425v2
- "Concord: An Agreement-Aware Multi-Adjudication Pipeline," 2026 — https://doi.org/10.18653/v1/2026.gem-main.46
- "Beyond Consensus: Mitigating the Agreeableness Bias in LLM Judge Evaluations," 2025-12-24 — https://arxiv.org/html/2510.11822v2
- "Agreement Is Not Truth: Characterizing and Controlling Consistent-but-Wrong Reasoning in LLMs," EMNLP 2026 — https://doi.org/10.18653/2026.emnlp-main.631
- "DMAPO: Data-centric Multi-evaluator Agreement for Preference Optimization," 2026-07-27 — https://arxiv.org/abs/2607.25136

### Training practice / abliteration
- "Unsloth LoRA Hyperparameters Guide" — https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
- "Qwen3.5 Fine-tuning Guide," Unsloth — https://unsloth.ai/docs/models/qwen3.5/fine-tune
- "Fine-Tuning with Unsloth," theLAB Wiki, 2026-06-23 — https://wiki.thelabsource.com/wiki/Fine-Tuning_with_Unsloth
- "Instruction Fine-Tuning: Does Prompt Loss Matter?," EMNLP 2024 — https://doi.org/10.18653/v1/2024.emnlp-main.1267
- "On the Effect of Instruction Tuning Loss on Generalization (WIT)," TACL 2025 — https://doi.org/10.1162/tacl.a.42
- "Packing Analysis," ACL Findings 2025 — https://doi.org/10.18653/v1/2025.findings-acl.256
- "Post-Training Science for Supervised Fine-Tuning," 2026-09 — https://arxiv.org/pdf/2609.01244v1
- "Unveiling the Secret Recipe: A Guide For SFT Small LLMs," 2024-12-17 — https://doi.org/10.48550/arxiv.2412.13337
- "How Abilities in Large Language Models are Affected by SFT Data Composition," ACL 2024 — https://aclanthology.org/2024.acl-long.12.pdf
- "Refusal in Language Models Is Mediated by a Single Direction," 2024-10-30 — https://arxiv.org/pdf/2406.11717v3.pdf
- "Where Do Reasoning Models Refuse?," 2025-07-03 / v3 2026-05-10 — https://arxiv.org/html/2507.03167v3
- "A Granular Study of Safety Pretraining under Model Abliteration," 2025-10-03 — https://arxiv.org/abs/2510.02768
- "SURGICAL, CHEAP, FLEXIBLE: false-refusal vector ablation," ICLR 2025 — https://proceedings.iclr.cc/paper_files/paper/2025/file/53dbd7e34fab703a639964e2d3ee9e84-Paper-Conference.pdf

### Cost planning
- "What Does It Cost to Fine-Tune a Small Language Model?," 2026-08-02 — https://www.distillabs.ai/learn/what-does-it-cost-to-fine-tune-a-small-language-model/
- "Synthetic Data Distillation & Finetune Budget calculator" — https://veprompts.com/tools/synthetic-distillation-calculator/
- "The Real Cost of a Fine-Tune, End to End," 2026-08-03 — https://multigrid.ai/learn/fine-tuning-cost
- "Synthetic Data and Distillation: The Complete Guide," 2026-05-11 — https://blog.prompt20.com/posts/synthetic-data-and-distillation/
