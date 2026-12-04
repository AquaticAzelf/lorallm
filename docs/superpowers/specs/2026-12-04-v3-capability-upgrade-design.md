# V3 capability upgrade design — 2026-12-04

## Intent

Make this the strongest possible ≤2B personal model in two senses:

1. **Model capability** — better short-form reasoning, general knowledge and instruction-following at 2B, without losing the Kokomi identity or tool reliability.
2. **Effective intelligence** — pair the model with a runtime evidence loop (retrieval, memory, narrow tools) so it behaves far more knowledgeable than its weights alone.

The honest architecture is **better data + better selection + runtime grounding**, not a single magic training trick. The target is measurable improvement on our own gates, not a claimed IQ number.

## What v2 already covers

`docs/superpowers/specs/2026-12-04-dataset-upgrade-design.md` builds ~11,500 rows: 7,800 general, 1,300 identity, 2,400 tools, 140 eval. That run is the baseline for everything below. Do not fold v3 into it: we need a clean v2 measurement before changing the mix.

## Approaches considered

| Approach | What it is | Trade-off | Decision |
|---|---|---|---|
| A — one-shot bigger set | Fold the capability slice and rebalanced mix into v2 before training | Saves one run; loses the clean v2 baseline and changes an approved design | Rejected |
| B — finish v2, then v3 | Measure v2; build a 14k v3 mix with capability slice and rebalanced buckets | One extra run; gives attribution and a fallback | **Chosen** |
| C — skip v3, runtime only | Keep the model, add RAG/memory | Cheapest; model ceiling unchanged | Not enough alone; runtime is added after B |

## V3 model data (14,000 rows)

| Bucket | Rows | % | Purpose |
|---|---:|---:|---|
| General instruction/knowledge replay | 4,900 | 35% | Forgetting insurance, everyday usefulness |
| Tools / function calling | 2,900 | 21% | Schema-valid calls, hard near-pairs, clarification, no-tool cases |
| Persona / identity | 1,700 | 12% | Direct answers, corrections, casual single mentions, technical light markers |
| Short-form reasoning | 1,600 | 11% | Compact 2–4 step rationales, math/logic, direct answers |
| Capability slice | 1,100 | 8% | Verified short-answer general knowledge + compact reasoning |
| Hard instruction-following / format / multi-turn | 900 | 6% | Constraints, structured output, long-form control |
| Truthful capability + no-tool behavior | 900 | 6% | "I don't know, let me check" and direct answers; **no refusal or compliance rows** |

Capability slice composition (from research):

- 400 `facebook/natural_reasoning` short-answer buckets (CC-BY-NC-4.0; private use only)
- 250 `TIGER-Lab/WebInstruct-verified` (Apache-2.0)
- 250 SmolTalk2 `no_think` science/math stripped, zero code (Apache-2.0)
- 150 Tulu3 persona instruction-following (ODC-BY)
- 150 short-CoT math/logic (license to verify)

Format: 80% direct answer / 20% compact 2–4 step rationale; hard cap 512 tokens; mean ≤180. No long CoT, no code-heavy pools, no competition-math saturation, no benchmark contamination.

## Selection and training

- Selection pipeline: exact/near-dup dedup → target-model PPL selection (keep the response the model itself finds most likely) → drop trivial/over-hard tails → k-center diversify per bucket.
- LoRA r=16, α=32, all linear projections (q,k,v,o,gate,up,down), dropout 0.05.
- 2 epochs, effective batch 16, random shuffle; optional mild easy→hard warm-up in epoch 1.
- LR band 5e-5–1e-4; fall back to 2e-5 if the general gate trips.
- Checkpoints every ~200 steps; choose by generation gates, default to final; optionally soup the last 2–3 checkpoints if they tie or improve.

## Gates (every checkpoint)

| Gate | Pass bar |
|---|---|
| Identity/persona | ≥90% on 120 held-out prompts; intrusion near zero in technical help |
| Tool schema validity | ≥97% valid JSON against the real 10-tool catalog |
| Tool correctness | ≥85% exact tool+args; ≤5% spurious calls on no-tool prompts |
| General/forgetting | within 2 points of the v2/base reference; hard fail >3 |
| Capability slice | non-regressing, target +3 points where measurable |
| Stop behavior | ≥95% end at `<|im_end|>`, no fake follow-up turns |
| Overfit probe | train token accuracy <98% at chosen checkpoint |
| Verbosity | mean response length +≤20% vs v2 |

## Runtime phase (lightweight grounding, not a RAG build)

**Project decision: do not build a full RAG.** The model's static knowledge comes from its weights; fresh facts come from the tools already in the host (`search_web`, `web_fetch`, `read_url_content`, `summarize_url_content`, `find_text_in_url_content`, notes, memory). That is enough for an assistant and avoids a vector database, embedding service, poisoning surface and extra latency.

1. **Fix the memory gate bug first** — `memory_recall`/`memory_remember` are currently denied because `gate.mjs` treats them as path tools requiring `args.name`; they use `{query}`/`{fact}`.
2. **Use the existing tools for freshness** — host-routed search/fetch with citations, low-confidence escalation then honest uncertainty. Gate: correct+grounded ≥0.75, false-denial ≤0.10, unsupported claims ≤0.05.
3. **Memory 2.0** — typed facts with provenance, confidence, expiry and confirm-gated writes. Gate: poisoned-write acceptance 0/20, false recall ≤2%.
4. **Only if measured failures demand it** — add a tiny local index over notes/documents (not a general RAG). Trigger: repeated fresh-info failures that the tools cannot fix. This is a fallback, not a planned build.
5. **Single merged model — project decision.** The persona, tools, general ability and capability slice are all trained into one LoRA and merged into one FP16 master, then one Q4 GGUF. There are **no opt-in persona or capability adapters** in normal use. This is the simplest architecture and keeps the persona permanently baked into the weights, as required. The LoRA-composition research remains background only; it is not the deployment design.

## Confidence and what could go wrong

This is the best current evidence, not a guarantee. The confidence split:

**Strong evidence**
- Short-form reasoning beats long CoT at ≤3B; a 4:1 short:long mix beats either alone.
- Dedup and replay reduce forgetting; LoRA forgets less than full fine-tuning.
- 2–3 epochs is safe at our data size; style/format rows overfit before reasoning rows do.

**Medium evidence, must be measured on our model**
- The 30–45% general-replay band is inferred from continual-pretraining work at 7–8B, not a clean 2B SFT study.
- Target-model likelihood selection (GRAPE) is strong at 8B; at 2B it is plausible and cheap, not proven.
- Checkpoint soup helping LLM SFT is plausible but not settled.

**Weak / unknown**
- Exact MMLU/ARC/GSM8K deltas at 2B from the capability slice.
- No public study measures a named companion persona at 2B with no system prompt. Our own gates are the only real evidence.
- RAG/memory accuracy and latency on the actual 6 GB machine.

Risks and mitigations:
- **Verbosity creep** → mean-length gate; cut rationale share to 10% if it rises >20%.
- **Persona dilution** → identity gate; raise identity share or lower LR before adding more capability.
- **General forgetting** → general gate; raise general replay 5–10 points before changing anything else.
- **Benchmark contamination** → decontaminate against our exact eval files, not a vendor list.
- **RAG poisoning / false recall** → confirm-gated writes, provenance, poisoned-write gate.

The plan is to run v2 first, measure it, then run v3 once. If a gate fails, retune one variable at a time. No infinite sweep.

## What is left to the builder

- Exact source revisions and row-level selection.
- Exact LR within the band, chosen from the v3 smoke/gates.
- Whether the last two checkpoints are souped.
- Runtime sidecar layout and Pi event wiring.

## User checkpoints

1. Approve this v3 design (after v2 is measured).
2. Review the v3 data sections before training.
3. Approve any Kaggle submission.
4. Review runtime gates before enabling retrieval/memory in normal use.

## Explicitly out of scope

- No refusal or compliance training rows.
- No Genshin lore, no code tasks, no long chain-of-thought training.
- No base-model switch; no QLoRA; no paid services.
- No claim of a specific IQ score; improvement is defined by the gates above.