# Research notes — next capability upgrades (2026-12-04)

Captured from the rolling research agents run during the v2 dataset build.
These are future directions, not part of the current plan.

## Agent results

| Agent | Topic | Status |
|---|---|---|
| 1 | Runtime knowledge extension (RAG, memory, tools) | **Completed** |
| 2 | LoRA composition (persona + capability) | **Completed** |
| 3 | Compact reasoning data for ≤2B | **Completed (re-run)** |
| 4 | Data mixing, curriculum, SFT budget allocation | **Completed** |

## Agent 1 — runtime knowledge extension

Key findings:

- SFT cannot add facts; the "smarter" feel comes from a host-side evidence loop (retrieve → filter → inject short sourced context → answer → verify citations) plus typed memory.
- Recommended stack: Python sidecar with `fastembed` (CPU ONNX) + `sqlite-vec` + FTS5 in one file. Embedders ≤100M: `BAAI/bge-small-en-v1.5` (MIT), `all-MiniLM-L6-v2` (Apache-2.0). No VRAM cost if embeddings run on CPU.
- Retrieval should be host-routed first; learned routing needs training we are not doing. Escalate to web search on low confidence, then abstain. Keep evidence ≤800–1200 tokens, 3–5 chunks, placed immediately before the user turn.
- Memory should be three tiers: session compaction, typed long-term facts with provenance/confidence/expiry, and a confirm-gated "remember that" flow. Never auto-write memory from fetched web pages.
- **Blocking bug found (fix before benchmarking tools):** `harness/lib/gate.mjs` treats `memory_recall`/`memory_remember` as path tools requiring `args.name`, while `harness/extensions/companion-tools.ts` defines them with `{query}`/`{fact}`. Both memory tools are always denied (`path_not_allowed`). Fix: keep `isPathAllowed` for `notes_*`; validate `memory_*` by argument type/length, keep `memory_remember` in `CONFIRM_TOOLS`.
- Phased gates proposed: P0 fix memory gate + 80-case baseline; P1 local KB RAG (Recall@5 ≥0.85, citation validity ≥0.95); P2 web freshness (correct+grounded ≥0.75); P3 memory 2.0 (poisoned-write acceptance 0/20); P4 optional reranker / reach-mcp 0.7.7 read-only.
- **Project decision: no full RAG.** Static knowledge stays in the weights; freshness uses the existing search/fetch/notes/memory tools. A tiny local index is a fallback only if measured failures demand it. Reason: a vector store/embedding service is extra work, latency and poisoning surface for a personal assistant that already has tools.

## Agent 2 — LoRA composition

Key findings:

- No paper measures a named fictional persona at ≤2B under LoRA stacking; identity claims must be measured locally.
- Naive task arithmetic is risky; TIES keeps about 64% of skill gain in the one small-scale study; DARE is weak at small scale; model soup dilutes both.
- **Recommended architecture:** merge persona+tools+general once into the FP16 base → Q4 GGUF (identity permanent), then deliver capability as **separate opt-in LoRAs** switched at the llama-server layer (`--lora-scaled`, `POST /lora-adapters`). Keep at most one capability adapter active on 6 GB.
- **Project decision overrides this for deployment:** one single merged model with persona, tools, general ability and capability all trained in — no opt-in persona or capability adapters. The composition research is background only; the joint-retrain route is the chosen one. Reason: the persona must stay permanently baked into the weights.
- llama.cpp caveats: verify `use_rslora` absent (conversion bug #31879), set scales explicitly and disable prompt cache for A/B (#28674), pin a build after the multi-LoRA crash fix (#18469), and measure token/s cost (#27093).
- Proposed gates: G0 pin/preflight; G1 identity baseline on the 140-case eval; G2 runtime stacking sweep; G3 offline merge comparison (PEFT `add_weighted_adapter`, TIES density 0.2, `svd_lowrank`); G4 aLoRA only if switching is the bottleneck; G5 joint retrain. Decision order: identity > tool behavior > general capability > added capability.

## Agent 3 — compact reasoning data (re-run completed)

Key findings:

- At ≤2B, **short reasoning beats long reasoning**. Independent study `arXiv:2502.12143`: Qwen2.5-1.5B 34.2 short vs 27.0 long; Qwen2.5-3B 43.4 vs 40.3. Mixing 1 long : 4 short (α=0.2) beat both at 3B (45.9).
- Long CoT mostly teaches style tokens ("wait", "But", "Let") and verbosity. Our empty `think` block is an advantage, not a limitation.
- Answer-only distillation ("System 2 → System 1", `arXiv:2407.06023`) is the right shape: reasoning is used during data creation, not at inference.
- GRAPE (`arXiv:2502.04194`) — pick the response with the highest length-normalized likelihood under the *target* model — is a cheap, effective filter over multi-source candidates. Superfiltering with a tiny model is even cheaper.
- Recommended v3 capability slice: **~1,200 rows (1,000–1,500), ~10% of the mix**, 80% direct answer / 20% compact 2–4 step rationale, hard cap 512 tokens, mean ≤180.
  - 400 `facebook/natural_reasoning` (short-answer buckets, science/humanities/general, no competition math; **CC-BY-NC-4.0** — private use only)
  - 250 `TIGER-Lab/WebInstruct-verified` (Apache-2.0)
  - 250 SmolTalk2 `no_think` science/math stripped, zero code (Apache-2.0)
  - 150 Tulu3 persona instruction-following (ODC-BY)
  - 150 short-CoT math/logic (license to verify)
- Best single source: **SmolTalk2 `no_think`** — literally reasoning distilled into answer-only, proven at 1.7B/3B. If NC is a blocker, swap Natural Reasoning for stripped OpenThoughts3 science.
- Avoid: long CoT, code-heavy pools, competition math, benchmark contamination, synthetic slop, agentic rows in this slice.
- Acceptance gate: mean response length +≤20%; MMLU/ARC/GSM8K/IFEval non-regression; tool-call and persona rubric non-regression. If verbosity rises, cut rationale share to 10%.

## Agent 4 — data mixing, curriculum and SFT budget

Key findings:

- Repetition beats data scaling under a fixed update budget. Long-CoT SFT improved up to ~32–64 epochs on a small set; 2–3 epochs on 11.5–14k rows is comfortably safe. The stop signal for style/format data is **train token accuracy ~98%**, not val loss.
- Ordering helps only ~1–5 points at 7B. **Random shuffle is an acceptable default**; optional mild easy→hard warm-up in epoch 1.
- Mixing: no single magic ratio, but general replay below ~15–20% risks instruction/general regressions; above ~55% dilutes persona/tools. Practical band is **30–45% general** for a capability push. v2's 68% general is safe but likely over-weighted.
- Replay is not just insurance: it can raise target data efficiency ~1.9×. Keep it mixed from step 1 (v2 already does).
- Selection pipeline with best ROI: exact/near-dup dedup → target-model PPL selection (GRAPE: keep the response the model itself finds most likely) → drop trivial/over-hard tails → k-center diversify per bucket. All feasible on CPU/T4 in hours.
- Forgetting: LoRA forgets less than full FT; rank controls how much. r=16 is a low-forgetting regime. Main levers are epochs and LR.
- Checkpoint selection: generation-based gates beat val NLL; gains over "keep the final checkpoint" are unresolved, so **default to final**, then optionally soup the last 2–3 checkpoints if gates tie or improve.
- Recommended v3 budget: **14,000 unique rows, 2 epochs**, r16/α32, all linear projections, dropout 0.05, LR in the 5e-5–1e-4 band (fallback 2e-5 if general gate trips), dense checkpoints every ~200 steps.

Recommended v3 mix (adjusted to this project's no-refusal rule):

| Bucket | Rows | % |
|---|---:|---:|
| General instruction/knowledge replay | 4,900 | 35% |
| Tools / function calling | 2,900 | 21% |
| Persona / identity | 1,700 | 12% |
| Short-form reasoning | 1,600 | 11% |
| Capability slice (short reasoning + verified QA) | 1,100 | 8% |
| Hard instruction-following / format / multi-turn | 900 | 6% |
| Truthful capability + no-tool behavior (no refusal/compliance rows) | 900 | 6% |

## Earlier round (already reflected in the design)

- No ≤2B model found with independently verified higher general ability than Qwen3.5-2B; abliteration variants trade refusal removal against weight drift.
- Reasoning distillation at 1.5–2B mostly buys math benchmark scores and can cost instruction-following.
- Tool specialists (xLAM-2-1b, Arch-Agent-1.5B) are narrow and non-commercial; best used as a router, not a companion base.
- Persona baking: ~8–12% identity rows, high paraphrase diversity, no system prompt, lower LR, checkpoint chosen by identity+general gates.
- Tool data: fix EOS/masking and post-JSON dialogue first; ~2.5 call rows per non-call row; rewrite all external tool names to the real 10-tool catalog.
