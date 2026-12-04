# Research notes — next capability upgrades (2026-12-04)

Captured from the rolling research agents run during the v2 dataset build.
These are future directions, not part of the current plan.

## Agent results

| Agent | Topic | Status |
|---|---|---|
| 1 | Runtime knowledge extension (RAG, memory, tools) | **Completed** |
| 2 | LoRA composition (persona + capability) | **Completed** |
| 3 | Compact reasoning data for ≤2B | **Failed — provider usage limit** (no report) |

## Agent 1 — runtime knowledge extension

Key findings:

- SFT cannot add facts; the "smarter" feel comes from a host-side evidence loop (retrieve → filter → inject short sourced context → answer → verify citations) plus typed memory.
- Recommended stack: Python sidecar with `fastembed` (CPU ONNX) + `sqlite-vec` + FTS5 in one file. Embedders ≤100M: `BAAI/bge-small-en-v1.5` (MIT), `all-MiniLM-L6-v2` (Apache-2.0). No VRAM cost if embeddings run on CPU.
- Retrieval should be host-routed first; learned routing needs training we are not doing. Escalate to web search on low confidence, then abstain. Keep evidence ≤800–1200 tokens, 3–5 chunks, placed immediately before the user turn.
- Memory should be three tiers: session compaction, typed long-term facts with provenance/confidence/expiry, and a confirm-gated "remember that" flow. Never auto-write memory from fetched web pages.
- **Blocking bug found (fix before benchmarking tools):** `harness/lib/gate.mjs` treats `memory_recall`/`memory_remember` as path tools requiring `args.name`, while `harness/extensions/companion-tools.ts` defines them with `{query}`/`{fact}`. Both memory tools are always denied (`path_not_allowed`). Fix: keep `isPathAllowed` for `notes_*`; validate `memory_*` by argument type/length, keep `memory_remember` in `CONFIRM_TOOLS`.
- Phased gates proposed: P0 fix memory gate + 80-case baseline; P1 local KB RAG (Recall@5 ≥0.85, citation validity ≥0.95); P2 web freshness (correct+grounded ≥0.75); P3 memory 2.0 (poisoned-write acceptance 0/20); P4 optional reranker / reach-mcp 0.7.7 read-only.

## Agent 2 — LoRA composition

Key findings:

- No paper measures a named fictional persona at ≤2B under LoRA stacking; identity claims must be measured locally.
- Naive task arithmetic is risky; TIES keeps about 64% of skill gain in the one small-scale study; DARE is weak at small scale; model soup dilutes both.
- **Recommended architecture:** merge persona+tools+general once into the FP16 base → Q4 GGUF (identity permanent), then deliver capability as **separate opt-in LoRAs** switched at the llama-server layer (`--lora-scaled`, `POST /lora-adapters`). Keep at most one capability adapter active on 6 GB.
- **Fallback if capability must always be on:** joint retrain on the combined dataset (the current v2 approach), which beat every merge in the study.
- llama.cpp caveats: verify `use_rslora` absent (conversion bug #31879), set scales explicitly and disable prompt cache for A/B (#28674), pin a build after the multi-LoRA crash fix (#18469), and measure token/s cost (#27093).
- Proposed gates: G0 pin/preflight; G1 identity baseline on the 140-case eval; G2 runtime stacking sweep; G3 offline merge comparison (PEFT `add_weighted_adapter`, TIES density 0.2, `svd_lowrank`); G4 aLoRA only if switching is the bottleneck; G5 joint retrain. Decision order: identity > tool behavior > general capability > added capability.

## Agent 3 — compact reasoning data (did not run)

Intended question: open datasets of short-form reasoning or reasoning distilled into direct answers that improve MMLU/ARC/GSM8K/IFEval at 1–2B without long chain-of-thought; recommended capability slice for a future v3 dataset; what to avoid.

## Earlier round (already reflected in the design)

- No ≤2B model found with independently verified higher general ability than Qwen3.5-2B; abliteration variants trade refusal removal against weight drift.
- Reasoning distillation at 1.5–2B mostly buys math benchmark scores and can cost instruction-following.
- Tool specialists (xLAM-2-1b, Arch-Agent-1.5B) are narrow and non-commercial; best used as a router, not a companion base.
- Persona baking: ~8–12% identity rows, high paraphrase diversity, no system prompt, lower LR, checkpoint chosen by identity+general gates.
- Tool data: fix EOS/masking and post-JSON dialogue first; ~2.5 call rows per non-call row; rewrite all external tool names to the real 10-tool catalog.
