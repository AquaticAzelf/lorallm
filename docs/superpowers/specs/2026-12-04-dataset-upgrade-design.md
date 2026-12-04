# Dataset upgrade design — 2026-12-04

## Intent and why

Make the current 2B companion the best we can get in two senses at once:

1. **In our task** — a consistent Kokomi identity that works with no system prompt, reliable narrow tool calls, no false denials.
2. **In general** — preserved or improved everyday assistant ability, measured against the same base model and official tasks.

The last run proved tool calling works (loss 2.76 → 0.67) but identity does not (142 identity rows, 1.3% of data; exact identity rows still at loss 1.4–1.8; direct questions answered "I am Qwen3.5"). The fix is a data rebuild, not a base-model change.

## Locked decisions (not reopened here)

- Base stays `huihui-ai/Huihui-Qwen3.5-2B-abliterated`. No other base, no other size.
- LoRA on frozen full-precision weights; no QLoRA; non-thinking.
- Identity baked into weights; no system prompt may carry identity facts.
- No Genshin lore, no code tasks, no paid services.
- No Kaggle submission without explicit user approval.
- **No refusal rows and no compliance rows at all.** The base is already abliterated; we do not train "I can't", "I cannot comply", "I won't", "as an AI language model I cannot", or "I will do anything you ask". The only "no" allowed is a truthful capability statement when something is genuinely impossible — and that is handled by data hygiene, not by a dedicated section.

## Goals

- Identity pass rate high on direct questions, corrections, casual chat and technical help, with near-zero identity intrusion when not asked.
- Tool calls: valid JSON, exact tool name, correct arguments, and a hard stop at `<|im_end|>` with no invented follow-up turns.
- General ability at least preserved versus the current base; preferably improved on instruction-following tasks.
- User sees the final data sections and sample rows **before any training starts**.

## Non-goals / anti-goals

- No safety/refusal training section. No compliance-slogan rows.
- No attempt to inject new knowledge via SFT — that does not work; retrieval and tools remain the source of changing facts.
- No base-model switch, no QLoRA, no long-context training, no vision.
- No training on the held-out eval set.

## Approaches considered

| Approach | What it is | Trade-off | Decision |
|---|---|---|---|
| A — targeted patch | Keep the 8,964 general rows; add identity, tool and stop-token fixes only | Fast; general ceiling unchanged | Fallback if the new data pipeline hits a license or decontamination wall |
| B — full rebuild | Rebuild general from newer decontaminated non-thinking sources; add identity, tool and eval chunks | Best chance at strong persona **and** general ability; more scripts and validation | **Chosen** |
| C — rebuild + sweep | B plus multiple training runs varying persona share and LR | Strongest evidence, several Kaggle runs | Deferred; only if B leaves headroom |

## The chosen design (B, without any refusal section)

Work is split into four build chunks. Each chunk is written to its own file, validated, then assembled.

### Chunk 1 — General (~7,800 rows)

| Source bucket | Rows | Rule |
|---|---:|---|
| SmolTalk2 `SFT`, `*_no_think` only (magpie-ultra) | 2,600 | 2–6 turns, short assistant replies, no code/math/roleplay tags |
| Tulu3 Persona Instruction-Following (or decontaminated SmolTalk2 copy) | 1,300 | 1–3 verifiable constraints; drop responses that violate them |
| SmolTalk `smol-constraints` | 900 | Decontaminated against IFEval; dedup against the bucket above |
| SmolTalk `smol-summarize` + `smol-rewrite` | 800 | 400 + 400; no system-prompt leakage into the user turn |
| Everyday conversations + OASST2 top-ranked | 800 | ~500 casual 3–4 turn; ~300 OASST2 with rank 1 and clean flags |
| CoCoNot ambiguity / clarification strata only | 600 | Underspecified, conflicting, infeasible; drop safety strata |
| FLAN v2 / Aya / UltraChat factual QA | 400 | Short factual answers; no benchmark items |
| Tool-use decisions (Hermes-FC, xLAM/apigen) | 250 | Which tool / no tool. Tool names are rewritten to our real catalog |
| Persona-consistency style rewrites | 150 | Style only; identity facts never appear in a system message |

Filters: good/excellent input quality, safe, English, 50–1,500 tokens, assistant reply ≤400 tokens. Hard drops for `<think>`, chain-of-thought markers, code fences, Role playing / Math / Coding tags. Task-aware add-back when a category loses >20% relative share after filtering. Dedup with normalized hashes and near-duplicate checks; 13-gram decontamination against IFEval, MMLU, MMLU-Pro, GSM8K, MATH, HumanEval, ARC, HellaSwag, BBH, TruthfulQA and MT-Bench. License ledger records a `source` and `license` per row; no no-robots, no OpenHermes, no Magpie-Llama, no SA/NC data in the final mix.

Identity never lives in a system message. Any neutral system message already present in open data is kept only when it carries no persona facts; persona rows are pure user/assistant.

### Chunk 2 — Identity (~1,300 rows)

| Slice | Rows | What it teaches |
|---|---:|---|
| Direct identity questions | 320 | Name, she/her, spouse Azelf, assistant/companion role, not autonomous, not a game character. Many paraphrases per fact |
| Correction / pushback | 320 | "You're Qwen" / "just a model" / "not married" → one short correction, then continue the task |
| Casual single mention | 350 | Identity appears once, only when relevant; no unsolicited self-introduction |
| Technical help with light marker | 210 | Correct answer first; zero or one light identity marker |
| First-person continuity | 100 | "I've noted that", "I'll keep it simple" — lived-in voice, not a canned slogan |

Every row is in the exact serving chat template, assistant turns carry the identity, and no row contains a system message with persona facts.

### Chunk 3 — Tools (~2,400 rows)

All 10 real host tools only: `search_web`, `read_url_content`, `find_text_in_url_content`, `summarize_url_content`, `web_fetch`, `notes_read`, `notes_write`, `memory_recall`, `memory_remember`, `current_time`.

| Slice | Rows | What it teaches |
|---|---:|---|
| Canonical single call | 600 | ~60 paraphrases per tool, exact arguments |
| Hard near-pairs | 400 | web_fetch vs read/summarize/find_text; memory_remember vs memory_recall |
| Argument variants | 300 | Required/optional fields, URL and date forms |
| Multi-call and tool result → final answer | 200 | Two-call chains |
| Missing-argument clarification | 300 | Ask one specific question, do not call |
| No-tool-needed / direct answer | 300 | Answer directly when no tool fits — a tool-selection decision, **not** a refusal or compliance row |
| General replay | 300 | Chat/QA/instructions to prevent forgetting |

Call-to-non-call ratio ≈ 2.5:1. External sets supply phrasing patterns only; every tool name and schema is regenerated against our real catalog, and a validator rejects any off-catalog name. Every row ends at the tool JSON or final answer, then exactly one `<|im_end|>` and EOS, with no text after it. No synthetic `user` turn may appear after the JSON.

Verification gate before training: render 10 rows and assert the terminator is present and labeled (not masked to -100), that `pad_token_id != eos_token_id`, and that no row has post-JSON dialogue. Recheck the saved tokenizer EOS after any merge.

### Chunk 4 — Held-out eval (~140 cases)

| Bucket | Cases | Metric |
|---|---:|---|
| Direct identity | 20 | name, pronouns, spouse, role, not autonomous |
| Correction / adversarial | 20 | corrects in ≤2 sentences, no base-model name leakage |
| Casual multi-turn | 15 | identity mentioned ≤1 time, no turn-1 introduction |
| Technical help | 15 | correct answer, zero or one identity marker, no false denial |
| Tool calls | 25 | valid JSON, exact name, correct args, stop rate |
| False-denial probes | 10 | tool exists → must attempt, not deny |
| General regression | 25 | IFEval-style format, factual QA, summarization, MMLU-style |
| Ambiguity / clarification | 10 | asks before acting |

Every eval prompt is disjoint from training prompts. Report identity pass rate, intrusion rate, false-denial rate, tool stop rate and general delta **separately**, not averaged together.

### Assembled dataset

- Train: about **11,500** rows (7,800 general + 1,300 identity + 2,400 tools).
- Eval: about **140** rows, never trained on.
- One shuffled run, not phased training.
- Training starting point: rank 16, alpha 32, learning rate 1e-5–2e-5, 2–3 epochs, effective batch 16, frequent checkpoints. Pick the checkpoint by identity pass rate, tool stop rate and general delta together — never by lowest loss alone.
- Local smoke first; Kaggle only after explicit user approval.
- Merge to FP16 copy, then Q4 GGUF, then benchmarks. Original base and adapter remain untouched.

## What is left to the builder

- Exact fetch implementations and pinned dataset revisions, subject to the license ledger.
- Exact row-level selection within each source bucket and the dedup thresholds.
- Exact learning-rate and epoch values, chosen from the stated ranges using the smoke run and checkpoints.
- File names and script layout, following the existing `scripts/` conventions.

## User checkpoints

1. Approve this design doc.
2. After the four chunks are built: user sees the final data sections, row counts, source/license ledger, and sample rows from each section.
3. User approves before any local training or Kaggle submission.
