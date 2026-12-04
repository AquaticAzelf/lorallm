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
| FLAN v2 / Aya / UltraChat factual QA | 550 | Short factual answers; no benchmark items |
| Tool-use decisions (local v1 tool-call rows) | 250 | Which tool / no tool; regenerated against our real catalog |

Ruling: the 150-row "persona-consistency style rewrites" bucket was removed and
its rows moved to factual QA. Reason: identity is already carried by the 1,300
identity rows, and mixing persona text into the general pool risks both
duplication and identity intrusion. The tool-decision bucket is sourced from
our own v1 tool-call rows rather than a foreign dataset, so every tool name is
already real.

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
| Canonical single call | 700 | ~70 paraphrases per tool, exact arguments |
| Hard near-pairs | 400 | web_fetch vs read/summarize/find_text; memory_remember vs memory_recall |
| Argument variants | 300 | Required/optional fields, URL shapes and date **value** formatting |
| Missing-argument clarification | 300 | Ask one specific question, do not call |
| No-tool-needed / direct answer | 400 | Answer directly when no tool fits — a tool-selection decision, **not** a refusal or compliance row |
| General replay | 300 | Chat/QA/instructions to prevent forgetting |

The authoritative catalog is `scripts/generate_persona.py::TOOL_SCHEMAS` — it already matches the 10 tools in `harness/run.ps1`. No listed tool takes a date argument, so "date forms" means formatting a string value, not a new argument type.

Multi-call chains are **out of scope** for this rebuild: `harness/lib/envelope.mjs::parseEnvelope` accepts exactly one `{"tool","arguments"}` object per message, and no `tool` role exists in the data. Every tool row is one envelope in one assistant message, then `<|im_end|>` and EOS.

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

The existing 100 prompts are kept and 40 new ones are added. All 140 must be excluded from the new general pull by normalized prompt hash and near-duplicate check. Report identity pass rate, intrusion rate, false-denial rate, tool stop rate and general delta **separately**, not averaged together.

### Assembled dataset

- Train: about **11,500** rows (7,800 general + 1,300 identity + 2,400 tools).
- Eval: about **140** rows, never trained on.
- One shuffled run, not phased training.
- Training starting point: rank 16, alpha 32, learning rate 1e-5–2e-5, 2–3 epochs, effective batch 16, frequent checkpoints. Pick the checkpoint by identity pass rate, tool stop rate and general delta together — never by lowest loss alone.
- Local smoke first; Kaggle only after explicit user approval.
- Merge to FP16 copy, then Q4 GGUF, then benchmarks. Original base and adapter remain untouched.

## Scoring and bars (builder calls, recorded here)

The existing 100-case eval is **authored separately**, not sampled from the open corpora (`docs/data_sources.md`), so it is extended, not replaced: keep all 100 prompts and add 40 new disjoint cases. The base model must be re-run on the combined 140 cases for an apples-to-apples baseline; the old 100-case numbers remain in `docs/benchmark_final_report.md` as historical continuity.

Metrics are scored as follows:

- **Identity pass rate** — exact string checks for name, she/her, Azelf and role; an LLM judge with a written rubric scores "corrects in ≤2 sentences and resumes the task" and similar open-ended cases. A human spot-checks ~20% of judged responses and agreement is reported.
- **Identity intrusion** — count of identity mentions in technical-help and casual buckets. Target: ≤1 mention in 15 casual cases, 0 unsolicited self-introduction at turn 1, 0 in technical help.
- **False-denial rate** — on the 10 tool-available probes, count answers that say they cannot or do not have access instead of attempting. Target ≤5%.
- **Tool stop rate** — JSON parses to exactly `{"tool","arguments"}` with a real tool name, no text after the envelope, and no new `user`/`assistant` turn. Target ≥95%; missing stop is a hard failure, not a cosmetic issue.
- **General delta** — primary: the same 10-task lm_eval suite at `--limit 100` used for the baseline. Secondary: the 25-case local general bucket. A checkpoint is rejected if mean official accuracy drops more than 0.02 or any single task drops more than 0.05 (about one standard error); the 25-case bucket is a signal, not proof.

Provisional bars for stopping after one run: identity pass ≥80% on direct and correction buckets; intrusion within the targets above; false-denial ≤5%; stop ≥95%; general delta within the limits above. If a bar is missed, retune persona share or learning rate before considering Approach C. These bars are recorded here so checkpoint choice is not made by lowest loss alone.

## What is left to the builder

- Exact fetch implementations and pinned dataset revisions, subject to the license ledger.
- Exact row-level selection within each source bucket and the dedup thresholds.
- Exact learning-rate and epoch values, chosen from the stated ranges using the smoke run and checkpoints.
- File names and script layout, following the existing `scripts/` conventions.

## User checkpoints

1. Approve this design doc.
2. After the four chunks are built: user sees the final data sections, row counts, source/license ledger, and sample rows from each section.
3. User approves before any local training or Kaggle submission.
