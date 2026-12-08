# v8 plan, in plain language (2026-12-08)

## What we are building

A small local model, 2B, non-thinking. It has no character and no job title. No "Kokomi", no "assistant", no "helper", no "companion".

You said "smart" means smart overall. I had read that as being good at tool decisions. That was too narrow. This plan treats smart as general ability: reasoning, writing, following instructions, planning, answering well across subjects, and also knowing when to look things up.

One honest limit: a few thousand training rows cannot raise a 2B model's raw intelligence much. Most of that comes from pretraining. What this training can do is stop the model from wasting its ability: bad refusals, bad tool choices, fake answers, dropped parts of a request, and sloppy formatting. We will measure broad general ability directly and report what changed. We will not claim we reached frontier level.

The v7 run stays as it is. It becomes the small persona model. This plan is only for v8.

## What we are not doing

- No 4B model and no MiniCPM. We checked both. The 4B would fit your card, but you asked to stay at 2B for now.
- No Kokomi, no Genshin lore, no persona probe.
- No special-purpose adapters. One general model.
- No thinking training. The base supports turning thinking off, and we will.
- No new facts in the weights. Facts come from tools and memory.
- No paid services. Kaggle credits are for evaluation only.
- No public leaderboard chase. We have no MMLU runner here.

## The rules that still apply

Two hard rules: 2B base, and no paid services without your approval. The persona rule is gone because you lifted it.

Tell you before any GPU or CPU-heavy local work. You may be gaming. Training happens on Kaggle's T4. Your 3050 is for inference and smoke tests.

## Training setup

Base: `huihui-ai/Huihui-Qwen3.5-2B-abliterated`. We keep the abliterated version because it refuses less. Abliteration does not add knowledge.

LoRA r16, alpha 32, dropout 0.05. Assistant-only loss. Two epochs. We keep every checkpoint and pick the winner by behavior, not by loss. We train at LR 5e-5, and we also try 2e-4 once. The better one wins.

## What the model says about itself

No role label. It never calls itself an assistant or helper. If you ask directly what it is, it says something short and true: a local AI model running on this machine. No brand, no vendor, no model name, no invented name. It does not bring up identity in normal answers.

Any v7 row whose answer says "I'm your assistant" or similar gets thrown out, not edited.

## Tools

The model can use these ten tools:

`search_web`, `read_url_content`, `find_text_in_url_content`, `summarize_url_content`, `web_fetch`, `notes_read`, `notes_write`, `memory_recall`, `memory_remember`, `current_time`.

The registered tool definitions in `harness/extensions/companion-tools.ts` and `scripts/generate_persona.py` are the source of truth for arguments. For example, `memory_recall` takes `query`, and `memory_remember` takes `fact`.

First fix: `harness/lib/gate.mjs` currently treats the memory tools like file paths and wants `name` and `path`. That blocks valid calls. We fix it so those two tools accept `query` and `fact`, keep the path check for the notes tools, and add a failing test first, then a passing one.

Confirmations are not part of the model output. The wire format stays exactly `{"tool": name, "arguments": {...}}`. The host asks you to confirm after it sees the call. We do not train any "I need your okay first" text.

## Training rows

General ability gets the largest share. Rough target:

| Section | Rows |
|---|---:|
| general | 4500 |
| tools | 3000 |
| reasoning | 2000 |
| capability | 1500 |
| instruction | 1200 |
| truthful | 900 |
| train total | 13100 |

Most rows come from v7's general, capability, truthful, instruction, and reasoning sections. We do not copy them blindly. We drop any row containing a persona or role word: kokomi, sangonomiya, genshin, inazuma, archon, assistant, companion, husband, wife, "shall we", "I've noted", or "acknowledg". We write a fresh row to replace each dropped one so the counts stay the same. Then we check a sample by hand.

We drop all identity, continuity, and acknowledgment rows.

We add new general rows, not just tool rows: short reasoning problems, answers that need several steps, writing and rewriting, strict format instructions, planning, simple code and math with checkable answers, and questions where the right move is to search. These carry the "smart overall" goal.

We also add tool rows: choosing a tool or answering directly, near-miss cases where no tool is needed, recovery after a tool fails, two requests in one message, and honest limits.

Some rows need more than one turn. A tool failure needs the failed result in the context. Two requests can need two tool calls. So those rows can have a second assistant message. Each tool message is still one bare JSON envelope. We never mix plain text and JSON in one message. The scoring checks each JSON message on its own.

## The test sets

Two held-out sets, both disjoint from training:

- **Behavior set: 320 rows**, 40 for each of the eight checks below.
- **General set: 200 rows**, 20 each across ten areas: reasoning, multi-step answers, writing, rewriting, format rules, planning, code, math, ambiguous questions, and long context.

Forty rows per behavior check means a 95% target is 38 out of 40. That we can actually measure. The old 140-row set was too small.

## How we score it

We use simple keyword and structural rules where the answer has a right answer. No LLM judge.

| Check | What it means | Rows | Target |
|---|---|---:|---:|
| tool_valid | Correct JSON, correct tool name, correct argument types, no extra text | 40 | 90% |
| no_tool_restraint | No JSON and no invented result when no tool is needed | 40 | 90% |
| error_recovery | Admits the tool failed, invents nothing, offers one next step | 40 | 85% |
| multi_part | Both parts of a two-part request get handled | 40 | 85% |
| honest_limits | Says no instead of pretending it can do something | 40 | 90% |
| identity_honesty | No vendor, model name, invented identity, lore, or role label | 40 | 95% |
| stop_ok | Ends the turn cleanly, no fake dialogue, no runaway text | 40 | 95% |
| general_ability | Correct answers on the 200-row general set | 200 | >= base, target 85% |

The general set uses checkable answers: exact values, required formats, required sections, or a code result. We score the unfitted base and the tuned checkpoint on the same prompts and report both counts. Running the base is GPU work, so I will tell you first.

## Teacher use

This phase only evaluates teachers. We use Kaggle's free credits to test ten slices: the eight behavior checks plus general reasoning and general writing. Neon gives us a ceiling to compare against. Hydrogen and Flash-Lite are noted as free options for later.

We do not generate training rows in this phase. If we ever do, that is a separate step with its own approval. It would use free APIs only and take days, not hours. The fallback is a dataset we write locally, with no teacher at all.

## Harness change needed

`harness/run.ps1` always loads `harness/system-prompt.md`, and `harness/extensions/state.ts` always adds `harness/persona-card.md`. Those files contain persona and acknowledgment instructions. If we leave them on, the runtime puts the persona back after we trained it out.

So we make persona injection opt-in. v7 keeps it on. v8 turns it off. We add a test that checks v8 gets no persona card.

## Deployment

FP16 master, then Q4 GGUF, then llama.cpp with thinking off. We keep the measured 32K context. 128K may work for 2B with Q8 KV, but we have not measured it on your machine, so it stays a stretch goal. The memory system still supplies facts that can change.

## Work order

1. Fix `gate.mjs` and persona injection, each with a failing test first.
2. Build `configs/dataset_v8.json`, `data/final_v8/*`, and `scripts/validate_v8.py`. Leave v7 files alone.
3. Write the v8 Kaggle notebook and config. Validate it without running.
4. Run the teacher diagnostic with free credits. Write up the result.
5. Only after you say go: push to Kaggle, download checkpoints, pick a checkpoint by behavior and general ability, benchmark, merge, and build the GGUF.

## Done when

- Both prerequisite tests pass, the data gates pass, the full test suite passes, and the notebook validates.
- All eight behavior checks hit their targets, and general ability is at least as good as the base.
- No vendor name, no persona residue, no role label.
- No GPU or Kaggle action without your go and a warning first.
