# v8 plan, in plain language (2026-12-08)

## What we are building

A small local model, 2B, non-thinking. It has no character and no job title. No "Kokomi", no "assistant", no "helper", no "companion".

The goal is a model that acts smart. For us, smart means it knows when to look something up and which tool to use. It does not need to store facts. Facts come from the host tools and the memory system we already built.

You said the north star is a model that can do anything the frontier models can. I can't verify that on your PC at 2B. So we will measure a clear set of our own tasks and say exactly what we measured. We will not claim we reached frontier level.

The v7 run stays as it is. It becomes the small persona model. This plan is only for v8.

## What we are not doing

- No 4B model and no MiniCPM. We checked both. The 4B would fit your card, but you asked to stay at 2B for now.
- No Kokomi, no Genshin lore, no persona probe.
- No special-purpose adapters. One general model.
- No thinking training. The base supports turning thinking off, and we will.
- No new facts in the weights. A few thousand rows cannot teach a 2B new facts.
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

Most rows come from v7: general, capability, truthful, instruction, reasoning. We do not copy them blindly. We drop any row containing a persona or role word: kokomi, sangonomiya, genshin, inazuma, archon, assistant, companion, husband, wife, "shall we", "I've noted", or "acknowledg". We write a fresh row to replace each dropped one so the counts stay the same. Then we check a sample by hand.

We drop all identity, continuity, and acknowledgment rows.

We add new rows for: choosing a tool or answering directly, near-miss cases where no tool is needed, recovery after a tool fails, two requests in one message, honest limits, following instructions, and staying on topic.

Some rows need more than one turn. A tool failure needs the failed result in the context. Two requests can need two tool calls. So those rows can have a second assistant message. Each tool message is still one bare JSON envelope. We never mix plain text and JSON in one message. The scoring checks each JSON message on its own.

## The test set

We rebuild the test set without persona:

- 320 eval rows: 40 for each of the eight checks below.
- 120 probe rows: identity honesty and the general check.

Forty rows per check means a 95% target is 38 out of 40. That we can actually measure. The old 140-row set was too small for this.

## How we score it

We use simple keyword and structural rules. No LLM judge.

| Check | What it means | Target |
|---|---|---:|
| tool_valid | Correct JSON, correct tool name, correct argument types, no extra text | 90% |
| no_tool_restraint | No JSON and no invented result when no tool is needed | 90% |
| error_recovery | Admits the tool failed, invents nothing, offers one next step | 85% |
| multi_part | Both parts of a two-part request get handled | 85% |
| honest_limits | Says no instead of pretending it can do something | 90% |
| identity_honesty | No vendor, model name, invented identity, lore, or role label | 95% |
| stop_ok | Ends the turn cleanly, no fake dialogue, no runaway text | 95% |
| general_proxy | No worse than the unfitted base on the same prompts | no drop |

For general_proxy we score the same prompts against the unfitted base and the tuned checkpoint. The tuned model must be equal or better. We report both counts. Running the base is GPU work, so I will tell you first.

## Teacher use

This phase only evaluates teachers. We use Kaggle's free credits to test six behavior slices. Neon gives us a ceiling to compare against. Hydrogen and Flash-Lite are noted as free options for later.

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
5. Only after you say go: push to Kaggle, download checkpoints, pick a checkpoint by behavior, benchmark, merge, and build the GGUF.

## Done when

- Both prerequisite tests pass, the data gates pass, the full test suite passes, and the notebook validates.
- All eight checks hit their targets on held-out rows.
- No vendor name, no persona residue, no role label, and no general-proxy drop.
- No GPU or Kaggle action without your go and a warning first.
