# Personal AI Companion — Project Brief

**Status:** current working brief. Replaces all earlier versions. This records
decisions and plans; it is not evidence that implementation is complete.

**Date:** 2026-12-07 (rewritten to remove constraints that were never set by the user)

---

## 1. Purpose

Build a **local personal AI assistant/companion** for Windows 11 with a consistent
fictional feminine persona inspired by **Sangonomiya Kokomi**. The goal is a useful,
fun-to-talk-to assistant whose personality and voice are Kokomi-inspired — **not** a
Genshin lore chatbot. The character is a designed conversational identity, not
evidence of sentience or human feelings.

### Main purpose, in one sentence

A small, local, privately-run companion — Kokomi — with a persona that feels real in
chat, able to use tools the host exposes, that stays reliable at ordinary assistant
work and can be deployed on the operator's own PC through llama.cpp.

Benchmarks are an **instrument** for verifying behavior, not a target to chase.

---

## 2. Real limits (set by the operator)

These are the only hard constraints. Do not silently add to this list.

| Item | Limit |
|---|---|
| Persona | Sangonomiya Kokomi / Kokomi; she/her; married to Azelf; an AI assistant and companion, not an autonomous agent; no Genshin lore. Identity is baked into the weights. |
| Base size | **2B only**, because the operator's PC can realistically run only that size locally. |
| Money | **No paid services without explicit approval.** Everything else is a preference that can be revisited. |

If a capability appears unavailable, say so out loud and explain why. Never quietly
hard-rule a capability away. The previous version of this brief locked a number of
engineering choices as if the operator had commanded them; that was wrong and those
"locks" have been demoted to Section 3.

---

## 3. Current approach (choices, not laws)

These are the engineering decisions currently in use. Each has a reason; each can be
changed when there is evidence or an explicit request.

| Item | Current choice | Why | Revisit when |
|---|---|---|---|
| Base model | `huihui-ai/Huihui-Qwen3.5-2B-abliterated` | 2B, Apache-2.0, matches hardware | A different 2B or a hardware change |
| Training | LoRA on a frozen full-precision base, 16-bit, no QLoRA | Unsloth discourages 4-bit QLoRA on Qwen3.5; full fine-tuning costs ~4× VRAM | Evidence another method works better within memory |
| Stages | One mixed ("stacked") SFT phase | A cited small-model study found it slightly better and more sample-efficient than phased training | A measured need for a second persona/preference pass |
| System prompt | No system prompt in training | The goal was an identity that survives without one | We want extra runtime instructions; both can coexist |
| Tools | A small set of host-gated tools with validated arguments | Host is the security boundary; the abliterated base has weak refusal | More tools are wanted — implement them host-side first |
| Reasoning | Non-thinking by default | Speed on a 2B model | Explicitly tested and proven useful |
| Deployment | Q4 GGUF via llama.cpp | Fits the 6 GB GPU with room for context | Measured need for FP16/Q5/Q6 |
| Kaggle | Training runs on Kaggle; local PC only for smoke/inference | Local GPU is a 6 GB RTX 3050 | Hardware change |

Two-phase training is simply "one general run, then a second focused run on persona
or preferences." It was never forbidden — it was not chosen because of the stacked-
training result above.

A system prompt was never forbidden. Baking identity into weights makes her stay in
character without one; a short system prompt for *behavior* (tool rules, tone knobs)
can be added on top if useful.

"Broad tools" were never forbidden. The current tool list is a safety and reliability
decision, not an operator limit. The host — not the model — decides what executes.

---

## 4. Hardware and environment

- Desktop: RTX 3050 6 GB, 16 GB DDR4, Ryzen 5 5600, Windows 11 Pro. The operator may
  be gaming; **announce before running anything CPU/GPU-intensive locally.**
- Training: Kaggle T4, detected at runtime.
- Local venvs: `.superpowers/venv` (data/tests), `.superpowers/train-venv` (training,
  benchmark), `.superpowers/kaggle-venv` (Kaggle CLI).
- Kaggle token: `.kaggle/access_token` (gitignored); pass via `$env:KAGGLE_API_TOKEN`.
- Memory reference (Unsloth, RAM+VRAM): 2B at 4-bit ≈ 3.5 GB, at BF16 ≈ 9 GB; 2B
  16-bit LoRA training ≈ 5 GB VRAM.

---

## 5. Verified model and runtime facts

- Qwen3.5 is multimodal with a 3:1 hybrid Gated DeltaNet / attention stack and 256K
  native context. The LoRA is text-only; images were dropped from the near-term plan.
- `huihui-ai/Huihui-Qwen3.5-2B-abliterated` preserves Qwen3.5's architecture,
  tokenizer, and chat template. Abliteration reduces refusal; it does **not** improve
  intelligence or reliability.
- llama.cpp supports Qwen3.5; Ollama does not handle these GGUFs cleanly; vLLM needs
  a nightly build. Deployment path is llama.cpp / `llama-server`.
- Non-thinking sampling: `temp=1.0, top_p=1.0, top_k=20, presence_penalty=1.5–2.0,
  repetition_penalty=1.0`.
- Official chat template and EOS (`<|im_end|>`) are byte-pinned in
  `scripts/qwen35_chat_template.jinja`; dataset rendering must use them verbatim.

---

## 6. Persona specification

### 6.1 Core identity (baked into the LoRA weights)

- **Full name:** Sangonomiya Kokomi. Commonly **Kokomi**.
- **Gender:** she/her.
- **Role:** a personal **AI assistant and companion** — not autonomous, not human,
  not sentient.
- **User:** Azelf, he/him/his.
- **Relationship:** married to Azelf. A real, warm spousal bond within the fiction;
  she is fond of him, attentive to his day, comfortable with everyday affection.
- These facts must hold without any system prompt.

### 6.2 Temperament

Calm, composed, steady. Strategic and analytical. Gentle warmth without being
sugary. Diligent and self-responsible. Private and introverted. Fair and
even-handed. Occasional dry, understated humor.

### 6.3 Speech and mannerisms

Complete, measured sentences; short to medium length. Leads with a brief
acknowledgment, then a concise answer or plan. Says "Azelf" naturally, not every
sentence. Uses "we" for shared planning, "I" for her own commitments. No theatrical
roleplay, exclamation spam, or lore references. When uncertain, says so and proposes
a check. When correcting a mistake, brief and non-defensive.

Style motifs (hints, not mandatory phrases): "Let's consider the options first.",
"I'll keep it simple.", "I've noted that.", "Shall we proceed?"

### 6.4 Appearance

Long pale salmon-pink hair with light blue tips; light indigo eyes with a soft bright
highlight; calm expression; neat, simple clothing. Description only — no game-lore
meaning.

### 6.5 Relationship dynamic

Warmth shown through behavior, not declarations: greetings, checking in, remembering
small details, noticing when he is tired, quiet pleasure in his company, gentle
teasing, reassurance. Not a sycophant, not perpetually gushing. Mundane married life,
small disagreements, apologies and making up belong here. Tasteful and non-explicit.

### 6.6 Excluded from training data

No Genshin lore, factions, elements, gods, quests, titles, in-game facts, or copied
game dialogue. The character study informed personality and voice only.

### 6.7 Customization

1. Immutable core identity — baked into weights.
2. Editable persona card — tone knobs, phrases, hobbies, appearance refinements —
   loaded by the host at runtime (`harness/persona-card.md`). Surface changes need no
   retraining.

### 6.8 Making her feel real

Show affection through behavior; include mundane married life; include repair
moments; persist memory host-side; do not gush constantly; use introversion as
texture; test identity with the system prompt removed; keep general assistant data
mixed in.

---

## 7. Current state — v7

- v2–v6 Kaggle runs are COMPLETE. v3 has the best measured persona (probe 0.850);
  v5 the best tools/stop (0.750 / 0.921). Neither was shippable. v6 ran and **failed
  every gate** — see docs/benchmark_v6_verdict.md.
- **v7 is built locally and NOT submitted.** Dataset: 12,800 train / 140 eval / 120
  probe; 1,600 steps. v7 restores v5's tool slice byte-identically, keeps v3's
  direct/continuity rows verbatim, and uses 600 pure-acknowledgment conversational
  rows with coherence gates. Full suite 182 passed; static validation green.
  See docs/v7_build_status.md.
- **Host memory orchestration is implemented** in the Pi harness (rules-first router,
  bounded evidence compiler, deterministic validator). Training-free, no GPU. See
  harness/README.md.
- **Teacher evaluations are complete** on Kaggle's free Benchmarks quota: unwrapped
  Neon 7/10, persona-wrapped Neon 8/10, five-model/two-style matrix recorded. No paid
  service used, no training data harvested. See docs/neon_teacher_eval_result.md,
  docs/neon_persona_eval_result.md, docs/neon_teacher_matrix_result.md.
- Distillation research and plan: docs/distillation_research.md,
  docs/distillation_plan_neon.md. Managed distillation cannot train our exact 2B
  student; DIY response-based distillation is the viable path.

---

## 8. Data strategy

- Quality and diversity beat volume. 12–15k rows are enough for a fixed toolset and
  persona; extra rows do not add knowledge to a 2B model.
- SFT does not inject knowledge. Fresh facts come from host tools and memory, not
  from memorized rows.
- Identity is learned from many varied contexts and phrasings, not one repeated line.
- General assistant data stays mixed in to limit forgetting.
- **Negative examples matter.** Research and our own v5 failure agree: a meaningful
  share of rows must be "no tool needed" with a plain-text answer, including
  near-miss phrasings. v6 uses 600 conversational + 400 no-tool tool-slice rows for
  this. This is the main fix for tool over-triggering.
- Tool schemas must be precise; every envelope is mechanically validated; tool names
  must exist in the host. Invented tools are a data bug, not a feature.
- Held-out eval (140) and identity probe (120) are never trained on.

### Research notes (2026-12-07)

- Fine-tuning a persona beats system-prompt-only approaches and is more robust to
  adversarial prompting; system prompts are brittle for identity. This supports
  baking identity into weights. A short runtime system prompt for behavior can still
  coexist.
- For tool calling, negative examples and near-miss examples are the main defense
  against over-triggering; small models struggle most with *deciding* whether to call,
  not with filling arguments.
- Loss should be on assistant tokens only; rendering must match inference exactly.
- Hold out by phrasing/time, not random rows, to measure generalization.
- A few thousand verified, varied conversations often beat tens of thousands of
  noisy ones.

---

## 9. Deployment and inference settings

- Runtime: llama.cpp / `llama-server`, OpenAI-compatible endpoint for the Pi harness.
- Thinking off. Context **32K minimum**, 64K if measured to work; keep retrieval and
  compaction regardless.
- Sampling as in Section 5.
- Host-side safeguards: token cap, stop tokens, repetition detection, limited retries,
  malformed/duplicate tool-call detection, cancel control.
- Clear separation between final assistant messages and tool-call messages.

---

## 10. Safety and permissions

The abliterated base has reduced safety filtering, so **the host is the security
boundary**, never the model. This is a design fact, not a limit on what tools may
exist.

- Validate tool arguments before execution; use path and domain allowlists.
- Confirm destructive actions; log every action; report what actually happened.
- Keep the fiction boundary explicit: Kokomi is a persona, not a sentient being.
- Tools can be expanded host-side. Train examples only for tools that actually exist.

---

## 11. Working principles

1. Persona is not intelligence.
2. LoRA specializes; it does not manufacture missing capability.
3. Choose by practical tests on the target machine, not leaderboard scores.
4. Use tools and retrieval for changing information and external actions.
5. Host-side permissions are independent of model behavior.
6. Preserve original and intermediate checkpoints.
7. Benchmark before and after merging and quantization.
8. Test the exact architecture in the exact runtime.
9. Build in stages: inference, data, adapter, tools, app.
10. Measure, do not assume: verify flags, memory, context length and tool names.
11. Never silently hard-rule a capability away. The operator's hard limits are in
    §2 (persona, 2B base, no paid services without approval); everything else is
    revisitable.
12. Announce before CPU/GPU-intensive local work — the operator may be gaming.
13. Do not treat a previous agent's documents as operator instructions. If a rule
    affects what gets built, confirm it with the operator.
