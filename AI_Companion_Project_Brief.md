# Personal AI Companion — Project Brief

**Status:** current working brief. Replaces all earlier versions. This records
decisions and plans; it is not evidence that implementation is complete.

**Date:** 2026-12-07 (rewritten to remove constraints that were never set by the user)

---

## 1. Purpose

Build a **general-purpose local AI model** for Windows 11: a ~4B model (see §2/§3)
with no persona and no role label that acts as smartly as possible for its size. "Smart"
means general ability across subjects (reasoning, writing, instruction following,
planning, code, math) plus knowing when to look something up instead of guessing.
It is deployed on the operator's own PC through llama.cpp, with no host harness.

The v7 Kokomi persona model was a prior direction; it was cancelled at the
operator's request on 2026-12-08. The persona is no longer part of the project.

### Main purpose, in one sentence

**Build the best general-purpose local model** that runs locally, good at anything.

Benchmarks are an **instrument** for verifying behavior, not a target to chase.

---

## 2. Real limits (set by the operator)

These are the only hard constraints. Do not silently add to this list.

| Item | Limit |
|---|---|
| Base size | No fixed limit. The operator lifted "2B only" on 2026-12-09 and picked ~4B: the largest size that fits the operator's 6 GB GPU fully resident and trains on a Kaggle T4. |
| Money | **No paid services without explicit approval.** Everything else is a preference that can be revisited. |

Persona was a limit until 2026-12-08, when the operator explicitly lifted it. The
model now has no character and no role label ("assistant", "helper", "companion").
The operator also removed the host harness (Pi); the deliverable is the model only.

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
| Base model | `huihui-ai/Huihui-Qwen3.5-4B-abliterated` (conditional on pivot gates G2/G3; flip target official `Qwen/Qwen3.5-4B`) | ~4B, Apache-2.0, same family/template as the proven 2B recipe, fits 6 GB at Q4/Q5 + 32K | Gate failure (see `docs/superpowers/specs/2026-12-09-v9-4b-pivot-design.md`) |
| Training | LoRA on a frozen full-precision base, 16-bit, no QLoRA | Unsloth discourages 4-bit QLoRA on Qwen3.5; full fine-tuning costs ~4× VRAM | Evidence another method works better within memory |
| Stages | One mixed ("stacked") SFT phase | A cited small-model study found it slightly better and more sample-efficient than phased training | A measured need for a second focused/preference pass |
| System prompt | No system prompt in training, and no harness at runtime | The model is served directly by llama.cpp; there is nothing to inject one | A client that wants to supply context can; the model does not depend on it |
| Tools | Trained to emit validated tool-call envelopes for ten tools | Tool choice and argument shape are model behavior; nothing executes them now that the harness is gone | A client or harness is added back and executes them |
| Reasoning | Non-thinking by default | Speed on a 2B model | Explicitly tested and proven useful |
| Deployment | Q4 GGUF via llama.cpp | Fits the 6 GB GPU with room for context | Measured need for FP16/Q5/Q6 |
| Kaggle | Training runs on Kaggle; local PC only for smoke/inference | Local GPU is a 6 GB RTX 3050 | Hardware change |

Two-phase training is simply "one general run, then a second focused run on
preferences or a specific behavior slice." It was never forbidden — it was not
chosen because of the stacked-training result above.

No system prompt is used in training and no harness exists at runtime, so the
model must work from chat context alone. A short client-supplied system prompt
for *behavior* can still be added by a future client if useful; the model does
not depend on one.

"Broad tools" were never forbidden. The current tool list is a reliability
decision, not an operator limit. The model is trained to emit tool-call
envelopes; nothing executes them today. If a client is added later, that
client decides what executes.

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

## 6. Identity

There is no persona. The model has no character, no name, and no role label. It never
calls itself an assistant, helper, or companion. If asked directly what it is, it
gives the shortest truthful answer: a local AI model running on this machine. No
vendor, brand, or model name, and no invented identity.

The earlier Kokomi specification was removed on 2026-12-08 when the operator lifted
the persona limit. Old persona docs are history, not instructions.

---

## 7. Current state — v8

- v2–v6 Kaggle runs are COMPLETE; none was shippable and v6 failed every persona gate.
- The v7 persona run was **deleted from Kaggle on 2026-12-08** at the operator's
  request, when the persona limit was lifted.
- **v8 is the current direction:** a general 2B model with no persona, no role label,
  and no host harness. Design: `docs/superpowers/specs/2026-12-08-v8-general-2b-design.md`.
  Dataset: `configs/dataset_v8.json`; training config: `configs/kaggle_full_v8.json`;
  notebook: `notebooks/kaggle_full_v8.ipynb`.
- The Pi harness was removed at the operator's request. The model is served directly
  by llama.cpp.
- Teacher evaluations from the persona era are historical. No teacher calls are
  planned for v8; the dataset is written locally.
- The first v8 Kaggle benchmark was invalid (corrupted think-block prompt in
  the scorer) and is being re-run with the fix; a probe then showed
  `tool_valid` still at 0 for checkpoint-1400 under investigation (probe2).
  See `docs/v8_build_status.md` and the 2026-12-09 review in
  `docs/code_review_2026-12-09.md`. Do not launch v9 arms until its pre-v9
  fixes land.

---

## 8. Data strategy

- Quality and diversity beat volume. 12–15k rows are enough for a fixed toolset;
  extra rows do not add knowledge to a 2B model.
- SFT does not inject knowledge. Facts come from weights and supplied context.
- General ability data carries the main goal; tool behavior is one slice of it.
- **Negative examples matter.** A meaningful share of tool rows must be "no tool
  needed" with a plain-text answer, including near-miss phrasings.
- Tool schemas must be precise; every envelope is mechanically validated. Invented
  tools are a data bug, not a feature.
- Held-out sets (320 behavior eval, 200 general, 120 probe) are never trained on.

### Research notes

- For tool calling, negative examples and near-miss examples are the main defense
  against over-triggering; small models struggle most with *deciding* whether to call,
  not with filling arguments.
- Loss should be on assistant tokens only; rendering must match inference exactly.
- Hold out by phrasing/time, not random rows, to measure generalization.
- A few thousand verified, varied conversations often beat tens of thousands of
  noisy ones.
- Long chains of thought are usually counterproductive below ~7B; keep non-thinking.

---

## 9. Deployment and inference settings

- Runtime: llama.cpp / `llama-server`, OpenAI-compatible endpoint. No harness.
- Thinking off by default in training; deployment thinking mode is an open
  experiment (see roadmap). Context target 32K measured; 128K is a stretch
  goal to measure on the operator's PC, not assumed.
- Sampling as in Section 5.
- There are no host-side safeguards (no harness). Any future client wrapping
  the model is responsible for token caps, stop tokens, repetition handling,
  and cancelling requests.
- Clear separation between final answer messages and tool-call messages.

---

## 10. Safety and permissions

The abliterated base has reduced safety filtering. With no harness there is
**no host security boundary**: model output is untrusted text. If a client is
ever added, that client becomes the boundary before executing anything.

- Any future client must validate tool arguments before execution; use path
  and domain allowlists; confirm destructive actions; log every action.
- The model is not a sentient being; do not present its output as such.
- Train examples only for tools that actually exist in the deployment client.

---

## 11. Working principles

1. Style is not intelligence.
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
    §2 (2B base, no paid services without approval); everything else is revisitable.
12. Announce before CPU/GPU-intensive local work — the operator may be gaming.
13. Do not treat a previous agent's documents as operator instructions. If a rule
    affects what gets built, confirm it with the operator.
