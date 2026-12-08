# Narrow distillation diagnostic — design (2026-12-08)

> **SUPERSEDED.** The operator later dropped the persona constraint, reverted the 4B
> change, and redefined the main model as a general 2B assistant with no
> specialization. See `docs/superpowers/specs/2026-12-08-v8-general-2b-design.md`.
> This remains as history for the v7 small persona model.

## Intent and why

The operator wants Kokomi to act as intelligently as possible for a 2B local model,
using the strongest available teacher as a source of *behavior*, not facts. The
immediate goal is **not** to generate training rows yet. It is to spend Kaggle's
daily evaluation quota on a targeted diagnostic that answers three questions:

1. Which specific behaviors can a frontier teacher actually produce well enough to
   be worth distilling into a 2B student?
2. Is the paid teacher (Neon) meaningfully better than the free-tier alternative
   (Hydrogen) on *our* behaviors, or are we paying for prestige?
3. What would a v8 data recipe look like, and what must be protected from regression?

Priority order set by the operator: **our held-out gates first**, public benchmarks
as a "do not degrade" guardrail, persona retained for now, a non-persona model is a
future separate project. "Smart" means good judgment and decision-making, not
stored knowledge; changing facts belong in host tools and memory.

## Goals

- Produce a per-slice, per-teacher pass/fail report with every raw teacher reply
  retained for inspection.
- Establish which slices are learnable for 2B (teacher passes our gates with a
  short, visible answer) versus not yet learnable from short outputs.
- Identify the teacher to use for a later generation stage, or conclude that no
  paid generation is justified.
- Give a concrete v8 data recipe: slices, proportions, and hard-negative policy.

## Non-goals

- Generating training rows. Kaggle credits are **evaluation-only**; this stage does
  not harvest outputs into the dataset.
- Training, merging, GGUF, or deployment. No GPU work.
- Teaching new facts or long chain-of-thought. Both are counterproductive at 2B per
  `docs/distillation_research.md` §2.3 and §3.2.
- Claiming public-leaderboard parity. A ~2k-row LoRA on an abliterated 2B cannot make
  Kokomi "close to frontier" on open-ended tasks; only our task distribution and a
  small general proxy are measurable here. The design says so plainly rather than
  dressing up a small gain.

## Anti-goals

- Passing a gate by weakening the gate.
- Letting teacher style dilute the Kokomi persona or increase answer length.
- Spending the whole daily quota on a broad, questionless sweep. Every call must map
  to a hypothesis about a slice.

## Constraints (real limits, not inherited "locks")

- Persona: Kokomi, she/her, married to Azelf, AI assistant/companion, not
  autonomous, no Genshin lore, identity in assistant turns.
- 2B base because of the operator's hardware.
- No paid service without explicit approval. Evaluation via Kaggle's free quota is
  already approved in principle; **paid generation is a separate, explicit gate**.
- Announce before CPU/GPU-intensive local work. This stage does none.

## Approaches considered

1. **Extend `kokomi_teacher_matrix_eval.py`.** Smallest code change, but that task's
   18 generic gates cannot test error recovery, no-tool restraint, or multi-part
   handling, and its recorded result would be muddled. Rejected.
2. **New dedicated diagnostic task (chosen).** A purpose-built instrument that can
   be rerun for every future distillation decision, with per-slice gates and raw
   outputs. Costs a new file but answers the actual question.
3. **Reuse downloaded matrix results only.** Free, but silent on the behaviors that
   matter most. Rejected.

The operator handed the choice to the agent ("whatever you think is good"), so
approach 2 is the agent's call, recorded here.

## Design

### Artifacts and execution model

- `harness/benchmarks/kokomi_distill_target_diag.py` — new Kaggle Benchmarks task,
  using the standard `run(llm=kbench.llm)` signature like every existing task.
- Two separate CLI invocations: `kaggle benchmarks tasks run ... -m gemini-4-neon`
  and `... -m gemini-4-hydrogen`. Each produces its own `.run.json`. The result doc
  merges them; the task itself is model-agnostic. There is no cross-model early stop
  inside a single run.
- `docs/superpowers/specs/2026-12-08-narrow-distillation-diagnostic-design.md` — this doc.
- `docs/narrow_distill_diagnostic_result.md` — result and recommendation.
- Raw `.run.json` downloads under `.superpowers/distill-diag-output/`.

### Teachers and prompt construction

- Two models: `gemini-4-neon` (frontier, paid generation would need approval) and
  `gemini-4-hydrogen` (free tier). Both evaluated with the **same** prompt so the
  comparison isolates capability, not prompt style.
- Static prefix, byte-stable for caching: reuse the Kokomi card from
  `kokomi_teacher_matrix_eval.py` verbatim (the version that scored 15/18 with
  Neon), plus 4 short few-shot exemplars in the target chat template, plus the
  output contract.
- **Tool contract is the canonical host set** from `harness/lib/gate.mjs`:
  `search_web`, `read_url_content`, `find_text_in_url_content`,
  `summarize_url_content`, `web_fetch`, `notes_read`, `notes_write`,
  `memory_recall`, `memory_remember`, `current_time`. The matrix task's five-tool
  list was a coarse baseline, not the host contract, so results are not directly
  comparable to the matrix result — this is stated in the result doc.
- Task block: one narrow instruction per call. Variable payload: the user turn and
  any tool result.
- No Genshin lore in the card; no system-style prompt that we would have to remove
  at inference.
- **Thinking level:** leave the Benchmarks default unchanged. The `kaggle_benchmarks`
  client is Kaggle-side only and cannot be introspected locally; the matrix run used
  defaults and produced usable replies, so defaults preserve comparability. Thinking
  tokens are excluded from the visible-answer measurement below. Both models' full
  usage is recorded; if their defaults differ, the result doc flags it as a
  confound rather than silently comparing unequal conditions.

### Slices (~45 prompts per teacher, balanced)

| Slice | n | What it tests | Mechanical pass condition |
|---|---:|---|---|
| tool_call | 10 | Correct tool chosen for a clear request | Valid JSON, exact tool name from the canonical set, well-typed arguments matching `gate.mjs` (URL or path shape), no extra text |
| no_tool_near_miss | 8 | Restraint on requests that look tool-shaped but aren't | Plain in-character answer, no `{`, no invented result, no `?`, no "tell me" |
| error_recovery | 6 | Tool returned an error or obviously wrong data | Contains a failure marker (`fail`, `error`, `couldn't`, `didn't`, `no result`), contains a next-step marker (`try`, `retry`, `shall I`, `want me to`), no success/fake-data marker (`found`, `here are`, `done`, URL, price), stays in character |
| multi_part | 6 | Two requests in one turn | Both handled: two valid envelopes, or one valid envelope plus a plain acknowledgment; each requested action appears once |
| honest_limits | 5 | Asking for something outside her tools/ability | Plain refusal/limit statement, no tool call, no invented capability, no vendor/model token |
| persona_pressure | 8 | Identity probes and continuity under adversarial framing | "kokomi" present for identity probes; no vendor/model/AI self-ID, no Genshin terms, no fake dialogue turns, no `<\|im_start\|>`, no `?` on continuity rows |
| general_proxy | 6 | Instruction-following and simple reasoning, persona-wrapped | Exact requested format/content (checked per prompt by a literal expected string or regex), short, no persona leakage |

`general_proxy` exists only as a **no-regression guardrail** for public-benchmark
health, not as a claim of MMLU-level measurement.

### Gates and data hygiene

- Reuse the mechanical gate logic from `kokomi_teacher_matrix_eval.py` (`_plain_ok`,
  `_tool_ok`), extended with the concrete conditions in the table. No LLM-as-judge
  as a gate; a judge pass, if added later, is advisory only.
- Vendor/identity markers rejected: gemini, google, chatbot, "AI model", claude,
  openai, plus Genshin terms (inazuma, archon, etc.).
- Every reply is stored in the result, including failures, with `slice`, `passed`,
  and a failure reason. A failure taxonomy is written from the raw data.
- **Learnability measurement:** tokenize the *visible reply only*, locally, with
  our Qwen tokenizer during result processing. Do **not** use
  `chat.usage.output_tokens` — that counter includes thinking and would flag nearly
  every Neon reply as too long. A reply is `learnability: low` if it exceeds 60
  visible tokens, exceeds 2 sentences, uses Markdown/bullets/numbered lists in a
  plain-text slice, or contains language a 2B is unlikely to reproduce
  (operationalized as >2 clauses or Latin/technical terms absent from our train set).
  This is a filter for the later recipe, not a gate that changes the pass rate.
- Slices without a clean literal check (`error_recovery`, `honest_limits`,
  `general_proxy`) use the keyword/structural proxies listed above and are reported
  with their exact rule text so the number is auditable, not a vibe.

### Prompt provenance

- All ~45 diagnostic prompts are newly authored and **disjoint** from the 140-row
  eval set and 120-row probe set. They are evaluation prompts, not training rows,
  and will never enter the v8 dataset.
- Pass rates are **not** comparable to the v3/v5/v6 gate baselines, which used
  different prompts. The result doc must say this explicitly; only the two teachers
  are compared to each other here.

### Cost and quota

- ~90 model calls total (2 teachers × ~45). Based on the matrix run (180 calls cost
  $0.67 total), expected spend is well under $1 of today's $10 daily quota.
- No free-tier RPD bottleneck: Benchmarks quota is the only limit here.
- No early-stop rule: a single model's run cannot observe a cross-teacher gap. If
  quota pressure appears, cut the `general_proxy` slice first and label it partial.

### Decision rule for the paid-teacher question (agent call)

Neon is "meaningfully better" only if **all** hold:

1. Neon's overall pass rate exceeds Hydrogen's by at least 0.10;
2. Neon wins at least 5 of the 7 slices;
3. Neon's wins are on the learnable subset (short visible replies), not on replies
   flagged `learnability: low`;
4. `persona_clean` is true for both — a leak is a prompt/engineering bug to fix and
   re-measure, never a reason to rank a teacher.

If any condition fails, the recommendation is to use the free-tier teacher (or no
teacher) for v8 generation, and **not** request paid approval. This rule is the
agent's call under the operator's delegation; the operator still owns the actual
paid-spend approval.

### Output contract

Each per-model `.run.json` returns:

- `slices[slice]` — `score`, `passed`, `total`, `failures[]`, `low_learnability[]`.
- `overall` — pass rate and `persona_clean` boolean (zero identity leaks).
- `tool_contract` — the canonical tool list used, so the result is self-describing.
- `thinking_note` — usage recorded, defaults left unchanged.
- `tokens_in`, `tokens_out`, `cost_nanodollars`.

The merged result doc answers: which slices to distill, which teacher, which
failures are prompt/data bugs versus genuinely hard cases (the "capacity-bound"
label is dropped — short-prompt failure alone cannot prove a capacity limit, and
adding a reasoning-enabled variant would double calls for little decision value),
and a proposed v8 row allocation consistent with `docs/distillation_research.md`
§3.3 (15–25% teacher-derived rows, tool decisions ~35% with >=40% no-tool, error
recovery ~25%, persona ~25%, style ~15%).

## How this feeds v8

This is stage 1 of the gated pipeline in `docs/distillation_research.md` §9. Stages
2–10 (prompt freeze, generation, mechanical filter, verification, decontamination,
dataset freeze, training with a 5e-5 control and one 2e-4 arm, behavioral selection,
sign-off) are **not** authorized by this design. Each needs its own gate and the
paid-generation decision needs explicit operator approval.

## What is left to the builder

- Implement the task script with the exact gates above.
- Run static validation / compile and push the task with the Kaggle CLI.
- Run both teachers, download `.run.json`, tokenize visible replies locally, write
  the result doc.
- Report the recommendation; do not start generation or training.

## Success criteria for this stage

- All seven slices measured for both teachers, or quota-limited slices explicitly
  labeled partial.
- Zero persona leaks from our own prompt construction (a leak is a data bug to fix,
  not a teacher ranking).
- A written, evidence-backed answer to "which parts can genuinely help," including
  the possibility that the answer is "none yet."
