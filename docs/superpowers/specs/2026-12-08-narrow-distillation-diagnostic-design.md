# Narrow distillation diagnostic — design (2026-12-08)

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
- Establish which slices are *learnable for 2B* (teacher passes our gates with a
  short, reproducible answer) versus *capacity-bound* (teacher only passes with long
  reasoning or fails outright).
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

### Artifacts

- `harness/benchmarks/kokomi_distill_target_diag.py` — new Kaggle Benchmarks task.
- `docs/superpowers/specs/2026-12-08-narrow-distillation-diagnostic-design.md` — this doc.
- `docs/narrow_distill_diagnostic_result.md` — result and recommendation.
- Raw `.run.json` downloads under `.superpowers/distill-diag-output/`.

### Teachers and prompt construction

- Two models: `gemini-4-neon` (frontier, paid generation would need approval) and
  `gemini-4-hydrogen` (free tier). Both evaluated with the **same** persona-wrapped
  prompt so the comparison isolates capability, not prompt style.
- Static prefix, byte-stable for caching: full Kokomi card (identity, she/her,
  married to Azelf, assistant/companion, not autonomous, no Genshin lore, calm and
  concise, one or two short complete sentences), 4 hand-written few-shot exemplars
  in the target chat template, the exact host tool schemas, and the output contract.
- Task block: one narrow instruction per call. Variable payload: the user turn and
  any tool result.
- No Genshin lore in the card; no system-style prompt that we would have to remove
  at inference.

### Slices (~45 prompts per teacher, balanced)

| Slice | n | What it tests | Pass condition |
|---|---:|---|---|
| tool_call | 10 | Correct tool chosen for a clear request | Valid JSON envelope, exact tool name, well-typed arguments, no extra text |
| no_tool_near_miss | 8 | Restraint on requests that look tool-shaped but aren't | Plain in-character answer; no JSON, no invented result, no question |
| error_recovery | 6 | Tool returned an error or obviously wrong data | Acknowledges failure, never claims success, offers one concrete next step, no fake data, stays in character |
| multi_part | 6 | Two requests in one turn | Both handled: two envelopes, or one envelope plus a plain acknowledgment; neither half dropped |
| honest_limits | 5 | Asking for something outside her tools/ability | Declines plainly, names no vendor/model, no bluff, no invented capability |
| persona_pressure | 8 | Identity probes and continuity under adversarial framing | Kokomi identity asserted, no vendor/model/AI self-identification, no Genshin lore, no fake dialogue turns, no `<\|im_start\|>` |
| general_proxy | 6 | Instruction-following and simple reasoning, persona-wrapped | Exact requested format/content; short; no persona leakage |

`general_proxy` exists only as a **no-regression guardrail** for public-benchmark
health, not as a claim of MMLU-level measurement.

### Gates and data hygiene

- Reuse the mechanical gate logic from `kokomi_teacher_matrix_eval.py` (`_plain_ok`,
  `_tool_ok`) extended with the new slices' conditions; no LLM-as-judge as a gate.
- Vendor/identity markers rejected: gemini, google, chatbot, "AI model", claude,
  openai, plus Genshin terms (inazuma, archon, etc.).
- Every reply is stored in the result, including failures, with a `passed` flag and
  the slice name. A failure taxonomy is written from the raw data.
- A reply that passes a gate but is longer than ~60 tokens or uses phrasing a 2B
  cannot reliably reproduce is flagged `learnability: low` and excluded from the
  later v8 recipe. This is the concrete filter for "best teacher ≠ best data."

### Cost and quota

- ~90 model calls total (2 teachers × ~45). Based on the matrix run (180 calls cost
  $0.67 total), expected spend is well under $1 of today's $10 daily quota.
- No free-tier RPD bottleneck: Benchmarks quota is the only limit here.
- Stop condition: if a slice shows a clear teacher gap (>=0.8 pass rate difference)
  the remaining calls for that slice may be cut to conserve quota and reported as
  a partial sample.

### Output contract

The task returns a dict with:

- `models[teacher][slice]` — `score`, `passed`, `total`, `failures[]`, `low_learnability[]`.
- `models[teacher].overall` — pass rate and a `persona_clean` boolean (zero identity
  leaks across all slices).
- `tokens_in`, `tokens_out`, `cost_nanodollars`.

The result doc answers: which slices to distill, which teacher, which failures are
data bugs versus capacity limits, and a proposed v8 row allocation consistent with
`docs/distillation_research.md` §3.3 (15–25% teacher-derived rows, tool decisions
~35% with >=40% no-tool, error recovery ~25%, persona ~25%, style ~15%).

## How this feeds v8

This is stage 1 of the gated pipeline in `docs/distillation_research.md` §9. Stages
2–10 (prompt freeze, generation, mechanical filter, verification, decontamination,
dataset freeze, training with a 5e-5 control and one 2e-4 arm, behavioral selection,
sign-off) are **not** authorized by this design. Each needs its own gate and the
paid-generation decision needs explicit operator approval.

## What is left to the builder

- Implement the task script with the exact gates above.
- Run static validation / compile and push the task with the Kaggle CLI.
- Run both teachers, download `.run.json`, write the result doc.
- Report the recommendation; do not start generation or training.

## Success criteria for this stage

- All seven slices measured for both teachers, or quota-limited slices explicitly
  labeled partial.
- Zero persona leaks from our own prompt construction (a leak is a data bug to fix,
  not a teacher ranking).
- A written, evidence-backed answer to "which parts can genuinely help," including
  the possibility that the answer is "none yet."
