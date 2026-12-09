# Codebase review — 2026-12-09

Two passes: main-session review, then an independent subagent review (which
verified or refuted each preliminary finding, ran the full test suite, and did a
stratified data-quality audit). CPU only, no edits by the subagent.

## Verdict

Not sound enough to continue as-is, but close and fixable without a restart.
The training core is real (v8 completed, data regenerates byte-identically,
notebooks/configs validate), but the measurement layer and docs around it are
not trustworthy yet. **Do not launch the v9 capacity arms until the pre-v9
fixes below land.**

Scoreboard on the 12 preliminary findings: 11 CONFIRMED, 1 REFUTED/superseded
(full suite re-run by the subagent: 202 passed, 1 skipped — the "not re-run"
claim is no longer true). Secrets are clean (token gitignored, nothing tracked).

## Critical

### C1. Assistant-only loss was NOT used, despite docs claiming it was

The notebook trains on `{'text': ...}` with only `dataset_text_field='text'`.
The actual Kaggle-saved `SFTConfig` in the downloaded checkpoint confirms
`assistant_only_loss=False, completion_only_loss=None`. Loss covered user turns
too. Docs (`AI_Companion_Project_Brief.md:152`, v8 design: "Assistant-only
loss") say the opposite, and no validator checks masking.

Fix: decide masked vs full-loss *intentionally* (masked matches the docs'
intent), implement prompt/completion columns or `assistant_only_loss`, add a
CPU test asserting user-token labels are -100, pin unsloth/trl versions (the
notebook installs unsloth unpinned), and add a validator assertion. If masking
changes, v8 is no longer a valid control for the capacity arms — add a masked
r16 control arm.

### C2. Benchmark staging guarantees stale code on Kaggle

The benchmark notebook copies the whole `scripts/` tree from a manually staged
dataset snapshot. That copy went stale (it still had the corrupted think tag),
and the probe worked around it by monkey-patching at runtime.

Fix: one staging script with a pinned file list + sha256 manifest; the
notebook asserts the manifest and the prompt-prefix regression check in-kernel.
Delete the monkey-patch pattern.

### C3. Held-out sets measure template conformity, not their labels

From the data audit (details below): `code` is expression evaluation only,
`long_context` is ~170 tokens, writing/rewriting/format are 100% exact-scored
template fills, planning held-out answers duplicate train scripts.

### C4. Contamination audit fails

`scripts/audit_contamination.py` exits 1: general prompts rows 4/12/195 at
>=0.5 n-gram overlap; 16 eval + 20 general answers (all of planning) at overlap
1.0 with train. `validate_v8.py` passes because it never runs this audit.

## Important

- **I1 No deployment path.** No merge/GGUF tooling in `scripts/` since the
  harness deletion. Add a parameterized merge/export script + pinned
  llama.cpp convert/quantize step + local smoke test.
- **I2 Ranking is underpowered/misweighted.** Overall = mean of three set
  overalls; at `--limit 8` general contributes 8 rows, probe 24, eval 64.
  `--load-4bit` is also dropped in the ranking subprocess. Fix limiting keys
  (gate+area), report per-set rates with n, confirm finalists on full sets.
- **I3 Scorers reward recitation.** `_prompt` feeds everything up to the last
  assistant turn, so error_recovery/multi_part never test tool emission.
  `_multi_ok` passes any "both"; `_error_ok` passes fail-word + next-word —
  exactly the templates train teaches. Greedy decoding diverges from
  deployment sampling.
- **I4 Dataset not regenerable from a clean clone.** `data/` is gitignored and
  generation reads gitignored `data/final_v7/train.jsonl`. Commit a sha256
  manifest + v7 source location.
- **I5 Legacy bloat is the drift source.** 216 tracked files; ~12 of 78
  scripts are live for v8. `generate_persona.py` (legacy) is the TOOL_SCHEMAS
  source of truth for three v8 tools. Extract `scripts/tool_schemas.py`,
  archive v1–v7 surface behind a tag, single registry for validators.
- **I6 No statistics layer.** No bootstrap/CIs/MDE despite roadmap Stage 0.
  At n=40/gate most arm comparisons will be noise. Per-row hits are saved, so
  paired bootstrap is a small add. Required before interpreting arm results.
- **I7 Docs contradict current design** (brief §3/§9/§10 persona/host/FP16
  remnants; v8 design "v7 stays as persona model"; roadmap "v8 is training").
  One docs sweep, build-status as single current-state page.

Minor: `--load-4bit` drop (in I2), hardcoded local HF-cache path in
`benchmark_v8.py:26-30`, venv/interpreter documentation, one train row with a
U+200B (add a ZWSP assertion to validate_v8), v9 r64 keeps alpha=32 so rank and
effective scale change together (record it), seed naming (data 20261208 vs
training 20261209 — harmless, document once).

## Data-quality audit (subagent, stratified sample + population checks)

Arithmetic in sampled rows: all correct (templates compute answers). Defects:

- **Rewriting template drops the agent** ("The X was examined by Y" ->
  "We examined the X"): 38 train + 4/20 held-out rows.
- **Capability inheritance teaches final-answer-only**: 328/392
  `webinstruct_verified` answers are <=5 words (483 train answers contain
  `\boxed{}`), including to explanation/proof prompts.
- **`contains` false positives**: 38/133 general contains rows expect <=2 chars
  (11 expect 1 char; `expected='Which'` x6 passes anything containing "which").
- **`exact` brittleness**: all writing/rewriting/format held-out rows are
  exact-scored template fills; valid paraphrases score 0.
- **Diversity is bimodal**: genuinely varied inherited text + heavily templated
  authored rows (tools: 1,228 unique normalized prompts / 3,000 rows; truthful
  authored = 6 templates; planning = 6 canned scripts; long_context filler
  pool = 20 sentences). Systematic nonsense contexts ("meadow seed packet").
- **Tool rows**: arguments always correctly typed and grounded (constructed
  from the same values), but requests are unrealistic. No-tool rows are all
  meta-explanation prompts, never plain questions. Error-recovery next steps
  are often mismatched to the failed tool. Multi-part final turns recite
  filler instead of synthesizing.
- **Inherited mannerisms survive**: truthful closers cycled ("Hope that
  helps" x30, "Anything else?" x30, "let me check" x80/250 promise with no
  executor).
- **Identity targets**: truthful but only 5 canned answers cycled uniformly —
  memorized templates pass the identity test.

Data verdict: (a) benchmark trusted as general-ability measure? **No** — as a
same-prompt relative comparison it carries weak signal. (b) Reuse train split
unchanged for v9 capacity arms? **Yes, conditionally** — one-change-per-stage
requires it, *provided* the loss recipe is held constant (see C1). Held-out
sets must not be reused unchanged for arm decisions. (c) Full train rebuild
first? **No** — minimal held-out + scorer fixes first (below).

## Probe anomaly (2026-12-09, after the review)

The fix-validation probe (`uxie2000/lorallm-v8-benchmark-probe`, checkpoint-1400,
correct prompt): `tool_valid` **0.000** (n=40), `stop_ok` **0.800**.
Tool prompts elicit the error-recovery template sentence plus fake user turns,
even though canonical train rows always teach JSON first for identical prompts.
Training data itself verified correct (2,000/2,000 canonical first turns are
JSON). Root cause unknown — probe2
(`uxie2000/lorallm-v8-probe2-tool-diagnostic`) tests closed/open/no-think
prompt variants with raw generation to isolate it. **The fixed benchmark is
still unproven until probe2 explains this.**

## Next actions (merged, prioritized)

Before launching v9 arms:

1. Loss decision + pinning (C1): masked vs full, CPU label test, version
   pins, validator assertion; masked r16 control arm if masking changes.
2. Benchmark staging integrity (C2): staging script + manifest, in-notebook
   assertions, restage from fixed commit, retire monkey-patch.
3. Minimal held-out decontamination (C4): general rows 4/12/195, planning
   answers x20 distinct, eval answer reuse x16, rewriting template fix;
   audit exits 0. Wire the audit into validate_v8's PASS meaning.
4. Scorer + statistics (I3/I6): boundary-aware numeric matching,
   constraint-based writing checks, paired bootstrap + CIs, pre-registered
   MDE per arm.
5. Ranking fix (I2): gate+area limiting, per-set n reporting, pass flags.
6. Decouple TOOL_SCHEMAS (I5): `scripts/tool_schemas.py` + shim, ZWSP check.

After/alongside: docs sweep (I7); launch arms on unchanged train (soup
within-run only); deployment tooling (I1) then deployment-format gates;
archive v1–v7 surface + dataset manifest (I4/I5).

## Could not verify

Probe status at review time (since resolved: COMPLETE, see anomaly above);
exact TRL/Unsloth version that ran on Kaggle (unpinned install — itself a
gap); Kaggle-side dataset contents beyond downloaded outputs; any
GPU/model-quality claim.
