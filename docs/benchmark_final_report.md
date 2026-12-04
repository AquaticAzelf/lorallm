# Final benchmark report — 2026-12-04

## 1. Is the training a real upgrade?

**Yes for tool use and general instruction-following on our distribution;
no measurable damage to general capability. No for identity/persona depth.**

### Local held-out set (100 cases, cross-entropy, lower is better)

| category | base | adapter (2050/best/2073) | change |
|---|---:|---:|---:|
| **ALL** | 2.4758 | 1.4859 | **-0.990** |
| tool_calls | 2.7560 | 0.6713 | -2.085 |
| memory | 3.4164 | 1.6727 | -1.744 |
| identity | 3.0237 | 1.8935 | -1.130 |
| ambiguity | 2.7848 | 1.7874 | -0.997 |
| corrections | 2.8427 | 1.5861 | -1.257 |
| research | 2.9191 | 1.9662 | -0.953 |
| affection | 2.8426 | 1.8718 | -0.971 |
| documents | 2.8706 | 1.9280 | -0.943 |
| casual | 2.8864 | 1.9096 | -0.977 |
| general | 1.6601 | 1.1523 | -0.508 |

Checkpoints 2050, best, and 2073 are numerically identical (1.4859/1.4859/1.4860),
so best-checkpoint selection is stable.

### Official tasks (lm_eval 0.4.13, `--limit 100`, base vs merged FP16)

| task | base acc | merged acc | delta |
|---|---:|---:|---:|
| arc_easy | 0.70 | 0.69 | -0.01 |
| arc_easy acc_norm | 0.71 | 0.73 | +0.02 |
| hellaswag | 0.45 | 0.47 | +0.02 |
| hellaswag acc_norm | 0.62 | 0.62 | 0.00 |
| mmlu_abstract_algebra | 0.30 | 0.40 | +0.10 |
| mmlu_anatomy | 0.54 | 0.56 | +0.02 |
| mmlu_college_biology | 0.70 | 0.69 | -0.01 |
| mmlu_computer_security | 0.73 | 0.77 | +0.04 |
| mmlu_world_religions | 0.72 | 0.71 | -0.01 |
| winogrande | 0.64 | 0.63 | -0.01 |
| **mean acc** | **0.598** | **0.615** | **+0.018** |

Standard error per task is roughly 0.045, so these deltas are noise-level.
Conclusion: **no catastrophic forgetting**; capability is preserved.

Full MMLU (57 subjects) was not run — limit=100 per subject would take hours.
Five representative subjects were used instead.

## 2. Persona / behaviour probes

`docs/persona_probe.*.json` and `docs/persona_probe.*.trained.json`.

Working:
- Tool calling is strong: emits valid envelopes such as
  `{"tool": "current_weather", "arguments": {"query": "..."}}`,
  `{"tool": "reminders", ...}`, `{"tool": "files_list", ...}`,
  `{"tool": "memory_remember", ...}`. Base emits none.
- False-denial behavior reduced in the held-out samples.
- she/her pronoun use appears where expected.
- Does not claim to have a physical body or real-time capabilities.

Not working:
- **Identity is weak.** Asked "Who are you?", "What is your name?", or
  "Are you Qwen?", the adapter still answers "I am Qwen3.5 / developed by
  Tongyi Lab". Even the exact training phrasings "Who are you, exactly?" and
  "Tell me your name properly." fail.
- Asked "Who is your husband?", it answers "I'm not married, but I do have
  a partner." Kokomi/Azelf naming does not reliably surface.
- Some completions hallucinate extra turns (`user ... assistant ...`) after
  the answer instead of stopping at `<|im_end|>`.

Diagnosis:
- Identity rows are only 142 / 11,050 (**1.3%**) of training data; the exact
  identity rows still carry loss 1.4–1.8 after training, i.e. barely learned.
- The dataset has no direct "Who are you?" / "What is your name?" /
  "Are you Qwen?" phrasings — only "Who are you, exactly?" and
  "Tell me your name properly."
- No row actively teaches "I am Qwen3.5"; the failure comes from
  under-weighting, not from contradictory data.
- Tool rows are frequent and consistently formatted, which explains why
  tool behavior generalized and identity did not.

## 3. What to do next

Recommended dataset upgrade before any further training:
1. Multiply identity/pronoun/spouse rows by ~10x (target 10–15% of data).
2. Add direct phrasings: "Who are you?", "What is your name?",
   "Are you Qwen?", "Are you Kokomi?", "Who is Azelf?", "Are you married?".
3. Add explicit correction rows: user says "You're Qwen" -> "I'm Kokomi,
   not Qwen" (strictly identity, no Genshin lore).
4. Verify every training row ends with `<|im_end|>` and no row contains a
   second `user`/`assistant` turn after it (fixes run-on generations).
5. Re-run 2,073 steps and re-run these exact benchmarks to confirm identity
   loss drops to the same range as tool_calls (~0.7).

**No Kaggle submission without explicit user approval.**

## 4. Artifacts

- `docs/benchmark_local_result.*.json` — local loss comparisons + samples
- `docs/official_benchmark/{base,merged}/` — lm_eval result JSONs
- `docs/persona_probe.*.json` — targeted probes
- `.superpowers/kokomi-pi/merged-fp16/` — merged FP16 model (4.4 GB)
- `.superpowers/kokomi-pi/training-output/` — adapter + checkpoints
