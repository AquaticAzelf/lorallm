# V5 data review — 2026-12-06

Status: built, validated, pending adversarial review and submission.
Samples: `docs/data_v5_samples.md`. Full status: `docs/v5_build_status.md`.

## What was wrong in v4 (measured)

| Chunk | Rows | Unique assistant strings | Dup rate |
|---|---:|---:|---:|
| v4 identity | 1,800 | 231 | 87.2% |
| v4 tools | 3,500 | 1,088 | 68.9% |
| v3 truthful | 900 | 75 | 91.7% |
| v4 full train | 14,700 | 9,714 | 33.9% |

- `current_time` was the identical envelope in 160 rows.
- Correction was 50 base assertions × 3 prefixes with 40 rebuttals.
- General was 39.7% multi-turn and 38% non-ASCII.

## What v5 changed

- General: single-turn, English-dominant, no tool JSON (3,000 rows).
- Identity: ≥150 distinct wrong assertions, ≥100 distinct rebuttals, 100
  affirmation hard negatives, **no** "Actually/No/Wait" prefix markers,
  slice-appropriate tails for factual answers.
- Tools: 200 URLs / 200 queries / 200 note names, ≥50 argument sets per tool,
  exact envelope capped at 1.2% of tool rows, 100 varied `current_time`
  envelopes, 200 near-pairs, 100 no-tool rows.
- Truthful: 700 rows with 0.886 unique-assistant share.

## Honest limitations

- We deliberately kept the JSON envelope rather than Qwen3.5's native
  `<tool_call>` format, because the host parser expects JSON. This leaves a
  train/inference format mismatch that may cap tool performance.
- Correction rows are still templated (though semantically varied), and the
  "affirmation" slice is small (100 rows).
- 12.2k rows teach persona/tool format; they do not add general knowledge.
- Q4 quantization has not been benchmarked yet.

## Gates

21/21 data gates, 8/8 v5 tests, full suite 134 passed, notebook static
validation ok. Submission only after the independent review agent signs off.
