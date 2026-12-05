# V4 dataset review — 2026-12-06

**Status: built, validated (15/15), notebook gates green. NOT submitted.**

Built from the benchmark verdict (`docs/benchmark_v2_v3_report.md`): v3 was the
better base but failed on correction (0.417), tool envelopes (0.611), and fake-turn
loops (stop_ok 0.893). v4 changes only the two weak sections; everything else is
carried over verbatim from v3, so attribution stays clean.

- Config: `configs/dataset_v4.json` (14,700 train / 140 eval / 120 identity probe)
- Samples: `docs/data_v4_samples.md`
- Validation: 15/15 gates; tool gate covers 3,496 tool rows

## Sections

| Section | Rows | Change from v3 | Purpose |
|---|---:|---|---|
| general | 4,900 | unchanged | replay / everyday usefulness |
| identity | 1,800 | 1,300 → 1,800, correction 420 → **1,200** | correction-heavy persona rebuttal |
| tools | 3,500 | 2,900 → 3,500, **no general replay** | canonical calls on all 10 real tools |
| reasoning | 1,600 | unchanged | compact short-CoT |
| capability | 1,100 | unchanged | verified short-answer knowledge |
| instruction | 900 | unchanged | constraint / format following |
| truthful | 900 | unchanged | honest check / direct / check-via-tool |

## What was actually fixed

1. **Correction ×3**: wrong-assertion bank (Qwen / model / marriage / autonomy /
   game / pronoun) expanded with prefix variations, each paired with a clean
   rebuttal. Target: correction gate ≥0.85 (was 0.417).
2. **Tools**: canonical 2,500 (250 per real tool), near-pairs 500, clarification
   300, no-tool 200. General replay removed — that was diluting tool learning.
   Target: ≥0.97 valid envelopes (was 0.611) and no hallucinated tool names.
3. **Stop**: new correction and tool slices are single-turn and end at
   `<|im_end|>`. Target: stop_ok ≥0.98 (was 0.893).

## Gates (all 15 pass)

train 14,700 · eval 140 · probe 120 · section counts exact · unique text ·
no system role · single terminator · tool gate (3,496 rows) · no general replay
in tools · eval disjoint · probe disjoint · licence clean · no refusal · no code
fences · no lore · empty think blocks.

## Honest notes

- Correction rows are deliberately near-duplicate variants of the same
  wrong-assertion bank. That is intentional for robustness, but it is not
  new semantic content.
- General still inherits v2's few non-English rows and multi-turn conversations,
  which are the most likely source of the remaining fake-turn loops. If v4 still
  loops, the next variable to change is the general replay mix, not the persona.
- `facebook/natural_reasoning` remains CC-BY-NC-4.0 (private/non-commercial only).

## Next

Local smoke must pass first. Then, with explicit approval: upload
`uxie2000/lorallm-v4`, run the v4 notebook (1,838 steps, 2 epochs), score on the
same 140 + 120 probe, and merge only if the gates clear.
