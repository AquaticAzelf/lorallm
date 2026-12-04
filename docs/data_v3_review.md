# V3 dataset review — 2026-12-05

**Status: built, validated (15/15 gates). NOT submitted. Awaiting your review and
approval before training.**

- Plan: `docs/superpowers/plans/2026-12-05-v3-capability-upgrade.md`
- Design: `docs/superpowers/specs/2026-12-04-v3-capability-upgrade-design.md`
- Data: `data/final_v3/train.jsonl` (14,000), `data/final_v3/eval.jsonl` (140),
  `data/final_v3/identity_probe.jsonl` (120 held-out prompts)
- Samples: `docs/data_v3_samples.md`
- Source ledger: `docs/data_sources_v3.md`

## Sections

| Section | Rows | Purpose | Source |
|---|---:|---|---|
| general | 4,900 | replay / everyday usefulness | v2 curated (sub-selected) |
| identity | 1,700 | persona, direct + correction + casual + technical + continuity | v2 banks + 15 new correction Qs, 7 new technical suffixes |
| tools | 2,900 | schema-valid calls, near-pairs, arg variants, clarification, no-tool | v2 catalogue, expanded args |
| reasoning | 1,600 | compact 2–4 step rationales | GSM8K 900 + SmolTalk2 science 700 |
| capability | 1,100 | verified short-answer knowledge | natural_reasoning 400, WebInstruct 250, SmolTalk2 science 250, Tulu3 IF 100, GSM8K 100 |
| instruction | 900 | constraint / format following | Tulu3 persona IF |
| truthful | 900 | honest "let me check", direct answers, check-via-tool | authored templates |

## Licences

| Source | Licence | Note |
|---|---|---|
| natural_reasoning | CC-BY-NC-4.0 | private, non-commercial only; not redistributed |
| WebInstruct-verified | Apache-2.0 | |
| SmolTalk2 | Apache-2.0 | card has no explicit licence field; flagged unverified |
| Tulu3 persona IF | ODC-BY-1.0 | |
| GSM8K | MIT | |
| v2-derived + authored | Apache-2.0 | |

## Validation (all 15 gates pass)

train 14,000 · eval 140 · probe 120 · section counts exact · unique text ·
no system role · single terminator · tool gate (2,096 tool rows) · eval disjoint ·
probe disjoint · licence clean · no refusal phrasing · no code fences · no lore ·
empty think blocks.

## Honest quality notes

- **Capability** includes some dense academic multiple-choice items (physics/QM)
  from SmolTalk2 science and natural_reasoning. They are capped at 512 assistant
  tokens but are not "everyday companion" content. If you prefer lighter
  knowledge, we can raise WebInstruct and cut SmolTalk2 science.
- **Instruction** rows are Tulu3 constraint tasks (e.g. "repeat the prompt with
  keyword X"). Good for format control; not conversational.
- **Truthful** direct phrasings drop the trailing "?" (e.g. "What is the freezing
  point of water") when the template strips it. Cosmetic.
- **General** inherits v2, including a few non-English rows (v2 already trained on
  them).
- Two design ambiguities were resolved in the plan (capability 1,100 vs 1,200
  composition; Tulu3 double-use) — see the plan's "Resolved Design Ambiguities".

## What happens next (needs your go)

1. You review these sections/samples. Tell me any slice to rebalance.
2. Upload the v3 inputs to Kaggle and run the v3 notebook (1,750 steps, 2 epochs).
3. Score v3 vs v2 on the 140 eval + 120 identity probe; reject if identity <0.90,
   tool schema <0.97, general gate drops >2 points, or stop behavior <0.95.

No Kaggle submission happens without your explicit approval.
