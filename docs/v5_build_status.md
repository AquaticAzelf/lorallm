# V5 build status — 2026-12-06

**SUBMITTED. Kernel `uxie2000/lorallm-v5-full-training-run` is QUEUED.**

- Dataset: `uxie2000/lorallm-v5` (private, nested layout verified).
- Kernel: https://www.kaggle.com/code/uxie2000/lorallm-v5-full-training-run
- Config: 1,526 steps, 2 epochs, 16-bit LoRA r16/α32/dropout 0.05, LR 5e-5.
- Notebook: `sha256 4305fc2e3fca`, static validation ok, internet enabled.
- Final smoke: `ok: true`, 6/6 checks, loss 1.73 → 0.72.
- Independent reviewer: **GO** after all BLOCKER/SERIOUS findings were fixed.
- No monitor (per your request) — check status manually.

- Kernel (planned): `uxie2000/lorallm-v5-full-training-run` — **QUEUED (v1)**.
- Dataset (planned): `uxie2000/lorallm-v5` — uploaded and verified.
- Config: 1,526 steps, 2 epochs, 16-bit LoRA r16/α32/dropout 0.05, LR 5e-5.
- Notebook: `notebooks/kaggle_full_v5.ipynb`, static validation ok (`sha256 4305fc2e3fca`, `ok: true`, no errors).
- Local smoke: rerunning on final data.
- Review: first pass found blockers; all fixed, verification pass running.

## Review fixes applied

1. Restored v3's `factual_qa` (500), `clarification` (300), `general_replay` (500),
   and expanded near-pairs to 400 — v5 no longer drops the data that made v3 best.
2. `current_time` now has ≥20 distinct JSON serializations; new
   `max_envelope_share_per_tool` gate measures duplication per tool.
3. Three previously-dead diversity gates now run: `correction_bases` (170),
   `rebuttal_answers` (329), `distinct_envelopes` (2,668).
4. Fixed the malformed `{x}-family` rebuttal stem and stale notebook markdown.
5. Static report regenerated green in the correct venv; staged kernel metadata
   confirmed `enable_internet: true`.

## Data

`data/final_v5/train.jsonl` 12,200 · eval 140 · identity probe 120.

| Section | Rows | Change vs v4 |
|---|---:|---|
| general | 3,000 | single-turn + English + no tool JSON (was 4,900 with 39.7% multi-turn, 38% non-ASCII) |
| identity | 1,500 | correction 800 from ≥150 distinct wrong assertions + 100 affirmation hard negatives; no prefix markers |
| tools | 4,000 | 200 URLs / 200 queries / 200 names; ≥50 arg sets per tool; 100 varied `current_time` envelopes; no general replay |
| reasoning | 1,200 | subset of v3 |
| capability | 1,000 | subset of v3 |
| instruction | 800 | subset of v3 |
| truthful | 700 | 0.886 unique assistant share (v3: 0.083) |

## Gates

21/21 validation gates pass, including assistant-diversity floors, ≥1,500
distinct tool envelopes, max envelope share 1.2%, normalized dedup 0.21%,
≥150 correction bases, ≥100 rebuttals, no lore, no refusal, no code fences.
8/8 v5 tests pass; full suite 134 passed (pre-final-data).

## Research that shaped v5

- **Tool format**: Qwen3.5's native tool schema is
  `<tool_call><function=NAME><parameter=K>v</parameter></function></tool_call>`,
  not our JSON envelope. We kept JSON for host compatibility but fixed target
  diversity and restored no-tool/replay rows.
- **Model collapse / duplicate memorization**: repetitive assistant targets shrink
  output diversity; v4 had 160 identical `current_time` envelopes.
- **Negation neglect**: prefixes like "Actually," before a false claim strengthen
  the false association. v5 removed them and added true-statement affirmations.
- **Data volume**: 12–15k rows are enough for persona and a fixed toolset; they
  do not add general knowledge. Quality/diversity, not volume, was the problem.

## Submission order

1. Smoke green on final data.
2. Review agent report; fix any blocker/serious finding.
3. Upload dataset + push kernel (internet enabled in kernel metadata).
4. Benchmark on the same 140 + 120 probe; merge only if gates clear.
