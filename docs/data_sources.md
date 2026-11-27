# Data sources and license ledger

Generated 2026-11-28 by `python scripts/fetch_open_data.py` from pinned Hub revisions.
Unique rows written: **11976** (combined: `data/general/raw/all.jsonl`).

Only subsets with an explicit dataset license OR a verified upstream subset license that permits fine-tuning are kept. The `License basis` column records which of the two applies to each kept subset; every kept row also carries its verified license in the `license` field. Rows are filtered against `BANNED_TERMS` so no game lore or copied game dialogue enters the training pool. Cross-corpus duplicate conversations are removed before writing. This is a bounded streaming sample of each corpus, not a full-corpus download; the eval split is never drawn from these rows.

## Kept subsets

| Source ID | Subset ID | License | License basis | Rows | Upstream rows |
| --- | --- | --- | --- | ---: | ---: |
| HuggingFaceTB/smoltalk | `smol-constraints` | Apache-2.0 (permits fine-tuning with attribution) | explicit dataset license (SmolTalk card) | 997 | ~36,000 |
| HuggingFaceTB/smoltalk | `smol-magpie-ultra` | Apache-2.0 (permits fine-tuning with attribution) | explicit dataset license (SmolTalk card) | 1,000 | ~400,000 |
| HuggingFaceTB/smoltalk | `smol-rewrite` | Apache-2.0 (permits fine-tuning with attribution) | explicit dataset license (SmolTalk card) | 1,000 | ~50,000 |
| HuggingFaceTB/smoltalk | `smol-summarize` | Apache-2.0 (permits fine-tuning with attribution) | explicit dataset license (SmolTalk card) | 1,000 | ~100,000 |
| aladinDJ/tulutalk-annotated | `smol-magpie-ultra` | Apache-2.0 (permits fine-tuning with attribution) | verified upstream subset license (no standalone TuluTalk data license) | 3,080 | 243,567 |
| aladinDJ/tulutalk-annotated | `smol-rewrite` | Apache-2.0 (permits fine-tuning with attribution) | verified upstream subset license (no standalone TuluTalk data license) | 373 | 23,063 |
| aladinDJ/tulutalk-annotated | `smol-summarize` | Apache-2.0 (permits fine-tuning with attribution) | verified upstream subset license (no standalone TuluTalk data license) | 526 | 36,474 |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/oasst1_converted` | Apache-2.0 (permits fine-tuning with attribution) | explicit per-subset license (Tulu 3 card) | 4,000 | 7,131 |

## Deduplication

- Method: SHA-256 over whitespace-normalised user/assistant turns (system text ignored); the first shard in sorted order wins, so every written conversation is unique across corpora.
- Raw rows considered: 12,000 over 1 sampling attempt(s).
- Cross-corpus duplicates dropped: 24 (by dropped-from source: {'HuggingFaceTB/smoltalk': 3, 'aladinDJ/tulutalk-annotated': 21}).
- Unique rows written: 11,976 (required minimum: 9,500).

## Excluded subsets (not fetched into `data/general/raw`)

| Source ID | Subset ID | Upstream rows | Reason |
| --- | --- | ---: | --- |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/coconot_converted` | 10,983 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/evol_codealpaca_heval_decontaminated` | 21,542 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/flan_v2_converted` | 1,422 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/no_robots_converted` | 361 | CC-BY-NC-4.0: non-commercial terms, not used for fine-tuning |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/numinamath_tir_math_decontaminated` | 11,974 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/oasst1_converted` | 736 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/personahub_code_v2_34999` | 26,110 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/personahub_math_v5_regen_149960` | 93,030 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/tulu_hard_coded_repeated_10` | 240 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/tulu_v3.9_aya_100k` | 100,000 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k` | 21,315 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k` | 10,860 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/tulu_v3.9_sciriff_10k` | 10,000 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k` | 50,000 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/tulu_v3.9_table_gpt_5k` | 5,000 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/tulu_v3.9_wildchat_100k` | 16,982 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `ai2-adapt-dev/tulu_v3.9_wildjailbreak_decontaminated_50k` | 50,000 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `allenai/tulu-3-sft-personas-math-grade` | 40,771 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `apigen-80k` | 40,697 | no verified data license for this upstream subset |
| aladinDJ/tulutalk-annotated | `explore-instruct-rewriting` | 5,921 | no verified data license for this upstream subset |
| aladinDJ/tulutalk-annotated | `longalign` | 472 | no verified data license for this upstream subset |
| aladinDJ/tulutalk-annotated | `metamathqa-50k` | 26,143 | no verified data license for this upstream subset |
| aladinDJ/tulutalk-annotated | `numina-cot-100k` | 34,008 | no verified data license for this upstream subset |
| aladinDJ/tulutalk-annotated | `openhermes-100k` | 31,918 | no verified data license for this upstream subset |
| aladinDJ/tulutalk-annotated | `other` | 126 | no verified data license for this upstream subset |
| aladinDJ/tulutalk-annotated | `self-oss-instruct` | 33,545 | no verified data license for this upstream subset |
| aladinDJ/tulutalk-annotated | `smol-constraints` | 6,085 | permitted license, but not reached in the bounded streaming window |
| aladinDJ/tulutalk-annotated | `systemchats-30k` | 13,840 | no verified data license for this upstream subset |
| HuggingFaceTB/smoltalk | `apigen-80k` | ~80,000 | no verified data license for this upstream subset |
| HuggingFaceTB/smoltalk | `explore-instruct-rewriting` | ~30,000 | no verified data license for this upstream subset |
| HuggingFaceTB/smoltalk | `longalign` | ~10,000 | no verified data license for this upstream subset |
| HuggingFaceTB/smoltalk | `metamathqa-50k` | ~50,000 | no verified data license for this upstream subset |
| HuggingFaceTB/smoltalk | `numina-cot-100k` | ~100,000 | no verified data license for this upstream subset |
| HuggingFaceTB/smoltalk | `openhermes-100k` | ~100,000 | no verified data license for this upstream subset |
| HuggingFaceTB/smoltalk | `self-oss-instruct` | ~50,000 | no verified data license for this upstream subset |
| HuggingFaceTB/smoltalk | `systemchats-30k` | ~30,000 | no verified data license for this upstream subset |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/coconot_converted` | 10,983 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/evol_codealpaca_heval_decontaminated` | 107,276 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/flan_v2_converted` | 89,982 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/no_robots_converted` | 9,500 | CC-BY-NC-4.0: non-commercial terms, not used for fine-tuning |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/numinamath_tir_math_decontaminated` | 64,312 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/personahub_code_v2_34999` | 34,999 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980` | 29,980 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/personahub_math_v5_regen_149960` | 149,960 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/tulu_hard_coded_repeated_10` | 240 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/tulu_v3.9_aya_100k` | 100,000 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k` | 50,000 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k` | 20,000 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/tulu_v3.9_sciriff_10k` | 10,000 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k` | 50,000 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/tulu_v3.9_table_gpt_5k` | 5,000 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/tulu_v3.9_wildchat_100k` | 100,000 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `ai2-adapt-dev/tulu_v3.9_wildjailbreak_decontaminated_50k` | 50,000 | permitted license, but not reached in the bounded streaming window |
| allenai/tulu-3-sft-mixture | `allenai/tulu-3-sft-personas-math-grade` | 49,980 | permitted license, but not reached in the bounded streaming window |

## Provenance and interpretation notes

- `aladinDJ/tulutalk-annotated` @ `98540a7af34f` - the dataset card does not declare a standalone data license. TuluTalk rows are deliberately kept because the plan allowlists them. Their fine-tuning permission is recorded as the **verified upstream subset license** (Tulu 3 card or SmolTalk card), listed per kept subset above and on every row's `license` field; this is an explicit policy basis, not a claim that TuluTalk itself publishes a dataset license. Rows without a verified upstream license are excluded.
- `HuggingFaceTB/smoltalk` @ `5feaf2fd3ffc` - the card states Apache-2.0 for the four new subsets (Smol-Magpie-Ultra, Smol-constraints, Smol-rewrite, Smol-summarize). Imported third-party configs are excluded because their licenses are only available at the original datasets.
- `allenai/tulu-3-sft-mixture` @ `b14afda60f1b` - mixture is ODC-BY-1.0; per-subset licenses are taken from its card. FLAN v2 is Apache-2.0 per google-research/FLAN. `no_robots` (CC-BY-NC-4.0) is excluded.
- Upstream row counts were read from the Hugging Face datasets-server `/statistics` endpoint for TuluTalk and Tulu 3 (exact for the pinned revision) and from the SmolTalk card (marked `~`). The TuluTalk card's older 808,322 figure disagrees with the current 740,962; the datasets-server count is used here.
- Reproduction requires `datasets` (installed here as 5.2.0 in `.superpowers/venv`). Rows were read with streaming `load_dataset`, so no full corpus was downloaded to disk.
- The 100-case held-out eval set is authored separately and is never trained on or sampled from these corpora.
