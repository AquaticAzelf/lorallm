"""Fetch license-vetted general SFT rows from the three allowlisted corpora.

The fetch is streaming and bounded: we never materialise a full 0.7--1M row
corpus on disk.  Only subsets with a documented license that permits
fine-tuning are written.  Every emitted row carries the provenance fields
required by the downstream curation stage, and ``docs/data_sources.md`` is
regenerated from the rows actually written.

Run from the workspace root::

    python scripts/fetch_open_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow ``python scripts/fetch_open_data.py``
    sys.path.insert(0, str(ROOT))

from datasets import load_dataset  # noqa: E402

from scripts.config import BANNED_TERMS, PATHS, SOURCE_ALLOWLIST  # noqa: E402

TULUTALK, SMOLTALK, TULU3 = SOURCE_ALLOWLIST

# Immutable Hub revisions the ledger and the data were produced from.
REVISIONS = {
    TULUTALK: "98540a7af34f178717eece3eee2e4ff3786c06cd",
    SMOLTALK: "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
    TULU3: "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
}

# Per-subset licenses documented in the allenai/tulu-3-sft-mixture card.
# FLAN v2 is Apache-2.0 per google-research/FLAN LICENSE.  No Robots is
# CC-BY-NC-4.0 and is deliberately absent: non-commercial terms do not permit
# this fine-tune.
TULU3_LICENSE = {
    "ai2-adapt-dev/coconot_converted": "ODC-BY-1.0",
    "ai2-adapt-dev/flan_v2_converted": "Apache-2.0",
    "ai2-adapt-dev/oasst1_converted": "Apache-2.0",
    "ai2-adapt-dev/personahub_math_v5_regen_149960": "ODC-BY-1.0",
    "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k": "ODC-BY-1.0",
    "ai2-adapt-dev/personahub_code_v2_34999": "ODC-BY-1.0",
    "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k": "ODC-BY-1.0",
    "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980": "ODC-BY-1.0",
    "ai2-adapt-dev/numinamath_tir_math_decontaminated": "Apache-2.0",
    "ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k": "Apache-2.0",
    "ai2-adapt-dev/tulu_v3.9_wildjailbreak_decontaminated_50k": "ODC-BY-1.0",
    "ai2-adapt-dev/tulu_hard_coded_repeated_10": "CC-BY-4.0",
    "ai2-adapt-dev/tulu_v3.9_aya_100k": "Apache-2.0",
    "ai2-adapt-dev/tulu_v3.9_wildchat_100k": "ODC-BY-1.0",
    "ai2-adapt-dev/tulu_v3.9_table_gpt_5k": "MIT",
    "ai2-adapt-dev/tulu_v3.9_sciriff_10k": "ODC-BY-1.0",
    "ai2-adapt-dev/evol_codealpaca_heval_decontaminated": "Apache-2.0",
    # Source aliases used by the TuluTalk annotation layer.
    "allenai/coconot": "ODC-BY-1.0",
    "OpenAssistant/oasst1": "Apache-2.0",
    "AI-MO/NuminaMath-TIR": "Apache-2.0",
    "allenai/wildguardmix": "Apache-2.0",
    "allenai/wildjailbreak": "ODC-BY-1.0",
    "allenai/tulu-3-hard-coded": "CC-BY-4.0",
    "CohereForAI/aya_dataset": "Apache-2.0",
    "allenai/WildChat-1M": "ODC-BY-1.0",
    "LipengCS/Table-GPT": "MIT",
    "allenai/SciRIFF": "ODC-BY-1.0",
    "theblackcat102/evol-codealpaca-v1": "Apache-2.0",
    "allenai/tulu-3-personas-math": "ODC-BY-1.0",
    "allenai/tulu-3-sft-personas-math-grade": "ODC-BY-1.0",
    "allenai/tulu-3-sft-personas-code": "ODC-BY-1.0",
    "allenai/tulu-3-personas-algebra": "ODC-BY-1.0",
    "allenai/tulu-3-sft-personas-instruction-following": "ODC-BY-1.0",
}

NON_COMMERCIAL = {
    "ai2-adapt-dev/no_robots_converted",
    "HuggingFaceH4/no_robots",
}

# The four *new* SmolTalk subsets are explicitly Apache-2.0 in its card.
# The other configs import third-party datasets whose licenses the card does
# not state, so they are not used until separately vetted.
SMOLTALK_APACHE = (
    "smol-magpie-ultra",
    "smol-constraints",
    "smol-rewrite",
    "smol-summarize",
)

PERMITTED_LICENSES = {"Apache-2.0", "MIT", "ODC-BY-1.0", "CC-BY-4.0"}
PERMITTED_SUFFIX = "(permits fine-tuning with attribution)"

CATEGORY_BY_TULU_SOURCE = {
    "ai2-adapt-dev/personahub_math_v5_regen_149960": "Math",
    "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k": "Math",
    "ai2-adapt-dev/personahub_code_v2_34999": "Coding & Debugging",
    "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k": "Math",
    "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980": "Instruction following",
    "ai2-adapt-dev/evol_codealpaca_heval_decontaminated": "Instruction following",
    "ai2-adapt-dev/tulu_v3.9_table_gpt_5k": "Data analysis",
    "ai2-adapt-dev/tulu_v3.9_aya_100k": "Multilingual",
    "ai2-adapt-dev/oasst1_converted": "General conversation",
}

# Row counts of the pinned revisions, read from the HF datasets-server
# /statistics and /api endpoints on 2026-11-28 (TuluTalk / Tulu 3) and from
# the SmolTalk dataset card (marked ~).
UPSTREAM_ROWS = {
    TULUTALK: {
        "smol-magpie-ultra": "243,567",
        "smol-summarize": "36,474",
        "smol-rewrite": "23,063",
        "smol-constraints": "6,085",
        "ai2-adapt-dev/personahub_math_v5_regen_149960": "93,030",
        "allenai/tulu-3-sft-personas-math-grade": "40,771",
        "ai2-adapt-dev/personahub_code_v2_34999": "26,110",
        "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k": "10,860",
        "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k": "21,315",
        "ai2-adapt-dev/evol_codealpaca_heval_decontaminated": "21,542",
        "ai2-adapt-dev/numinamath_tir_math_decontaminated": "11,974",
        "ai2-adapt-dev/tulu_v3.9_wildchat_100k": "16,982",
        "ai2-adapt-dev/oasst1_converted": "736",
        "ai2-adapt-dev/flan_v2_converted": "1,422",
        "ai2-adapt-dev/tulu_hard_coded_repeated_10": "240",
        "ai2-adapt-dev/coconot_converted": "10,983",
        "ai2-adapt-dev/tulu_v3.9_sciriff_10k": "10,000",
        "ai2-adapt-dev/tulu_v3.9_table_gpt_5k": "5,000",
        "ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k": "50,000",
        "ai2-adapt-dev/tulu_v3.9_wildjailbreak_decontaminated_50k": "50,000",
        "ai2-adapt-dev/tulu_v3.9_aya_100k": "100,000",
        "ai2-adapt-dev/no_robots_converted": "361",
        "other": "126",
        "apigen-80k": "40,697",
        "self-oss-instruct": "33,545",
        "openhermes-100k": "31,918",
        "numina-cot-100k": "34,008",
        "metamathqa-50k": "26,143",
        "explore-instruct-rewriting": "5,921",
        "systemchats-30k": "13,840",
        "longalign": "472",
    },
    SMOLTALK: {
        "smol-magpie-ultra": "~400,000",
        "smol-constraints": "~36,000",
        "smol-rewrite": "~50,000",
        "smol-summarize": "~100,000",
        "apigen-80k": "~80,000",
        "self-oss-instruct": "~50,000",
        "openhermes-100k": "~100,000",
        "numina-cot-100k": "~100,000",
        "metamathqa-50k": "~50,000",
        "explore-instruct-rewriting": "~30,000",
        "systemchats-30k": "~30,000",
        "longalign": "~10,000",
    },
    TULU3: {
        "ai2-adapt-dev/personahub_math_v5_regen_149960": "149,960",
        "ai2-adapt-dev/tulu_v3.9_wildchat_100k": "100,000",
        "ai2-adapt-dev/tulu_v3.9_aya_100k": "100,000",
        "ai2-adapt-dev/flan_v2_converted": "89,982",
        "ai2-adapt-dev/evol_codealpaca_heval_decontaminated": "107,276",
        "ai2-adapt-dev/numinamath_tir_math_decontaminated": "64,312",
        "ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k": "50,000",
        "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k": "50,000",
        "ai2-adapt-dev/tulu_v3.9_wildjailbreak_decontaminated_50k": "50,000",
        "allenai/tulu-3-sft-personas-math-grade": "49,980",
        "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980": "29,980",
        "ai2-adapt-dev/personahub_code_v2_34999": "34,999",
        "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k": "20,000",
        "ai2-adapt-dev/coconot_converted": "10,983",
        "ai2-adapt-dev/tulu_v3.9_sciriff_10k": "10,000",
        "ai2-adapt-dev/oasst1_converted": "7,131",
        "ai2-adapt-dev/tulu_v3.9_table_gpt_5k": "5,000",
        "ai2-adapt-dev/no_robots_converted": "9,500",
        "ai2-adapt-dev/tulu_hard_coded_repeated_10": "240",
    },
}


def license_for(source_id: str, subset_id: str) -> tuple[str | None, str]:
    """Return ``(license, exclusion_reason)`` for one upstream subset."""
    if subset_id in NON_COMMERCIAL:
        return None, "CC-BY-NC-4.0: non-commercial terms, not used for fine-tuning"
    if source_id == TULU3:
        license_name = TULU3_LICENSE.get(subset_id)
        if license_name:
            return license_name, ""
        return None, "license not documented in the Tulu 3 dataset card"
    if source_id in (TULUTALK, SMOLTALK):
        if subset_id in SMOLTALK_APACHE:
            return "Apache-2.0", ""
        license_name = TULU3_LICENSE.get(subset_id)
        if license_name:
            return license_name, ""
        return None, "no verified data license for this upstream subset"
    raise ValueError(f"unexpected source id: {source_id!r}")


def license_basis(source_id: str, subset_id: str) -> str:
    """State where a kept subset's fine-tuning permission was verified."""
    if source_id == TULUTALK:
        return "verified upstream subset license (no standalone TuluTalk data license)"
    if source_id == SMOLTALK:
        return "explicit dataset license (SmolTalk card)"
    return "explicit per-subset license (Tulu 3 card)"


def _clean_messages(row: dict) -> list[dict]:
    cleaned = []
    for message in row.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role, content = message.get("role"), message.get("content")
        if role in ("system", "user", "assistant") and isinstance(content, str):
            if content.strip():
                cleaned.append({"role": role, "content": content.strip()})
    return cleaned


def _banned(messages: list[dict]) -> bool:
    text = " ".join(message["content"] for message in messages).lower()
    return any(term.lower() in text for term in BANNED_TERMS)


def _number(value) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def make_record(row: dict, source_id: str, subset_id: str, license_name: str) -> dict | None:
    """Normalise one upstream row, or return None when it fails our filters."""
    if source_id == TULUTALK:
        # Fail closed: a missing or empty safety label is NOT assumed safe.
        guard = str(row.get("llama_guard_2") or "").strip().lower()
        if guard != "safe":
            return None
    messages = _clean_messages(row)
    if not messages or _banned(messages):
        return None
    if source_id == TULUTALK:
        category = str(row.get("task_category") or "general")
        quality = str(row.get("input_quality") or "unknown")
        reward_value = row.get("st_instruct_reward")
        if reward_value is None:
            reward_value = row.get("mt_instruct_reward")
        reward = _number(reward_value)
    elif source_id == SMOLTALK:
        category = str(row.get("category") or "general")
        quality = str(row.get("quality") or "unknown")
        reward = _number(row.get("reward_model_score"))
    else:
        category = CATEGORY_BY_TULU_SOURCE.get(subset_id, "general")
        quality = "unknown"
        reward = 0.0
    return {
        "source_id": source_id,
        "subset_id": subset_id,
        "messages": messages,
        "task_category": category,
        "turn_count": max(1, sum(1 for m in messages if m["role"] == "user")),
        "input_quality": quality,
        "reward": reward,
        "license": license_name,
    }


def _slug(source_id: str, subset_id: str) -> str:
    prefix = {TULUTALK: "tulutalk", SMOLTALK: "smoltalk", TULU3: "tulu3"}[source_id]
    raw = f"{prefix}__{subset_id}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw) + ".jsonl"


def fetch_corpus(
    source_id: str,
    configs: tuple[str | None, ...],
    row_target: int,
    subset_cap: int,
    scan_cap: int,
    config_is_subset: bool = False,
) -> dict[str, list[dict]]:
    """Stream one corpus and return records grouped by shard filename.

    ``config_is_subset`` marks corpora (SmolTalk) where each config is itself a
    single subset, so we can move on to the next config once its cap is hit.
    """
    shards: dict[str, list[dict]] = defaultdict(list)
    scanned = 0
    kept = 0
    per_config_target = max(1, row_target // len(configs)) if config_is_subset else row_target
    for config in configs:
        config_kept = 0
        rows = load_dataset(
            source_id,
            config,
            split="train",
            streaming=True,
            revision=REVISIONS[source_id],
        )
        for row in rows:
            scanned += 1
            if scanned > scan_cap or kept >= row_target:
                break
            if config_is_subset and config_kept >= min(subset_cap, per_config_target):
                break
            # For config-as-subset corpora the config is authoritative: a
            # third-party `source` value must not re-slot or re-license a row.
            raw_subset = (
                str(config or "default")
                if config_is_subset
                else str(row.get("source") or config or "default")
            )
            license_name, _ = license_for(source_id, raw_subset)
            if license_name is None or license_name not in PERMITTED_LICENSES:
                continue
            if len(shards[_slug(source_id, raw_subset)]) >= subset_cap:
                continue
            record = make_record(row, source_id, raw_subset, license_name)
            if record is None:
                continue
            shards[_slug(source_id, raw_subset)].append(record)
            kept += 1
            config_kept += 1
    if not kept:
        raise RuntimeError(
            f"no fine-tuning-permitted rows streamed from {source_id}; "
            "check network access or the license maps"
        )
    print(f"{source_id}: scanned {scanned} rows, kept {kept}")
    return shards


CORPORA = (
    (TULUTALK, (None,)),
    (SMOLTALK, SMOLTALK_APACHE),
    (TULU3, (None,)),
)


def dedup_key(record: dict) -> str:
    """Hash the user/assistant turns; annotation/system prefixes cannot hide a duplicate."""
    parts = [
        message["role"] + ":" + " ".join(message["content"].split())
        for message in record["messages"]
        if message["role"] in ("user", "assistant")
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def deduplicate(shards: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], dict]:
    """Drop cross-corpus duplicates, keeping the first shard in sorted order."""
    seen: dict[str, str] = {}
    unique: dict[str, list[dict]] = defaultdict(list)
    dropped_by_source: Counter = Counter()
    for filename in sorted(shards):
        for record in shards[filename]:
            key = dedup_key(record)
            if key in seen:
                dropped_by_source[record["source_id"]] += 1
                continue
            seen[key] = filename
            unique[filename].append(record)
    return unique, {
        "dropped": sum(dropped_by_source.values()),
        "by_source": dict(dropped_by_source),
    }


def fetch_all(
    target_rows: int,
    subset_cap: int,
    scan_cap: int,
    min_unique: int,
    max_attempts: int = 6,
) -> tuple[dict[str, list[dict]], dict]:
    """Stream every corpus, dedup across them, widen sampling if short."""
    attempt = 0
    total_unique = 0
    while attempt < max_attempts:
        shards: dict[str, list[dict]] = {}
        for source_id, configs in CORPORA:
            for name, records in fetch_corpus(
                source_id,
                configs,
                target_rows,
                subset_cap,
                scan_cap,
                config_is_subset=(source_id == SMOLTALK),
            ).items():
                shards.setdefault(name, []).extend(records)
        raw_rows = sum(len(records) for records in shards.values())
        unique, dedup_stats = deduplicate(shards)
        total_unique = sum(len(records) for records in unique.values())
        print(
            f"attempt {attempt + 1}: {raw_rows} raw rows, "
            f"{dedup_stats['dropped']} cross-corpus duplicates dropped, "
            f"{total_unique} unique rows"
        )
        if total_unique >= min_unique:
            return unique, {
                "attempts": attempt + 1,
                "raw_rows": raw_rows,
                "duplicates_dropped": dedup_stats["dropped"],
                "duplicates_by_source": dedup_stats["by_source"],
                "target_rows": target_rows,
                "subset_cap": subset_cap,
                "scan_cap": scan_cap,
                "min_unique": min_unique,
            }
        attempt += 1
        target_rows = int(target_rows * 1.8)
        subset_cap = int(subset_cap * 1.8)
        scan_cap = int(scan_cap * 1.5)
    raise RuntimeError(
        f"only {total_unique} unique rows after {max_attempts} attempts; "
        f"need at least {min_unique}"
    )


def write_shards(shards: dict[str, list[dict]]) -> int:
    raw_dir = ROOT / PATHS["general_raw"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    for stale in raw_dir.glob("*.jsonl"):
        stale.unlink()

    all_lines = []
    for filename in sorted(shards):
        lines = [
            __import__("json").dumps(record, ensure_ascii=False, sort_keys=True)
            for record in shards[filename]
        ]
        (raw_dir / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")
        all_lines.extend(lines)

    (ROOT / PATHS["raw_all"]).write_text("\n".join(all_lines) + "\n", encoding="utf-8")
    return len(all_lines)


def write_ledger(
    shards: dict[str, list[dict]], total_rows: int, stats: dict | None = None
) -> Path:
    kept: dict[tuple[str, str], tuple[str, int]] = {}
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for records in shards.values():
        for record in records:
            key = (record["source_id"], record["subset_id"])
            counts[key] += 1
            kept[key] = (record["license"], counts[key])

    stats = stats or {}
    attempts = stats.get("attempts", 1)
    raw_rows = stats.get("raw_rows", total_rows)
    duplicates = stats.get("duplicates_dropped", 0)
    duplicate_sources = stats.get("duplicates_by_source", {})
    minimum = stats.get("min_unique", 9500)

    today = date.today().isoformat()
    lines = [
        "# Data sources and license ledger",
        "",
        f"Generated {today} by `python scripts/fetch_open_data.py` from pinned Hub revisions.",
        f"Unique rows written: **{total_rows}** (combined: `{PATHS['raw_all']}`).",
        "",
        "Only subsets with an explicit dataset license OR a verified upstream subset "
        "license that permits fine-tuning are kept. The `License basis` column records "
        "which of the two applies to each kept subset; every kept row also carries its "
        "verified license in the `license` field. Rows are filtered against "
        "`BANNED_TERMS` so no game lore or copied game dialogue enters the training "
        "pool. Cross-corpus duplicate conversations are removed before writing. This "
        "is a bounded streaming sample of each corpus, not a full-corpus download; "
        "the eval split is never drawn from these rows.",
        "",
        "## Kept subsets",
        "",
        "| Source ID | Subset ID | License | License basis | Rows | Upstream rows |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for (source_id, subset_id), (license_name, count) in sorted(kept.items()):
        upstream = UPSTREAM_ROWS.get(source_id, {}).get(subset_id, "not listed")
        lines.append(
            f"| {source_id} | `{subset_id}` | {license_name} {PERMITTED_SUFFIX} "
            f"| {license_basis(source_id, subset_id)} | {count:,} | {upstream} |"
        )
    lines += [
        "",
        "## Deduplication",
        "",
        "- Method: SHA-256 over whitespace-normalised user/assistant turns (system text "
        "ignored); the first shard in sorted order wins, so every written conversation "
        "is unique across corpora.",
        f"- Raw rows considered: {raw_rows:,} over {attempts} sampling attempt(s).",
        f"- Cross-corpus duplicates dropped: {duplicates:,} "
        f"(by dropped-from source: {duplicate_sources or 'none'}).",
        f"- Unique rows written: {total_rows:,} (required minimum: {minimum:,}).",
        "",
        "## Excluded subsets (not fetched into `data/general/raw`)",
        "",
        "| Source ID | Subset ID | Upstream rows | Reason |",
        "| --- | --- | ---: | --- |",
    ]
    for source_id in SOURCE_ALLOWLIST:
        for subset_id in sorted(UPSTREAM_ROWS.get(source_id, {})):
            if (source_id, subset_id) in kept:
                continue
            license_name, reason = license_for(source_id, subset_id)
            if not reason:
                reason = "permitted license, but not reached in the bounded streaming window"
            lines.append(
                f"| {source_id} | `{subset_id}` | "
                f"{UPSTREAM_ROWS[source_id][subset_id]} | {reason} |"
            )
    lines += [
        "",
        "## Provenance and interpretation notes",
        "",
        f"- `aladinDJ/tulutalk-annotated` @ `{REVISIONS[TULUTALK][:12]}` - the dataset card "
        "does not declare a standalone data license. TuluTalk rows are deliberately kept "
        "because the plan allowlists them. Their fine-tuning permission is recorded as "
        "the **verified upstream subset license** (Tulu 3 card or SmolTalk card), listed "
        "per kept subset above and on every row's `license` field; this is an explicit "
        "policy basis, not a claim that TuluTalk itself publishes a dataset license. "
        "Rows without a verified upstream license are excluded.",
        f"- `HuggingFaceTB/smoltalk` @ `{REVISIONS[SMOLTALK][:12]}` - the card states Apache-2.0 "
        "for the four new subsets (Smol-Magpie-Ultra, Smol-constraints, Smol-rewrite, "
        "Smol-summarize). Imported third-party configs are excluded because their "
        "licenses are only available at the original datasets.",
        f"- `allenai/tulu-3-sft-mixture` @ `{REVISIONS[TULU3][:12]}` - mixture is ODC-BY-1.0; "
        "per-subset licenses are taken from its card. FLAN v2 is Apache-2.0 per "
        "google-research/FLAN. `no_robots` (CC-BY-NC-4.0) is excluded.",
        "- Upstream row counts were read from the Hugging Face datasets-server "
        "`/statistics` endpoint for TuluTalk and Tulu 3 (exact for the pinned "
        "revision) and from the SmolTalk card (marked `~`). The TuluTalk card's "
        "older 808,322 figure disagrees with the current 740,962; the datasets-server "
        "count is used here.",
        "- Reproduction requires `datasets` (installed here as 5.2.0 in "
        "`.superpowers/venv`). Rows were read with streaming `load_dataset`, "
        "so no full corpus was downloaded to disk.",
        "- The 100-case held-out eval set is authored separately and is never "
        "trained on or sampled from these corpora.",
        "",
    ]
    destination = ROOT / "docs" / "data_sources.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-rows", type=int, default=4000,
                        help="upper bound on rows kept per corpus, before dedup (default: 4000)")
    parser.add_argument("--subset-cap", type=int, default=4000,
                        help="maximum rows kept from one subset, before dedup (default: 4000)")
    parser.add_argument("--scan-cap", type=int, default=30000,
                        help="maximum upstream rows scanned per corpus per attempt (default: 30000)")
    parser.add_argument("--min-unique", type=int, default=9500,
                        help="required unique rows after cross-corpus dedup (default: 9500)")
    args = parser.parse_args()

    shards, stats = fetch_all(
        args.target_rows, args.subset_cap, args.scan_cap, args.min_unique
    )
    total_rows = write_shards(shards)
    ledger = write_ledger(shards, total_rows, stats)
    print(f"wrote {total_rows} unique rows across {len(shards)} shards; ledger: {ledger}")


if __name__ == "__main__":
    main()
