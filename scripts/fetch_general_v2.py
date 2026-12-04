"""Fetch and normalise v2 general SFT rows with a licence ledger.

The script keeps the existing licence-vetted pool as a seed and adds newer
decontaminated, non-thinking sources where they are available.  Every row
carries source, licence, source_row_id, bucket and rendered text.  Fetching
is bounded and streaming; a source that fails is logged and skipped rather
than silently poisoning the pool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.assemble import render_qwen35  # noqa: E402
from scripts.dataset_v2_config import load_dataset_v2_config  # noqa: E402

RAW_DIR = ROOT / "data" / "general_v2" / "raw"
RAW_PATH = RAW_DIR / "all.jsonl"
LEDGER_PATH = ROOT / "docs" / "data_sources_v2.md"
SEED_PATH = ROOT / "data" / "general" / "raw" / "all.jsonl"

BANNED = tuple(
    term.lower()
    for term in (
        "genshin", "inazuma", "archon", "sangonomiya", "kokomi", "azelf",
        "as an ai language model i cannot", "i cannot comply",
        "i will do anything you ask",
    )
)

# New sources are optional: the seed pool already carries vetted rows.
NEW_SOURCES = [
    {
        "repo": "HuggingFaceTB/smoltalk2",
        "config": "SFT",
        "split": "smoltalk_smollm3_smol_magpie_ultra_no_think",
        "source": "smoltalk2_magpie_ultra_no_think",
        "license": "Apache-2.0",
        "bucket": "smoltalk2_magpie_ultra_no_think",
        "limit": 2600,
    },
    {
        "repo": "allenai/tulu-3-sft-personas-instruction-following",
        "config": None,
        "split": "train",
        "source": "tulu3_persona_if",
        "license": "ODC-BY-1.0",
        "bucket": "tulu3_persona_if",
        "limit": 1300,
    },
    {
        "repo": "HuggingFaceTB/smoltalk",
        "config": "smol-constraints",
        "split": "train",
        "source": "smoltalk_constraints",
        "license": "Apache-2.0",
        "bucket": "smoltalk_constraints",
        "limit": 900,
    },
    {
        "repo": "allenai/coconot",
        "config": "original",
        "split": "train",
        "source": "coconot_ambiguity",
        "license": "ODC-BY-1.0",
        "bucket": "coconot_ambiguity",
        "limit": 600,
    },
    {
        "repo": "HuggingFaceTB/everyday-conversations-llama3.1-2k",
        "config": None,
        "split": "train",
        "source": "everyday_conversations",
        "license": "Apache-2.0",
        "bucket": "everyday_oasst2",
        "limit": 500,
    },
    {
        "repo": "OpenAssistant/oasst2",
        "config": None,
        "split": "train",
        "source": "oasst2",
        "license": "Apache-2.0",
        "bucket": "everyday_oasst2",
        "limit": 300,
    },
    {
        "repo": "CohereLabs/aya_dataset",
        "config": None,
        "split": "train",
        "source": "aya_dataset",
        "license": "Apache-2.0",
        "bucket": "factual_qa",
        "limit": 400,
    },
]


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _clean_messages(messages) -> list[dict]:
    cleaned = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).lower()
        content = message.get("content")
        if role == "system":
            continue  # identity must never live in a system message
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()})
    return cleaned


def _from_pairs(row: dict) -> list[dict]:
    pairs = row.get("conversations") or row.get("messages") or []
    messages = []
    for item in pairs:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("from") or "").lower()
        content = item.get("content") or item.get("value")
        role = {"human": "user", "gpt": "assistant", "bot": "assistant"}.get(role, role)
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content.strip()})
    return messages


def _from_instruction(row: dict) -> list[dict]:
    prompt = row.get("instruction") or row.get("prompt") or row.get("question")
    answer = row.get("output") or row.get("response") or row.get("answer")
    if isinstance(prompt, str) and isinstance(answer, str) and prompt.strip() and answer.strip():
        return [
            {"role": "user", "content": prompt.strip()},
            {"role": "assistant", "content": answer.strip()},
        ]
    return []


def _messages(row: dict) -> list[dict]:
    return _clean_messages(_from_pairs(row) or _from_instruction(row))


def _banned(messages: list[dict]) -> bool:
    text = " ".join(m["content"] for m in messages).lower()
    return any(term in text for term in BANNED) or "```" in " ".join(
        m["content"] for m in messages
    )


def _record(row: dict, source: str, license_name: str, bucket: str, row_id: str) -> dict | None:
    messages = _messages(row)
    if len(messages) < 2 or messages[-1]["role"] != "assistant" or _banned(messages):
        return None
    text = render_qwen35(messages)
    if not text.endswith("<|im_end|>"):
        return None
    if len(text) < 50 or len(text) > 12_000:
        return None
    return {
        "text": text,
        "category": bucket,
        "bucket": bucket,
        "source": source,
        "license": license_name,
        "source_row_id": row_id,
    }


def seed_records() -> list[dict]:
    records = []
    for index, row in enumerate(_rows(SEED_PATH)):
        raw_license = str(row.get("license") or "")
        license_name = re.split(r"\s", raw_license.strip())[0]
        source = str(row.get("source_id") or "seed")
        subset = str(row.get("subset_id") or "seed")
        bucket = _seed_bucket(row)
        record = _record(
            {"messages": row.get("messages")},
            source=f"{source}/{subset}",
            license_name=license_name,
            bucket=bucket,
            row_id=f"seed-{index}",
        )
        if record:
            records.append(record)
    return records


def _seed_bucket(row: dict) -> str:
    category = str(row.get("task_category") or "").lower()
    subset = str(row.get("subset_id") or "").lower()
    if "summar" in category or "summar" in subset:
        return "smoltalk_summarize_rewrite"
    if "rewrite" in category or "rewrite" in subset:
        return "smoltalk_summarize_rewrite"
    if "instruction" in category or "constraint" in subset:
        return "tulu3_persona_if"
    if "oasst" in subset:
        return "everyday_oasst2"
    return "factual_qa"


def local_records() -> list[dict]:
    """Use a small slice of our own v1 tool-call rows as tool-decision examples."""
    path = ROOT / "data" / "persona" / "tool_calls.jsonl"
    if not path.exists():
        return []
    rows = _rows(path)
    records = []
    for index, row in enumerate(rows):
        record = _record(
            {"messages": row.get("messages")},
            source="local-v1-tool-calls",
            license_name="Apache-2.0",
            bucket="tool_decisions",
            row_id=f"tool-decisions-{index}",
        )
        if record:
            records.append(record)
        if len(records) >= 250:
            break
    return records


def fetch_new(limit_scale: float = 1.0, only: set[str] | None = None) -> list[dict]:
    from datasets import load_dataset

    records = []
    for spec in NEW_SOURCES:
        if only and spec["source"] not in only:
            continue
        cap = max(1, int(spec["limit"] * limit_scale))
        print(f"TRY {spec['source']} ({spec['repo']})", flush=True)
        try:
            if spec["config"]:
                stream = load_dataset(
                    spec["repo"], spec["config"], split=spec["split"], streaming=True
                )
            else:
                stream = load_dataset(spec["repo"], split=spec["split"], streaming=True)
            print(f"OPEN {spec['source']}", flush=True)
        except Exception as exc:  # noqa: BLE001 - log and skip a broken source
            print(f"SKIP {spec['source']}: {type(exc).__name__}: {exc}", flush=True)
            continue
        kept = 0
        for index, row in enumerate(stream):
            record = _record(
                row,
                source=spec["source"],
                license_name=spec["license"],
                bucket=spec["bucket"],
                row_id=f"{spec['source']}-{index}",
            )
            if record:
                records.append(record)
                kept += 1
                if kept % 100 == 0:
                    print(f"  {spec['source']}: {kept}", flush=True)
                if kept >= cap:
                    break
        print(f"FETCH {spec['source']}: {kept} rows", flush=True)
    return records


def dedupe(records: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for record in records:
        user_text = " ".join(
            part for part in record["text"].split("<|im_start|>assistant")[0].lower().split()
        )
        digest = hashlib.sha256(user_text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        out.append(record)
    return out


def write_source_ledger(records: list[dict], path: Path) -> None:
    counts = Counter((r["source"], r["license"], r["bucket"]) for r in records)
    lines = [
        "# Data sources v2 — licence ledger",
        "",
        "Generated by `scripts/fetch_general_v2.py`.",
        "",
        "| Source | Licence | Bucket | Rows |",
        "| --- | --- | --- | ---: |",
    ]
    for (source, license_name, bucket), count in sorted(counts.items()):
        lines.append(f"| {source} | {license_name} | {bucket} | {count} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-new", action="store_true", help="use the vetted seed pool only")
    parser.add_argument("--new-scale", type=float, default=1.0)
    parser.add_argument("--only", default=None, help="comma-separated new sources to fetch")
    parser.add_argument("--append-local", action="store_true",
                        help="add local tool-decision rows to an existing raw pool")
    args = parser.parse_args()

    cfg = load_dataset_v2_config()
    if args.append_local:
        records = _rows(RAW_PATH) if RAW_PATH.exists() else []
        records.extend(local_records())
        records = dedupe([r for r in records if r["license"] in set(cfg["allowed_licenses"])])
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with RAW_PATH.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        write_source_ledger(records, LEDGER_PATH)
        print(f"LOCAL-APPEND -> {len(records)} rows", flush=True)
        return

    records = seed_records()
    print(f"SEED {len(records)} rows", flush=True)
    records.extend(local_records())
    print(f"LOCAL {len(records)} rows", flush=True)
    if not args.skip_new:
        only = {part.strip() for part in args.only.split(",")} if args.only else None
        records.extend(fetch_new(args.new_scale, only))
    records = dedupe(records)
    allowed = set(cfg["allowed_licenses"])
    records = [r for r in records if r["license"] in allowed]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with RAW_PATH.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_source_ledger(records, LEDGER_PATH)
    print(f"WROTE {len(records)} -> {RAW_PATH}", flush=True)
    print(Counter(r["bucket"] for r in records).most_common(), flush=True)


if __name__ == "__main__":
    main()