"""Assemble the v4 training set (14,600 rows) from v4 and carried-over v3 chunks."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v4_config import TRAIN_SECTIONS, load_dataset_v4_config  # noqa: E402

PATHS = {
    "general": ROOT / "data" / "general_v3" / "curated.jsonl",
    "identity": ROOT / "data" / "persona_v4" / "identity.jsonl",
    "tools": ROOT / "data" / "persona_v4" / "tools.jsonl",
    "reasoning": ROOT / "data" / "slices_v3" / "reasoning.jsonl",
    "capability": ROOT / "data" / "capability_v3" / "all.jsonl",
    "instruction": ROOT / "data" / "slices_v3" / "instruction.jsonl",
    "truthful": ROOT / "data" / "slices_v3" / "truthful.jsonl",
}
OUT = ROOT / "data" / "final_v4" / "train.jsonl"
EVAL_PATH = ROOT / "data" / "final_v3" / "eval.jsonl"
SURPLUS = ROOT / "data" / "general_v2" / "curated.jsonl"


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build() -> list[dict]:
    cfg = load_dataset_v4_config()
    rows: list[dict] = []
    for section, path in PATHS.items():
        if section == "general":
            continue
        for row in _rows(path):
            row = dict(row)
            row.setdefault("license", "Apache-2.0")
            row["section"] = section
            rows.append(row)

    seen = {row["text"] for row in rows}
    general_rows = _rows(PATHS["general"])
    selected = {row["text"] for row in general_rows}
    surplus: dict[str, list[dict]] = {}
    for row in _rows(SURPLUS):
        if row["text"] in selected or row["text"] in seen:
            continue
        surplus.setdefault(row.get("bucket"), []).append(row)

    for row in general_rows:
        row = dict(row)
        row.setdefault("license", "Apache-2.0")
        row["section"] = "general"
        if row["text"] in seen:
            pool = surplus.get(row.get("bucket"))
            if not pool:
                pool = next((p for p in surplus.values() if p), None)
            if not pool:
                raise SystemExit("no surplus general row to resolve a duplicate")
            replacement = pool.pop(0)
            row["text"] = replacement["text"]
            row["license"] = replacement.get("license", "Apache-2.0")
            row["source"] = replacement.get("source", "unused-general")
            if row["text"] in seen:
                raise SystemExit("surplus general row is itself a duplicate")
        seen.add(row["text"])
        rows.append(row)

    eval_texts = {r["text"] for r in _rows(EVAL_PATH)} if EVAL_PATH.exists() else set()
    replacement_pool = [
        row for row in _rows(SURPLUS)
        if row["text"] not in selected and row["text"] not in seen
        and row["text"] not in eval_texts
    ]
    for row in rows:
        if row["text"] in eval_texts:
            if not replacement_pool:
                raise SystemExit("no replacement row for an eval collision")
            replacement = replacement_pool.pop(0)
            seen.discard(row["text"])
            row["text"] = replacement["text"]
            row["license"] = replacement.get("license", "Apache-2.0")
            row["source"] = replacement.get("source", "unused-general")
            seen.add(row["text"])

    seen_map: dict[str, str] = {}
    for row in rows:
        if row["text"] in seen_map:
            raise SystemExit(f"duplicate train text between {seen_map[row['text']]} and {row['section']}")
        seen_map[row["text"]] = row["section"]

    counts = Counter(row["section"] for row in rows)
    expected = {section: cfg["counts"][section] for section in TRAIN_SECTIONS}
    if dict(counts) != expected:
        raise SystemExit(f"section counts: {dict(counts)}")

    random.Random(cfg["train_seed"]).shuffle(rows)
    return rows


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"WROTE {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()