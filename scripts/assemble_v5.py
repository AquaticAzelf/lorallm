"""Assemble the v5 training set (12,200 rows) from the seven v5 chunks."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v5_config import TRAIN_SECTIONS, load_dataset_v5_config  # noqa: E402

PATHS = {
    "general": ROOT / "data" / "general_v5" / "curated.jsonl",
    "identity": ROOT / "data" / "persona_v5" / "identity.jsonl",
    "tools": ROOT / "data" / "persona_v5" / "tools.jsonl",
    "reasoning": ROOT / "data" / "slices_v5" / "reasoning.jsonl",
    "capability": ROOT / "data" / "slices_v5" / "capability.jsonl",
    "instruction": ROOT / "data" / "slices_v5" / "instruction.jsonl",
    "truthful": ROOT / "data" / "slices_v5" / "truthful.jsonl",
}
OUT = ROOT / "data" / "final_v5" / "train.jsonl"
EVAL_PATH = ROOT / "data" / "final_v5" / "eval.jsonl"
SURPLUS = ROOT / "data" / "general_v2" / "raw" / "all.jsonl"


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build() -> list[dict]:
    cfg = load_dataset_v5_config()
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
    surplus = [row for row in _rows(SURPLUS)
               if row["text"] not in selected and row["text"] not in seen]
    for row in general_rows:
        row = dict(row)
        row.setdefault("license", "Apache-2.0")
        row["section"] = "general"
        if row["text"] in seen:
            if not surplus:
                raise SystemExit("no surplus row for duplicate")
            replacement = surplus.pop(0)
            row["text"] = replacement["text"]
            row["license"] = replacement.get("license", "Apache-2.0")
            row["source"] = replacement.get("source", "unused-general")
            if row["text"] in seen:
                raise SystemExit("surplus row is itself a duplicate")
        seen.add(row["text"])
        rows.append(row)

    eval_texts = {r["text"] for r in _rows(EVAL_PATH)} if EVAL_PATH.exists() else set()
    for row in rows:
        if row["text"] in eval_texts:
            if not surplus:
                raise SystemExit("no surplus row for eval collision")
            replacement = surplus.pop(0)
            row["text"] = replacement["text"]
            row["license"] = replacement.get("license", "Apache-2.0")
            row["source"] = replacement.get("source", "unused-general")

    seen_map: dict[str, str] = {}
    for row in rows:
        if row["text"] in seen_map:
            raise SystemExit(f"duplicate train text between {seen_map[row['text']]} and {row['section']}")
        seen_map[row["text"]] = row["section"]

    counts = Counter(row["section"] for row in rows)
    expected = {s: cfg["counts"][s] for s in TRAIN_SECTIONS}
    if dict(counts) != expected:
        raise SystemExit(f"section counts: {dict(counts)}")

    random.Random(cfg["train_seed"]).shuffle(rows)
    return rows


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8", newline="\n")
    print(f"WROTE {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()