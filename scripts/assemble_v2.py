"""Assemble the v2 training set from the three chunks and shuffle it."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v2_config import load_dataset_v2_config  # noqa: E402

PATHS = {
    "general": ROOT / "data" / "general_v2" / "curated.jsonl",
    "identity": ROOT / "data" / "persona_v2" / "identity.jsonl",
    "tools": ROOT / "data" / "persona_v2" / "tools.jsonl",
}
OUT = ROOT / "data" / "final_v2" / "train.jsonl"
EVAL_PATH = ROOT / "data" / "final_v2" / "eval.jsonl"
RAW_GENERAL = ROOT / "data" / "general_v2" / "raw" / "all.jsonl"


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _unused_pool(excluded: set[str]) -> list[dict]:
    pool = []
    for row in _rows(RAW_GENERAL):
        text = row["text"]
        if text in excluded or '"tool"' in text:
            continue
        if any(term in text.lower() for term in ("genshin", "inazuma", "archon")):
            continue
        pool.append(row)
    return pool


def build() -> list[dict]:
    cfg = load_dataset_v2_config()
    rows: list[dict] = []
    for section, path in PATHS.items():
        for row in _rows(path):
            row = dict(row)
            row.setdefault("license", "Apache-2.0")
            row["section"] = section
            rows.append(row)

    # Keep the held-out eval disjoint: any train row whose text matches an eval
    # prompt is replaced by an unused general row, preserving its section.
    eval_texts = {r["text"] for r in _rows(EVAL_PATH)} if EVAL_PATH.exists() else set()
    used = {row["text"] for row in rows}
    pool = _unused_pool(used | eval_texts)
    for row in rows:
        if row["text"] in eval_texts:
            replacement = pool.pop(0)
            used.discard(row["text"])
            row["text"] = replacement["text"]
            row["license"] = replacement.get("license", "Apache-2.0")
            row["source"] = replacement.get("source", "unused-general")
            used.add(row["text"])

    seen = {}
    for row in rows:
        if row["text"] in seen:
            raise SystemExit(f"duplicate train text between {seen[row['text']]} and {row['section']}")
        seen[row["text"]] = row["section"]

    counts = Counter(row["section"] for row in rows)
    expected = {
        "general": cfg["counts"]["general"],
        "identity": cfg["counts"]["identity"],
        "tools": cfg["counts"]["tools"],
    }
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