"""Assemble the v6 training set (12,300 rows) from seven chunks."""

from __future__ import annotations

import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v6_config import TRAIN_SECTIONS, load_dataset_v6_config  # noqa: E402

PATHS = {
    "general": ROOT / "data" / "general_v5" / "curated.jsonl",
    "identity": ROOT / "data" / "persona_v6" / "identity.jsonl",
    "tools": ROOT / "data" / "persona_v6" / "tools.jsonl",
    "reasoning": ROOT / "data" / "slices_v5" / "reasoning.jsonl",
    "capability": ROOT / "data" / "slices_v5" / "capability.jsonl",
    "instruction": ROOT / "data" / "slices_v5" / "instruction.jsonl",
    "truthful": ROOT / "data" / "slices_v5" / "truthful.jsonl",
}
OUT = ROOT / "data" / "final_v6" / "train.jsonl"
EVAL_SRC = ROOT / "data" / "final_v5" / "eval.jsonl"
EVAL_PATH = ROOT / "data" / "final_v6" / "eval.jsonl"
PROBE_PATH = ROOT / "data" / "final_v6" / "identity_probe.jsonl"
SURPLUS = ROOT / "data" / "general_v2" / "raw" / "all.jsonl"


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build() -> list[dict]:
    cfg = load_dataset_v6_config()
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

    eval_texts = {r["text"] for r in _rows(EVAL_SRC)} if EVAL_SRC.exists() else set()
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
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                   encoding="utf-8", newline="\n")
    shutil.copyfile(EVAL_SRC, EVAL_PATH)
    from scripts.build_eval_v3 import build_probe
    probe = build_probe()
    PROBE_PATH.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in probe),
        encoding="utf-8", newline="\n",
    )
    print(f"WROTE {len(rows)} -> {OUT}")
    print(f"WROTE {len(probe)} -> {PROBE_PATH}")


if __name__ == "__main__":
    main()
