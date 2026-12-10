#!/usr/bin/env python3
"""Build the Tier-2 merged dataset: decontaminated v8 train + frontier seeds.

Reads data/final_v8/train.jsonl and the four seed files
(data/seed_frontier_v1.jsonl, data/seed_frontier_v2_{error,multi,general}.jsonl),
drops seed rows whose normalized first prompt collides with base train or an
already-accepted seed row, stamps a ``tool`` field on tools-section seed rows
(first envelope tool, or "none"), and writes data/final_v9_4b/ with held-out
sets copied byte-identically from final_v8. Dataset config counts/slices are
recomputed from the merged rows and written to configs/dataset_v9_4b.json, so
scripts/validate_v8.py --config configs/dataset_v9_4b.json --data-dir
data/final_v9_4b must pass, and scripts/audit_contamination.py against the
merged train must exit 0.

    python scripts/build_v9_4b_data.py
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.masked_dataset import expand_rendered_texts  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

BASE_DIR = ROOT / "data" / "final_v8"
OUT_DIR = ROOT / "data" / "final_v9_4b"
CONFIG_OUT = ROOT / "configs" / "dataset_v9_4b.json"
SEED_FILES = (
    "seed_frontier_v1.jsonl",
    "seed_frontier_v2_error.jsonl",
    "seed_frontier_v2_multi.jsonl",
    "seed_frontier_v2_general.jsonl",
)


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _first_prompt(row: dict) -> str:
    return normalize(parse_messages(row["text"])[0][1])


def _first_envelope_tool(row: dict) -> str:
    for role, body in parse_messages(row["text"]):
        if role == "assistant" and body.strip().startswith("{"):
            try:
                return json.loads(body.strip()).get("tool", "none")
            except ValueError:
                return "none"
    return "none"


def build() -> tuple[dict[str, list[dict]], dict, dict]:
    base_train = _read(BASE_DIR / "train.jsonl")
    seen_prompts = {_first_prompt(row) for row in base_train}
    merged = list(base_train)
    skipped = 0
    for fname in SEED_FILES:
        for row in _read(ROOT / "data" / fname):
            prompt = _first_prompt(row)
            if prompt in seen_prompts:
                skipped += 1
                continue
            seen_prompts.add(prompt)
            if row.get("section") == "tools" and "tool" not in row:
                row = dict(row, tool=_first_envelope_tool(row))
            merged.append(row)

    held_out = {name: _read(BASE_DIR / f"{name}.jsonl") for name in ("eval", "general", "probe")}

    config = json.loads((ROOT / "configs" / "dataset_v8.json").read_text(encoding="utf-8"))
    section_counts = Counter(row.get("section") for row in merged)
    for section in config["sections"]:
        config["counts"][section] = section_counts.get(section, 0)
    config["counts"]["train"] = len(merged)
    config["name"] = "general-4b-dataset-v9"
    tool_rows = [row for row in merged if row.get("section") == "tools"]
    config["tool_slices"] = dict(sorted(Counter(row.get("tool") for row in tool_rows).items()))
    config["tool_behavior_slices"] = dict(sorted(
        Counter(row.get("slice") for row in tool_rows).items()))
    config["seed_note"] = (
        "Tier-2 build: decontaminated v8 train + frontier-seed v1/v2 rows "
        f"({len(merged) - len(base_train)} accepted, {skipped} prompt-collisions skipped). "
        "Held-out sets copied from final_v8 unchanged."
    )

    rows = {"train": merged, **held_out}
    stats = {
        "base_train": len(base_train),
        "seed_accepted": len(merged) - len(base_train),
        "seed_skipped_collisions": skipped,
        "masked_examples": len(expand_rendered_texts([r["text"] for r in merged])),
    }
    stats["masked_steps"] = -(-stats["masked_examples"] // 16) * 2
    return rows, config, stats


def main() -> None:
    rows, config, stats = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("train", "eval", "general", "probe"):
        path = OUT_DIR / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows[name]:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"wrote {path.relative_to(ROOT)}: {len(rows[name])} rows")
    CONFIG_OUT.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8", newline="\n")
    print(f"wrote {CONFIG_OUT.relative_to(ROOT)}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
