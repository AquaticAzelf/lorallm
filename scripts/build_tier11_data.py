#!/usr/bin/env python3
"""Build the Tier-11 dataset: final_tier10 + overnight verified sectors.

Reads data/final_tier10/train.jsonl plus sql_v1 (execution-verified),
mermaid_v1 (structure-verified), svg_v2 (geometry-computed), threejs_v2
(node-checked), seed_multilingual_es_v2/zh_v2 (authored, checker-passed)
and teacher_thinking_v3 (brute-verified traces). Long-context XL rows are
deliberately NOT merged: they exceed the 2048 training window and belong
to a future 4K/8K-sequence arm. Drops extra rows whose normalized first
prompt collides with base train or an already-accepted extra row, stamps
a ``tool`` field on tools-section rows missing one, and writes
data/final_tier11/ with held-out sets copied from final_tier10. Config
counts/slices are recomputed into configs/dataset_tier11.json so
scripts/validate_v8.py --config configs/dataset_tier11.json --data-dir
data/final_tier11 passes and the contamination audit vs merged train
exits 0. Tier-11 arm derivation is queued until Tier-5 results land.

    python scripts/build_tier11_data.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.masked_dataset import expand_rendered_texts  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

BASE_DIR = ROOT / "data" / "final_tier10"
OUT_DIR = ROOT / "data" / "final_tier11"
CONFIG_OUT = ROOT / "configs" / "dataset_tier11.json"
CONFIG_IN = ROOT / "configs" / "dataset_tier10.json"
EXTRA_FILES = ("sql_v1.jsonl", "mermaid_v1.jsonl", "svg_v2.jsonl",
               "threejs_v2.jsonl", "seed_multilingual_es_v2.jsonl",
               "seed_multilingual_zh_v2.jsonl", "teacher_thinking_v3.jsonl")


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
    for fname in EXTRA_FILES:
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

    config = json.loads(CONFIG_IN.read_text(encoding="utf-8"))
    section_counts = Counter(row.get("section") for row in merged)
    for section in config["sections"]:
        config["counts"][section] = section_counts.get(section, 0)
    config["counts"]["train"] = len(merged)
    config["name"] = "general-4b-dataset-tier11"
    tool_rows = [row for row in merged if row.get("section") == "tools"]
    config["tool_slices"] = dict(sorted(Counter(row.get("tool") for row in tool_rows).items()))
    config["tool_behavior_slices"] = dict(sorted(
        Counter(row.get("slice") for row in tool_rows).items()))
    config["tier11_note"] = (
        "Tier-11 build: final_tier10 train + overnight verified sectors "
        f"(sql/mermaid/svgv2/threejsv2/multilingual-v2/thinking-v3; "
        f"{len(merged) - len(base_train)} extra accepted, "
        f"{skipped} prompt-collisions skipped). Longctx-XL excluded by design. "
        "Held-out sets copied from final_tier10 unchanged."
    )

    rows = {"train": merged, **held_out}
    stats = {
        "base_train": len(base_train),
        "extra_accepted": len(merged) - len(base_train),
        "extra_skipped_collisions": skipped,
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
