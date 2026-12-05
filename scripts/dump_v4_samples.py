"""Write a human-review sample of each v4 section to docs/data_v4_samples.md."""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data_v4_samples.md"

SECTIONS = [
    ("general", "data/general_v3/curated.jsonl", 2),
    ("identity", "data/persona_v4/identity.jsonl", 3),
    ("tools", "data/persona_v4/tools.jsonl", 4),
    ("reasoning", "data/slices_v3/reasoning.jsonl", 2),
    ("capability", "data/capability_v3/all.jsonl", 2),
    ("instruction", "data/slices_v3/instruction.jsonl", 2),
    ("truthful", "data/slices_v3/truthful.jsonl", 2),
]


def main() -> None:
    lines = ["# V4 data samples (review)", "",
             "Random samples per section, rendered text truncated to 500 chars.", ""]
    for name, rel, count in SECTIONS:
        rows = [json.loads(line) for line in (ROOT / rel).read_text(encoding="utf-8").splitlines() if line.strip()]
        picks = random.Random(7).sample(rows, min(count, len(rows)))
        lines.append(f"## {name} ({len(rows)} rows)")
        for row in picks:
            lines.append(f"- `{row['text'].replace(chr(10), chr(92) + 'n')[:500]}`")
        lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"WROTE {OUT}")


if __name__ == "__main__":
    main()