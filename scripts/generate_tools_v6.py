"""Generate the v6 tool chunk (3,500 rows).

v5's envelope diversity is kept; the canonical slice is cut to 1,800 and no_tool
is raised to 400 so ordinary conversation maps to plain text, not tool calls.
"""

from __future__ import annotations

import json
import random
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v6_config import load_dataset_v6_config  # noqa: E402
from scripts.generate_tools_v5 import (  # noqa: E402
    NEAR_TEMPLATES, OBJECTIVES, QUERIES, TEMPLATES, TIME_PREFIXES, TIME_PROMPTS,
    TIME_ROWS, URLS, _args_for, _call, _row, borrowed_rows, current_time_rows,
    near_pair_rows,
)

OUT = ROOT / "data" / "persona_v6" / "tools.jsonl"
PER_TOOL = 200

NO_TOOL_PROMPTS = [
    "Read {url} and tell me if it is worth reading.",
    "Should I bother opening {url}?",
    "Is {url} likely to be useful?",
    "Give me your take on {url} without fetching it.",
    "What do you expect from {url}?",
    "Do I need to read {url}?",
    "Tell me whether {url} matters.",
    "Is there any point in opening {url}?",
    "What would you say about {url}?",
    "Should we look at {url} later?",
    "Do you want me to hold off on {url}?",
    "Is {url} worth my time?",
]
NO_TOOL_ANSWERS = [
    "I'd need to see the page first.", "Hard to say without reading it.",
    "Tell me what matters and I'll check.", "I can read it if you want details.",
    "Let me know what you're looking for.", "I'd rather check than guess.",
    "That depends on what you need from it.", "I can't judge a page I haven't seen.",
    "Say the word and I'll open it.", "Let's take a look if it's important.",
    "I'll wait until you ask.", "Only you can decide that.",
]
NO_TOOL_TAILS = ["", " Anything else?", " Your call.", " I'm here.", " Tell me more."]


def canonical_rows() -> list[dict]:
    rows = []
    for tool, templates in TEMPLATES.items():
        pairs = [(t.format(**a), a) for t, a in product(templates, _args_for(tool))]
        if len(pairs) < PER_TOOL:
            raise SystemExit(f"{tool}: {len(pairs)} pairs < {PER_TOOL}")
        for index, (user, args) in enumerate(pairs[:PER_TOOL]):
            rows.append(_row(user, _call(tool, args, index % 4), "canonical"))
    return rows


def no_tool_rows(count: int = 400) -> list[dict]:
    combos = list(product(NO_TOOL_PROMPTS, NO_TOOL_ANSWERS, NO_TOOL_TAILS, URLS))
    random.Random(20261208).shuffle(combos)
    rows: list[dict] = []
    seen: set[str] = set()
    for prompt, answer, tail, url in combos:
        text = _row(prompt.format(url=url), answer + tail, "no_tool")["text"]
        if text in seen:
            continue
        seen.add(text)
        rows.append({"text": text, "category": "tool_calls", "slice": "no_tool"})
        if len(rows) == count:
            return rows
    raise SystemExit(f"no_tool pool exhausted: {len(rows)}/{count}")


def build() -> list[dict]:
    cfg = load_dataset_v6_config()
    rows = (canonical_rows() + current_time_rows() + near_pair_rows()
            + borrowed_rows(("clarification",), 300)
            + borrowed_rows(("general_replay", "extra_replay"), 500)
            + no_tool_rows())
    seen: set[str] = set()
    unique = []
    for row in rows:
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        unique.append(row)
    buckets: dict[str, list[dict]] = {}
    for row in unique:
        buckets.setdefault(row["slice"], []).append(row)
    final: list[dict] = []
    for slice_name, count in cfg["tool_slices"].items():
        pool = buckets.get(slice_name, [])
        if len(pool) < count:
            raise SystemExit(f"tool slice {slice_name}: {len(pool)}/{count}")
        final.extend(pool[:count])
    if len(final) != cfg["counts"]["tools"]:
        raise SystemExit(f"tool total: {len(final)}")
    return final


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                   encoding="utf-8", newline="\n")
    print(f"WROTE {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
