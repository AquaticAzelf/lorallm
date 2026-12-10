#!/usr/bin/env python3
"""Agentic multi-step tool sequences: two calls with invented results.

Programmatic tool -> result -> tool -> result -> synthesis conversations
(fixed 10-tool universe). Result payloads are fabricated in-generator from
the same spec dicts the final synthesis cites, so every final statement is
grounded in a preceding tool result by construction. New topic pools vs
the frontier-seed multi_part rows; envelope order and arguments are
checked against the spec before writing.

    python scripts/agentic_pilot.py [--seed 24] [--out data/agentic_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tool_schemas import validate_tool_call  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

ITEMS = [
    ("brass garden lantern", 34), ("folding step stool", 27), ("ceramic teapot", 41),
    ("woollen throw blanket", 58), ("hand-crank radio", 63), ("bamboo bath caddy", 22),
    ("leather journal", 31), ("glass terrarium kit", 47),
]
NOTE_NAMES = ["pantry inventory", "bike maintenance", "reading list", "gift ideas",
              "garden plan", "meal planner", "tool inventory", "study plan"]
NOTE_CONTENTS = [
    "Restock rice, oats, and lentils this week.",
    "Oil the bicycle chain before Saturday's ride.",
    "Finish chapter four and start chapter five.",
    "Order the blue scarf for Rosa's birthday.",
    "Plant the basil seedlings by the fence.",
    "Buy eggs, spinach, and sourdough on Friday.",
    "Label the paint tins by colour.",
    "Revise verbs for Tuesday's lesson.",
]
MEMORY_FACTS = [
    ("my bicycle color", "Your bicycle is green."),
    ("my favorite season", "Your favorite season is spring."),
    ("my usual train seat", "You usually take a window seat."),
    ("my dog's name", "Your dog is named Biscuit."),
]


def _env(tool: str, arguments: dict) -> str:
    validate_tool_call({"tool": tool, "arguments": arguments})
    return json.dumps({"tool": tool, "arguments": arguments}, ensure_ascii=False)


def _text(turns: list[tuple[str, str]]) -> str:
    parts = []
    for role, body in turns:
        if role == "assistant":
            parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{body}<|im_end|>")
        else:
            parts.append(f"<|im_start|>user\n{body}<|im_end|>")
    return "".join(parts)


def _row(turns: list[tuple[str, str]]) -> dict:
    return {"text": _text(turns), "section": "tools", "slice": "multi_part",
            "source": "agentic-programmatic-v1", "license": "original", "kind": "agentic"}


def search_then_time(rng: random.Random) -> dict:
    item, price = rng.choice(ITEMS)
    limit = rng.randint(1, 4)
    rows = []
    for _ in range(2):
        rows.append(f"{item} listed at ${price} with free shipping")
        rows.append(f"a similar {item} at ${price + rng.randint(3, 15)}")
    rows = rows[:limit] if limit <= len(rows) else rows
    result_text = "; ".join(rows)
    return _row([
        ("user", f"Search the web for a {item}, showing at most {limit} results; also check the current time."),
        ("assistant", _env("search_web", {"query": item, "limit": limit})),
        ("user", f"Tool result for search_web: {result_text}"),
        ("assistant", _env("current_time", {})),
        ("user", "Tool result for current_time: Tuesday, 14 October 2026, 09:15"),
        ("assistant", f"Search results show {rows[0]}. The current time is Tuesday, 14 October 2026, 09:15."),
    ])


def search_then_notes(rng: random.Random) -> dict:
    item, price = rng.choice(ITEMS)
    limit = rng.randint(1, 3)
    name = rng.choice(NOTE_NAMES)
    content = NOTE_CONTENTS[NOTE_NAMES.index(name)]
    return _row([
        ("user", f"Look up a {item} online, showing at most {limit} results; also show me the note '{name}'."),
        ("assistant", _env("search_web", {"query": item, "limit": limit})),
        ("user", f"Tool result for search_web: {item} listed at ${price} with free shipping"),
        ("assistant", _env("notes_read", {"name": name})),
        ("user", f"Tool result for notes_read: {content}"),
        ("assistant", f"The {item} is listed at ${price}. Your '{name}' note says: {content}"),
    ])


def notes_then_memory(rng: random.Random) -> dict:
    name = rng.choice(NOTE_NAMES)
    content = NOTE_CONTENTS[NOTE_NAMES.index(name)]
    query, answer = rng.choice(MEMORY_FACTS)
    return _row([
        ("user", f"Show me the note '{name}'; also, from memory, tell me about {query}."),
        ("assistant", _env("notes_read", {"name": name})),
        ("user", f"Tool result for notes_read: {content}"),
        ("assistant", _env("memory_recall", {"query": query})),
        ("user", f"Tool result for memory_recall: {answer}"),
        ("assistant", f"Your '{name}' note says: {content} {answer}"),
    ])


def fetch_then_summarize(rng: random.Random) -> dict:
    site = rng.choice(["orchardcare.example", "hilltop.example", "northwind.example"])
    url = f"https://{site}/guides/seasonal-care"
    objective = rng.choice(["watering schedules", "common pests", "pruning dates", "soil preparation"])
    return _row([
        ("user", f"Fetch the page at {url}; also summarize {url} focusing on {objective}."),
        ("assistant", _env("web_fetch", {"url": url})),
        ("user", f"Tool result for web_fetch: seasonal care guide mentioning watering schedules, pests, and pruning dates"),
        ("assistant", _env("summarize_url_content", {"url": url, "objective": objective})),
        ("user", f"Tool result for summarize_url_content: summary covers {objective} in the guide"),
        ("assistant", f"The fetched guide's summary covers {objective}."),
    ])


BUILDERS = [(search_then_time, 25), (search_then_notes, 25),
            (notes_then_memory, 25), (fetch_then_summarize, 25)]


def make_rows(seed: int = 24) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        for _ in range(count):
            rows.append(builder(rng))
    rng.shuffle(rows)
    return rows


def load_seen(data_dir: Path) -> set[str]:
    seen: set[str] = set()
    for name in ("train", "eval", "general", "probe"):
        path = data_dir / f"{name}.jsonl"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen.add(normalize(parse_messages(json.loads(line)["text"])[0][1]))
    return seen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=24)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "agentic_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier11")
    kept, own = [], set()
    for row in rows:
        key = normalize(parse_messages(row["text"])[0][1])
        if key in seen or key in own:
            continue
        own.add(key)
        kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(rows)} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
