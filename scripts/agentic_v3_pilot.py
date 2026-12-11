#!/usr/bin/env python3
"""Agentic v3 pilot: longer chains, mid-chain errors, ask-then-act flows.

- chain3_error: search ok -> read_url_content 404 -> web_fetch retry ok
  -> final cites fetched spec
- ask_then_chain: missing query slot -> assistant asks -> user supplies
  -> search -> final cites result
- write_then_verify: notes_write -> notes_read back -> final confirms the
  stored content matches what was written
- search_compare: two searches -> final compares prices (difference
  computed in-generator)
Finals cite substrings from the fabricated tool results by construction.

    python scripts/agentic_v3_pilot.py [--seed 38] [--out data/agentic_v3.jsonl]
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

from scripts.agentic_pilot import ITEMS, NOTE_CONTENTS, NOTE_NAMES, _env, _text  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

SITES = ["gardenarbor.example", "northwind.example", "harborpaper.example"]


def _row(turns: list[tuple[str, str]], slice_name: str) -> dict:
    return {"text": _text(turns), "section": "tools", "slice": slice_name,
            "source": "agentic-v3-programmatic", "license": "original", "kind": "agentic"}


def chain3_error(rng: random.Random) -> dict:
    item, price = rng.choice(ITEMS)
    site = rng.choice(SITES)
    url = f"https://{site}/{item.replace(' ', '-')}"
    return _row([
        ("user", rng.choice([
            f"Find a {item} online, open the product page, and tell me its price and material.",
            f"Look up a {item} on the web, then read the product page for its price and material.",
            f"I need a {item}: search for it, open the top page, and report the price and material.",
        ])),
        ("assistant", _env("search_web", {"query": item, "limit": 1})),
        ("user", f"Tool result for search_web: {item} at {site} for ${price}"),
        ("assistant", _env("read_url_content", {"url": url, "mode": "main"})),
        ("user", "Tool result: error - page not found (404). No data was returned."),
        ("assistant", _env("web_fetch", {"url": url})),
        ("user", f"Tool result for web_fetch: product page confirms {item} priced at ${price} with free shipping"),
        ("assistant", f"The read failed with a 404, so I fetched the page directly instead. It lists the {item} at ${price} with free shipping."),
    ], "multi_turn_memory")


def ask_then_chain(rng: random.Random) -> dict:
    item, price = rng.choice(ITEMS)
    first = rng.choice([
        "I need a gift for my sister. Can you find something nice online?",
        "I'm furnishing my balcony. Find me something useful online.",
        "Help me shop: I need a present for a friend.",
    ])
    return _row([
        ("user", first),
        ("assistant", "What item should I search for, and how many results should I show?"),
        ("user", f"A {item}, showing at most 2 results."),
        ("assistant", _env("search_web", {"query": item, "limit": 2})),
        ("user", f"Tool result for search_web: {item} listed at ${price}; a similar one at ${price + 6}"),
        ("assistant", f"The {item} is listed at ${price}."),
    ], "multi_turn_memory")


def write_then_verify(rng: random.Random) -> dict:
    name = rng.choice(NOTE_NAMES)
    content = NOTE_CONTENTS[NOTE_NAMES.index(name)]
    return _row([
        ("user", rng.choice([
            f"Save a note named '{name}' with this content: {content}",
            f"Please store this in a note called '{name}': {content}",
        ])),
        ("assistant", _env("notes_write", {"name": name, "content": content})),
        ("user", f"Tool result for notes_write: saved note '{name}'"),
        ("assistant", _env("notes_read", {"name": name})),
        ("user", f"Tool result for notes_read: {content}"),
        ("assistant", f"Saved and verified: your '{name}' note now reads: {content}"),
    ], "multi_part")


def search_compare(rng: random.Random) -> dict:
    (item_a, price_a), (item_b, price_b) = rng.sample(ITEMS, 2)
    cheaper, diff = (item_a, price_b - price_a) if price_a < price_b else (item_b, price_a - price_b)
    return _row([
        ("user", f"Compare prices: search for a {item_a} and a {item_b}, then tell me which is cheaper and by how much."),
        ("assistant", _env("search_web", {"query": item_a, "limit": 1})),
        ("user", f"Tool result for search_web: {item_a} listed at ${price_a}"),
        ("assistant", _env("search_web", {"query": item_b, "limit": 1})),
        ("user", f"Tool result for search_web: {item_b} listed at ${price_b}"),
        ("assistant", f"The {cheaper} is cheaper by ${diff} (${price_a} vs ${price_b})."),
    ], "multi_part")


BUILDERS = [(chain3_error, 20), (ask_then_chain, 20),
            (write_then_verify, 20), (search_compare, 20)]


def make_rows(seed: int = 38) -> list[dict]:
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
    ap.add_argument("--seed", type=int, default=38)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "agentic_v3.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier20")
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
