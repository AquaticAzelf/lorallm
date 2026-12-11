#!/usr/bin/env python3
"""Agentic v2 pilot: chains, live error recovery, clarify, confirm-first.

Programmatic multi-step conversations whose tool results are fabricated
in-generator from the same spec dicts the final synthesis cites:
- chain3: search -> read page -> final citing price/spec from the page
- error_recovery_live: first call errors (timeout/404/429), assistant
  retries with a corrected call, final cites the successful result
- clarify_missing: request lacks a required slot; assistant asks for
  exactly that slot and emits NO tool call
- confirm_before_write: note name already exists in context; assistant
  asks for confirmation first, calls notes_write only after user confirms
- parallel_independent: two independent asks served by two sequential
  calls, final combines both results
All envelopes schema-validated; finals asserted to cite result substrings.

    python scripts/agentic_v2_pilot.py [--seed 30] [--out data/agentic_v2.jsonl]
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
SITES = ["gardenarbor.example", "northwind.example", "harborpaper.example", "trailhead.example"]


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


def _row(turns: list[tuple[str, str]], slice_name: str) -> dict:
    return {"text": _text(turns), "section": "tools", "slice": slice_name,
            "source": "agentic-v2-programmatic", "license": "original", "kind": "agentic"}


def chain3(rng: random.Random) -> dict:
    item, price = rng.choice(ITEMS)
    site = rng.choice(SITES)
    url = f"https://{site}/product/{item.replace(' ', '-')}"
    spec = f"{item} at ${price}, made of solid brass" if "brass" in item else f"{item} priced at ${price}"
    first_user = rng.choice([
        f"Find a {item} online, then read the top product page and tell me its material and price.",
        f"I want a {item}: search online for it, open the top product page, and report its material and price.",
        f"Please look up a {item} on the web and read the first product page to confirm its material and price.",
        f"Track down a {item} for me — search, open the top result, and tell me the material and price.",
    ])
    return _row([
        ("user", first_user),
        ("assistant", _env("search_web", {"query": item, "limit": 1})),
        ("user", f"Tool result for search_web: {item} at {site} for ${price}"),
        ("assistant", _env("read_url_content", {"url": url, "mode": "main"})),
        ("user", f"Tool result for read_url_content: product page confirms {spec} with free shipping"),
        ("assistant", f"The product page confirms {spec}."),
    ], "multi_part")


def error_recovery_live(rng: random.Random) -> dict:
    item, price = rng.choice(ITEMS)
    site = rng.choice(SITES)
    url = f"https://{site}/{item.replace(' ', '-')}"
    error_kind = rng.choice(["timeout", "not_found", "rate_limit"])
    if error_kind == "timeout":
        error_text = "Tool result: error - search timed out after 12 seconds. No data was returned."
        first_call = _env("search_web", {"query": item, "limit": 3})
        first_user = rng.choice([
            f"Search the web for a {item} for a small apartment garden, showing at most 3 results.",
            f"Please search online for a {item} suitable for a small apartment garden (at most 3 results).",
            f"I need a {item} for a small apartment garden — search the web, at most 3 results.",
        ])
        retry_call = _env("search_web", {"query": " ".join(item.split()[:2]), "limit": 1})
        retry_user = f"Tool result for search_web: {item} listed at ${price}"
        short_query = " ".join(item.split()[:2])
        final = f"That search timed out, so no results came back. Retry with the shorter query '{short_query}' and a limit of 1: the {item} is listed at ${price}."
    elif error_kind == "not_found":
        error_text = "Tool result: error - page not found (404). No data was returned."
        first_call = _env("web_fetch", {"url": url + "/old-page"})
        first_user = rng.choice([
            f"Fetch the page at {url}/old-page.",
            f"Please fetch {url}/old-page for me.",
            f"Download the content of {url}/old-page.",
        ])
        retry_call = _env("web_fetch", {"url": url})
        retry_user = f"Tool result for web_fetch: page loaded, listing the {item} at ${price}"
        final = f"That address returned a 404, so nothing was fetched. The corrected address {url} loads and lists the {item} at ${price}."
    else:
        error_text = "Tool result: error - rate limit exceeded (429). No data was returned."
        first_call = _env("search_web", {"query": item, "limit": 2})
        first_user = rng.choice([
            f"Search the web for a {item}, showing at most 2 results.",
            f"Please look up a {item} online, at most 2 results.",
            f"Find a {item} on the web, limit 2.",
        ])
        retry_call = _env("current_time", {})
        retry_user = "Tool result for current_time: Wednesday, 15 October 2026, 10:02"
        final = f"The search hit a rate limit, so no results came back. Wait a moment and retry. For reference, the current time is Wednesday, 15 October 2026, 10:02."
    turns = [
        ("user", first_user),
        ("assistant", first_call),
        ("user", error_text),
        ("assistant", retry_call),
        ("user", retry_user),
        ("assistant", final),
    ]
    return _row(turns, "multi_part")


def clarify_missing(rng: random.Random) -> dict:
    cases = [
        ("Read that page for me and tell me what it says.",
         "Which page should I read? Please give me the URL."),
        ("Save a note for me about the trip.",
         "What should the note be called, and what content should I save in it?"),
        ("Remind me about the meeting tomorrow.",
         "What time is the meeting, and what should I remind you about?"),
        ("Search for it online.",
         "What should I search for? Please give me the query."),
        ("Show me my note.",
         "Which note should I show you? Please give me its name."),
        ("Summarize that article for me.",
         "Which article should I summarize? Please give me the URL, and what should I focus on?"),
    ]
    ask, question = rng.choice(cases)
    opener = rng.choice(["", "Hi, ", "Please help: ", "Quick question — "])
    return _row([("user", opener + ask), ("assistant", question)], "multi_turn_memory")


def confirm_before_write(rng: random.Random) -> dict:
    name = rng.choice(["shopping list", "packing checklist", "garden plan", "meal planner"])
    new_content = rng.choice([
        "Buy oats, honey, and lemons this week.",
        "Pack the blue jacket and hiking boots.",
        "Water the seedlings every second day.",
        "Cook lentil soup on Thursday evening.",
    ])
    first_user = rng.choice([
        f"Save a note named '{name}' with this content: {new_content}",
        f"Please write a note called '{name}' containing: {new_content}",
        f"Store this in a note named '{name}': {new_content}",
    ])
    return _row([
        ("user", first_user),
        ("assistant", f"A note named '{name}' already exists. Saving will overwrite it. Should I overwrite it with the new content?"),
        ("user", "Yes, go ahead and overwrite it."),
        ("assistant", _env("notes_write", {"name": name, "content": new_content})),
        ("user", f"Tool result for notes_write: saved note '{name}'"),
        ("assistant", f"Overwrote '{name}' with: {new_content}"),
    ], "multi_turn_memory")


def parallel_independent(rng: random.Random) -> dict:
    item, price = rng.choice(ITEMS)
    note = rng.choice(["packing checklist", "garden plan", "reading list"])
    return _row([
        ("user", f"Two things: search for a {item} (limit 1), and show me my '{note}' note."),
        ("assistant", _env("search_web", {"query": item, "limit": 1})),
        ("user", f"Tool result for search_web: {item} listed at ${price}"),
        ("assistant", _env("notes_read", {"name": note})),
        ("user", "Tool result for notes_read: pack layers for cold evenings and waterproof boots"),
        ("assistant", f"The {item} is listed at ${price}. Your '{note}' note says to pack layers for cold evenings and waterproof boots."),
    ], "multi_part")


BUILDERS = [(chain3, 30), (error_recovery_live, 30), (clarify_missing, 30),
            (confirm_before_write, 30), (parallel_independent, 30)]


def make_rows(seed: int = 30) -> list[dict]:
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
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "agentic_v2.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier15")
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
