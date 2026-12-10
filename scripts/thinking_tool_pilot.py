#!/usr/bin/env python3
"""Thinking-mode tool rows: short plan trace, then the exact envelope.

Agentic harnesses enable thinking while driving tool calls. Our tool rows
teach immediate envelope emission under a closed think block; under an
open think they must emit a BRIEF plan and then the envelope instead of
narrating at length (probe 2026-12-11: control burned 384 tokens thinking
about searching and never called the tool). These rows reuse the selfgen
tool prompts with a 1-2 sentence plan trace per tool, verified by the
strict schema checker on the post-think envelope.

    python scripts/thinking_tool_pilot.py [--seed 21] [--per-tool 10]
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

from scripts.selfgen_pilot import make_tool_prompts  # noqa: E402
from scripts.tool_schemas import validate_tool_call  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

TRACES = {
    "search_web": [
        "The user wants a web search. I will emit a search_web call with the requested query and limit.",
        "A search is needed here. I will call search_web with the query from the request and the stated limit.",
    ],
    "read_url_content": [
        "The user wants a page read. I will emit a read_url_content call with the given URL and mode.",
        "I need the content of that URL. I will call read_url_content in the requested mode.",
    ],
    "find_text_in_url_content": [
        "The user wants a phrase located on a page. I will emit a find_text_in_url_content call with the URL and phrase.",
        "I will search the page text by calling find_text_in_url_content with the given URL and query.",
    ],
    "summarize_url_content": [
        "The user wants a focused summary. I will emit a summarize_url_content call with the URL and objective.",
        "I will summarize that page by calling summarize_url_content with the URL and the stated objective.",
    ],
    "web_fetch": [
        "The user wants a page fetched. I will emit a web_fetch call with the given URL.",
        "I will fetch that URL directly with a web_fetch call.",
    ],
    "notes_read": [
        "The user wants a note read. I will emit a notes_read call with the note name.",
        "I will open that note by calling notes_read with its name.",
    ],
    "notes_write": [
        "The user wants a note saved. I will emit a notes_write call with the name and content given.",
        "I will save the note by calling notes_write with the stated name and content.",
    ],
    "memory_recall": [
        "The user is asking from memory. I will emit a memory_recall call with the query.",
        "I will check memory by calling memory_recall with the requested topic.",
    ],
    "memory_remember": [
        "The user wants a fact remembered. I will emit a memory_remember call with that fact.",
        "I will store the fact by calling memory_remember with the given statement.",
    ],
    "current_time": [
        "The user asks for the current time. I will emit a current_time call with no arguments.",
        "I will get the clock by calling current_time with empty arguments.",
    ],
}


def make_rows(seed: int = 21, per_tool: int = 10) -> list[dict]:
    rng = random.Random(seed + 999)
    prompts = make_tool_prompts(seed=seed, per_tool=per_tool)
    rows = []
    for item in prompts:
        envelope = json.dumps({"tool": item["tool"], "arguments": item["arguments"]},
                              ensure_ascii=False)
        validate_tool_call(json.loads(envelope))
        trace = rng.choice(TRACES[item["tool"]])
        text = (
            f"<|im_start|>user\n{item['prompt']}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n{trace}\n</think>\n\n{envelope}<|im_end|>"
        )
        rows.append({"text": text, "section": "tools", "slice": "tool_valid",
                     "source": "thinking-tool-v1", "license": "original",
                     "tool": item["tool"]})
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
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--per-tool", type=int, default=10)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "thinking_tool_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed, args.per_tool)
    seen = load_seen(ROOT / "data" / "final_tier9")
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
