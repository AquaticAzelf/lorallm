"""Generate the v3 tool chunk (2,900 rows) against the real 10-tool catalog.

Reuses the v2 catalogue, envelope builder, validator and unused-general pool,
but expands the argument pools and adds distinct near-pair phrasings so the
per-slice targets survive deduplication. Every row ends in exactly one
<|im_end|>; tool rows carry exactly one JSON envelope and nothing after it.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v3_config import load_dataset_v3_config  # noqa: E402
from scripts.generate_tools_v2 import (  # noqa: E402
    CANONICAL,
    CLARIFY,
    MODES,
    _call,
    _expand,
    _row,
    _unused_general,
    validate_tool_row,
)

OUT_PATH = ROOT / "data" / "persona_v3" / "tools.jsonl"
GENERAL_V3 = ROOT / "data" / "general_v3" / "curated.jsonl"

URLS = [f"https://example.org/page-{i}" for i in range(1, 21)]
QUERIES = [
    "local weather", "best budget laptop", "renewable energy news",
    "cheap flights", "python tutorial", "book recommendations",
    "train times", "healthy dinner ideas", "current news", "phone reviews",
    "electric cars", "home workout", "travel insurance", "coffee brewing",
    "space news", "budget hotels", "language learning", "garden herbs",
    "running shoes", "board games",
]
NAMES = [
    "groceries.md", "ideas.md", "project.md", "meeting.md", "reading.md",
    "recipes.md", "budget.md", "travel.md", "health.md", "contacts.md",
]
CONTENTS = [
    "buy milk and bread", "call the dentist", "finish the report",
    "book the train", "water the plants", "renew the passport",
    "email the landlord", "order new pens", "plan the weekend",
    "check the invoice",
]
FACTS = [
    "Azelf prefers oat milk", "the project codename is Nimbus",
    "the meeting is on Friday", "the spare key is in the drawer",
    "Azelf likes jasmine tea", "the wifi password changed",
    "the library books are due Monday", "the car needs an MOT",
    "the wedding anniversary is in May", "Azelf takes coffee black",
]
OBJECTIVES = ["the main claim", "the key findings", "the action items",
              "the summary", "the risks", "the timeline", "the costs"]

CANONICAL_COUNTS = {
    "search_web": 100,
    "read_url_content": 95,
    "find_text_in_url_content": 95,
    "summarize_url_content": 95,
    "web_fetch": 85,
    "notes_read": 75,
    "notes_write": 75,
    "memory_recall": 80,
    "memory_remember": 80,
    "current_time": 20,
}

# Generate a few extra rows per slice so dedup/curation cannot leave a target short.
CANONICAL_BUFFER = 3
ARG_VARIANT_PER_TOOL = 40

NEAR_PAIRS = {
    "read_url_content": [
        "Read {url} and give me the text.",
        "Open {url} and read the article.",
        "Pull the text from {url}.",
        "Read the whole page at {url}.",
        "Open {url} for reading.",
        "Read everything on {url}.",
    ],
    "web_fetch": [
        "Render {url} in the browser.",
        "Render the page {url} fully.",
        "Load the rendered site at {url}.",
        "Show me {url} as rendered.",
        "Browser-render {url}.",
        "Render {url} so scripts run.",
    ],
    "summarize_url_content": [
        "Condense {url} into a few lines.",
        "Give me the short version of {url}.",
        "Sum up {url} for me.",
        "Boil {url} down to its points.",
        "Give {url} a short summary.",
        "Reduce {url} to a paragraph.",
    ],
    "find_text_in_url_content": [
        "Does {url} contain '{query}'?",
        "Scan {url} for '{query}'.",
        "Locate '{query}' on {url}.",
        "Search {url} for the text '{query}'.",
        "Where is '{query}' in {url}?",
        "Check whether {url} has '{query}'.",
    ],
}


def _args_for(tool: str) -> list[dict]:
    return {
        "search_web": [{"query": q, "limit": n} for q in QUERIES for n in (3, 5, 10)],
        "read_url_content": [{"url": u, "mode": m} for u in URLS for m in MODES],
        "find_text_in_url_content": [{"url": u, "query": q} for u in URLS for q in QUERIES],
        "summarize_url_content": [{"url": u, "objective": o} for u in URLS for o in OBJECTIVES],
        "web_fetch": [{"url": u} for u in URLS],
        "notes_read": [{"name": n} for n in NAMES],
        "notes_write": [{"name": n, "content": c} for n in NAMES for c in CONTENTS],
        "memory_recall": [{"query": q} for q in QUERIES],
        "memory_remember": [{"fact": f} for f in FACTS],
        "current_time": [{}],
    }[tool]


def _pairs(tool: str):
    templates = list(CANONICAL[tool][1])
    if tool == "current_time":
        templates += [
            "Could you check the clock?",
            "What's the clock say?",
            "Time and date, please.",
            "Do you have the time?",
            "Give me the local time.",
            "What's today's date and time?",
        ]
    return list(_expand(templates, _args_for(tool)))


def canonical_rows() -> list[dict]:
    rows = []
    for tool, count in CANONICAL_COUNTS.items():
        pairs = _pairs(tool)
        need = count + CANONICAL_BUFFER
        if len(pairs) < need:
            raise SystemExit(f"{tool}: {len(pairs)} canonical pairs < {need}")
        for user, args in pairs[:need]:
            rows.append(_row(user, _call(tool, args), "canonical"))
    return rows


def arg_variant_rows() -> list[dict]:
    rows = []
    for tool, count in CANONICAL_COUNTS.items():
        pairs = _pairs(tool)[count + CANONICAL_BUFFER:]
        if len(pairs) < ARG_VARIANT_PER_TOOL:
            raise SystemExit(f"{tool}: {len(pairs)} arg-variant pairs < {ARG_VARIANT_PER_TOOL}")
        for user, args in pairs[:ARG_VARIANT_PER_TOOL]:
            rows.append(_row(user, _call(tool, args), "arg_variants"))
    return rows


def near_pair_rows() -> list[dict]:
    rows = []
    for url_index, url in enumerate(URLS):
        for template_index in range(6):
            query = QUERIES[(url_index * 6 + template_index) % len(QUERIES)]
            find_template = NEAR_PAIRS["find_text_in_url_content"][template_index]
            rows.append(_row(
                find_template.format(url=url, query=query),
                _call("find_text_in_url_content", {"url": url, "query": query}),
                "near_pairs",
            ))
            read_template = NEAR_PAIRS["read_url_content"][template_index]
            rows.append(_row(
                read_template.format(url=url),
                _call("read_url_content", {"url": url, "mode": MODES[template_index % 2]}),
                "near_pairs",
            ))
            fetch_template = NEAR_PAIRS["web_fetch"][template_index]
            rows.append(_row(
                fetch_template.format(url=url),
                _call("web_fetch", {"url": url}),
                "near_pairs",
            ))
            summary_template = NEAR_PAIRS["summarize_url_content"][template_index]
            rows.append(_row(
                summary_template.format(url=url),
                _call("summarize_url_content", {
                    "url": url,
                    "objective": OBJECTIVES[template_index % len(OBJECTIVES)],
                }),
                "near_pairs",
            ))
    return rows


def clarification_rows() -> list[dict]:
    rows = []
    suffixes = (
        "", " Please.", " I need one detail first.", " Could you ask me?",
        " One question first.", " Help me fill it in.", " Ask me first.",
        " What do you need?", " Tell me what to use.", " One detail, please.",
        " Just ask first.", " I'll wait for your question.",
        " One thing first.", " Ask me what I need.", " Tell me the specifics.",
    )
    for tool, (answer, prompts) in CLARIFY.items():
        for prompt in prompts:
            for suffix in suffixes:
                rows.append(_row(prompt + suffix, answer, "clarification"))
    return rows


def general_rows() -> list[dict]:
    spare = _unused_general(1400, 0)
    if len(spare) < 950:
        raise SystemExit(f"unused general short for tools: {len(spare)}")
    no_tool = spare[:450]
    replay = spare[450:950]
    rows = []
    for row in no_tool:
        rows.append({**row, "category": "tool_calls", "slice": "no_tool_direct"})
    for row in replay:
        rows.append({**row, "category": "tool_calls", "slice": "general_replay"})
    return rows


def build() -> list[dict]:
    cfg = load_dataset_v3_config()
    rows = canonical_rows() + near_pair_rows() + arg_variant_rows()
    rows += clarification_rows() + general_rows()

    # Deduplicate within the chunk and against the v3 general chunk.
    general_texts = set()
    if GENERAL_V3.exists():
        general_texts = {
            json.loads(line)["text"]
            for line in GENERAL_V3.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    seen: set[str] = set()
    unique: list[dict] = []
    for row in rows:
        if row["text"] in seen or row["text"] in general_texts:
            continue
        seen.add(row["text"])
        unique.append(row)

    # Enforce the exact configured slice counts.
    targets = cfg["tool_slices"]
    buckets: dict[str, list[dict]] = {}
    for row in unique:
        buckets.setdefault(row["slice"], []).append(row)
    final: list[dict] = []
    for slice_name, count in targets.items():
        pool = buckets.get(slice_name, [])
        if len(pool) < count:
            raise SystemExit(f"tool slice {slice_name}: {len(pool)}/{count}")
        final.extend(pool[:count])

    if len(final) != cfg["counts"]["tools"]:
        raise SystemExit(f"tool total: {len(final)}")
    for row in final:
        if not validate_tool_row(row["text"]):
            raise SystemExit(f"invalid tool row: {row['text'][:120]}")
    return final


def main() -> None:
    rows = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"WROTE {len(rows)} -> {OUT_PATH}")


if __name__ == "__main__":
    main()