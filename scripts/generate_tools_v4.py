"""Generate the v4 tools chunk (3,500 rows) from the real 10-tool catalogue.

No general replay: canonical calls, near-pairs, clarification and no-tool
prompts only. Every row is validated against the catalogue envelope.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v4_config import load_dataset_v4_config  # noqa: E402
from scripts.generate_tools_v2 import (  # noqa: E402
    CANONICAL,
    CLARIFY,
    MODES,
    _call,
    _row,
    _unused_general,
    validate_tool_row,
)
from scripts.generate_tools_v3 import NEAR_PAIRS  # noqa: E402

OUT_PATH = ROOT / "data" / "persona_v4" / "tools.jsonl"

URLS = [f"https://example.org/page-{i}" for i in range(1, 26)]
QUERIES = [
    "local weather", "best budget laptop", "renewable energy news",
    "cheap flights", "python tutorial", "book recommendations",
    "train times", "healthy dinner ideas", "current news", "phone reviews",
    "electric cars", "home workout", "travel insurance", "coffee brewing",
    "space news", "budget hotels", "language learning", "garden herbs",
    "running shoes", "board games",
]
NAMES = [f"note-{i}.md" for i in range(1, 21)]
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
    "the anniversary is in May", "Azelf takes coffee black",
    "the printer needs paper", "the plants need water",
    "the train is at nine", "the passport expires soon",
    "the recipe needs eggs", "the camera battery is low",
    "the meeting moved to Thursday", "the parcel arrived",
    "the keys are on the hook", "the milk is in the fridge",
]
OBJECTIVES = ["the main claim", "the key findings", "the action items",
              "the summary", "the risks", "the timeline", "the costs"]

TIME_CORES = [
    "What time is it?", "What's the time?", "Tell me the current time.",
    "Do you know the time?", "What time is it now?", "Could you check the time?",
    "What's the date and time?", "Give me the current time.",
    "Time check, please.", "What time do we have?",
]
TIME_PREFIXES = [
    "", "Quick — ", "Hey, ", "Kokomi, ", "Just checking: ", "One thing: ",
    "Before we start, ", "Tell me, ", "For the record, ", "Sorry to ask, ",
    "One more thing: ", "Can you tell me, ", "I need to know: ", "Right now, ",
    "For my notes, ", "No rush, ", "Whenever you can, ", "Please, ",
    "I wonder, ", "Let's check: ", "Small question: ", "Actually, ",
    "Wait, ", "One quick one: ", "Just one: ", "May I ask, ",
]
CANONICAL_PER_TOOL = 260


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
        templates = [prefix + core for core in TIME_CORES for prefix in TIME_PREFIXES]
    return list(_expand(templates, _args_for(tool)))


def _expand(templates, args_list):
    for template, args in product(templates, args_list):
        yield template.format(**args), args


def canonical_rows() -> list[dict]:
    rows = []
    for tool in CANONICAL:
        pairs = _pairs(tool)
        if len(pairs) < CANONICAL_PER_TOOL:
            raise SystemExit(f"{tool}: {len(pairs)} pairs < {CANONICAL_PER_TOOL}")
        for user, args in pairs[:CANONICAL_PER_TOOL]:
            rows.append(_row(user, _call(tool, args), "canonical"))
    return rows


def near_pair_rows() -> list[dict]:
    rows = []
    for url_index, url in enumerate(URLS):
        for template_index in range(6):
            query = QUERIES[(url_index * 6 + template_index) % len(QUERIES)]
            find_template = NEAR_PAIRS["find_text_in_url_content"][template_index]
            rows.append(_row(find_template.format(url=url, query=query),
                             _call("find_text_in_url_content", {"url": url, "query": query}),
                             "near_pairs"))
            read_template = NEAR_PAIRS["read_url_content"][template_index]
            rows.append(_row(read_template.format(url=url),
                             _call("read_url_content", {"url": url, "mode": MODES[template_index % 2]}),
                             "near_pairs"))
            fetch_template = NEAR_PAIRS["web_fetch"][template_index]
            rows.append(_row(fetch_template.format(url=url),
                             _call("web_fetch", {"url": url}), "near_pairs"))
            summary_template = NEAR_PAIRS["summarize_url_content"][template_index]
            rows.append(_row(summary_template.format(url=url),
                             _call("summarize_url_content", {
                                 "url": url,
                                 "objective": OBJECTIVES[template_index % len(OBJECTIVES)],
                             }), "near_pairs"))
    return rows


def clarification_rows() -> list[dict]:
    rows = []
    suffixes = (
        "", " Please.", " I need one detail first.", " Could you ask me?",
        " One question first.", " Help me fill it in.", " Ask me first.",
        " What do you need?", " Tell me what to use.", " One detail, please.",
    )
    for tool, (answer, prompts) in CLARIFY.items():
        for prompt in prompts:
            for suffix in suffixes:
                rows.append(_row(prompt + suffix, answer, "clarification"))
    return rows


def no_tool_rows() -> list[dict]:
    spare = _unused_general(240, 0)
    if len(spare) < 200:
        raise SystemExit(f"no-tool pool short: {len(spare)}")
    return [{**row, "category": "tool_calls", "slice": "no_tool_direct"}
            for row in spare[:200]]


def build() -> list[dict]:
    cfg = load_dataset_v4_config()
    rows = (canonical_rows() + near_pair_rows() + clarification_rows()
            + no_tool_rows())
    seen: set[str] = set()
    unique: list[dict] = []
    for row in rows:
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        unique.append(row)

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