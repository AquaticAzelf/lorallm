"""Generate the v2 tool chunk (2,400 rows) against the real 10-tool catalog.

Every row is one assistant message, then exactly one <|im_end|>.  Tool rows
carry exactly one JSON envelope and nothing after it.  No multi-call chains,
no synthetic follow-up turns.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.assemble import render_qwen35  # noqa: E402
from scripts.dataset_v2_config import load_dataset_v2_config  # noqa: E402
from scripts.generate_persona import TOOL_SCHEMAS, validate_tool_call  # noqa: E402

OUT = ROOT / "data" / "persona_v2" / "tools.jsonl"
RAW_GENERAL = ROOT / "data" / "general_v2" / "raw" / "all.jsonl"
CURATED_GENERAL = ROOT / "data" / "general_v2" / "curated.jsonl"

URLS = [f"https://example.org/page-{i}" for i in range(1, 11)]
QUERIES = [
    "local weather", "best budget laptop", "renewable energy news",
    "cheap flights", "python tutorial", "book recommendations",
    "train times", "healthy dinner ideas", "current news", "phone reviews",
]
NAMES = ["groceries.md", "ideas.md", "project.md", "meeting.md", "reading.md"]
CONTENTS = [
    "buy milk and bread", "call the dentist", "finish the report",
    "book the train", "water the plants",
]
FACTS = [
    "Azelf prefers oat milk", "the project codename is Nimbus",
    "the meeting is on Friday", "the spare key is in the drawer",
    "Azelf likes jasmine tea",
]
OBJECTIVES = ["the main claim", "the key findings", "the action items", "the summary", "the risks"]
MODES = ["main", "full"]


def _call(tool: str, args: dict) -> str:
    call = {"tool": tool, "arguments": args}
    validate_tool_call(call)
    return json.dumps(call, sort_keys=True, separators=(", ", ": "))


def _row(user: str, assistant: str, slice_name: str) -> dict:
    text = render_qwen35([
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ])
    return {"text": text, "category": "tool_calls", "slice": slice_name}


def _expand(templates, args_list):
    for template, args in product(templates, args_list):
        yield template.format(**args), args


# --- canonical -------------------------------------------------------------

CANONICAL = {
    "search_web": (70, [
        "Search the web for {query}.", "Look up {query} online.",
        "Web search: {query}.", "Find information about {query}.",
        "Search online for {query}.", "Can you search for {query}?",
        "Please look up {query} on the web.", "Run a web search for {query}.",
        "Find me sources on {query}.", "Look up {query} and give me the top results.",
        "Search for {query} with a limit of {limit}.",
        "Web search {query}, {limit} results.",
        "I need information on {query} — search online.",
        "Search the web for {query} and keep it to {limit} results.",
    ], [{"query": q, "limit": n} for q, n in zip(QUERIES[:5], [3, 5, 10, 3, 5])]),

    "read_url_content": (75, [
        "Read this page: {url}.", "Open the URL {url}.",
        "Read the page at {url}.", "Can you read {url}?",
        "Fetch and read {url}.", "Read {url} in {mode} mode.",
        "Give me the contents of {url}.", "Open {url} and read it.",
        "Read the article at {url}.", "Please read this link: {url}.",
        "Load {url} for me.", "Read {url} — {mode} mode is fine.",
        "Open this page and tell me what it says: {url}.",
        "Read {url} and keep the full text.", "Check what is on {url}.",
    ], [{"url": u, "mode": m} for u, m in list(zip(URLS[:5], MODES * 3))[:5]]),

    "find_text_in_url_content": (75, [
        "Find '{query}' in {url}.", "Search {url} for '{query}'.",
        "Look for '{query}' on this page: {url}.",
        "Does {url} mention '{query}'?",
        "Find the text '{query}' in {url}.",
        "Check {url} for '{query}'.", "Locate '{query}' in the page {url}.",
        "Search this page for '{query}': {url}.",
        "Find '{query}' on the page at {url}.",
        "Scan {url} for '{query}'.", "Where does {url} mention '{query}'?",
        "Look up '{query}' inside {url}.",
        "Find '{query}' in this link: {url}.",
        "Search within {url} for '{query}'.", "Locate '{query}' on {url}.",
    ], [{"url": u, "query": q} for u, q in zip(URLS[:5], QUERIES[:5])]),

    "summarize_url_content": (75, [
        "Summarize this page: {url}.", "Summarize {url} for me.",
        "Give me a summary of {url}.", "Summarize {url} focusing on {objective}.",
        "What is {url} about? Summarize it.",
        "Condense the page at {url}.",
        "Summarize the article at {url}.",
        "Tell me the key points of {url}.",
        "Summarize {url} in a few lines.",
        "Give me the gist of {url}.",
        "Summarize this link for {objective}: {url}.",
        "Read and summarize {url}.",
        "Make a short summary of {url}.",
        "Summarize {url} with an eye on {objective}.",
        "What are the main points of {url}?",
    ], [{"url": u, "objective": o} for u, o in zip(URLS[:5], OBJECTIVES)]),

    "web_fetch": (75, [
        "Render this site: {url}.", "Can you render the page at {url}?",
        "Render the site {url}.", "Please render this page: {url}.",
        "Load the rendered version of {url}.",
        "Fetch the rendered page at {url}.",
        "Render {url} for me.", "Open the rendered site {url}.",
        "I need the rendered content of {url}.",
        "Render this URL: {url}.", "Get the rendered page {url}.",
        "Show me the rendered version of {url}.",
        "Render the page {url} and give me the text.",
        "Use the browser on {url}.", "Render {url} so I can see it.",
    ], [{"url": u} for u in URLS[:5]]),

    "notes_read": (65, [
        "Read my note {name}.", "Open the note {name}.",
        "What is in {name}?", "Show me the note {name}.",
        "Read the note called {name}.", "Open my notes file {name}.",
        "What does {name} say?", "Pull up {name}.",
        "Read {name} for me.", "Check my note {name}.",
        "Open {name} and read it.", "What did I write in {name}?",
        "Show me what is in {name}.",
    ], [{"name": n} for n in NAMES]),

    "notes_write": (65, [
        "Save a note called {name}: {content}.",
        "Write {content} to {name}.",
        "Add {content} to the note {name}.",
        "Save {content} in {name}.",
        "Put this in {name}: {content}.",
        "Write a note {name} with {content}.",
        "Note down {content} in {name}.",
        "Create {name} and write {content}.",
        "Save this to {name}: {content}.",
        "Add a line to {name}: {content}.",
        "Write it down in {name}: {content}.",
        "Store {content} under {name}.",
        "Keep {content} in the file {name}.",
    ], [{"name": n, "content": c} for n, c in zip(NAMES, CONTENTS)]),

    "memory_recall": (70, [
        "Do you remember {query}?", "What do you recall about {query}?",
        "Recall {query} for me.", "What do you know about {query}?",
        "Can you remember {query}?", "Bring up {query}.",
        "What did I say about {query}?", "Search your memory for {query}.",
        "Do you have anything on {query}?", "Recall what I told you about {query}.",
        "What is in your memory about {query}?", "Remember anything about {query}?",
        "Pull up what you know about {query}.", "Check your memory for {query}.",
    ], [{"query": q} for q in QUERIES[:5]]),

    "memory_remember": (70, [
        "Remember that {fact}.", "Keep in mind that {fact}.",
        "Note that {fact}.", "Don't forget that {fact}.",
        "Store this: {fact}.", "Remember: {fact}.",
        "Make a note that {fact}.", "Save this fact: {fact}.",
        "Keep this in memory: {fact}.", "I want you to remember that {fact}.",
        "Add this to memory: {fact}.", "Hold on to this: {fact}.",
        "Remember this for later: {fact}.", "Note it down: {fact}.",
    ], [{"fact": f} for f in FACTS]),

    "current_time": (60, [
        f"{prefix}{core}"
        for core in [
            "What time is it?", "What's the time?", "Tell me the current time.",
            "Do you know the time?", "What time is it now?", "Could you check the time?",
            "What's the date and time?", "Give me the current time.",
            "Time check, please.", "What time do we have?",
        ]
        for prefix in ["", "Quick — ", "Hey, ", "Kokomi, ", "Just checking: ", "One thing: "]
    ], [{}]),
}


def canonical_rows() -> list[dict]:
    rows = []
    for tool, (count, templates, args_list) in CANONICAL.items():
        pairs = list(_expand(templates, args_list))
        if len(pairs) < count:
            raise SystemExit(f"{tool}: {len(pairs)} canonical pairs < {count}")
        for user, args in pairs[:count]:
            rows.append(_row(user, _call(tool, args), "canonical"))
    return rows


# --- near pairs ------------------------------------------------------------

def near_pair_rows() -> list[dict]:
    rows = []
    combos = [(u, q) for u in URLS for q in QUERIES]
    if len(combos) < 100:
        raise SystemExit("near-pair combos short")
    for url, query in combos[:100]:
        rows.append(_row(f"Read this page: {url}.", _call("read_url_content", {"url": url, "mode": "main"}), "near_pairs"))
        rows.append(_row(f"Render this page: {url}.", _call("web_fetch", {"url": url}), "near_pairs"))
        rows.append(_row(f"Summarize this page for me: {url}.", _call("summarize_url_content", {"url": url, "objective": "the main claim"}), "near_pairs"))
        rows.append(_row(f"Find '{query}' in this page: {url}.", _call("find_text_in_url_content", {"url": url, "query": query}), "near_pairs"))
    return rows


# --- argument variants -----------------------------------------------------

def arg_variant_rows() -> list[dict]:
    rows = []
    specs = {
        "search_web": ("Search for {query} with limit {limit}.", [{"query": q, "limit": n} for q in QUERIES for n in (3, 5, 10)][:30]),
        "read_url_content": ("Read {url} in {mode} mode.", [{"url": u, "mode": m} for u, m in list(product(URLS, MODES)) * 2][:30]),
        "find_text_in_url_content": ("Find '{query}' in {url}.", [{"url": u, "query": q} for u, q in product(URLS, QUERIES)][:30]),
        "summarize_url_content": ("Summarize {url} for {objective}.", [{"url": u, "objective": o} for u, o in product(URLS, OBJECTIVES)][:30]),
        "web_fetch": ("Render {url}.", [{"url": u} for u in URLS for _ in range(3)][:30]),
        "notes_read": ("Open the note {name}.", [{"name": n} for n in NAMES for _ in range(6)][:30]),
        "notes_write": ("Write {content} to {name}.", [{"name": n, "content": c} for n, c in list(product(NAMES, CONTENTS)) * 2][:30]),
        "memory_recall": ("Recall {query}.", [{"query": q} for q in QUERIES for _ in range(3)][:30]),
        "memory_remember": ("Remember that {fact}.", [{"fact": f} for f in FACTS for _ in range(6)][:30]),
        "current_time": ("Tell me the time, variation {n}.", [{} for _ in range(30)]),
    }
    for tool, (template, args_list) in specs.items():
        for index, args in enumerate(args_list):
            user = template.format(n=index, **args)
            rows.append(_row(user, _call(tool, args), "arg_variants"))
    return rows


# --- clarification ---------------------------------------------------------

CLARIFY = {
    "search_web": ("What should I search for?", ["Search.", "Can you search for me?", "I need a web search."]),
    "read_url_content": ("Which URL should I read?", ["Read a page for me.", "Open a link.", "I need a page read."]),
    "find_text_in_url_content": ("What text should I look for, and on which page?", ["Find something on a page.", "Search a page for text.", "Look for a phrase in a URL."]),
    "summarize_url_content": ("Which page should I summarize?", ["Summarize a page.", "Give me a summary.", "I need a page summarized."]),
    "web_fetch": ("Which site should I render?", ["Render a page.", "Load a rendered site.", "I need a rendered page."]),
    "notes_read": ("Which note should I open?", ["Read a note.", "Open one of my notes.", "Show me a note."]),
    "notes_write": ("What should I call the note, and what should it say?", ["Write a note.", "Save a note for me.", "I need to note something down."]),
    "memory_recall": ("What should I try to recall?", ["Do you remember?", "Recall something for me.", "Check your memory."]),
    "memory_remember": ("What should I remember?", ["Remember something.", "Keep this in mind.", "Save a fact for me."]),
    "current_time": ("Do you want local time or UTC?", ["What time is it?", "Tell me the time.", "What's the date?"]),
}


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
    # 10 tools x 3 prompts x 10 suffixes = 300
    return rows


# --- unused general rows ---------------------------------------------------

def _unused_general(count: int, start: int = 0) -> list[dict]:
    curated = set()
    if CURATED_GENERAL.exists():
        curated = {
            json.loads(line)["text"]
            for line in CURATED_GENERAL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    raw = [
        json.loads(line)
        for line in RAW_GENERAL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    picked = []
    for row in raw:
        text = row["text"]
        if text in curated or '"tool"' in text:
            continue
        if any(term in text.lower() for term in ("genshin", "inazuma", "archon", "sangonomiya", "kokomi", "azelf")):
            continue
        picked.append(row)
    picked.sort(key=lambda r: r["source_row_id"])
    return picked[start : start + count]


def general_rows() -> list[dict]:
    no_tool = _unused_general(400, 0)
    replay = _unused_general(300, 400)
    if len(no_tool) != 400 or len(replay) != 300:
        raise SystemExit(f"unused general short: {len(no_tool)} / {len(replay)}")
    rows = []
    for row in no_tool:
        rows.append({**row, "category": "tool_calls", "slice": "no_tool_direct"})
    for row in replay:
        rows.append({**row, "category": "tool_calls", "slice": "general_replay"})
    return rows


def validate_tool_row(text: str) -> bool:
    if not text.endswith("<|im_end|>"):
        return False
    assistant_tail = text.split("<|im_start|>assistant")[-1]
    if assistant_tail.count("<|im_end|>") != 1:
        return False
    if "<|im_start|>user" in assistant_tail:
        return False
    content = text.split("<|im_start|>assistant\n", 1)[-1].rsplit("<|im_end|>", 1)[0]
    if content.startswith("<think>"):
        content = content.split("</think>", 1)[-1].strip()
    if not content.startswith("{"):
        return True
    try:
        call = json.loads(content)
        validate_tool_call(call)
    except Exception:  # noqa: BLE001
        return False
    return True


def build() -> list[dict]:
    cfg = load_dataset_v2_config()
    rows = canonical_rows()
    rows += near_pair_rows()
    rows += arg_variant_rows()
    rows += clarification_rows()
    rows += general_rows()

    # Deduplicate within the chunk, then drop any collision with the general
    # chunk, then top up with unused general rows so no train text repeats.
    seen: set[str] = set()
    unique = []
    for row in rows:
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        unique.append(row)
    rows = unique

    if CURATED_GENERAL.exists():
        curated = {
            json.loads(line)["text"]
            for line in CURATED_GENERAL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        rows = [row for row in rows if row["text"] not in curated]
    missing = cfg["counts"]["tools"] - len(rows)
    if missing > 0:
        extra = _unused_general(missing, 700)
        if len(extra) != missing:
            raise SystemExit(f"tool top-up short: {len(extra)}/{missing}")
        rows += [{**row, "category": "tool_calls", "slice": "extra_replay"} for row in extra]
    if len(rows) != cfg["counts"]["tools"]:
        raise SystemExit(f"tool total: {len(rows)}")
    for row in rows:
        if not validate_tool_row(row["text"]):
            raise SystemExit(f"invalid tool row: {row['text'][:120]}")
    return rows


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"WROTE {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()