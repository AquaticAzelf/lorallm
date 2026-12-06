"""Generate the v5 tool chunk (4,000 rows) with diverse assistant envelopes.

Every exact envelope is capped at <=1% of the corpus; each tool has >=50 distinct
argument combinations where the schema permits. current_time has no arguments, so
its 100 rows vary JSON key order/spacing and are capped at 2.5% of the chunk.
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
from scripts.dataset_v5_config import load_dataset_v5_config  # noqa: E402
from scripts.generate_persona import TOOL_SCHEMAS, validate_tool_call  # noqa: E402

OUT = ROOT / "data" / "persona_v5" / "tools.jsonl"
RAW = ROOT / "data" / "general_v2" / "raw" / "all.jsonl"

URLS = [f"https://example.org/page-{i}" for i in range(1, 201)]
QUERIES = [
    "local weather", "best budget laptop", "renewable energy news", "cheap flights",
    "python tutorial", "book recommendations", "train times", "healthy dinner ideas",
    "current news", "phone reviews", "electric cars", "home workout", "travel insurance",
    "coffee brewing", "space news", "budget hotels", "language learning", "garden herbs",
    "running shoes", "board games", "weekend plans", "tax deadlines", "library hours",
    "airport transfers", "museum tickets", "sourdough starter", "bike maintenance",
    "house plants", "rain forecast", "energy bills", "gym routines", "film releases",
    "train delays", "visa rules", "recipe substitutions", "phone plans", "hotel reviews",
    "concert dates", "local elections", "pet care", "garden furniture", "wifi routers",
    "laptop batteries", "car insurance", "student discounts", "hiking trails", "weather alerts",
    "flight cancellations", "crop prices", "new restaurants", "book stores",
    "public holidays", "bus routes", "water quality", "home security", "cat behavior",
    "coffee beans", "electricity prices", "sports results", "board game rules",
]
NAMES = [f"note-{i}.md" for i in range(1, 201)]
FACTS = [
    f"the {item} is {place}" for item, place in zip(
        ["key", "file", "meeting", "book", "plant", "battery", "passport", "invoice",
         "camera", "receipt", "folder", "calendar", "list", "note", "card", "ticket",
         "password", "address", "schedule", "reminder"],
        ["drawer", "cabinet", "Friday", "shelf", "window", "charger", "envelope",
         "inbox", "bag", "pocket", "desk", "app", "kitchen", "phone", "wallet",
         "hallway", "notebook", "filing cabinet", "fridge", "laptop"],
    )
] + [
    f"Azelf likes {item}" for item in [
        "oat milk", "jasmine tea", "black coffee", "rainy mornings", "quiet evenings",
        "paper books", "thick socks", "cinnamon toast", "old films", "long walks",
        "blue notebooks", "warm soup", "jazz radio", "winter coats", "small cafes",
        "handwritten notes", "window seats", "herb tea", "soft blankets", "early nights",
        "orange marmalade", "gardening", "train travel", "library visits", "baking",
        "chess", "documentaries", "postcards", "markets", "stargazing",
        "bakery bread", "wool scarves", "city maps", "tea shops", "poetry books",
        "summer rain", "old letters", "wooden desks", "train stations", "clear skies",
    ]
] + [f"the {i}th item is filed under {i}" for i in range(1, 161)]
CONTENTS = [
    "buy milk and bread", "call the dentist", "finish the report", "book the train",
    "water the plants", "renew the passport", "email the landlord", "order new pens",
    "plan the weekend", "check the invoice", "fix the bike", "pay the electricity bill",
    "clean the kitchen", "charge the camera", "send the parcel", "submit the form",
    "book a table", "check the timetable", "wash the car", "print the tickets",
]
OBJECTIVES = ["the main claim", "the key findings", "the action items", "the summary",
              "the risks", "the timeline", "the costs"]
MODES = ("main", "full")
PER_TOOL = 290
V3_TOOLS = ROOT / "data" / "persona_v3" / "tools.jsonl"

NEAR_TEMPLATES = {
    "read_url_content": [
        "Open this page and read it: {url}.", "Pull the text from {url}.",
        "Read the whole page at {url}.", "Open {url} for reading.",
        "Read everything on {url}.", "Give me the article body of {url}.",
        "Read this link fully: {url}.", "Show me the text at {url}.",
    ],
    "web_fetch": [
        "Render {url} in the browser.", "Render the page {url} fully.",
        "Load the rendered site at {url}.", "Show me {url} as rendered.",
        "Browser-render {url}.", "Render {url} so scripts run.",
        "Give me the rendered version of {url}.", "Run the page at {url}.",
    ],
    "summarize_url_content": [
        "Condense {url} into a few lines.", "Give me the short version of {url}.",
        "Sum up {url} for me.", "Boil {url} down to its points.",
        "Reduce {url} to a paragraph.", "Summarize {url} in brief.",
        "What are the highlights of {url}?", "Give {url} a quick summary.",
    ],
    "find_text_in_url_content": [
        "Scan {url} for '{query}'.", "Locate '{query}' on {url}.",
        "Search {url} for the text '{query}'.", "Where is '{query}' in {url}?",
        "Check whether {url} has '{query}'.", "Find the phrase '{query}' on {url}.",
        "Look through {url} for '{query}'.", "Does {url} contain '{query}'?",
    ],
}
TIME_ROWS = 100

TIME_PROMPTS = [
    "What time is it?", "What's the time?", "Tell me the current time.",
    "Do you know the time?", "What time is it now?", "Could you check the time?",
    "What's the date and time?", "Give me the current time.", "Time check, please.",
    "What time do we have?", "Can you tell me the time?", "Do you have the time?",
]
TIME_PREFIXES = ["", "Quick — ", "Hey, ", "Kokomi, ", "Just checking: ", "One thing: ",
                 "Before we start, ", "Tell me, ", "For the record, ", "Sorry to ask, "]


def _call(tool: str, args: dict, variant: int = 0) -> str:
    call = {"tool": tool, "arguments": args}
    validate_tool_call(call)
    if tool == "current_time" and not args:
        # No arguments to vary: produce >=20 distinct JSON serializations so no
        # single exact envelope dominates the slice.
        separators = ((", ", ": "), (",", ":"), (", ", ":"), (",", ": "))
        indents = (None, 0, 1, 2, 4)
        return json.dumps(
            call,
            sort_keys=variant % 2 == 0,
            separators=separators[variant % len(separators)],
            indent=indents[variant % len(indents)],
        )
    if variant == 0:
        return json.dumps(call, sort_keys=True, separators=(", ", ": "))
    if variant == 1:
        return json.dumps(call, sort_keys=False, separators=(", ", ": "))
    if variant == 2:
        return json.dumps(call, sort_keys=True, separators=(",", ":"))
    return json.dumps(call, sort_keys=False)


def _row(user: str, assistant: str, slice_name: str) -> dict:
    return {"text": render_qwen35([
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]), "category": "tool_calls", "slice": slice_name}


def _args_for(tool: str) -> list[dict]:
    return {
        "search_web": [{"query": q, "limit": n} for q in QUERIES for n in (3, 5, 10)],
        "read_url_content": [{"url": u, "mode": m} for u in URLS for m in ("main", "full")],
        "find_text_in_url_content": [{"url": u, "query": q} for u, q in zip(URLS, QUERIES)],
        "summarize_url_content": [{"url": u, "objective": o} for u, o in product(URLS, OBJECTIVES)],
        "web_fetch": [{"url": u} for u in URLS],
        "notes_read": [{"name": n} for n in NAMES],
        "notes_write": [{"name": n, "content": c} for n, c in product(NAMES, CONTENTS)],
        "memory_recall": [{"query": q} for q in QUERIES],
        "memory_remember": [{"fact": f} for f in FACTS],
    }[tool]


TEMPLATES = {
    "search_web": ["Search the web for {query}.", "Look up {query} online.", "Find sources on {query}.", "Search for {query}, limit {limit}.", "Can you search online for {query}?", "I need details on {query} — search.", "Get me {limit} results for {query}.", "Please look up {query}."],
    "read_url_content": ["Read this page: {url}.", "Open {url} in {mode} mode.", "Read the page at {url}.", "Give me the text of {url}.", "Can you read {url} for me?", "Fetch and read {url}.", "Read the article at {url}.", "Please read this link: {url}."],
    "find_text_in_url_content": ["Find '{query}' in {url}.", "Does {url} mention '{query}'?", "Search {url} for '{query}'.", "Locate '{query}' on {url}.", "Look for '{query}' on this page: {url}.", "Scan {url} for '{query}'.", "Find the text '{query}' in {url}.", "Where does {url} mention '{query}'?"],
    "summarize_url_content": ["Summarize {url} focusing on {objective}.", "Give me the gist of {url}.", "Summarize {url}.", "Sum up {url} for me.", "What is {url} about?", "Condense the page at {url}.", "Make a short summary of {url}.", "Tell me the key points of {url}."],
    "web_fetch": ["Render {url}.", "Fetch the rendered page {url}.", "Show me {url} as rendered.", "Render this site: {url}.", "Open the rendered version of {url}.", "Use the browser on {url}.", "Give me the rendered content of {url}.", "Render {url} so I can see it."],
    "notes_read": ["Read my note {name}.", "Open the note {name}.", "What is in {name}?", "Show me {name}.", "Read the note called {name}.", "Pull up {name}.", "What did I write in {name}?", "Open {name} and read it."],
    "notes_write": ["Save a note {name}: {content}.", "Write {content} to {name}.", "Add {content} to {name}.", "Store {content} in {name}.", "Write a note {name} with {content}.", "Note down {content} in {name}.", "Put this in {name}: {content}.", "Keep {content} in the file {name}."],
    "memory_recall": ["Do you remember {query}?", "Recall {query} for me.", "What do you know about {query}?", "Search your memory for {query}.", "Can you remember {query}?", "What did I say about {query}?", "Bring up {query}.", "Check your memory for {query}."],
    "memory_remember": ["Remember that {fact}.", "Keep in mind that {fact}.", "Note that {fact}.", "Store this: {fact}.", "Don't forget that {fact}.", "Remember: {fact}.", "Save this fact: {fact}.", "Add this to memory: {fact}."],
}


def canonical_rows() -> list[dict]:
    rows = []
    for tool, templates in TEMPLATES.items():
        args_list = _args_for(tool)
        pairs = [(t.format(**a), a) for t, a in product(templates, args_list)]
        if len(pairs) < PER_TOOL:
            raise SystemExit(f"{tool}: {len(pairs)} pairs < {PER_TOOL}")
        for index, (user, args) in enumerate(pairs[:PER_TOOL]):
            rows.append(_row(user, _call(tool, args, index % 4), "canonical"))
    return rows


def current_time_rows() -> list[dict]:
    rows = []
    for index in range(TIME_ROWS):
        prompt = TIME_PROMPTS[index % len(TIME_PROMPTS)]
        prefix = TIME_PREFIXES[index // len(TIME_PROMPTS) % len(TIME_PREFIXES)]
        rows.append(_row(prefix + prompt, _call("current_time", {}, index), "current_time"))
    return rows


def near_pair_rows() -> list[dict]:
    rows = []
    for pass_index in range(2):
        for index, url in enumerate(URLS):
            query = QUERIES[(index + pass_index * 7) % len(QUERIES)]
            objective = OBJECTIVES[(index + pass_index) % len(OBJECTIVES)]
            specs = (
                ("read_url_content", {"url": url, "mode": MODES[(index + pass_index) % 2]}),
                ("web_fetch", {"url": url}),
                ("summarize_url_content", {"url": url, "objective": objective}),
                ("find_text_in_url_content", {"url": url, "query": query}),
            )
            for tool, args in specs:
                templates = NEAR_TEMPLATES[tool]
                template = templates[(index + pass_index * 3) % len(templates)]
                rows.append(_row(template.format(**args), _call(tool, args), "near_pairs"))
    return rows


def no_tool_rows() -> list[dict]:
    prompts = [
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
    ]
    answers = [
        "I'd need to see the page first.", "Hard to say without reading it.",
        "Tell me what matters and I'll check.", "I can read it if you want details.",
        "Let me know what you're looking for.", "I'd rather check than guess.",
        "That depends on what you need from it.", "I can't judge a page I haven't seen.",
        "Say the word and I'll open it.", "Let's take a look if it's important.",
    ]
    rows = []
    for index in range(100):
        url = URLS[index % len(URLS)]
        prompt = prompts[(index // len(answers)) % len(prompts)]
        answer = answers[index % len(answers)] + (f" ({url})" if index % 2 else "")
        rows.append(_row(prompt.format(url=url), answer, "no_tool"))
    return rows


def borrowed_rows(slice_names, count: int) -> list[dict]:
    rows = [json.loads(line) for line in V3_TOOLS.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    pool = [row for row in rows if row.get("slice") in slice_names]
    if len(pool) < count:
        raise SystemExit(f"borrowed tool slice {slice_names}: {len(pool)}/{count}")
    return pool[:count]


def build() -> list[dict]:
    cfg = load_dataset_v5_config()
    rows = (canonical_rows() + current_time_rows() + near_pair_rows()
            + borrowed_rows(("clarification",), 300)
            + borrowed_rows(("general_replay", "extra_replay"), 500)
            + no_tool_rows())
    seen = set()
    unique = []
    for row in rows:
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        unique.append(row)
    targets = cfg["tool_slices"]
    buckets: dict[str, list[dict]] = {}
    for row in unique:
        buckets.setdefault(row["slice"], []).append(row)
    final = []
    for slice_name, count in targets.items():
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
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8", newline="\n")
    print(f"WROTE {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()