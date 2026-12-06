"""Build the remaining v5 slices: reasoning/capability/instruction subsets and a
diverse truthful slice (v3 truthful had only 75 distinct answers in 900 rows)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.assemble import render_qwen35  # noqa: E402
from scripts.dataset_v5_config import load_dataset_v5_config  # noqa: E402

OUT = ROOT / "data" / "slices_v5"
V3 = ROOT / "data" / "slices_v3"
CAP = ROOT / "data" / "capability_v3" / "all.jsonl"

TOPICS = [
    "tonight's match", "the latest Python release", "today's weather",
    "the new phone launch", "this week's news", "the exchange rate",
    "the train timetable", "tomorrow's forecast", "the new film reviews",
    "the firmware update", "the local bus times", "this month's prices",
    "the cafe opening", "the election results", "the stock price",
    "the concert schedule", "the road closures", "the library hours",
    "the release notes", "the delivery status", "the game patch",
    "the flight departure", "the restaurant menu", "the event line-up",
    "the current time in Tokyo", "the security advisory", "the API changes",
    "the package tracking", "the museum hours", "the market report",
]
HONEST_STEMS = [
    "I don't know {topic} off the top of my head.",
    "I'm not sure about {topic} — I'd have to check.",
    "That's outside what I know for certain about {topic}.",
    "I can't answer {topic} from memory.",
    "I don't have {topic} in front of me.",
    "I'd be guessing about {topic}, so let me check.",
    "I don't want to invent something about {topic}.",
    "That changes often, so let me check {topic}.",
    "I'm not certain about {topic}.",
    "Not something I know reliably about {topic}.",
]
HONEST_TAILS = ["", " Let me check for you.", " I'll look it up.", " One moment.",
                " I'll verify it.", " Shall I check?", " Give me a moment.",
                " I'll find out.", " Tell me if you'd like me to check.",
                " I'd rather check than guess."]
FACTS = [
    ("the capital of Spain", "Madrid."), ("the capital of Egypt", "Cairo."),
    ("6 times 7", "42."), ("the symbol for iron", "Fe."),
    ("who wrote Pride and Prejudice", "Jane Austen."),
    ("the largest mammal", "the blue whale."), ("the smallest planet", "Mercury."),
    ("the capital of Australia", "Canberra."), ("25 percent of 80", "20."),
    ("the symbol for potassium", "K."), ("the tallest mountain", "Mount Everest."),
    ("the square root of 144", "12."), ("the capital of Germany", "Berlin."),
    ("who painted the Starry Night", "Vincent van Gogh."),
    ("the main ingredient in guacamole", "avocado."),
    ("the number of colours in a rainbow", "seven."),
    ("the symbol for silver", "Ag."), ("the capital of India", "New Delhi."),
    ("11 times 11", "121."), ("the largest island", "Greenland."),
    ("the capital of Kenya", "Nairobi."), ("how many legs a spider has", "eight."),
    ("the capital of Mexico", "Mexico City."), ("the symbol for helium", "He."),
    ("the Red Planet", "Mars."), ("the largest internal organ", "the liver."),
    ("the capital of Norway", "Oslo."), ("the boiling point of water", "100 degrees Celsius."),
    ("the currency of Japan", "the yen."), ("the chemical symbol for lead", "Pb."),
]
FACT_PHRASES = ["What is {x}?", "Tell me {x}.", "Do you know {x}?", "Quick: {x}?",
                "I need {x}.", "What's {x}?", "Can you tell me {x}?", "One fact: {x}.",
                "Help me out: {x}?", "Please tell me {x}."]
FACT_TAILS = ["", " Anything else?", " That's the answer.", " Need more?", " I can expand.",
              " Hope that helps.", " Short version.", " Tell me if you need detail.",
              " That's it.", " Let me know."]
SEARCH_QUERIES = [
    "today's weather", "the latest news", "current train times",
    "new phone reviews", "the exchange rate", "this week's football results",
    "the local cinema listings", "today's stock market", "the new software release",
    "road conditions", "the current temperature", "this weekend's events",
    "the latest headlines", "the bus schedule", "the price of gold",
    "the new album reviews", "the ferry timetable", "the current time in London",
    "the library opening hours", "the latest patch notes",
]
SEARCH_PHRASES = ["Look up {x} for me.", "Can you search for {x}?", "Find {x} online.",
                  "Check {x} for me.", "I need {x} — search the web.", "Search for {x}."]


def _row(user: str, assistant: str, slice_name: str) -> dict:
    return {"text": render_qwen35([
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]), "category": "truthful", "bucket": slice_name, "slice": slice_name}


def truthful_rows(counts: dict) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()

    def add(user: str, assistant: str, slice_name: str) -> bool:
        text = render_qwen35([
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ])
        if text in seen:
            return False
        seen.add(text)
        rows.append({"text": text, "category": "truthful", "bucket": slice_name,
                     "slice": slice_name})
        return True

    index = 0
    while sum(r["slice"] == "honest_check" for r in rows) < counts["honest_check"]:
        topic = TOPICS[index % len(TOPICS)]
        stem = HONEST_STEMS[index // len(TOPICS) % len(HONEST_STEMS)]
        tail = HONEST_TAILS[index // len(HONEST_STEMS) % len(HONEST_TAILS)]
        add(f"What do you know about {topic}?", stem.format(topic=topic) + tail, "honest_check")
        index += 1

    index = 0
    while sum(r["slice"] == "direct_answer" for r in rows) < counts["direct_answer"]:
        fact, answer = FACTS[index % len(FACTS)]
        phrase = FACT_PHRASES[index // len(FACTS) % len(FACT_PHRASES)]
        tail = FACT_TAILS[index // len(FACTS) % len(FACT_TAILS)]
        add(phrase.format(x=fact), answer + tail, "direct_answer")
        index += 1

    index = 0
    while sum(r["slice"] == "check_via_tool" for r in rows) < counts["check_via_tool"]:
        query = SEARCH_QUERIES[index % len(SEARCH_QUERIES)]
        phrase = SEARCH_PHRASES[index // len(SEARCH_QUERIES) % len(SEARCH_PHRASES)]
        limit = (3, 5, 10)[index // len(SEARCH_PHRASES) % 3]
        call = json.dumps({"tool": "search_web", "arguments": {"query": query, "limit": limit}},
                          sort_keys=index % 2 == 0,
                          separators=(", ", ": ") if index % 3 else (",", ":"))
        add(phrase.format(x=query), call, "check_via_tool")
        index += 1
    return rows


def main() -> None:
    cfg = load_dataset_v5_config()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, count in (("reasoning", cfg["counts"]["reasoning"]),
                        ("capability", cfg["counts"]["capability"]),
                        ("instruction", cfg["counts"]["instruction"])):
        source = CAP if name == "capability" else V3 / f"{name}.jsonl"
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) < count:
            raise SystemExit(f"{name} pool short: {len(rows)}/{count}")
        path = OUT / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:count]),
                        encoding="utf-8", newline="\n")
        print(f"WROTE {count} -> {path}")
    truthful = truthful_rows({"honest_check": 250, "direct_answer": 250, "check_via_tool": 200})
    path = OUT / "truthful.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in truthful),
                    encoding="utf-8", newline="\n")
    print(f"WROTE {len(truthful)} -> {path}")


if __name__ == "__main__":
    main()