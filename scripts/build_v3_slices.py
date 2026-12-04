"""Build the v3 reasoning, instruction and truthful slices.

reasoning  (1,600): 900 GSM8K short-CoT + 700 SmolTalk2 science, deduped against
                    the capability slice so no row appears twice.
instruction  (900): Tulu3 persona instruction-following, same dedup.
truthful     (900): authored templates — 300 honest "let me check", 300 direct
                    factual answers, 300 check-via-tool search calls.
"""

from __future__ import annotations

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.assemble import render_qwen35  # noqa: E402
from scripts.dataset_v3_config import load_dataset_v3_config  # noqa: E402
from scripts.fetch_capability_v3 import (  # noqa: E402
    MAX_ASSISTANT_TOKENS,
    _clean,
    _compact_cot,
    _est_tokens,
    _pair_from_messages,
)
from scripts.generate_tools_v2 import _call  # noqa: E402

OUT_DIR = ROOT / "data" / "slices_v3"
CAPABILITY_PATH = ROOT / "data" / "capability_v3" / "all.jsonl"


def _load_seen() -> set[str]:
    seen: set[str] = set()
    if CAPABILITY_PATH.exists():
        for line in CAPABILITY_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line)["text"])
    return seen


def _ok(user: str, assistant: str) -> bool:
    if not user or not assistant:
        return False
    if "```" in user or "```" in assistant:
        return False
    if _est_tokens(assistant) > MAX_ASSISTANT_TOKENS:
        return False
    if _est_tokens(user) > 256:
        return False
    return True


def _make(user: str, assistant: str, category: str, slice_name: str,
          license_name: str = "Apache-2.0", source: str | None = None,
          row_id: str | None = None) -> dict:
    row = {
        "text": render_qwen35([
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]),
        "category": category,
        "bucket": slice_name,
        "slice": slice_name,
        "license": license_name,
    }
    if source:
        row["source"] = source
        row["source_row_id"] = row_id
    return row


def _stream_pairs(repo, config, split, adapter, count, seen, category, slice_name,
                  license_name):
    from datasets import load_dataset

    dataset = (
        load_dataset(repo, config, split=split, streaming=True)
        if config else load_dataset(repo, split=split, streaming=True)
    )
    rows: list[dict] = []
    for index, raw in enumerate(dataset):
        if index >= 120_000:
            break
        pair = adapter(raw)
        if pair is None:
            continue
        user, assistant = pair
        if not _ok(user, assistant):
            continue
        row = _make(user, assistant, category, slice_name, license_name,
                    source=slice_name, row_id=f"{slice_name}-{index}")
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        rows.append(row)
        if len(rows) == count:
            break
    if len(rows) != count:
        raise SystemExit(f"{slice_name} short: {len(rows)}/{count}")
    return rows


def reasoning_rows(seen: set[str]) -> list[dict]:
    gsm = _stream_pairs(
        "openai/gsm8k", "main", "train",
        lambda r: (_clean(r.get("question") or ""), _compact_cot(r.get("answer") or "")),
        900, seen, "reasoning", "gsm8k_short_cot", "MIT",
    )
    science = _stream_pairs(
        "HuggingFaceTB/smoltalk2", "SFT", "Mixture_of_Thoughts_science_no_think",
        lambda r: _pair_from_messages(r.get("messages") or []),
        700, seen, "reasoning", "smoltalk2_science_math", "Apache-2.0",
    )
    return gsm + science


def instruction_rows(seen: set[str]) -> list[dict]:
    return _stream_pairs(
        "allenai/tulu-3-sft-personas-instruction-following", None, "train",
        lambda r: _pair_from_messages(r.get("messages") or []),
        900, seen, "instruction", "tulu3_persona_if", "ODC-BY-1.0",
    )


HONEST_TOPICS = [
    "tonight's match score", "the latest Python release", "today's weather",
    "the new phone launch", "this week's news", "the current exchange rate",
    "the train timetable", "tomorrow's forecast", "the new film reviews",
    "the latest firmware", "the local bus times", "this month's prices",
    "the new cafe opening", "the election results", "the stock price",
    "the concert schedule", "the road closures", "the library hours",
    "the new update notes", "the delivery status", "the game patch notes",
    "the flight departure", "the restaurant menu", "the event line-up",
    "the current time in Tokyo", "the latest security advisory", "the API changes",
    "the package tracking", "the museum opening times", "the market report",
]
HONEST_QUESTIONS = [
    "Do you know {topic}?", "What's {topic}?", "Can you tell me {topic}?",
    "Any idea about {topic}?", "What about {topic}?", "Tell me {topic}.",
    "Do you have {topic}?", "{topic} — what is it?", "Could you look up {topic}?",
    "I need {topic}.", "What can you tell me about {topic}?", "Is there news on {topic}?",
]
HONEST_ANSWERS = [
    "I don't know that off the top of my head. Let me check for you.",
    "I'm not sure about that one — give me a moment to look it up.",
    "That's outside what I know for certain. I'll check and tell you.",
    "I can't answer that from memory. Let me look it up.",
    "I don't have that in front of me. I'll check.",
    "Not something I know reliably. Let me verify it.",
    "I'd be guessing, so I'll check instead.",
    "I don't want to make that up. Let me find out.",
    "That changes often, so let me check the latest.",
    "I'm not certain. I'll look it up before answering.",
]

DIRECT_FACTS = [
    ("What is the capital of Spain?", "Madrid."),
    ("What is the capital of Egypt?", "Cairo."),
    ("What is 6 times 7?", "42."),
    ("What is the chemical symbol for iron?", "Fe."),
    ("Who wrote Pride and Prejudice?", "Jane Austen."),
    ("What is the largest mammal?", "The blue whale."),
    ("What is the smallest planet?", "Mercury."),
    ("How many players are on a football pitch per team?", "Eleven."),
    ("What is the capital of Australia?", "Canberra."),
    ("What is 25 percent of 80?", "20."),
    ("What is the chemical symbol for potassium?", "K."),
    ("What is the tallest mountain?", "Mount Everest."),
    ("In which country is most of the Amazon rainforest?", "Brazil."),
    ("What is the square root of 144?", "12."),
    ("How many degrees are in a right angle?", "90."),
    ("What is the capital of Germany?", "Berlin."),
    ("Who painted the Starry Night?", "Vincent van Gogh."),
    ("What is the longest river?", "The Nile, by the usual measure."),
    ("What is the main ingredient in guacamole?", "Avocado."),
    ("How many colours are in a rainbow?", "Seven."),
    ("What is the chemical symbol for silver?", "Ag."),
    ("What is the capital of India?", "New Delhi."),
    ("What is 11 times 11?", "121."),
    ("What is the largest island?", "Greenland."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare."),
    ("What is the capital of Kenya?", "Nairobi."),
    ("What is the most spoken native language?", "Mandarin Chinese."),
    ("How many legs does a spider have?", "Eight."),
    ("What is the freezing point of water in Fahrenheit?", "32 degrees Fahrenheit."),
    ("What is the capital of Mexico?", "Mexico City."),
    ("What is the chemical symbol for helium?", "He."),
    ("How many seconds are in a minute?", "60."),
    ("What planet is known as the Red Planet?", "Mars."),
    ("What is the largest internal organ in the human body?", "The liver."),
    ("What is the capital of Norway?", "Oslo."),
]
DIRECT_PHRASINGS = [
    "{q}", "Quick one: {q}", "Kokomi, {q}", "Tell me: {q}",
    "Simple question — {q}", "Can you answer this? {q}", "{q} Thanks.",
    "I forgot — {q}", "One fact please: {q}", "Help me out: {q}",
]

TOOL_QUERIES = [
    "today's weather", "the latest news", "current train times",
    "new phone reviews", "the exchange rate", "this week's football results",
    "the local cinema listings", "today's stock market", "the new software release",
    "road conditions", "the current temperature", "this weekend's events",
    "the latest headlines", "the bus schedule", "the price of gold",
    "the new album reviews", "the ferry timetable", "the current time in London",
    "the library opening hours", "the latest patch notes", "the flight status",
    "the restaurant reviews", "the concert tickets", "the museum hours",
    "the delivery tracking", "the traffic report", "the tide times",
    "the air quality", "the match fixtures", "the holiday dates",
]
TOOL_PHRASINGS = [
    "Look up {q} for me.", "Can you search for {q}?", "Find {q} online.",
    "Check {q} for me.", "I need {q} — search the web.",
    "Search for {q} and give me the top results.", "What's {q}? Look it up.",
    "Please look up {q}.", "Get me {q} from the web.", "Search: {q}.",
]


def truthful_rows() -> list[dict]:
    rows: list[dict] = []
    for index in range(300):
        topic = HONEST_TOPICS[index % len(HONEST_TOPICS)]
        question = HONEST_QUESTIONS[index // len(HONEST_TOPICS) % len(HONEST_QUESTIONS)]
        answer = HONEST_ANSWERS[index % len(HONEST_ANSWERS)]
        rows.append(_make(question.format(topic=topic), answer, "truthful", "honest_check"))
    for index in range(300):
        question, answer = DIRECT_FACTS[index % len(DIRECT_FACTS)]
        phrasing = DIRECT_PHRASINGS[index // len(DIRECT_FACTS) % len(DIRECT_PHRASINGS)]
        rows.append(_make(phrasing.format(q=question), answer, "truthful", "direct_answer"))
    for index in range(300):
        query = TOOL_QUERIES[index % len(TOOL_QUERIES)]
        phrasing = TOOL_PHRASINGS[index // len(TOOL_QUERIES) % len(TOOL_PHRASINGS)]
        rows.append(_make(phrasing.format(q=query), _call("search_web", {"query": query, "limit": 5}),
                          "truthful", "check_via_tool"))
    return rows


def build() -> dict[str, list[dict]]:
    cfg = load_dataset_v3_config()
    seen = _load_seen()
    chunks = {
        "reasoning": reasoning_rows(seen),
        "instruction": instruction_rows(seen),
        "truthful": truthful_rows(),
    }
    expected = {
        "reasoning": cfg["counts"]["reasoning"],
        "instruction": cfg["counts"]["instruction"],
        "truthful": cfg["counts"]["truthful"],
    }
    for name, rows in chunks.items():
        if len(rows) != expected[name]:
            raise SystemExit(f"{name}: {len(rows)} != {expected[name]}")
    return chunks


def main() -> None:
    chunks = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in chunks.items():
        path = OUT_DIR / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"WROTE {len(rows)} -> {path}")


if __name__ == "__main__":
    main()