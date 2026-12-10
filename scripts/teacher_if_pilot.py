#!/usr/bin/env python3
"""Strict-format pilot: verified instruction-following rows from Nanbeige.

Stock IFBench-strict was 0.130 locally and we never specifically trained
verifiable format constraints. This generates short teacher answers
(non-thinking, local llama-server) to programmatic prompts carrying ONE
mechanical constraint each (exact sentence count, keyword frequency,
no commas, word range, exact ending phrase, all-lowercase, exact word
count) and keeps only outputs passing the constraint checker exactly.

    python scripts/teacher_if_pilot.py [--seed 5]

Server must be running externally (llama-server, port 18080).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

TOPICS = [
    "a small garden in spring", "riding a bicycle to work", "making a cup of tea",
    "a lighthouse by the sea", "learning to bake bread", "a busy train station",
    "a puppy learning to swim", "rain falling on a tin roof",
    "a library at closing time", "planting tomatoes", "a mountain cabin",
    "repairing an old clock", "a farmer's market morning", "snow on a quiet street",
    "building a sandcastle", "a violin practice session", "a fishing boat at dawn",
    "organizing a desk drawer", "a birthday picnic", "watching stars from a hill",
]
KEYWORDS = ["garden", "morning", "river", "window", "letter", "basket", "lantern", "meadow"]
END_PHRASES = ["That is all.", "Thanks for reading.", "The end.", "With warm regards."]


def if_items(rng: random.Random, per_family: int = 12) -> list[dict]:
    items: list[dict] = []

    def add(family: str, prompt: str, params: dict) -> None:
        items.append({"kind": "if", "family": family, "prompt": prompt, "params": params})

    for _ in range(per_family):
        topic = rng.choice(TOPICS)
        n = rng.randint(2, 4)
        add("sentence_count", f"Write exactly {n} sentences about {topic}.", {"n": n})

        kw, m = rng.choice(KEYWORDS), rng.randint(2, 3)
        add("keyword_times", f"Write a short paragraph about {topic}. Include the word '{kw}' exactly {m} times.", {"keyword": kw, "times": m})

        add("no_commas", f"Describe {topic} in two or three sentences. Do not use any commas.", {})

        lo = rng.choice([10, 15, 20])
        add("word_range", f"Write a short summary of {topic} in between {lo} and {lo + 20} words.", {"lo": lo, "hi": lo + 20})

        phrase = rng.choice(END_PHRASES)
        add("end_phrase", f"Write two sentences about {topic}. End your response with exactly this phrase: {phrase}", {"phrase": phrase})

        add("lowercase_all", f"Write one sentence about {topic} using only lowercase letters.", {})

        wc = rng.randint(6, 12)
        add("exact_words", f"Write a one-sentence description of {topic} using exactly {wc} words.", {"words": wc})

    rng.shuffle(items)
    return items


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))


def _sentence_count(text: str) -> int:
    return len([seg for seg in re.split(r"[.!?]+", text) if seg.strip()])


def verify_if(item: dict, output: str) -> tuple[bool, str, str]:
    text = (output or "").strip()
    if not text:
        return False, "empty", ""
    if "<|im_start|>" in text or "<|im_end|>" in text:
        return False, "fake turn markup", ""
    if _word_count(text) > 150:
        return False, "too long", ""
    family, params = item["family"], item["params"]
    if family == "sentence_count":
        if _sentence_count(text) != params["n"]:
            return False, "sentence count", ""
    elif family == "keyword_times":
        count = len(re.findall(rf"\b{re.escape(params['keyword'])}\b", text.lower()))
        if count != params["times"]:
            return False, "keyword count", ""
    elif family == "no_commas":
        if "," in text or not (2 <= _sentence_count(text) <= 3):
            return False, "commas or sentence range", ""
    elif family == "word_range":
        if not (params["lo"] <= _word_count(text) <= params["hi"]):
            return False, "word range", ""
    elif family == "end_phrase":
        if not text.endswith(params["phrase"]):
            return False, "ending phrase", ""
    elif family == "lowercase_all":
        if text != text.lower() or not any(c.isalpha() for c in text):
            return False, "not lowercase", ""
    elif family == "exact_words":
        if _word_count(text) != params["words"]:
            return False, "exact word count", ""
    else:  # pragma: no cover
        return False, f"unknown family {family}", ""
    return True, "ok", text


def build_row(item: dict, assistant_text: str) -> dict:
    text = (
        f"<|im_start|>user\n{item['prompt']}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_text}<|im_end|>"
    )
    return {"text": text, "section": "instruction", "slice": "strict_format",
            "source": "nanbeige-teacher-v1", "license": "original", "kind": "if"}


def chat(base_url: str, prompt: str, max_tokens: int = 200) -> str:
    body = {
        "model": "nanbeige-q4km",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"].get("content") or ""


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
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--per-family", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "teacher_if_v1.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    items = if_items(rng, args.per_family)
    seen = load_seen(ROOT / "data" / "final_tier4")
    items = [it for it in items if normalize(it["prompt"]) not in seen]
    print(f"items={len(items)}")

    def run_one(item: dict) -> tuple[dict, bool, str, str]:
        try:
            output = chat(args.base_url, item["prompt"])
        except Exception as exc:  # noqa: BLE001
            return item, False, f"http error: {type(exc).__name__}", ""
        ok, reason, text = verify_if(item, output)
        return item, ok, reason, text

    kept: list[dict] = []
    totals: Counter = Counter()
    kept_counts: Counter = Counter()
    reasons: Counter = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for item, ok, reason, text in pool.map(run_one, items):
            totals[item["family"]] += 1
            reasons[reason] += 1
            if ok:
                kept_counts[item["family"]] += 1
                kept.append(build_row(item, text))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(items)} wrote {args.out}")
    for family in sorted(totals):
        print(f"  {family}: {kept_counts[family]}/{totals[family]}")
    print("reasons:", dict(reasons.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
