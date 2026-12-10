#!/usr/bin/env python3
"""Programmatic strict-format rows: answers correct by construction.

The teacher-generated IF pilot kept only 56/84 rows and exact-word-count
scored 1/12 (the teacher cannot count). These rows need no teacher: every
answer text is assembled from counted word/sentence banks and then
re-verified with the same checker (scripts.teacher_if_pilot.verify_if)
before writing, so kept rows satisfy their stated constraint exactly.

    python scripts/programmatic_if.py [--seed 11] [--out data/programmatic_if_v1.jsonl]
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

from scripts.teacher_if_pilot import TOPICS, verify_if  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

ADJS = ["quiet", "warm", "bright", "golden", "soft", "calm", "dusty", "early"]
NOUNS = ["garden", "harbor", "meadow", "lantern", "basket", "window", "river", "letter"]
PLACES = ["river bank", "old mill", "pine forest", "stone bridge", "market square", "hill path"]
VERBS = ["glows", "rests", "waits", "shines", "settles", "lingers"]
NAMES = ["Mara", "Jonas", "Elif", "Tomas", "Ines", "Ravi"]


def _sentence(rng: random.Random) -> str:
    kind = rng.randrange(4)
    if kind == 0:
        return f"The {rng.choice(ADJS)} {rng.choice(NOUNS)} {rng.choice(VERBS)} near the {rng.choice(PLACES)} in the morning light."
    if kind == 1:
        return f"{rng.choice(NAMES)} watches the {rng.choice(NOUNS)} as the {rng.choice(ADJS)} wind moves through the {rng.choice(PLACES)}."
    if kind == 2:
        return f"A {rng.choice(ADJS)} path leads past the {rng.choice(NOUNS)} toward the {rng.choice(PLACES)}."
    return f"Rain taps the {rng.choice(NOUNS)} roof while the {rng.choice(ADJS)} {rng.choice(PLACES)} sleeps."


def _exact_words_sentence(rng: random.Random, n: int) -> str:
    # Fixed skeleton whose word count is adjusted with optional adjectives.
    words = ["The", rng.choice(ADJS), rng.choice(NOUNS), rng.choice(VERBS),
             "near", "the", rng.choice(PLACES).split()[0]]
    place = rng.choice(PLACES).split()
    words = ["The", rng.choice(ADJS), rng.choice(NOUNS), rng.choice(VERBS), "near"] + place
    pads = ["quiet", "warm", "bright", "soft", "golden", "calm", "dusty", "early", "gentle", "still"]
    i = 0
    while len(words) < n:
        words.insert(2, pads[i % len(pads)])
        i += 1
    words = words[:n]
    text = " ".join(words)
    return text[0].upper() + text[1:] + "."


def make_items(seed: int = 11, per_family: int = 30) -> list[tuple[dict, str]]:
    """Return (item, answer_text) pairs; every pair passes verify_if."""
    rng = random.Random(seed)
    pairs: list[tuple[dict, str]] = []

    def add(family: str, prompt: str, params: dict, text: str) -> None:
        item = {"kind": "if", "family": family, "prompt": prompt, "params": params}
        ok, reason, _ = verify_if(item, text)
        assert ok, (family, reason, text)
        pairs.append((item, text))

    for _ in range(per_family):
        topic = rng.choice(TOPICS)
        n = rng.randint(2, 5)
        text = " ".join(_sentence(rng) for _ in range(n))
        add("sentence_count", f"Write exactly {n} sentences about {topic}.", {"n": n}, text)

        kw = rng.choice(NOUNS)
        m = rng.randint(2, 3)
        sents = []
        safe_places = [p for p in PLACES if kw not in p.split()]
        for idx in range(3):
            if idx < m:
                sents.append(f"The {kw} stood near the {rng.choice(safe_places)} in the {rng.choice(ADJS)} light.")
            else:
                sents.append(_sentence(rng).replace(kw, "bench"))
        add("keyword_times", f"Write a short paragraph about {topic}. Include the word '{kw}' exactly {m} times.",
            {"keyword": kw, "times": m}, " ".join(sents))

        text = " ".join(_sentence(rng) for _ in range(rng.randint(2, 3)))
        add("no_commas", f"Describe {topic} in two or three sentences. Do not use any commas.", {}, text)

        lo = rng.choice([15, 25, 35])
        hi = lo + 15
        text = ""
        while len(text.split()) < lo:
            candidate = (text + " " + _sentence(rng)).strip()
            if len(candidate.split()) > hi:
                break
            text = candidate
        if len(text.split()) < lo:
            text = _exact_words_sentence(rng, lo + 3)
        add("word_range", f"Write a short summary of {topic} in between {lo} and {hi} words.",
            {"lo": lo, "hi": hi}, text)

        phrase = rng.choice(["That is all.", "Thanks for reading.", "The end.", "With warm regards."])
        text = " ".join(_sentence(rng) for _ in range(2)) + " " + phrase
        add("end_phrase", f"Write two sentences about {topic}. End your response with exactly this phrase: {phrase}",
            {"phrase": phrase}, text)

        add("lowercase_all", f"Write one sentence about {topic} using only lowercase letters.", {},
            _sentence(rng).lower())

        wc = rng.randint(7, 14)
        add("exact_words", f"Write a one-sentence description of {topic} using exactly {wc} words.",
            {"words": wc}, _exact_words_sentence(rng, wc))

    rng.shuffle(pairs)
    return pairs


def build_row(prompt: str, assistant_text: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_text}<|im_end|>"
    )
    return {"text": text, "section": "instruction", "slice": "strict_format",
            "source": "programmatic-if-v1", "license": "original", "kind": "if"}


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
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--per-family", type=int, default=30)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "programmatic_if_v1.jsonl")
    args = ap.parse_args(argv)

    pairs = make_items(args.seed, args.per_family)
    seen = load_seen(ROOT / "data" / "final_tier7")
    rows: list[dict] = []
    own: set[str] = set()
    for item, text in pairs:
        key = normalize(item["prompt"])
        if key in seen or key in own:
            continue
        own.add(key)
        rows.append(build_row(item["prompt"], text))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(rows)}/{len(pairs)} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
