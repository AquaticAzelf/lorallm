#!/usr/bin/env python3
"""Long-context pilot rows: programmatic needle/multi-fact retrieval data.

The model trains at 2048 max_seq_length but ships toward 32K context; local
probes (2026-12-10) show base rope extrapolation retrieving needles at ~3.4K
tokens, but nothing in training teaches long-passage retrieval/synthesis.
This generates rows whose answers are correct by construction (values are
planted by the generator and computed from the same source-of-truth dicts),
at lengths fitting the current 2048 training window:

- needle_recall: filler ledger passages with 1-3 planted code words; ask one.
- multi_fact: person records; question identifies a person by one fact and
  asks another attribute (cross-referencing within the passage).
- doc_compare: two-device spec blurbs; ask which is cheaper and by how much
  (difference computed in-generator).

    python scripts/longctx_pilot.py [--seed 6] [--out data/longctx_v1.jsonl]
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

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

FIRST = ["Amelia", "Bruno", "Clara", "Dmitri", "Elsa", "Farid", "Greta", "Hugo",
         "Ines", "Jonas", "Kira", "Lars", "Mina", "Nils", "Olga", "Pablo"]
CITIES = ["Lisbon", "Krakow", "Turin", "Aarhus", "Gdansk", "Porto", "Lyon",
          "Brno", "Graz", "Malmo", "Cadiz", "Utrecht"]
JOBS = ["baker", "carpenter", "archivist", "violin maker", "beekeeper",
        "cartographer", "glazier", "bookbinder", "milliner", "watchmaker"]
HOBBIES = ["amateur astronomy", "wild swimming", "choir singing", "rock climbing",
           "pottery", "birdwatching", "trail running", "watercolor painting"]
PETS = ["a dog named Pico", "a cat named Miso", "a parrot named Kiwi",
        "a rabbit named Clover", "two finches", "a tortoise named Sage"]
CODE_A = ["violet", "copper", "sudden", "amber", "quiet", "bright", "velvet", "rustic"]
CODE_B = ["harbor", "meadow", "candle", "ledger", "falcon", "willow", "compass", "orchard"]


def _filler(rng: random.Random, n_sentences: int) -> list[str]:
    adjs = ["amber", "dusty", "golden", "harbor", "willow", "stone", "river", "market"]
    nouns = ["ledger", "crates", "baskets", "envelopes", "lanterns", "notebooks", "bottles", "bricks"]
    out = []
    for i in range(n_sentences):
        out.append(
            f"Entry {i + 1} notes that the {rng.choice(adjs)} {rng.choice(nouns)} "
            f"were counted in bay {rng.randint(1, 60)} during week {rng.randint(1, 12)}."
        )
    return out


def _row(user: str, answer: str) -> dict:
    text = (
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>"
    )
    return {"text": text, "section": "reasoning", "slice": "long_context",
            "source": "longctx-programmatic-v1", "license": "original", "kind": "longctx"}


def needle_items(rng: random.Random, count: int) -> list[dict]:
    items = []
    for _ in range(count):
        n_sent = rng.choice([45, 70, 90])
        sents = _filler(rng, n_sent)
        n_needles = rng.randint(1, 3)
        needles = []
        positions = sorted(rng.sample(range(len(sents)), n_needles))
        for pos in positions:
            code = f"{rng.choice(CODE_A)}-{rng.choice(CODE_B)}-{rng.randint(1, 9)}"
            needles.append(code)
            sents.insert(pos, f"Remember the code word is {code}.")
        code = rng.choice(needles)
        passage = " ".join(sents)
        user = (f"Passage:\n{passage}\n\nQuestion: What code word is planted in "
                "the passage as a memory marker? Answer with the code word only.")
        # Ask unambiguously for a specific planted code when several exist:
        if n_needles > 1:
            idx = needles.index(code)
            user = (f"Passage:\n{passage}\n\nQuestion: Three memory markers were planted in this passage. "
                    f"What is the {['first', 'second', 'third'][idx]} code word planted, in order of appearance? "
                    "Answer with the code word only.")
        items.append(_row(user, code))
    return items


def multi_fact_items(rng: random.Random, count: int) -> list[dict]:
    items = []
    for _ in range(count):
        people = rng.sample(FIRST, rng.randint(6, 9))
        records = []
        truth = {}
        for name in people:
            city, job, hobby, pet = rng.choice(CITIES), rng.choice(JOBS), rng.choice(HOBBIES), rng.choice(PETS)
            truth[name] = {"city": city, "job": job, "hobby": hobby, "pet": pet}
            records.append(
                f"{name} lives in {city} and works as a {job}. "
                f"In free time, {name} enjoys {hobby} and keeps {pet}."
            )
        rng.shuffle(records)
        # filler between records to stretch length
        body = []
        for rec in records:
            body.append(rec)
            body.extend(_filler(rng, rng.randint(3, 6)))
        passage = " ".join(body)
        name = rng.choice(people)
        t = truth[name]
        ask = rng.choice(["job", "city", "hobby", "pet"])
        clue_field = rng.choice([f for f in ("city", "job", "hobby", "pet") if f != ask])
        clue = t[clue_field]
        answers = {
            "job": f"{name} works as a {t['job']}.",
            "city": f"{name} lives in {t['city']}.",
            "hobby": f"{name} enjoys {t['hobby']}.",
            "pet": f"{name} keeps {t['pet']}.",
        }
        clue_phrases = {
            "city": f"lives in {clue}",
            "job": f"works as a {clue}",
            "hobby": f"enjoys {clue}",
            "pet": f"keeps {clue}",
        }
        user = (f"Records:\n{passage}\n\nQuestion: One person in the records {clue_phrases[clue_field]}. "
                f"What is that person's {'occupation' if ask == 'job' else ask}? Answer briefly.")
        items.append(_row(user, answers[ask]))
    return items


def doc_compare_items(rng: random.Random, count: int) -> list[dict]:
    items = []
    devices = ["Pocket projector", "Trail backpack", "Desk fan", "Electric kettle",
               "Webcam", "Mechanical keyboard", "Air purifier", "Standing desk"]
    for _ in range(count):
        a, b = rng.sample(devices, 2)
        pa, pb = rng.randint(25, 400), rng.randint(25, 400)
        if pa == pb:
            pb += 7
        wa, wb = rng.randint(2, 30), rng.randint(2, 30)
        filler_a = " ".join(_filler(rng, 25))
        filler_b = " ".join(_filler(rng, 25))
        passage = (
            f"Product notes: The {a} costs ${pa} and weighs {wa} hundred grams. "
            f"{filler_a} The {b} costs ${pb} and weighs {wb} hundred grams. {filler_b}"
        )
        cheaper, diff = (a, pb - pa) if pa < pb else (b, pa - pb)
        user = (f"Notes:\n{passage}\n\nQuestion: Which of the two products costs less, "
                f"and by how many dollars? Answer briefly.")
        items.append(_row(user, f"The {cheaper} costs less, by ${diff}."))
    return items


def make_rows(seed: int = 6) -> list[dict]:
    rng = random.Random(seed)
    rows = (needle_items(rng, 60) + multi_fact_items(rng, 60)
            + doc_compare_items(rng, 40))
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
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "longctx_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier5")
    kept = []
    skipped = 0
    for row in rows:
        prompt = parse_messages(row["text"])[0][1]
        if normalize(prompt) in seen:
            skipped += 1
            continue
        # Word-count guard: keep rows inside the 2048-token training window
        # (~1.35 tokens/word worst case for this filler style).
        if len(row["text"].split()) > 1400:
            skipped += 1
            continue
        kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)} skipped={skipped} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
