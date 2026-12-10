#!/usr/bin/env python3
"""Multi-turn memory pilot rows: programmatic conversations, verified answers.

General multi-turn memory (recall preferences, apply corrections, track
entities across turns) was never trained or evaluated — seed multi_part
covered tool sequences only. These rows are templated conversations whose
final answers are correct by construction from generator-held ground truth:
preference recall, preference updates (new value overrides old), entity
tracking across introductions, and explicit corrections.

    python scripts/multiturn_pilot.py [--seed 8] [--out data/multiturn_v1.jsonl]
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

from scripts.longctx_pilot import CITIES, FIRST, HOBBIES, JOBS, PETS  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

ACKS = ["Got it.", "Thanks.", "Understood.", "Okay.", "Sure."]
COLORS = ["teal", "crimson", "mustard", "navy", "olive", "scarlet", "turquoise", "amber"]
FOODS = ["ramen", "tacos", "pierogi", "curry", "falafel", "sushi", "pasta", "soup"]
DOGS = ["Rex", "Milo", "Biscuit", "Pepper", "Rocky", "Luna", "Archie", "Willow"]


def _turns_to_text(turns: list[tuple[str, str]]) -> str:
    parts = []
    for role, body in turns:
        if role == "assistant":
            parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{body}<|im_end|>")
        else:
            parts.append(f"<|im_start|>user\n{body}<|im_end|>")
    return "".join(parts)


def _row(turns: list[tuple[str, str]]) -> dict:
    return {
        "text": _turns_to_text(turns),
        "section": "general",
        "slice": "multi_turn_memory",
        "source": "multiturn-programmatic-v1",
        "license": "original",
        "kind": "multiturn",
    }


def preference_recall(rng: random.Random, count: int) -> list[dict]:
    rows = []
    kinds = [
        ("favorite color is {v}", "What is my favorite color?", "Your favorite color is {v}."),
        ("favorite food is {v}", "What is my favorite food?", "Your favorite food is {v}."),
        ("dog is named {v}", "What is my dog's name?", "Your dog is named {v}."),
        ("live in {v}", "Which city do I live in?", "You live in {v}."),
        ("work as a {v}", "What is my job?", "You work as a {v}."),
        ("enjoy {v} in my free time", "What do I enjoy doing in my free time?", "You enjoy {v}."),
    ]
    pools = {
        "favorite color is {v}": COLORS,
        "favorite food is {v}": FOODS,
        "dog is named {v}": DOGS,
        "live in {v}": CITIES,
        "work as a {v}": JOBS,
        "enjoy {v} in my free time": HOBBIES,
    }
    for _ in range(count):
        template, question, answer_template = rng.choice(kinds)
        value = rng.choice(pools[template])
        opener = rng.choice(["", "Hi! ", "Quick note: ", "By the way, ", "For reference, "])
        rows.append(_row([
            ("user", f"{opener}My {template.format(v=value)}."),
            ("assistant", rng.choice(ACKS)),
            ("user", rng.choice([
                "How is the weather today where you are?",
                "I had a long day at work.",
                "Tell me a short fact about the moon.",
                "I am planning a picnic next weekend.",
            ])),
            ("assistant", rng.choice(ACKS)),
            ("user", question),
            ("assistant", answer_template.format(v=value)),
        ]))
    return rows


def preference_update(rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        kind = rng.choice(["color", "food", "city", "job"])
        pool = {"color": COLORS, "food": FOODS, "city": CITIES, "job": JOBS}[kind]
        old, new = rng.sample(pool, 2)
        templates = {
            "color": (
                f"My favorite color is {old}.", f"Actually, my favorite color is now {new}.",
                "What is my favorite color?", f"Your favorite color is {new}.",
            ),
            "food": (
                f"My favorite food is {old}.", f"Actually, my favorite food is now {new}.",
                "What is my favorite food?", f"Your favorite food is {new}.",
            ),
            "city": (
                f"I live in {old}.", f"Correction: I now live in {new}.",
                "Which city do I live in?", f"You live in {new}.",
            ),
            "job": (
                f"I work as a {old}.", f"Actually, I now work as a {new}.",
                "What is my job?", f"You work as a {new}.",
            ),
        }
        first, second, question, answer = templates[kind]
        opener = rng.choice(["", "Hi! ", "Quick note: ", "By the way, ", "For reference, "])
        rows.append(_row([
            ("user", opener + first),
            ("assistant", rng.choice(ACKS)),
            ("user", second),
            ("assistant", rng.choice(ACKS)),
            ("user", question),
            ("assistant", answer),
        ]))
    return rows


def entity_tracking(rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        names = rng.sample(FIRST, 3)
        people = {
            name: {
                "city": rng.choice(CITIES),
                "job": rng.choice(JOBS),
                "pet": rng.choice(PETS),
            }
            for name in names
        }
        intros = []
        for n in names:
            facts = (f"{n} lives in {people[n]['city']} and works as a {people[n]['job']}. "
                     f"{n} keeps {people[n]['pet']}.")
            intros.append(rng.choice([
                f"This is {n}. {facts}",
                f"Meet {n}. {facts}",
                f"{n} just joined us. {facts}",
                f"Next is {n}. {facts}",
            ]))
        target = rng.choice(names)
        field = rng.choice(["city", "job", "pet"])
        questions = {
            "city": f"Where does {target} live?",
            "job": f"What does {target} do for work?",
            "pet": f"What pet does {target} keep?",
        }
        answers = {
            "city": f"{target} lives in {people[target]['city']}.",
            "job": f"{target} works as a {people[target]['job']}.",
            "pet": f"{target} keeps {people[target]['pet']}.",
        }
        rows.append(_row([
            ("user", intros[0]),
            ("assistant", rng.choice(ACKS)),
            ("user", intros[1]),
            ("assistant", rng.choice(ACKS)),
            ("user", intros[2]),
            ("assistant", rng.choice(ACKS)),
            ("user", questions[field]),
            ("assistant", answers[field]),
        ]))
    return rows


def correction_rows(rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        dog1, dog2 = rng.sample(DOGS, 2)
        opener = rng.choice(["", "Hi! ", "Quick note: ", "By the way, ", "For reference, "])
        rows.append(_row([
            ("user", f"{opener}My dog is named {dog1}."),
            ("assistant", rng.choice(ACKS)),
            ("user", f"Sorry, correction: my dog is named {dog2}. {dog1} is my neighbor's dog."),
            ("assistant", rng.choice(ACKS)),
            ("user", "What is my dog's name?"),
            ("assistant", f"Your dog is named {dog2}."),
        ]))
    return rows


def make_rows(seed: int = 8) -> list[dict]:
    rng = random.Random(seed)
    rows = (preference_recall(rng, 50) + preference_update(rng, 40)
            + entity_tracking(rng, 40) + correction_rows(rng, 30))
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
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "multiturn_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier6")
    kept = []
    own_seen: set[str] = set()
    for row in rows:
        first = normalize(parse_messages(row["text"])[0][1])
        if first not in seen and first not in own_seen:
            own_seen.add(first)
            kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(rows)} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
