#!/usr/bin/env python3
"""Thinking-trace v3: 8 new brute-verified families from Nanbeige-thinking.

Inclusion-exclusion counts, sum of squares, coprime pair counts, calendar
weekdays, clock angles, compound interest, lattice paths, combined
averages — every answer computed by brute force/reference in this script
and verified exactly (numeric or string) before a trace is kept.

    python scripts/teacher_thinking_v3.py [--seed 20]
Server must be running externally (llama-server, port 18080).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import teacher_thinking_pilot as V1  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

SUFFIX = V1.SUFFIX
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def hard_items_v3(rng: random.Random, per_family: int = 8) -> list[dict]:
    items: list[dict] = []

    def add(family: str, prompt: str, answer: str) -> None:
        items.append({"kind": "thinking", "template": family,
                      "prompt": prompt + SUFFIX, "answer": answer})

    for _ in range(per_family):
        n = rng.randint(60, 300)
        a, b, c = sorted(rng.sample(range(3, 13), 3))
        ans = sum(1 for x in range(1, n + 1) if x % a == 0 or x % b == 0 or x % c == 0)
        add("inclusion3", f"How many positive integers up to {n} are divisible by {a}, {b}, or {c} (or any of them)?", str(ans))

        n = rng.randint(8, 30)
        ans = sum(i * i for i in range(1, n + 1))
        add("sum_squares", f"What is 1^2 + 2^2 + ... + {n}^2?", str(ans))

        n = rng.randint(8, 14)
        ans = sum(1 for x in range(1, n + 1) for y in range(x + 1, n + 1) if math.gcd(x, y) == 1)
        add("coprime_pairs", f"How many pairs (a, b) with 1 <= a < b <= {n} have a greatest common divisor of 1?", str(ans))

        y, m, d = rng.randint(2001, 2025), rng.randint(1, 12), rng.randint(1, 28)
        ans = WEEKDAYS[datetime.date(y, m, d).weekday()]
        add("weekday", f"On which day of the week did {y}-{m:02d}-{d:02d} fall? Answer with the weekday name.", ans)

        h, minute = rng.randint(1, 11), rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
        angle = abs(30 * h - 5.5 * minute) % 360
        angle = min(angle, 360 - angle)
        ans_str = str(int(angle)) if float(angle).is_integer() else str(angle)
        add("clock_angle", f"What is the smaller angle in degrees between the hour and minute hands of a clock at {h}:{minute:02d}?", ans_str)

        principal, rate, years = rng.choice([500, 800, 1000, 1200, 2000]), rng.randint(3, 9), rng.randint(2, 5)
        ans = round(principal * (1 + rate / 100) ** years)
        add("compound_interest", f"A deposit of ${principal} grows at {rate}% interest per year, compounded annually. "
                                 f"To the nearest dollar, how much is it worth after {years} years?", str(ans))

        a, b = rng.randint(2, 6), rng.randint(2, 6)
        ans = math.comb(a + b, a)
        add("lattice_paths", f"How many shortest paths (only moving right or up) are there on a grid from the bottom-left to the top-right corner of a {a} by {b} grid of cells?", str(ans))

        n1, avg1, n2, avg2 = rng.randint(10, 30), rng.randint(60, 85), rng.randint(10, 30), rng.randint(60, 85)
        total = n1 * avg1 + n2 * avg2
        combined = total / (n1 + n2)
        ans_str = str(int(combined)) if float(combined).is_integer() else str(round(combined, 2))
        add("combined_average", f"One class of {n1} students has an average score of {avg1}, and another class of {n2} students has an average score of {avg2}. "
                                f"What is the combined average score of all students?", ans_str)

    rng.shuffle(items)
    return items


def verify_v3(item: dict, reasoning: str, content: str) -> tuple[bool, str, str]:
    """Like V1.verify but also grades non-numeric (weekday) answers."""
    lines = re.findall(r"Answer:\s*(.+)", content or "")
    if not lines:
        return False, "no answer line", ""
    got = lines[-1].strip().strip(".")
    expected = item["answer"]
    if expected.isalpha():
        if got.lower() != expected.lower():
            return False, "wrong answer", ""
    elif not V1.answers_match(expected, V1.extract_answer(content) or ""):
        return False, "wrong answer", ""
    trace = (reasoning or "").strip()
    trace_words = len(trace.split())
    if trace_words < 30:
        return False, "trace too short", ""
    if trace_words > 700:
        return False, "trace too long", ""
    assistant = f"<think>\n{trace}\n</think>\n\nAnswer: {expected}"
    return True, "ok", assistant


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
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--per-family", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "teacher_thinking_v3.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    items = hard_items_v3(rng, args.per_family)
    seen = load_seen(ROOT / "data" / "final_tier10")
    items = [it for it in items if normalize(it["prompt"]) not in seen]
    print(f"items={len(items)}")

    def run_one(item: dict) -> tuple[dict, bool, str, str]:
        try:
            reasoning, content = V1.chat_thinking(args.base_url, item["prompt"])
        except Exception as exc:  # noqa: BLE001
            return item, False, f"http error: {type(exc).__name__}", ""
        ok, reason, text = verify_v3(item, reasoning, content)
        return item, ok, reason, text

    kept: list[dict] = []
    totals: Counter = Counter()
    kept_counts: Counter = Counter()
    reasons: Counter = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for item, ok, reason, text in pool.map(run_one, items):
            totals[item["template"]] += 1
            reasons[reason] += 1
            if ok:
                kept_counts[item["template"]] += 1
                row = V1.build_row(item, text)
                row["source"] = "nanbeige-thinking-v3"
                kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(items)} wrote {args.out}")
    for template in sorted(totals):
        print(f"  {template}: {kept_counts[template]}/{totals[template]}")
    print("reasons:", dict(reasons.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
