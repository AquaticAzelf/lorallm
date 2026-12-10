#!/usr/bin/env python3
"""Thinking-trace v2: harder brute-verified families from Nanbeige-thinking.

Second slice of verified reasoning traces (54 prompts, 9 new families whose
answers are computed by brute force/reference here). Reuses verify/build
logic from teacher_thinking_pilot (canonical verified finals, trace caps);
rows are stamped source=nanbeige-thinking-v2.

    python scripts/teacher_thinking_v2.py [--seed 14]
Server must be running externally (llama-server, port 18080).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import teacher_thinking_pilot as V1  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

SUFFIX = V1.SUFFIX


def hard_items_v2(rng: random.Random, per_family: int = 8) -> list[dict]:
    items: list[dict] = []

    def add(family: str, prompt: str, answer: str) -> None:
        items.append({"kind": "thinking", "template": family,
                      "prompt": prompt + SUFFIX, "answer": answer})

    for _ in range(per_family):
        a, r, n = rng.randint(2, 9), rng.randint(2, 4), rng.randint(4, 9)
        ans = sum(a * r**i for i in range(n))
        add("geometric_series", f"What is the sum of the geometric sequence {a}, {a * r}, {a * r * r}, ... for the first {n} terms?", str(ans))

        a, m = rng.sample(range(3, 30), 2)
        if math.gcd(a, m) != 1:
            m += 1
        if math.gcd(a, m) != 1:
            a += 1
        ans = pow(a, -1, m)
        add("modular_inverse", f"Find the smallest positive integer x such that {a} times x leaves a remainder of 1 when divided by {m}.", str(ans))

        n = rng.randint(20, 200)
        fact = math.factorial(n)
        ans = len(str(fact)) - len(str(fact).rstrip("0"))
        add("trailing_zeros", f"How many trailing zeros does {n}! (the factorial of {n}) have?", str(ans))

        length, width, base, height = (rng.randint(6, 20) for _ in range(4))
        ans = length * width + base * height // 2 if (base * height) % 2 == 0 else length * width + base * height / 2
        ans_str = str(int(ans)) if float(ans).is_integer() else str(ans)
        add("composite_area", f"A rectangle of length {length} cm and width {width} cm is joined to a triangle with base {base} cm and height {height} cm. What is their combined area in square centimeters?", ans_str)

        p = rng.randint(1, 9)
        ans = sum(1 for n in range(10, 100) if (n // 10) * (n % 10) == p)
        add("digit_product", f"How many 2-digit numbers have a digit product equal to {p}?", str(ans))

        n = rng.randint(6, 20)
        add("handshakes", f"At a meeting, {n} people each shake hands once with every other person. How many handshakes take place in total?", str(n * (n - 1) // 2))

        a, b, c, m = (rng.randint(3, 40) for _ in range(4))
        add("remainder_chain", f"What is the remainder when (({a} + {b}) times {c}) is divided by {m}?", str(((a + b) * c) % m))

        da, db = rng.randint(3, 15), rng.randint(3, 15)
        frac = Fraction(da * db, da + db)
        add("work_together", f"Worker A can finish a job in {da} days and worker B in {db} days. Working together at the same rates, how many days will they take? Give the answer as a simplified fraction.", str(frac))

        steps, step_len = rng.randint(4, 12), rng.randint(2, 9)
        ans = steps * step_len
        add("staircase", f"A staircase has exactly {steps} flights, and each flight has {step_len} steps. How many steps are there in total?", str(ans))

    rng.shuffle(items)
    return items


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
    ap.add_argument("--seed", type=int, default=14)
    ap.add_argument("--per-family", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "teacher_thinking_v2.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    items = hard_items_v2(rng, args.per_family)
    seen = load_seen(ROOT / "data" / "final_tier8")
    items = [it for it in items if normalize(it["prompt"]) not in seen]
    print(f"items={len(items)}")

    def run_one(item: dict) -> tuple[dict, bool, str, str]:
        try:
            reasoning, content = V1.chat_thinking(args.base_url, item["prompt"])
        except Exception as exc:  # noqa: BLE001
            return item, False, f"http error: {type(exc).__name__}", ""
        ok, reason, text = V1.verify(item, reasoning, content)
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
                row["source"] = "nanbeige-thinking-v2"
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
