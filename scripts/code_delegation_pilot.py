#!/usr/bin/env python3
"""Code-delegation pilot: compute via code instead of enumerating in-head.

For problem families where in-head enumeration fails (digit-sum counting,
calendar weekdays, compound interest, lattice paths, two-draw probability),
the assistant answer is a short program that computes the result, plus the
printed result. Every program is executed in-generator (subprocess) and
its stdout compared against the independently computed expected answer.

    python scripts/code_delegation_pilot.py [--seed 32] [--out data/code_delegation_v1.jsonl]
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _row(prompt: str, code: str, printed: str) -> dict:
    assistant = f"```python\n{code}\n```\n\nOutput: {printed}"
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant}<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "code_delegation",
            "source": "code-delegation-v1", "license": "original", "kind": "code_delegation"}


def _execute(code: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "solution.py"
        path.write_text(code, encoding="utf-8")
        proc = subprocess.run([sys.executable, str(path)], capture_output=True,
                              text=True, timeout=60, cwd=tmp)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def digit_sum_item(rng: random.Random) -> dict:
    s = rng.randint(10, 25)
    lo = rng.choice([10000, 100000])
    hi = rng.choice([99999, 999999]) if lo == 10000 else 999999
    prompt = (f"Write Python code that counts how many integers from {lo} to {hi} have digits summing to {s}, "
              "and prints the count. Reply with only Python code in a ```python block, then the output.")
    code = (
        f"count = 0\nfor n in range({lo}, {hi} + 1):\n"
        f"    if sum(int(d) for d in str(n)) == {s}:\n"
        "        count += 1\nprint(count)"
    )
    expected = str(sum(1 for n in range(lo, hi + 1) if sum(map(int, str(n))) == s))
    assert _execute(code) == expected
    return _row(prompt, code, expected)


def weekday_item(rng: random.Random) -> dict:
    y, m, d = rng.randint(2001, 2025), rng.randint(1, 12), rng.randint(1, 28)
    prompt = (f"Write Python code that determines the day of the week for {y}-{m:02d}-{d:02d} "
              "and prints the weekday name. Reply with only Python code in a ```python block, then the output.")
    code = (
        "import datetime\n\n"
        f"date = datetime.date({y}, {m}, {d})\n"
        "print(date.strftime('%A'))"
    )
    expected = WEEKDAYS[datetime.date(y, m, d).weekday()]
    assert _execute(code) == expected
    return _row(prompt, code, expected)


def compound_item(rng: random.Random) -> dict:
    principal = rng.choice([500, 800, 1000, 1200, 2000])
    rate, years = rng.randint(3, 9), rng.randint(2, 6)
    prompt = (f"Write Python code that computes the value of a ${principal} deposit after {years} years "
              f"at {rate}% annual interest compounded annually, rounded to the nearest dollar, and prints it. "
              "Reply with only Python code in a ```python block, then the output.")
    code = (
        f"balance = {principal}.0\nfor _ in range({years}):\n"
        f"    balance *= 1 + {rate} / 100\nprint(round(balance))"
    )
    expected = str(round(principal * (1 + rate / 100) ** years))
    assert _execute(code) == expected
    return _row(prompt, code, expected)


def lattice_item(rng: random.Random) -> dict:
    a, b = rng.randint(3, 8), rng.randint(3, 8)
    prompt = (f"Write Python code that counts shortest paths (only right or up moves) on a {a} by {b} grid "
              "from bottom-left to top-right, and prints the count. Reply with only Python code in a ```python block, then the output.")
    code = (
        "import math\n\n"
        f"print(math.comb({a + b}, {a}))"
    )
    expected = str(math.comb(a + b, a))
    assert _execute(code) == expected
    return _row(prompt, code, expected)


def probability_item(rng: random.Random) -> dict:
    red, blue = rng.randint(3, 9), rng.randint(2, 9)
    prompt = (f"Write Python code that computes the probability of drawing 2 red marbles without replacement "
              f"from a bag with {red} red and {blue} blue marbles, as a simplified fraction, and prints it. "
              "Reply with only Python code in a ```python block, then the output.")
    code = (
        "import math\nfrom fractions import Fraction\n\n"
        f"both_red = math.comb({red}, 2)\ntotal = math.comb({red + blue}, 2)\n"
        "print(Fraction(both_red, total))"
    )
    expected = str(Fraction(math.comb(red, 2), math.comb(red + blue, 2)))
    assert _execute(code) == expected
    return _row(prompt, code, expected)


BUILDERS = [(digit_sum_item, 10), (weekday_item, 10), (compound_item, 10),
            (lattice_item, 10), (probability_item, 10)]


def make_rows(seed: int = 32) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        for _ in range(count):
            rows.append(builder(rng))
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
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "code_delegation_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier16")
    kept, own = [], set()
    for row in rows:
        key = normalize(parse_messages(row["text"])[0][1])
        if key in seen or key in own:
            continue
        own.add(key)
        kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(rows)} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
