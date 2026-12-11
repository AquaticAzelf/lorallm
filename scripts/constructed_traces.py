#!/usr/bin/env python3
"""Constructed thinking traces for teacher-weak families, correct by code.

Weekday (Zeller congruence with every term computed), compound interest
(year-by-year balances), digit-sum counting (inclusion-exclusion with
computed correction terms), lattice paths (factorial substitution), and
two-draw probability (combination counts + gcd simplification). Traces
are templated from generator-computed intermediates and asserted against
independent brute-force/reference answers before writing.

    python scripts/constructed_traces.py [--seed 26] [--out data/constructed_thinking_v1.jsonl]
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import math
import random
import sys
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ZELLER_NAMES = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def _row(prompt: str, trace: str, answer: str) -> dict:
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"<think>\n{trace}\n</think>\n\nAnswer: {answer}<|im_end|>"
    )
    return {"text": text, "section": "reasoning", "slice": "thinking_trace",
            "source": "constructed-thinking-v1", "license": "original", "kind": "thinking"}


def weekday_item(rng: random.Random) -> dict:
    y, m, d = rng.randint(2001, 2025), rng.randint(1, 12), rng.randint(1, 28)
    q = d
    mm = m + 12 if m <= 2 else m
    yy = y - 1 if m <= 2 else y
    K, J = yy % 100, yy // 100
    term_m = (13 * (mm + 1)) // 5
    h = (q + term_m + K + K // 4 + J // 4 - 2 * J) % 7
    answer = ZELLER_NAMES[h]
    assert answer == WEEKDAYS[datetime.date(y, m, d).weekday()]
    adjusted = " (January/February count as months 13/14 of the previous year)" if m <= 2 else ""
    trace = (
        f"Use Zeller's congruence for the date {y}-{m:02d}-{d:02d}.{adjusted}\n"
        f"Here q = {q}, m = {mm}, K = {K} (year within century), J = {J} (century).\n"
        f"The month term is floor(13*({mm}+1)/5) = floor({13 * (mm + 1)}/5) = {term_m}.\n"
        f"h = ({q} + {term_m} + {K} + {K // 4} + {J // 4} - 2*{J}) mod 7 = {h}.\n"
        f"In Zeller's mapping h={h} means {answer}."
    )
    prompt = (f"On which day of the week did {y}-{m:02d}-{d:02d} fall? Answer with the weekday name.\n"
              "Think step by step, then give your final answer ending with a line 'Answer: <value>'.")
    return _row(prompt, trace, answer)


def compound_item(rng: random.Random) -> dict:
    principal = rng.choice([500, 800, 1000, 1200, 2000, 1500])
    rate = rng.randint(3, 9)
    years = rng.randint(2, 5)
    balance = Decimal(principal)
    lines = [f"Start with ${principal} at {rate}% per year."]
    for year in range(1, years + 1):
        interest = (balance * rate / 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        balance += interest
        lines.append(f"Year {year}: interest is {interest}, so the balance becomes {balance}.")
    answer = str(int(balance.quantize(Decimal("1"), rounding=ROUND_HALF_UP)))
    lines.append(f"After {years} years the balance is {balance}, which rounds to {answer} dollars.")
    trace = "\n".join(lines)
    prompt = (f"A deposit of ${principal} grows at {rate}% interest per year, compounded annually. "
              f"To the nearest dollar, how much is it worth after {years} years?\n"
              "Think step by step, then give your final answer ending with a line 'Answer: <value>'.")
    return _row(prompt, trace, answer)


def _comb(n: int, k: int) -> int:
    return math.comb(n, k) if 0 <= k <= n else 0


def digit_sum_item(rng: random.Random) -> dict:
    s = rng.randint(8, 18)
    brute = sum(1 for n in range(100, 1000) if sum(map(int, str(n))) == s)
    # x1=a-1 in 0..8, x2=b in 0..9, x3=c in 0..9, sum T=s-1. Inclusion-exclusion
    # over violations x1>=9, x2>=10, x3>=10.
    T = s - 1
    bounds = [9, 10, 10]
    total = _comb(T + 2, 2)
    corrections = []
    inclusion = total
    for r in range(1, 4):
        for subset in itertools.combinations(range(3), r):
            rest = T - sum(bounds[i] for i in subset)
            term = _comb(rest + 2, 2)
            if term:
                sign = "-" if r % 2 == 1 else "+"
                corrections.append((sign, subset, term))
                inclusion += term if r % 2 == 0 else -term
    assert inclusion == brute, (s, inclusion, brute)
    names = ["a>=10 impossible cap (x1>=9)", "b>=10", "c>=10"]
    corr_text = "; ".join(
        f"{sign} C({T - sum(bounds[i] for i in sub) + 2}, 2) = {term} for {', '.join(names[i] for i in sub)}"
        for sign, sub, term in corrections
    ) or "no corrections apply"
    trace = (
        f"Let the digits be a (1..9), b and c (0..9) with a+b+c={s}. "
        f"Substitute x1=a-1, x2=b, x3=c, so x1+x2+x3={T} with x1<=8 and x2,x3<=9.\n"
        f"Without the upper bounds there are C({T + 2}, 2) = {total} nonnegative solutions.\n"
        f"Subtract the bound violations by inclusion-exclusion: {corr_text}.\n"
        f"The count is {inclusion}."
    )
    prompt = (f"How many 3-digit numbers have digits that sum to {s}?\n"
              "Think step by step, then give your final answer ending with a line 'Answer: <value>'.")
    return _row(prompt, trace, str(brute))


def lattice_item(rng: random.Random) -> dict:
    a, b = rng.randint(2, 6), rng.randint(2, 6)
    n, k = a + b, min(a, b)
    ans = math.comb(n, k)
    trace = (
        f"A monotone path makes {a} right moves and {b} up moves, {n} moves in total. "
        f"Choose which {k} of the {n} moves are the {'right' if k == a else 'up'} moves.\n"
        f"The count is C({n}, {k}) = {n}! / ({k}! * {n - k}!) = {math.factorial(n)} / ({math.factorial(k)} * {math.factorial(n - k)}) = {ans}."
    )
    prompt = (f"How many shortest paths (only moving right or up) are there on a grid from the bottom-left to the top-right corner of a {a} by {b} grid of cells?\n"
              "Think step by step, then give your final answer ending with a line 'Answer: <value>'.")
    return _row(prompt, trace, str(ans))


def probability_item(rng: random.Random) -> dict:
    red, blue = rng.randint(3, 9), rng.randint(2, 9)
    both_red = math.comb(red, 2)
    total = math.comb(red + blue, 2)
    frac = Fraction(both_red, total)
    g = math.gcd(both_red, total)
    trace = (
        f"Choose any 2 marbles from {red + blue}: C({red + blue}, 2) = {total} equally likely pairs.\n"
        f"Favourable pairs are both red: C({red}, 2) = {both_red}.\n"
        f"The probability is {both_red}/{total}; dividing numerator and denominator by their gcd {g} gives {frac}."
    )
    prompt = (f"A bag has {red} red marbles and {blue} blue marbles. Two marbles are drawn without replacement. "
              "What is the probability that both are red? Express your answer as a simplified fraction.\n"
              "Think step by step, then give your final answer ending with a line 'Answer: <value>'.")
    return _row(prompt, trace, str(frac))


BUILDERS = [(weekday_item, 20), (compound_item, 20), (digit_sum_item, 20),
            (lattice_item, 20), (probability_item, 20)]


def make_rows(seed: int = 26) -> list[dict]:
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
    ap.add_argument("--seed", type=int, default=26)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "constructed_thinking_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier12")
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
