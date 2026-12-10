#!/usr/bin/env python3
"""Thinking-trace pilot: verified Nanbeige reasoning traces for our student.

Generates from stock Nanbeige4.3-3B in THINKING mode (local llama-server,
enable_thinking=true) on hard programmatic problems whose answers are
computed by brute force/reference in this script, keeps only traces whose
final answer verifies exactly (teacher traces can be confidently wrong —
see digit-sum probe, 2026-12-10), and renders student rows whose assistant
turn carries the real trace inside <think>...</think>.

    python scripts/teacher_thinking_pilot.py [--seed 4]

Server must be running externally (llama-server, port 18080).
Plan: docs/superpowers/plans/2026-12-10-selfmod-verified-loop-plan.md
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

SUFFIX = "\nThink step by step, then give your final answer ending with a line 'Answer: <value>'."


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % d for d in range(2, math.isqrt(n) + 1))


def hard_items(rng: random.Random, per_family: int = 6) -> list[dict]:
    items: list[dict] = []

    def add(family: str, prompt: str, answer: str) -> None:
        items.append({"kind": "thinking", "template": family,
                      "prompt": prompt + SUFFIX, "answer": answer})

    for _ in range(per_family):
        s = rng.randint(6, 20)
        ans = sum(1 for n in range(100, 1000) if sum(map(int, str(n))) == s)
        add("digit_sum", f"How many 3-digit numbers have digits that sum to {s}?", str(ans))

        n_max = rng.randint(100, 1000)
        a, b = rng.sample(range(3, 10), 2)
        ans = sum(1 for n in range(1, n_max + 1) if n % a == 0 or n % b == 0)
        add("multiples_or", f"How many positive integers up to {n_max} are divisible by {a} or by {b} (or both)?", str(ans))

        m = rng.randint(30, 300)
        ans = sum(d for d in range(1, m + 1) if m % d == 0)
        add("sum_divisors", f"What is the sum of all positive divisors of {m}?", str(ans))

        lim = rng.randint(50, 300)
        ans = sum(1 for n in range(2, lim + 1) if _is_prime(n))
        add("prime_count", f"How many prime numbers are there up to {lim}?", str(ans))

        a, b = rng.sample(range(4, 19), 2)
        add("lcm", f"What is the smallest positive integer that is divisible by both {a} and {b}?", str(math.lcm(a, b)))

        base, exp, mod = rng.randint(2, 12), rng.randint(5, 30), rng.randint(5, 20)
        add("power_remainder", f"What is the remainder when {base} raised to the power {exp} is divided by {mod}?", str(pow(base, exp, mod)))

        first, diff, n = rng.randint(2, 20), rng.randint(2, 9), rng.randint(8, 25)
        ans = sum(first + diff * i for i in range(n))
        add("series_sum", f"What is the sum of the first {n} terms of the arithmetic sequence starting at {first} with a common difference of {diff}?", str(ans))

        red, blue = rng.randint(3, 9), rng.randint(2, 9)
        frac = Fraction(red * (red - 1), (red + blue) * (red + blue - 1))
        add("probability", f"A bag has {red} red marbles and {blue} blue marbles. Two marbles are drawn without replacement. "
                           f"What is the probability that both are red? Express your answer as a simplified fraction.", str(frac))

        x, y = rng.randint(2, 15), rng.randint(2, 15)
        c1, c2, c3, c4 = rng.sample(range(1, 8), 4)
        if c1 * c4 == c2 * c3:
            c4 += 1
        e1, e2 = c1 * x + c2 * y, c3 * x + c4 * y
        add("system", f"Solve the system: {c1}x + {c2}y = {e1} and {c3}x + {c4}y = {e2}, where x and y are integers. What is the value of x?", str(x))

    rng.shuffle(items)
    return items


def extract_answer(text: str) -> str | None:
    matches = re.findall(r"Answer:\s*(-?[\d][\d,]*\.?\d*(?:/\d+)?)", text or "")
    return matches[-1].replace(",", "") if matches else None


def answers_match(expected: str, got: str) -> bool:
    if got is None:
        return False
    try:
        return Fraction(got) == Fraction(expected)
    except (ValueError, ZeroDivisionError):
        pass
    try:
        return abs(float(got) - float(expected)) <= 0.011
    except ValueError:
        return False


def verify(item: dict, reasoning: str, content: str) -> tuple[bool, str, str]:
    """Return (ok, reason, student assistant text with real trace)."""
    got = extract_answer(content)
    if got is None:
        return False, "no answer line", ""
    if not answers_match(item["answer"], got):
        return False, "wrong answer", ""
    trace = (reasoning or "").strip()
    trace_words = len(trace.split())
    if trace_words < 30:
        return False, "trace too short", ""
    if trace_words > 700:
        return False, "trace too long", ""
    # Student final is canonicalized to the verified answer line: the
    # teacher's own final usually restates the whole solution, which would
    # teach duplicated reasoning after the trace. The trace itself and the
    # exact answer check above are unchanged.
    assistant = f"<think>\n{trace}\n</think>\n\nAnswer: {item['answer']}"
    return True, "ok", assistant


def build_row(item: dict, assistant_text: str) -> dict:
    text = (
        f"<|im_start|>user\n{item['prompt']}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_text}<|im_end|>"
    )
    return {"text": text, "section": "reasoning", "slice": "thinking_trace",
            "source": "nanbeige-thinking-v1", "license": "original", "kind": "thinking"}


def chat_thinking(base_url: str, prompt: str, max_tokens: int = 2048) -> tuple[str, str]:
    body = {
        "model": "nanbeige-q4km",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read().decode())
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    if not reasoning:
        match = re.search(r"<think>\n?(.*?)</think>", content, re.S)
        if match:
            reasoning = match.group(1).strip()
            content = (content[:match.start()] + content[match.end():]).strip()
    return reasoning, content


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
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--per-family", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "teacher_thinking_v1.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    items = hard_items(rng, args.per_family)
    seen = load_seen(ROOT / "data" / "final_tier4")
    items = [it for it in items if normalize(it["prompt"]) not in seen]
    print(f"items={len(items)}")

    def run_one(item: dict) -> tuple[dict, bool, str, str]:
        try:
            reasoning, content = chat_thinking(args.base_url, item["prompt"])
        except Exception as exc:  # noqa: BLE001
            return item, False, f"http error: {type(exc).__name__}", ""
        ok, reason, text = verify(item, reasoning, content)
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
                kept.append(build_row(item, text))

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
