#!/usr/bin/env python3
"""Teacher pilot: Nanbeige (local llama-server) verified generation slice.

Generates answers from stock Nanbeige4.3-3B (GGUF via local llama-server,
non-thinking, card sampling settings) on fresh programmatic verifiable
prompts — multi-step arithmetic with computed answers and small coding
tasks with executable tests — and keeps only outputs that pass exact
verification. Kept rows are rendered in our ChatML format for a future
training tier. The server is started externally (see plan); this script
only talks HTTP to it.

    python scripts/teacher_pilot.py [--seed 3] [--out data/teacher_pilot_v1.jsonl]

Plan: docs/superpowers/plans/2026-12-10-selfmod-verified-loop-plan.md
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

NAMES = ["Maya", "Tom", "Priya", "Leo", "Ana", "Ben", "Sofia", "Sam", "Nina", "Omar"]
ITEMS = ["notebooks", "pencils", "mugs", "posters", "candles", "keyrings"]


def math_items(rng: random.Random, per_template: int = 10) -> list[dict]:
    items: list[dict] = []

    def add(template: str, prompt: str, answer: float) -> None:
        items.append({"kind": "math", "template": template,
                      "prompt": prompt + "\nShow brief steps, then end with a line 'Answer: <number>'.",
                      "answer": float(answer)})

    for _ in range(per_template):
        name, item = rng.choice(NAMES), rng.choice(ITEMS)
        price, n = rng.randint(3, 12), rng.randint(3, 9)
        change_options = [x for x in (5, 10, 20, 50) if x > price * n]
        paid = rng.choice(change_options) if change_options else price * n + 5
        add("change", f"{name} buys {n} {item} at ${price} each and pays with ${paid}. "
                      f"How much change does {name} get, in dollars?", paid - price * n)

        full = rng.choice([20, 25, 40, 50, 60, 80, 100])
        pct = rng.choice([10, 20, 25, 40, 50])
        add("discount", f"A jacket costs ${full}. It is discounted by {pct}%. "
                        f"How many dollars does a buyer pay?", full * (100 - pct) // 100)

        scores = [rng.randint(40, 99) for _ in range(4)]
        total = sum(scores)
        scores[3] += (4 - total % 4) % 4
        add("average", f"Quiz scores are {', '.join(map(str, scores))}. "
                       f"What is the average score?", sum(scores) / 4)

        age, mult = rng.randint(4, 15), rng.randint(2, 8)
        add("age", f"Sara is {age} years old. Her brother is {mult} times as old as Sara. "
                   f"How old is her brother?", age * mult)

        per_day, days = rng.randint(8, 30), rng.randint(2, 12)
        total_pages = per_day * days + rng.randint(5, 120)
        add("pages", f"A book has {total_pages} pages. Leo reads {per_day} pages a day "
                     f"for {days} days. How many pages are left unread?", total_pages - per_day * days)

        adults, adult_price = rng.randint(1, 6), rng.randint(8, 20)
        children, child_price = rng.randint(0, 6), rng.randint(3, 12)
        add("tickets", f"Adult tickets cost ${adult_price} and child tickets cost ${child_price}. "
                       f"A group buys {adults} adult tickets and {children} child tickets. "
                       f"What is the total cost in dollars?",
            adults * adult_price + children * child_price)

        per_pack, total_cookies = rng.randint(4, 12), rng.randint(20, 120)
        add("leftover", f"There are {total_cookies} cookies packed into boxes of {per_pack}. "
                        f"After making as many full boxes as possible, how many cookies are left over?",
            total_cookies % per_pack)

        d1, d2 = rng.randint(15, 200), rng.randint(15, 200)
        add("distance", f"A bus travels {d1} miles in the morning and {d2} miles in the afternoon. "
                        f"How many miles does it travel in total?", d1 + d2)
    rng.shuffle(items)
    return items


def _ints(rng: random.Random, lo: int, hi: int, n_lo: int = 3, n_hi: int = 8) -> tuple:
    return ([rng.randint(lo, hi) for _ in range(rng.randint(n_lo, n_hi))],)


def _nth_largest_args(rng: random.Random) -> tuple:
    nums = _ints(rng, 0, 30, 4, 7)[0]
    return (nums, rng.randint(1, len(nums)))


CODE_TEMPLATES = [
    ("sum_evens", "sum_evens(nums)", "return the sum of the even numbers in the list nums",
     lambda nums: sum(x for x in nums if x % 2 == 0), lambda r: _ints(r, -5, 20)),
    ("count_words", "count_words(text)", "return the number of words in the string text, splitting on whitespace",
     lambda text: len(text.split()), lambda r: (" ".join(r.choice(["red", "blue", "green", "cat", "dog"]) for _ in range(r.randint(1, 7))),)),
    ("reverse_words", "reverse_words(text)", "return the string text with its words in reverse order, joined by single spaces",
     lambda text: " ".join(text.split()[::-1]), lambda r: (" ".join(r.sample(["alpha", "beta", "gamma", "delta", "omega"], r.randint(2, 4))),)),
    ("clamp_value", "clamp_value(value, low, high)", "return value limited to the range low to high inclusive",
     lambda v, lo, hi: max(lo, min(hi, v)), lambda r: (r.randint(-10, 30), 0, 10)),
    ("longest_word", "longest_word(words)", "return the longest string in the list words (the first one if there is a tie)",
     lambda words: max(words, key=len), lambda r: (r.sample(["cat", "giraffe", "ox", "hippopotamus", "emu", "ant"], r.randint(2, 5)),)),
    ("count_vowels", "count_vowels(text)", "return how many vowels (a, e, i, o, u, case-insensitive) are in text",
     lambda text: sum(1 for c in text.lower() if c in "aeiou"), lambda r: ("".join(r.choice("bcdfghjklmnpqrstvwxzaeiouAEIOU") for _ in range(r.randint(3, 12))),)),
    ("flatten_once", "flatten_once(nested)", "return a flat list containing all items of the list of lists nested, in order",
     lambda nested: [x for sub in nested for x in sub], lambda r: ([[r.randint(0, 9) for _ in range(r.randint(0, 3))] for _ in range(r.randint(1, 4))],)),
    ("merge_counts", "merge_counts(first, second)", "return a new dict combining first and second, where values for the same key are added together",
     lambda a, b: {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)},
     lambda r: ({"a": r.randint(0, 5), "b": r.randint(0, 5)}, {"b": r.randint(0, 5), "c": r.randint(0, 5)})),
    ("is_palindrome", "is_palindrome(text)", "return True if text reads the same forwards and backwards ignoring case, otherwise False",
     lambda text: text.lower() == text.lower()[::-1], lambda r: (r.choice(["level", "Radar", "hello", "madam", "world", "noon"]),)),
    ("product_list", "product_list(nums)", "return the product of all numbers in the list nums (1 for an empty list)",
     lambda nums: __import__("math").prod(nums), lambda r: _ints(r, -3, 6, 1, 5)),
    ("dedupe_preserve", "dedupe_preserve(items)", "return the items with duplicates removed, keeping the first occurrence order",
     lambda items: list(dict.fromkeys(items)), lambda r: ([r.choice(["a", "b", "c", "d"]) for _ in range(r.randint(3, 8))],)),
    ("nth_largest", "nth_largest(nums, n)", "return the n-th largest number in nums (n starts at 1), assuming n is valid",
     lambda nums, n: sorted(nums, reverse=True)[n - 1], _nth_largest_args),
]


def code_items(rng: random.Random, variants_per_template: int = 3) -> list[dict]:
    items: list[dict] = []
    for name, sig, desc, ref, gen_args in CODE_TEMPLATES:
        for _ in range(variants_per_template):
            tests = []
            arg_sets = [gen_args(rng) for _ in range(3)]
            seen_args: set[str] = set()
            unique_args = []
            for args in arg_sets:
                key = repr(args)
                if key not in seen_args:
                    seen_args.add(key)
                    unique_args.append(args)
            for args in unique_args:
                tests.append((args, ref(*args)))
            prompt = (
                f"Write a Python function with this signature: `{sig}`. "
                f"It should {desc}. Return the result; do not print anything. "
                f"Reply with only the Python code in a ```python block."
            )
            items.append({"kind": "code", "template": name, "prompt": prompt,
                          "function": name, "tests": tests})
    rng.shuffle(items)
    return items


def extract_answer(text: str) -> float | None:
    matches = re.findall(r"Answer:\s*(-?[\d,]+\.?\d*)", text or "")
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def extract_code(text: str, function: str) -> str | None:
    match = re.search(r"```(?:python)?\n(.*?)```", text or "", re.S)
    if match:
        return match.group(1).strip()
    idx = (text or "").find(f"def {function}")
    if idx >= 0:
        return text[idx:].strip()
    return None


_UNSAFE = re.compile(r"\b(import|open|exec|eval|__|input|print)\b")


def check_code(code: str, function: str, tests: list) -> tuple[bool, str]:
    if _UNSAFE.search(code):
        return False, "unsafe tokens"
    harness = code + "\n"
    for args, expected in tests:
        harness += f"assert {function}({', '.join(repr(a) for a in args)}) == {expected!r}\n"
    harness += "print('OK')\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(path)], cwd=tmp, capture_output=True,
                text=True, timeout=10,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if proc.returncode != 0:
        return False, "tests failed"
    return True, "ok"


def clean_math_output(text: str) -> str:
    lines = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith(">") or stripped == "---":
            continue
        lines.append(line.replace("**", "").rstrip())
    return "\n".join(lines).strip()


def verify(item: dict, output: str) -> tuple[bool, str, str]:
    """Return (ok, reason, student-visible assistant text)."""
    if item["kind"] == "math":
        got = extract_answer(output)
        if got is None:
            return False, "no answer line", ""
        if abs(got - item["answer"]) > 0.011:
            return False, "wrong answer", ""
        cleaned = clean_math_output(output)
        if len(cleaned.split()) > 120:
            return False, "too long", ""
        return True, "ok", cleaned
    code = extract_code(output, item["function"])
    if code is None:
        return False, "no code", ""
    ok, reason = check_code(code, item["function"], item["tests"])
    if not ok:
        return False, reason, ""
    return True, "ok", f"```python\n{code}\n```"


def build_row(item: dict, assistant_text: str) -> dict:
    text = (
        f"<|im_start|>user\n{item['prompt']}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_text}<|im_end|>"
    )
    if item["kind"] == "math":
        return {"text": text, "section": "reasoning", "slice": "math_word",
                "source": "nanbeige-teacher-v1", "license": "original", "kind": "math"}
    return {"text": text, "section": "general", "slice": "code",
            "source": "nanbeige-teacher-v1", "license": "original", "kind": "code"}


def chat(base_url: str, prompt: str, max_tokens: int) -> str:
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
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--math-per-template", type=int, default=10)
    ap.add_argument("--code-variants", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "teacher_pilot_v1.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    items = math_items(rng, args.math_per_template) + code_items(rng, args.code_variants)
    seen = load_seen(ROOT / "data" / "final_tier3")
    items = [it for it in items if normalize(it["prompt"]) not in seen]
    print(f"items={len(items)}")

    def run_one(item: dict) -> tuple[dict, bool, str, str]:
        try:
            output = chat(args.base_url, item["prompt"],
                          220 if item["kind"] == "math" else 500)
        except Exception as exc:  # noqa: BLE001
            return item, False, f"http error: {type(exc).__name__}", ""
        ok, reason, text = verify(item, output)
        return item, ok, reason, text

    kept: list[dict] = []
    totals: Counter = Counter()
    kept_counts: Counter = Counter()
    reasons: Counter = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for item, ok, reason, text in pool.map(run_one, items):
            totals[item["kind"]] += 1
            reasons[reason] += 1
            if ok:
                kept_counts[item["kind"]] += 1
                kept.append(build_row(item, text))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(items)} wrote {args.out}")
    for kind in sorted(totals):
        print(f"  {kind}: {kept_counts[kind]}/{totals[kind]}")
    print("reasons:", dict(reasons.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
