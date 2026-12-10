#!/usr/bin/env python3
"""Code v2: harder execution-verified coding tasks from Nanbeige (local).

Second code slice with harder algorithmic templates than teacher_pilot v1
(search in sorted lists, merges, rotations, subarray sums, matrix diagonal,
grouping, cipher shifts, palindromic substrings, dict flattening). Every
candidate is executed against reference-computed tests in a subprocess;
only passing code becomes a student row. Reuses teacher_pilot's
verify/build/chat machinery; rows stamped source=nanbeige-code-v2.

    python scripts/teacher_code_v2.py [--seed 15]
Server must be running externally (llama-server, port 18080).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import teacher_pilot as V1  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402


def _matrix_arg(rng: random.Random) -> tuple:
    n = rng.randint(2, 4)
    return ([[rng.randint(0, 9) for _ in range(n)] for _ in range(n)],)


def _sorted_unique(rng: random.Random) -> list[int]:
    return sorted(rng.sample(range(0, 60), rng.randint(4, 8)))


def _lps(s: str) -> str:
    best = ""
    for i in range(len(s)):
        for j in range(i + 1, len(s) + 1):
            sub = s[i:j]
            if sub == sub[::-1] and len(sub) > len(best):
                best = sub
    return best


def _caesar(text: str, shift: int) -> str:
    out = []
    for ch in text:
        if "a" <= ch <= "z":
            out.append(chr((ord(ch) - 97 + shift) % 26 + 97))
        else:
            out.append(ch)
    return "".join(out)


TEMPLATES = [
    ("binary_search_index", "binary_search_index(sorted_nums, target)",
     "return the index of target in the ascending list sorted_nums, or -1 if target is not present",
     lambda nums, t: nums.index(t) if t in nums else -1,
     lambda r: (_s := _sorted_unique(r), r.choice(_s + [99, -1]))),
    ("merge_sorted", "merge_sorted(first, second)",
     "return a new sorted list containing all elements of the two ascending lists first and second",
     lambda a, b: sorted(a + b),
     lambda r: (sorted(r.choices(range(20), k=3)), sorted(r.choices(range(20), k=3)))),
    ("rotate_right", "rotate_right(items, k)",
     "return a new list with the elements of items rotated to the right by k positions (k may exceed the length)",
     lambda items, k: [items[(i - k) % len(items)] for i in range(len(items))] if items else [],
     lambda r: (r.choices(["a", "b", "c", "d", "e"], k=r.randint(3, 6)), r.randint(0, 9))),
    ("max_subarray_sum", "max_subarray_sum(nums)",
     "return the maximum sum of any contiguous subarray of the non-empty list nums",
     lambda nums: max(sum(nums[i:j + 1]) for i in range(len(nums)) for j in range(i, len(nums))),
     lambda r: ([r.randint(-5, 9) for _ in range(r.randint(3, 7))],)),
    ("sum_diagonal", "sum_diagonal(matrix)",
     "return the sum of the main diagonal of the square matrix matrix (a list of lists)",
     lambda m: sum(m[i][i] for i in range(len(m))),
     lambda r: _matrix_arg(r)),
    ("second_largest_unique", "second_largest_unique(nums)",
     "return the second largest distinct value in nums, assuming at least two distinct values exist",
     lambda nums: sorted(set(nums), reverse=True)[1],
     lambda r: (r.choices(range(10), k=r.randint(4, 8)),)),
    ("group_by_length", "group_by_length(words)",
     "return a dict mapping each word length to the list of words with that length, preserving order",
     lambda words: {n: [w for w in words if len(w) == n] for n in {len(w) for w in words}},
     lambda r: (r.choices(["cat", "dogs", "sun", "elephant", "ox", "tree"], k=r.randint(3, 6)),)),
    ("caesar_shift", "caesar_shift(text, shift)",
     "return text with each lowercase letter shifted forward by shift positions in the alphabet (wrap around); other characters are unchanged",
     _caesar,
     lambda r: (r.choice(["hello world", "zebra", "abc xyz"]), r.randint(1, 25))),
    ("longest_palindrome", "longest_palindrome(text)",
     "return the longest palindromic substring of text (the first one if there is a tie)",
     _lps,
     lambda r: (r.choice(["babad", "cbbd", "racecarx", "abacdfgdcaba", "forgeeksskeegfor"]),)),
    ("flatten_dict", "flatten_dict(d)",
     "return a flat dict where nested keys are joined with dots, e.g. {'a': {'b': 1}} becomes {'a.b': 1}",
     lambda d: {f"{pre}.{k}" if pre else k: v for k, v in d.items() for pre, v in
                ([(kk, vv) for kk, vv in _flatten(v).items()] if isinstance(v, dict) else [("", v)])},
     lambda r: ({"a": {"b": 1, "c": 2}, "d": 3},) if r.random() < 0.5 else ({"x": {"y": {"z": 9}}},)),
    ("count_frequencies", "count_frequencies(items)",
     "return a dict mapping each distinct item to how many times it appears in the list items",
     lambda items: {x: items.count(x) for x in set(items)},
     lambda r: (r.choices(["a", "b", "c"], k=r.randint(4, 8)),)),
    ("is_sorted_asc", "is_sorted_asc(nums)",
     "return True if the list nums is in non-decreasing order, otherwise False",
     lambda nums: all(nums[i] <= nums[i + 1] for i in range(len(nums) - 1)),
     lambda r: (r.choice([sorted(r.choices(range(15), k=5)),
                          [r.randint(0, 15) for _ in range(5)]]),)),
]


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def code_items_v2(rng: random.Random, variants_per_template: int = 4) -> list[dict]:
    items: list[dict] = []
    for name, sig, desc, ref, gen_args in TEMPLATES:
        for _ in range(variants_per_template):
            tests = []
            seen: set[str] = set()
            attempts = 0
            while len(tests) < 3 and attempts < 12:
                attempts += 1
                args = gen_args(rng)
                # second_largest_unique needs >=2 distinct values
                if name == "second_largest_unique" and len(set(args[0])) < 2:
                    continue
                key = repr(args)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    expected = ref(*args)
                except Exception:
                    continue
                tests.append((args, expected))
            prompt = (
                f"Write a Python function with this signature: `{sig}`. "
                f"It should {desc}. Return the result; do not print anything. "
                f"Reply with only the Python code in a ```python block."
            )
            items.append({"kind": "code", "template": name, "prompt": prompt,
                          "function": name, "tests": tests})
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
    ap.add_argument("--seed", type=int, default=15)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "teacher_code_v2.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    items = code_items_v2(rng, args.variants)
    seen = load_seen(ROOT / "data" / "final_tier8")
    items = [it for it in items if normalize(it["prompt"]) not in seen]
    print(f"items={len(items)}")

    def run_one(item: dict) -> tuple[dict, bool, str, str]:
        try:
            output = V1.chat(args.base_url, item["prompt"], 500)
        except Exception as exc:  # noqa: BLE001
            return item, False, f"http error: {type(exc).__name__}", ""
        ok, reason, text = V1.verify(item, output)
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
                row["source"] = "nanbeige-code-v2"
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
