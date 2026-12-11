#!/usr/bin/env python3
"""Repo-edit + repo-Q&A pilot: planted-bug mini-repos, patch-verified.

Each fixture is a small repo (utils.py with one planted bug, helpers.py,
main.py, test_utils.py). The buggy version fails its tests (captured);
the reference fix is produced by difflib between buggy and corrected
utils.py, applied with `git apply` in the fixture, and the test suite is
re-run to green before the row is kept. Q&A rows ask about the buggy
repo's actual behavior, answered by executing its functions.

    python scripts/repo_pilot.py [--seed 34] [--out data/repo_v1.jsonl]
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

# (function name, correct body lines, buggy body lines, bug description, test cases as python asserts)
TEMPLATES = [
    (
        "sum_list",
        ["def sum_list(nums):", "    return sum(nums)"],
        ["def sum_list(nums):", "    return sum(nums) - 1"],
        "sum_list subtracts 1 from the total",
        ["assert sum_list([1, 2, 3]) == 6", "assert sum_list([]) == 0", "assert sum_list([5, -2, 4]) == 7"],
    ),
    (
        "clamp_value",
        ["def clamp_value(value, low, high):", "    return max(low, min(high, value))"],
        ["def clamp_value(value, low, high):", "    return min(high, value)"],
        "clamp_value never applies the lower bound",
        ["assert clamp_value(15, 0, 10) == 10", "assert clamp_value(-5, 0, 10) == 0", "assert clamp_value(5, 0, 10) == 5"],
    ),
    (
        "is_even",
        ["def is_even(n):", "    return n % 2 == 0"],
        ["def is_even(n):", "    return n % 2 == 1"],
        "is_even checks the wrong remainder",
        ["assert is_even(4) is True", "assert is_even(7) is False", "assert is_even(0) is True"],
    ),
    (
        "count_words",
        ["def count_words(text):", "    return len(text.split()) if text.strip() else 0"],
        ["def count_words(text):", "    return len(text.split()) + 1"],
        "count_words adds a phantom extra word",
        ["assert count_words('hello world') == 2", "assert count_words('one') == 1", "assert count_words('') == 0"],
    ),
    (
        "factorial",
        ["def factorial(n):", "    result = 1", "    for i in range(2, n + 1):", "        result *= i", "    return result"],
        ["def factorial(n):", "    result = 1", "    for i in range(2, n):", "        result *= i", "    return result"],
        "factorial stops one short of n in its loop",
        ["assert factorial(5) == 120", "assert factorial(0) == 1", "assert factorial(3) == 6"],
    ),
    (
        "reverse_words",
        ["def reverse_words(text):", "    return ' '.join(text.split()[::-1])"],
        ["def reverse_words(text):", "    return ' '.join(text.split())"],
        "reverse_words never reverses the word order",
        ["assert reverse_words('hello world ok') == 'ok world hello'", "assert reverse_words('one') == 'one'"],
    ),
]

HELPERS = '''def shout(text):
    return text.upper() + "!"


def is_short(text, limit=10):
    return len(text) <= limit
'''


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    import os

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # avoid stale .pyc after git apply (same-size, same-second mtime)
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=120, env=env)


def _make_repo(tmp: Path, utils_code: str, tests: list[str]) -> None:
    (tmp / "utils.py").write_text(utils_code + "\n", encoding="utf-8")
    (tmp / "helpers.py").write_text(HELPERS, encoding="utf-8")
    (tmp / "main.py").write_text(
        "from utils import sum_list\n\nprint(sum_list([1, 2, 3]))\n", encoding="utf-8")
    indented = "\n".join("    " + t for t in tests)
    test_code = f"from utils import *\n\n\ndef test_utils():\n{indented}\n"
    (tmp / "test_utils.py").write_text(test_code, encoding="utf-8")


def _git_diff(buggy: str, fixed: str) -> str:
    diff = difflib.unified_diff(
        buggy.splitlines(keepends=True), fixed.splitlines(keepends=True),
        fromfile="a/utils.py", tofile="b/utils.py",
    )
    return "diff --git a/utils.py b/utils.py\n" + "".join(diff)


def edit_row(rng: random.Random, template) -> dict:
    fname, correct_lines, buggy_lines, bug_desc, tests = template
    buggy_code = "\n".join(buggy_lines)
    fixed_code = "\n".join(correct_lines)
    tests = rng.sample(tests, len(tests))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        _make_repo(tmp, buggy_code, tests)
        buggy_proc = _run([sys.executable, "-m", "pytest", "-q", "test_utils.py"], tmp)
        assert buggy_proc.returncode != 0
        raw_lines = (buggy_proc.stdout + buggy_proc.stderr).splitlines()
        # Drop summary/timing lines so prompts are deterministic across runs.
        keep = [ln for ln in raw_lines
                if "failed in" not in ln and "passed in" not in ln
                and not ln.startswith("====") and "short test summary" not in ln]
        failure_tail = "\n".join(keep[-6:])
        # Apply reference diff via git apply and re-run to green.
        _run(["git", "init", "-q"], tmp)
        _run(["git", "config", "user.email", "gen@example.com"], tmp)
        _run(["git", "config", "user.name", "gen"], tmp)
        _run(["git", "add", "-A"], tmp)
        _run(["git", "commit", "-qm", "buggy"], tmp)
        diff_text = _git_diff(buggy_code + "\n", fixed_code + "\n")
        (tmp / "fix.diff").write_text(diff_text, encoding="utf-8")
        applied = _run(["git", "apply", "fix.diff"], tmp)
        assert applied.returncode == 0, applied.stderr
        fixed_proc = _run([sys.executable, "-m", "pytest", "-q", "test_utils.py"], tmp)
        assert fixed_proc.returncode == 0, fixed_proc.stdout + fixed_proc.stderr
    prompt = (
        f"The repository below has a failing test suite. {fname} is broken: {bug_desc}. "
        "Fix utils.py with a unified diff.\n\n"
        f"```python\n# utils.py\n{buggy_code}\n```\n\n"
        f"```python\n# helpers.py\n{HELPERS}```\n\n"
        f"Failing test output:\n{failure_tail}\n\n"
        "Reply with only the unified diff in a ```diff block."
    )
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```diff\n{diff_text}```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "repo_edit",
            "source": "repo-programmatic-v1", "license": "original", "kind": "repo_edit"}


def _exec_buggy(buggy_lines: list[str], expr: str):
    namespace: dict = {}
    exec("\n".join(buggy_lines), namespace)
    return eval(expr, namespace)


def qa_row(rng: random.Random, template) -> dict:
    fname, correct_lines, buggy_lines, bug_desc, tests = template
    buggy_code = "\n".join(buggy_lines)
    # build an example call from a randomly chosen asserted expression
    first_assert = rng.choice(tests).replace("assert ", "")
    expr = re.split(r" (?:==|is) ", first_assert)[0]
    actual = _exec_buggy(buggy_lines, expr)
    prompt = (
        f"Repository file utils.py:\n```python\n{buggy_code}\n```\n\n"
        f"Question: What does {expr} return with this code, and why do the tests fail? "
        "Answer briefly."
    )
    answer = f"It returns {actual!r}. The tests fail because {bug_desc}."
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "repo_qa",
            "source": "repo-programmatic-v1", "license": "original", "kind": "repo_qa"}


def make_rows(seed: int = 34) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for template in TEMPLATES:
        for _ in range(3):
            rows.append(edit_row(rng, template))
        for _ in range(3):
            rows.append(qa_row(rng, template))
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
    ap.add_argument("--seed", type=int, default=34)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "repo_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier17")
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
