#!/usr/bin/env python3
"""Repo v2 pilot: parametrized buggy-repo tasks (unique prompts per row).

Like repo_pilot v1 but test inputs are generated per variant and filtered
to inputs where buggy and correct implementations actually disagree, so
every row has a distinct failing suite. Diffs are applied with git and
the generated test suite re-run to green before a row is kept.

    python scripts/repo_v2_pilot.py [--seed 36] [--out data/repo_v2.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import repo_pilot as V1  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

WORDS = ["apple", "banana", "cherry", "delta", "ember", "fjord"]


def _inputs(rng: random.Random, fname: str) -> tuple:
    if fname == "sum_list":
        return ([rng.randint(-5, 20) for _ in range(rng.randint(0, 6))],)
    if fname == "clamp_value":
        return (rng.randint(-10, 20), 0, 10)
    if fname == "is_even":
        return (rng.randint(-20, 20),)
    if fname == "count_words":
        return (" ".join(rng.choices(WORDS, k=rng.randint(1, 5))),)
    if fname == "factorial":
        return (rng.randint(2, 8),)
    if fname == "reverse_words":
        return (" ".join(rng.choices(WORDS, k=rng.randint(2, 4))),)
    raise ValueError(fname)


def _exec(lines: list[str], fname: str, args: tuple):
    namespace: dict = {}
    exec("\n".join(lines), namespace)
    return namespace[fname](*args)


def _gen_tests(rng: random.Random, template) -> list[str] | None:
    fname, correct_lines, buggy_lines, _desc, _fixed_tests = template
    tests: list[str] = []
    seen: set[str] = set()
    attempts = 0
    while len(tests) < 3 and attempts < 40:
        attempts += 1
        args = _inputs(rng, fname)
        key = repr(args)
        if key in seen:
            continue
        seen.add(key)
        try:
            correct = _exec(correct_lines, fname, args)
            buggy = _exec(buggy_lines, fname, args)
        except Exception:
            continue
        if correct == buggy:
            continue  # non-discriminating input: bug invisible
        call = f"{fname}({', '.join(repr(a) for a in args)})"
        tests.append(f"assert {call} == {correct!r}")
    return tests if len(tests) == 3 else None


def edit_row(rng: random.Random, template) -> dict | None:
    fname, correct_lines, buggy_lines, bug_desc, _tests = template
    tests = _gen_tests(rng, template)
    if tests is None:
        return None
    buggy_code = "\n".join(buggy_lines)
    fixed_code = "\n".join(correct_lines)
    shuffled = rng.sample(tests, len(tests))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        V1._make_repo(tmp, buggy_code, shuffled)
        buggy_proc = V1._run([sys.executable, "-m", "pytest", "-q", "test_utils.py"], tmp)
        if buggy_proc.returncode == 0:
            return None
        raw = (buggy_proc.stdout + buggy_proc.stderr).splitlines()
        keep = [ln for ln in raw if "failed in" not in ln and "passed in" not in ln
                and not ln.startswith("====") and "short test summary" not in ln]
        failure_tail = "\n".join(keep[-6:])
        V1._run(["git", "init", "-q"], tmp)
        V1._run(["git", "config", "user.email", "gen@example.com"], tmp)
        V1._run(["git", "config", "user.name", "gen"], tmp)
        V1._run(["git", "add", "-A"], tmp)
        V1._run(["git", "commit", "-qm", "buggy"], tmp)
        diff_text = V1._git_diff(buggy_code + "\n", fixed_code + "\n")
        (tmp / "fix.diff").write_text(diff_text, encoding="utf-8")
        applied = V1._run(["git", "apply", "fix.diff"], tmp)
        if applied.returncode != 0:
            return None
        fixed_proc = V1._run([sys.executable, "-m", "pytest", "-q", "test_utils.py"], tmp)
        if fixed_proc.returncode != 0:
            return None
    prompt = (
        f"The repository below has a failing test suite. {fname} is broken: {bug_desc}. "
        "Fix utils.py with a unified diff.\n\n"
        f"```python\n# utils.py\n{buggy_code}\n```\n\n"
        f"```python\n# helpers.py\n{V1.HELPERS}```\n\n"
        f"Failing test output:\n{failure_tail}\n\n"
        "Reply with only the unified diff in a ```diff block."
    )
    text = (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n```diff\n{diff_text}```<|im_end|>"
    )
    return {"text": text, "section": "general", "slice": "repo_edit",
            "source": "repo-programmatic-v2", "license": "original", "kind": "repo_edit"}


def qa_row(rng: random.Random, template) -> dict | None:
    fname, correct_lines, buggy_lines, bug_desc, _tests = template
    for _attempt in range(20):
        args = _inputs(rng, fname)
        try:
            buggy_val = _exec(buggy_lines, fname, args)
            correct_val = _exec(correct_lines, fname, args)
        except Exception:
            continue
        if buggy_val == correct_val:
            continue
        buggy_code = "\n".join(buggy_lines)
        call = f"{fname}({', '.join(repr(a) for a in args)})"
        prompt = (
            f"Repository file utils.py:\n```python\n{buggy_code}\n```\n\n"
            f"Question: What does {call} return with this code, and why do the tests fail? Answer briefly."
        )
        answer = f"It returns {buggy_val!r}. The tests fail because {bug_desc}."
        text = (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>"
        )
        return {"text": text, "section": "general", "slice": "repo_qa",
                "source": "repo-programmatic-v2", "license": "original", "kind": "repo_qa"}
    return None


def make_rows(seed: int = 36) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for template in V1.TEMPLATES:
        for _ in range(8):
            row = edit_row(rng, template)
            if row:
                rows.append(row)
        for _ in range(4):
            row = qa_row(rng, template)
            if row:
                rows.append(row)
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
    ap.add_argument("--seed", type=int, default=36)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "repo_v2.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier19")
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
