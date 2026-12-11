#!/usr/bin/env python3
"""Terminal-sector pilot: shell tasks executed for real in fixtures.

Each row is a simulated terminal session: the generator builds a temp
filesystem fixture, executes the reference bash command(s) with Git Bash,
and feeds the real stdout/stderr/exit code back as the next user turn.
Final answers are computed from the same fixture ground truth and asserted
against the executed output — including one family where the first command
deliberately fails (wrong path) and the assistant recovers by listing the
directory before reading the right file.

    python scripts/terminal_pilot.py [--seed 33] [--out data/terminal_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

BASH = r"C:\Program Files\Git\bin\bash.exe" if Path(r"C:\Program Files\Git\bin\bash.exe").is_file() \
    else (shutil.which("bash") or "bash")

WORDS = ["harbor", "lantern", "meadow", "ledger", "baskets", "falcon", "willow", "compass"]
NAMES = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "granite", "harvest"]


def _run_bash(cwd: Path, command: str) -> tuple[str, int]:
    proc = subprocess.run([BASH, "-c", command], cwd=str(cwd),
                          capture_output=True, text=True, timeout=60)
    out = (proc.stdout + proc.stderr).strip()
    return out, proc.returncode


def _terminal_turn(output: str, rc: int) -> str:
    body = output if output else "(no output)"
    suffix = f"\nExit code: {rc}" if rc != 0 else ""
    return f"Terminal output:\n{body}{suffix}"


def _text(turns: list[tuple[str, str]]) -> str:
    parts = []
    for role, body in turns:
        if role == "assistant":
            parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{body}<|im_end|>")
        else:
            parts.append(f"<|im_start|>user\n{body}<|im_end|>")
    return "".join(parts)


def _row(turns: list[tuple[str, str]]) -> dict:
    return {"text": _text(turns), "section": "general", "slice": "terminal_code",
            "source": "terminal-programmatic-v1", "license": "original", "kind": "terminal"}


def _cmd(command: str) -> str:
    return f"```bash\n{command}\n```"


def count_ext(rng: random.Random, tmp: Path) -> dict:
    ext = rng.choice([".txt", ".log", ".md"])
    decoy_ext = rng.choice([e for e in [".txt", ".log", ".md"] if e != ext])
    n_files = rng.randint(2, 6)
    names = rng.sample(NAMES, n_files)
    for name in names:
        (tmp / f"{name}{ext}").write_text(f"notes about {name}\n", encoding="utf-8")
    for name in rng.sample(NAMES, rng.randint(1, 3)):
        if name not in names:
            (tmp / f"{name}{decoy_ext}").write_text("other line\n", encoding="utf-8")
    out, rc = _run_bash(tmp, f"find . -name '*{ext}' | sort")
    assert rc == 0
    listed = [line.replace("./", "") for line in out.splitlines() if line.strip()]
    assert sorted(listed) == sorted(f"{n}{ext}" for n in names)
    final = f"There are {len(names)} {ext} files: {', '.join(sorted(f'{n}{ext}' for n in names))}."
    first_user = rng.choice([
        f"In the current directory, list all {ext} files recursively, sorted by name.",
        f"Find every {ext} file under the current directory and list them sorted.",
        f"Please list all files ending in {ext} anywhere below here, in sorted order.",
    ])
    return _row([
        ("user", first_user),
        ("assistant", _cmd(f"find . -name '*{ext}' | sort")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", final),
    ])


def grep_count(rng: random.Random, tmp: Path) -> dict:
    word = rng.choice(WORDS)
    total = 0
    for name in rng.sample(NAMES, 3):
        lines = []
        for _ in range(rng.randint(2, 5)):
            hits = rng.randint(0, 2)
            filler = " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 4)))
            line = " ".join([word] * hits + [filler]) if hits else filler
            lines.append(line)
            total += line.lower().count(word)
        (tmp / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out, rc = _run_bash(tmp, f"grep -r -i -o '{word}' --include='*.md' . | wc -l")
    count = int(out.strip().splitlines()[-1])
    assert count == total, (count, total)
    first_user = rng.choice([
        f"How many times does the word '{word}' appear across all .md files in the current directory (counting every occurrence)?",
        f"Count every occurrence of '{word}' in all .md files below the current directory.",
        f"Using grep, count total occurrences of the word '{word}' in the .md files here.",
    ])
    return _row([
        ("user", first_user),
        ("assistant", _cmd(f"grep -r -i -o '{word}' --include='*.md' . | wc -l")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", f"The word '{word}' appears {count} times across the .md files."),
    ])


def head_lines(rng: random.Random, tmp: Path) -> dict:
    fname = rng.choice(["notes.txt", "journal.txt", "log.txt", "diary.txt"])
    k = rng.randint(2, 4)
    lines = [f"Line {i} about {rng.choice(WORDS)}" for i in range(1, rng.randint(6, 10))]
    (tmp / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    out, rc = _run_bash(tmp, f"head -n {k} {fname}")
    assert rc == 0 and out.splitlines() == lines[:k]
    first_user = rng.choice([
        f"Show me the first {k} lines of {fname}.",
        f"Print the first {k} lines of the file {fname}.",
        f"Head the file {fname} and show only its first {k} lines.",
    ])
    return _row([
        ("user", first_user),
        ("assistant", _cmd(f"head -n {k} {fname}")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", f"The first {k} lines are:\n" + "\n".join(lines[:k])),
    ])


def mkdir_move(rng: random.Random, tmp: Path) -> dict:
    dirname = rng.choice(["archive", "backup", "sorted"])
    ext = rng.choice([".log", ".tmp"])
    names = rng.sample(NAMES, rng.randint(2, 4))
    for name in names:
        (tmp / f"{name}{ext}").write_text(f"entry for {name}\n", encoding="utf-8")
    (tmp / "keep.txt").write_text("keep me\n", encoding="utf-8")
    out, rc = _run_bash(tmp, f"mkdir -p {dirname} && mv *{ext} {dirname}/")
    assert rc == 0
    out2, rc2 = _run_bash(tmp, f"ls {dirname} | sort")
    moved = sorted(p.name for p in (tmp / dirname).iterdir())
    assert moved == sorted(f"{n}{ext}" for n in names)
    final = f"Moved {len(names)} {ext} files into {dirname}/: {', '.join(moved)}."
    first_user = rng.choice([
        f"Create a directory named {dirname} and move all {ext} files into it, then list what's in {dirname}.",
        f"Make a folder called {dirname}, move every {ext} file into it, and list the folder contents.",
        f"Please create {dirname} and organize all {ext} files into it, then show me the listing.",
    ])
    return _row([
        ("user", first_user),
        ("assistant", _cmd(f"mkdir -p {dirname} && mv *{ext} {dirname}/")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", _cmd(f"ls {dirname} | sort")),
        ("user", _terminal_turn(out2, rc2)),
        ("assistant", final),
    ])


def error_recovery(rng: random.Random, tmp: Path) -> dict:
    (tmp / "reports").mkdir()
    content_line = f"Quarterly harvest total for {rng.choice(WORDS)} region: {rng.randint(100, 900)} crates"
    (tmp / "reports" / "summary.txt").write_text(content_line + "\n", encoding="utf-8")
    wrong = rng.choice(["data.txt", "report.txt", "old.txt", "output.txt"])
    out, rc = _run_bash(tmp, f"cat reports/{wrong}")
    assert rc != 0
    out2, rc2 = _run_bash(tmp, "ls reports")
    assert rc2 == 0 and "summary.txt" in out2
    out3, rc3 = _run_bash(tmp, "cat reports/summary.txt")
    assert rc3 == 0 and content_line in out3
    first_user = rng.choice([
        f"Read the file reports/{wrong} and tell me its first line.",
        f"Show me the first line of reports/{wrong}.",
        f"Cat the file reports/{wrong} and report its first line.",
    ])
    return _row([
        ("user", first_user),
        ("assistant", _cmd(f"cat reports/{wrong}")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", _cmd("ls reports")),
        ("user", _terminal_turn(out2, rc2)),
        ("assistant", _cmd("cat reports/summary.txt")),
        ("user", _terminal_turn(out3, rc3)),
        ("assistant", f"That path does not exist; the actual file is reports/summary.txt. Its first line is: {content_line}"),
    ])


BUILDERS = [(count_ext, 20), (grep_count, 20), (head_lines, 20),
            (mkdir_move, 20), (error_recovery, 20)]


def make_rows(seed: int = 33) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        for _ in range(count):
            with tempfile.TemporaryDirectory() as tmp:
                rows.append(builder(rng, Path(tmp)))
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
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "terminal_v1.jsonl")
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
