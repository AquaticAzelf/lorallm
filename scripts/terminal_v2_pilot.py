#!/usr/bin/env python3
"""Terminal v2 pilot: grep-files, wc, diff, tar listing, sed replace, uniq.

All commands executed for real (Git Bash) in temp fixtures generated per
row; finals grounded in executed outputs / python-side ground truth.
Families: grep_files, wc_per_file, diff_files, tar_list, sed_replace,
sort_uniq.

    python scripts/terminal_v2_pilot.py [--seed 37] [--out data/terminal_v2.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.terminal_pilot import BASH, _cmd, _row, _run_bash, _terminal_turn  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

WORDS = ["harbor", "lantern", "meadow", "ledger", "baskets", "falcon"]
NAMES = ["alpha", "bravo", "cedar", "delta", "ember", "fjord"]


def grep_files(rng: random.Random, tmp: Path) -> dict:
    word = rng.choice(WORDS)
    hits = []
    filler_words = [w for w in WORDS if w != word]
    for name in rng.sample(NAMES, 4):
        has = rng.random() < 0.6
        lines = [f"entry about {w}" for w in rng.choices(filler_words, k=3)]
        if has:
            lines.insert(rng.randrange(len(lines) + 1), f"the {word} appears here")
            hits.append(f"{name}.md")
        (tmp / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out, rc = _run_bash(tmp, f"grep -l '{word}' *.md | sort")
    assert rc in (0, 1)  # grep exits 1 when nothing matches
    listed = sorted(line.strip() for line in out.splitlines() if line.strip())
    assert listed == sorted(hits), (listed, hits)
    first = rng.choice([
        f"Which .md files mention '{word}'?",
        f"List the .md files that contain the word '{word}', sorted.",
        f"Search the .md files for '{word}' and list the matching filenames.",
    ])
    final = (f"Files mentioning '{word}': {', '.join(sorted(hits))}." if hits
             else f"No .md file mentions '{word}'.")
    return _row([
        ("user", first),
        ("assistant", _cmd(f"grep -l '{word}' *.md | sort")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", final),
    ])


def wc_per_file(rng: random.Random, tmp: Path) -> dict:
    names = rng.sample(NAMES, rng.randint(2, 4))
    counts = {}
    for name in names:
        n = rng.randint(2, 9)
        counts[f"{name}.txt"] = n
        (tmp / f"{name}.txt").write_text("".join(f"line {i}\n" for i in range(n)), encoding="utf-8")
    out, rc = _run_bash(tmp, "wc -l *.txt")
    assert rc == 0
    final = "Line counts:\n" + "\n".join(
        f"{counts[f]} {f}" for f in sorted(counts))
    # wc output lines must match ground truth counts
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] in counts:
            assert int(parts[0]) == counts[parts[1]]
    return _row([
        ("user", rng.choice([
            "Show the line count of each .txt file in the current directory.",
            "How many lines does each .txt file have? List every file with its count.",
        ])),
        ("assistant", _cmd("wc -l *.txt")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", final),
    ])


def diff_files(rng: random.Random, tmp: Path) -> dict:
    base = [f"section {i} content" for i in range(1, 7)]
    changed = list(base)
    idx = rng.randrange(len(changed))
    changed[idx] = f"section {idx + 1} UPDATED"
    (tmp / "a.txt").write_text("\n".join(base) + "\n", encoding="utf-8")
    (tmp / "b.txt").write_text("\n".join(changed) + "\n", encoding="utf-8")
    out, rc = _run_bash(tmp, "diff a.txt b.txt || true")
    assert changed[idx] in out and base[idx] in out
    return _row([
        ("user", "Show the differences between a.txt and b.txt."),
        ("assistant", _cmd("diff a.txt b.txt || true")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", f"Only one line differs: a.txt has '{base[idx]}' where b.txt has '{changed[idx]}'."),
    ])


def tar_list(rng: random.Random, tmp: Path) -> dict:
    names = rng.sample(NAMES, rng.randint(2, 4))
    archive = tmp / "bundle.tar"
    with tarfile.open(archive, "w") as tf:
        for name in names:
            member = tmp / f"{name}.dat"
            member.write_text(f"payload {name}\n", encoding="utf-8")
            tf.add(member, arcname=f"{name}.dat")
    out, rc = _run_bash(tmp, "tar -tf bundle.tar")
    assert rc == 0
    listed = sorted(line.strip() for line in out.splitlines() if line.strip())
    assert listed == sorted(f"{n}.dat" for n in names)
    return _row([
        ("user", "List the contents of bundle.tar."),
        ("assistant", _cmd("tar -tf bundle.tar")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", f"The archive contains: {', '.join(listed)}."),
    ])


def sed_replace(rng: random.Random, tmp: Path) -> dict:
    old, new = rng.sample(WORDS, 2)
    lines = [f"the {old} sits by the {rng.choice(WORDS)}" for _ in range(3)]
    lines.append(f"another {old} mention here")
    (tmp / "notes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    expected = [ln.replace(old, new) for ln in lines]
    out, rc = _run_bash(tmp, f"sed -i 's/{old}/{new}/g' notes.txt")
    assert rc == 0
    out2, rc2 = _run_bash(tmp, "cat notes.txt")
    assert out2.splitlines() == expected
    return _row([
        ("user", f"In notes.txt, replace every occurrence of '{old}' with '{new}', then show the file."),
        ("assistant", _cmd(f"sed -i 's/{old}/{new}/g' notes.txt")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", _cmd("cat notes.txt")),
        ("user", _terminal_turn(out2, rc2)),
        ("assistant", "After the replacement, notes.txt reads:\n" + "\n".join(expected)),
    ])


def sort_uniq(rng: random.Random, tmp: Path) -> dict:
    words = rng.choices(WORDS, k=rng.randint(6, 10))
    (tmp / "words.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    out, rc = _run_bash(tmp, "sort words.txt | uniq -c")
    assert rc == 0
    from collections import Counter
    counts = Counter(words)
    final = "Counts per distinct word:\n" + "\n".join(
        f"{counts[w]} {w}" for w in sorted(counts))
    for line in out.splitlines():
        n, w = line.split()
        assert int(n) == counts[w]
    return _row([
        ("user", "Count how many times each distinct word appears in words.txt, sorted alphabetically."),
        ("assistant", _cmd("sort words.txt | uniq -c")),
        ("user", _terminal_turn(out, rc)),
        ("assistant", final),
    ])


BUILDERS = [(grep_files, 12), (wc_per_file, 12), (diff_files, 12),
            (tar_list, 12), (sed_replace, 12), (sort_uniq, 12)]


def make_rows(seed: int = 37) -> list[dict]:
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
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "terminal_v2.jsonl")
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
