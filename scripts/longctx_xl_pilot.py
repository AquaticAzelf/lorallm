#!/usr/bin/env python3
"""Long-context XL rows: needle retrieval at ~3.2K and ~6K tokens.

Companion to longctx_pilot (which fits the current 2048 training window).
These rows deliberately exceed it — they are staged for a future
4096/8192-sequence arm and must NOT be merged into a 2048-sequence tier.
Answers are single planted code words (correct by construction).

    python scripts/longctx_xl_pilot.py [--seed 22] [--out data/longctx_xl_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.longctx_pilot import CODE_A, CODE_B, _filler, _row  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402


def make_rows(seed: int = 22) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for n_sent, count in ((160, 20), (300, 20)):
        for _ in range(count):
            sents = _filler(rng, n_sent)
            code = f"{rng.choice(CODE_A)}-{rng.choice(CODE_B)}-{rng.randint(1, 9)}"
            pos = rng.randrange(len(sents))
            sents.insert(pos, f"Remember the code word is {code}.")
            user = ("Passage:\n" + " ".join(sents) +
                    "\n\nQuestion: What code word is planted in the passage as a memory marker? "
                    "Answer with the code word only.")
            row = _row(user, code)
            row["slice"] = "long_context_xl"
            row["source"] = "longctx-xl-v1"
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
    ap.add_argument("--seed", type=int, default=22)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "longctx_xl_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier10")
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
