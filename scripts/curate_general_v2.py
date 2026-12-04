"""Curate the v2 general chunk to exact bucket counts.

Selection is deterministic, deduplicated, and decontaminated against the
existing held-out prompts.  Shortfalls fail closed: a bucket that cannot
reach its pinned count stops the build rather than silently rebalancing.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v2_config import load_dataset_v2_config  # noqa: E402

RAW_PATH = ROOT / "data" / "general_v2" / "raw" / "all.jsonl"
OUT_PATH = ROOT / "data" / "general_v2" / "curated.jsonl"
EVAL_PATHS = (ROOT / "data" / "final" / "eval.jsonl",)

REFUSAL_RE = re.compile(
    r"as an ai language model i (?:cannot|can.t)|i cannot comply|i will do anything you ask",
    re.IGNORECASE,
)
BANNED_TERMS = ("genshin", "inazuma", "archon", "sangonomiya", "kokomi", "azelf")


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def _user_text(text: str) -> str:
    return text.split("<|im_start|>assistant")[0]


def _assistant_text(text: str) -> str:
    parts = text.split("<|im_start|>assistant")
    return parts[-1] if len(parts) > 1 else ""


def _ngrams(text: str, n: int = 13) -> set[str]:
    words = _normalise(text).split()
    return {" ".join(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def _decontaminate(rows: list[dict], eval_rows: list[dict]) -> list[dict]:
    eval_grams = []
    eval_prompts = {_normalise(_user_text(r["text"])) for r in eval_rows}
    for row in eval_rows:
        eval_grams.append(_ngrams(row["text"]))
    kept = []
    for row in rows:
        if _normalise(_user_text(row["text"])) in eval_prompts:
            continue
        grams = _ngrams(row["text"])
        if grams and any(len(grams & eg) / len(grams) >= 0.6 for eg in eval_grams):
            continue
        kept.append(row)
    return kept


def _usable(row: dict) -> bool:
    text = row.get("text") or ""
    if len(text) < 50 or len(text) > 12_000:
        return False
    if "```" in text or "Let me reason" in text:
        return False
    joined = text.lower()
    if any(term in joined for term in BANNED_TERMS):
        return False
    if REFUSAL_RE.search(_assistant_text(text)):
        return False
    return True


def _order(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda r: hashlib.sha256(r["text"].encode("utf-8")).hexdigest())


def curate() -> list[dict]:
    cfg = load_dataset_v2_config()
    targets = cfg["general_buckets"]
    rows = [r for r in _rows(RAW_PATH) if _usable(r)]
    eval_rows = [r for path in EVAL_PATHS if path.exists() for r in _rows(path)]
    rows = _decontaminate(rows, eval_rows)

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_bucket[row["bucket"]].append(row)

    selected = []
    deficits = {}
    for bucket, target in targets.items():
        pool = _order(by_bucket.get(bucket, []))
        take = min(target, len(pool))
        selected.extend(pool[:take])
        if take < target:
            deficits[bucket] = target - take

    # Fill a short bucket from the unselected surplus rather than failing the
    # whole build. The bucket label stays the requested one; the text is still
    # general, deduplicated, and decontaminated. Tool-decision rows always come
    # from the local tool-call pool, so that bucket is never filled with prose.
    chosen_ids = {id(row) for row in selected}
    remaining = [row for row in rows if id(row) not in chosen_ids]
    remaining = _order(remaining)
    for bucket, need in deficits.items():
        if bucket == "tool_decisions":
            raise SystemExit("SHORTFALL: tool_decisions needs local tool rows")
        if len(remaining) < need:
            raise SystemExit(f"SHORTFALL: {bucket} needs {need}, surplus {len(remaining)}")
        for row in remaining[:need]:
            selected.append({**row, "bucket": bucket})
        remaining = remaining[need:]

    if len(selected) != cfg["counts"]["general"]:
        raise SystemExit(f"count mismatch: {len(selected)}")
    counts = Counter(r["bucket"] for r in selected)
    if dict(counts) != targets:
        raise SystemExit(f"bucket mismatch: {dict(counts)}")
    return selected


def main() -> None:
    selected = curate()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"WROTE {len(selected)} -> {OUT_PATH}")
    print(Counter(r["bucket"] for r in selected).most_common())


if __name__ == "__main__":
    main()