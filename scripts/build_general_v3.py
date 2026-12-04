"""Rebalance the v2 curated general pool to the v3 bucket counts.

v3 needs fewer general rows (4,900 vs 7,800) and the v2 curated pool already
exceeds every v3 bucket target, so this is a deterministic sub-selection, not a
new fetch. Text is already rendered with the pinned template and is passed
through unchanged.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v3_config import load_dataset_v3_config  # noqa: E402

RAW_PATH = ROOT / "data" / "general_v2" / "curated.jsonl"
OUT_PATH = ROOT / "data" / "general_v3" / "curated.jsonl"


def _sha(row: dict) -> str:
    return hashlib.sha256(row["text"].encode("utf-8")).hexdigest()


def build() -> list[dict]:
    """Return the v3 general chunk at the configured bucket counts."""
    cfg = load_dataset_v3_config()
    targets = cfg["general_buckets"]
    rows = [
        json.loads(line)
        for line in RAW_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_bucket: dict[str, list[dict]] = {}
    for row in rows:
        by_bucket.setdefault(row.get("bucket"), []).append(row)

    selected: list[dict] = []
    for bucket, count in targets.items():
        pool = sorted(by_bucket.get(bucket, []), key=_sha)
        if len(pool) < count:
            raise ValueError(f"general bucket {bucket!r} needs {count}, pool has {len(pool)}")
        selected.extend(pool[:count])

    if len(selected) != cfg["counts"]["general"]:
        raise ValueError(f"general chunk is {len(selected)}, expected {cfg['counts']['general']}")
    return selected


def write(rows: list[dict], path: Path | None = None) -> Path:
    target = path or OUT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    return target


def main() -> None:
    rows = build()
    path = write(rows)
    print(f"v3 general: {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()