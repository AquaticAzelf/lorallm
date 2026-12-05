"""Generate the v4 identity chunk (1,800 rows), correction-heavy.

Direct/casual/technical/continuity rows are re-used from v3. The correction
slice is expanded to 1,200 by prefix-variation over the v3 wrong-assertion bank,
keeping the rebuttal answers intact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v4_config import load_dataset_v4_config  # noqa: E402
from scripts.generate_identity_v3 import (  # noqa: E402
    CORRECTION_ANSWERS,
    EXTRA_CORRECTION_QUESTIONS,
    CORRECTION_QUESTIONS,
    _render,
    build as build_v3,
)

OUT_PATH = ROOT / "data" / "persona_v4" / "identity.jsonl"

PREFIXES = ("", "Actually, ", "Wait — ", "No, ")


def _correction_rows(quota: int, seen: set[str]) -> list[dict]:
    rows: list[dict] = []
    for category, questions in CORRECTION_QUESTIONS.items():
        extended = list(questions) + EXTRA_CORRECTION_QUESTIONS[category]
        answers = CORRECTION_ANSWERS[category]
        for question in extended:
            for prefix in PREFIXES:
                for answer in answers:
                    text = _render(prefix + question, answer)
                    if text in seen:
                        continue
                    seen.add(text)
                    rows.append({"text": text, "category": "identity",
                                 "slice": "correction"})
                    if len(rows) == quota:
                        return rows
    raise SystemExit(f"correction pool short: {len(rows)}/{quota}")


def build() -> list[dict]:
    cfg = load_dataset_v4_config()
    quotas = cfg["identity_slices"]
    v3_rows = build_v3()
    by_slice: dict[str, list[dict]] = {}
    for row in v3_rows:
        by_slice.setdefault(row["slice"], []).append(row)

    seen = {row["text"] for row in v3_rows}
    rows: list[dict] = []
    for slice_name, count in quotas.items():
        if slice_name == "correction":
            rows.extend(_correction_rows(count, seen))
        else:
            pool = by_slice.get(slice_name, [])
            if len(pool) < count:
                raise SystemExit(f"identity slice {slice_name}: {len(pool)}/{count}")
            rows.extend(pool[:count])
    if len(rows) != cfg["counts"]["identity"]:
        raise SystemExit(f"identity total: {len(rows)}")
    return rows


def main() -> None:
    rows = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"WROTE {len(rows)} -> {OUT_PATH}")


if __name__ == "__main__":
    main()