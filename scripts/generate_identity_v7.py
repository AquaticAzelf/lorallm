"""Generate the v7 identity chunk (2,100 rows).

Fixes v5's persona regression: direct/casual/technical/continuity rows are taken
verbatim from v3 (no appended tails), correction and affirmation keep v5's diversity,
and 600 no-tool conversational rows teach text acknowledgments instead of tool calls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.generate_identity_v5 as v5  # noqa: E402
from scripts.dataset_v7_config import load_dataset_v7_config  # noqa: E402
from scripts.generate_conversational_v7 import build as conversational_rows  # noqa: E402
from scripts.generate_identity_v3 import build as v3_build  # noqa: E402

OUT = ROOT / "data" / "persona_v7" / "identity.jsonl"


def build() -> list[dict]:
    cfg = load_dataset_v7_config()
    quotas = cfg["identity_slices"]
    v3_rows = v3_build()
    by_slice: dict[str, list[dict]] = {}
    for row in v3_rows:
        by_slice.setdefault(row["slice"], []).append(row)
    seen = {row["text"] for row in v3_rows
            if row["slice"] in ("correction", "affirmation")}
    rows: list[dict] = []
    for slice_name, count in quotas.items():
        if slice_name == "correction":
            rows.extend(v5._correction_rows(count, seen))
        elif slice_name == "affirmation":
            rows.extend(v5._affirmation_rows(count, seen))
        elif slice_name == "conversational":
            rows.extend(conversational_rows(count))
        else:
            pool = by_slice.get(slice_name, [])
            added = 0
            for row in pool:
                if row["text"] in seen:
                    continue
                seen.add(row["text"])
                rows.append(dict(row))
                added += 1
                if added == count:
                    break
            if added != count:
                raise SystemExit(f"identity slice {slice_name}: {added}/{count} from v3")
    if len(rows) != cfg["counts"]["identity"]:
        raise SystemExit(f"identity total: {len(rows)}")
    texts = [row["text"] for row in rows]
    if len(set(texts)) != len(texts):
        raise SystemExit("identity chunk contains duplicate text")
    return rows


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                   encoding="utf-8", newline="\n")
    print(f"WROTE {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
