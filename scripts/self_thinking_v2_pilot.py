#!/usr/bin/env python3
"""Self-thinking v2: rejection-sampled traces from our merged GGUF model.

Expands self_thinking_pilot to more families/items (new seeds): sample k
thinking traces per hard item from the merged control model via
llama-server, keep the first brute-verified trace per item. Answers are
computed by the teacher-pilot generators; grading reuses
teacher_thinking_v3.verify_v3 (numeric + weekday string).

    python scripts/self_thinking_v2_pilot.py [--seed 42] [--samples 3]
Server must be running externally (merged GGUF, port 18080).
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

from scripts import teacher_thinking_pilot as V1  # noqa: E402
from scripts import teacher_thinking_v3 as V3  # noqa: E402
from scripts.self_thinking_pilot import chat_sample, load_seen  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "self_thinking_v2.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    v1_items = [i for i in V1.hard_items(rng, 4)
                if i["template"] in ("digit_sum", "probability", "system", "lcm", "series_sum")]
    v3_items = [i for i in V3.hard_items_v3(rng, 3)
                if i["template"] in ("weekday", "compound_interest", "combined_average",
                                     "lattice_paths", "coprime_pairs")]
    items = v1_items + v3_items
    seen = load_seen(ROOT / "data" / "final_tier20")
    from scripts.validate_v8 import normalize
    items = [it for it in items if normalize(it["prompt"]) not in seen]
    print(f"items={len(items)} samples_per_item={args.samples}")

    def try_item(item: dict) -> tuple[dict, bool, str, str]:
        reason = "unverified"
        for k in range(args.samples):
            try:
                reasoning, content = chat_sample(
                    args.base_url, item["prompt"], seed=args.seed * 1000 + k)
            except Exception as exc:  # noqa: BLE001
                return item, False, f"http error: {type(exc).__name__}", ""
            ok, reason, text = V3.verify_v3(item, reasoning, content)
            if ok:
                return item, True, "ok", text
        return item, False, reason, ""

    kept: list[dict] = []
    totals: Counter = Counter()
    kept_counts: Counter = Counter()
    reasons: Counter = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for item, ok, reason, text in pool.map(try_item, items):
            totals[item["template"]] += 1
            reasons[reason] += 1
            if ok:
                kept_counts[item["template"]] += 1
                row = V1.build_row(item, text)
                row["source"] = "self-thinking-v2"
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
