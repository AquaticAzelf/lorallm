#!/usr/bin/env python3
"""Self-thinking rejection sampling from our own merged model (llama.cpp).

Samples k thinking traces per hard item from the merged control GGUF
(server must be running) on the families where the Nanbeige teacher was
weakest (digit_sum, probability, system, weekday, compound_interest,
combined_average), keeps the first brute-verified trace per item. Answers
are computed by the teacher-pilot generators; verification reuses
teacher_thinking_v3.verify_v3 (numeric + weekday string grading).

    python scripts/self_thinking_pilot.py [--seed 31] [--samples 3]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import teacher_thinking_pilot as V1  # noqa: E402
from scripts import teacher_thinking_v3 as V3  # noqa: E402
from scripts.validate_v8 import normalize, parse_messages  # noqa: E402


def chat_sample(base_url: str, prompt: str, seed: int) -> tuple[str, str]:
    body = {
        "model": "control-q5",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.9,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "max_tokens": 1536,
        "chat_template_kwargs": {"enable_thinking": True},
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read().decode())
    msg = data["choices"][0]["message"]
    return (msg.get("reasoning_content") or ""), (msg.get("content") or "")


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
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "self_thinking_v1.jsonl")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    v3_items = [i for i in V3.hard_items_v3(rng, 3)
                if i["template"] in ("weekday", "compound_interest", "combined_average")]
    v1_items = [i for i in V1.hard_items(rng, 3)
                if i["template"] in ("digit_sum", "probability", "system")]
    items = v3_items + v1_items
    seen = load_seen(ROOT / "data" / "final_tier11")
    items = [it for it in items if normalize(it["prompt"]) not in seen]
    print(f"items={len(items)} samples_per_item={args.samples}")

    def try_item(item: dict) -> tuple[dict, bool, str, str]:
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
                row["source"] = "self-thinking-v1"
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
