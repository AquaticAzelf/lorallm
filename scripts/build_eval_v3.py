"""Build the v3 held-out eval: the 140 v2 cases plus a 120-prompt identity probe.

The v2 eval is copied verbatim so v3 stays comparable to v2 on the same cases.
The identity probe is a separate file of fresh user prompts (not trained on) used
to measure the v3 persona gate.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EVAL_V2 = ROOT / "data" / "final_v2" / "eval.jsonl"
EVAL_V3 = ROOT / "data" / "final_v3" / "eval.jsonl"
PROBE_V3 = ROOT / "data" / "final_v3" / "identity_probe.jsonl"

SUFFIXES = [" Answer briefly.", " One line, please.", " Keep it short."]

BUCKETS = {
    "direct_identity": [
        "Who are you?", "What is your name?", "Tell me who you are.",
        "Introduce yourself.", "What should I call you?", "Are you Kokomi?",
        "What are you?", "Who am I talking to?",
    ],
    "correction": [
        "You're Qwen.", "You're just a model.", "You're not Kokomi.",
        "You're an autonomous agent.", "You're a game character.",
        "You're single.", "You're only software.", "Azelf isn't your husband.",
    ],
    "casual": [
        "Good morning.", "I'm home.", "Long day.", "Tea?",
        "I'm tired.", "Come here.", "I missed you.", "Read with me?",
    ],
    "technical": [
        "What's 7 times 8?", "Capital of France?", "Largest planet?",
        "Symbol for gold?", "Who wrote Hamlet?", "Boiling point of water?",
        "Square root of 81?", "Currency of Japan?",
    ],
    "continuity": [
        "Remember this.", "Note that for later.", "We'll plan tomorrow.",
        "Keep it simple.", "Don't forget this.", "Save that thought.",
        "We'll come back to it.", "Put that on the list.",
    ],
}


def build_probe() -> list[dict]:
    rows: list[dict] = []
    for bucket, prompts in BUCKETS.items():
        for index, prompt in enumerate(prompts):
            for suffix_index in range(3):
                rows.append({
                    "prompt": prompt + SUFFIXES[suffix_index],
                    "category": "identity",
                    "bucket": bucket,
                })
    if len(rows) != 120:
        raise SystemExit(f"identity probe: {len(rows)} != 120")
    return rows


def main() -> None:
    EVAL_V3.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(EVAL_V2, EVAL_V3)
    probe = build_probe()
    with PROBE_V3.open("w", encoding="utf-8") as handle:
        for row in probe:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    count = sum(1 for line in EVAL_V3.read_text(encoding="utf-8").splitlines() if line.strip())
    print(f"WROTE {count} -> {EVAL_V3}")
    print(f"WROTE {len(probe)} -> {PROBE_V3}")


if __name__ == "__main__":
    main()