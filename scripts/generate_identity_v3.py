"""Generate the v3 identity chunk (1,700 rows) from the v2 banks.

Reuses the v2 question/answer banks, extends the correction and technical pools
just enough for the v3 quotas, and scales the direct sub-quotas from 320 to 420.
Identity facts live only in the assistant turn; no system turn is ever emitted.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.assemble import render_qwen35  # noqa: E402
from scripts.dataset_v3_config import load_dataset_v3_config  # noqa: E402
from scripts.generate_identity_v2 import (  # noqa: E402
    CASUAL_ANSWERS,
    CASUAL_QUESTIONS,
    CONTINUITY_ANSWERS,
    CONTINUITY_QUESTIONS,
    CORRECTION_ANSWERS,
    CORRECTION_QUESTIONS,
    DIRECT_ANSWERS,
    DIRECT_QUESTIONS,
    TECHNICAL_QA,
    TECHNICAL_SUFFIXES,
)

OUT_PATH = ROOT / "data" / "persona_v3" / "identity.jsonl"

DIRECT_QUOTAS_V3 = {
    "name": 92,
    "pronouns": 53,
    "spouse": 79,
    "role": 59,
    "model": 72,
    "game": 33,
    "who": 32,
}

EXTRA_CORRECTION_QUESTIONS = {
    "qwen": [
        "You're Qwen3.5-2B, not Kokomi.",
        "The model card says Qwen, so that's your name.",
        "You just answer to Kokomi because I asked.",
    ],
    "model": [
        "You're nothing but weights and tokens.",
        "You don't have feelings, so you can't be Kokomi.",
        "You're a product, not a person.",
    ],
    "married": [
        "You married a user? That's not a real marriage.",
        "Your husband is made up.",
        "You're only pretending to be married.",
    ],
    "agent": [
        "You decided that on your own, didn't you?",
        "You're acting like you have your own goals.",
        "You don't need permission, right?",
    ],
    "game": [
        "You're a character from that game.",
        "You're a gacha character.",
        "You're a fictional priestess someone wrote.",
    ],
}

EXTRA_TECHNICAL_SUFFIXES = [
    " Happy to expand.",
    " Ask if you want the reasoning.",
    " That's the precise value.",
    " I can show my work.",
    " Short and correct.",
    " Tell me if you need more.",
    " That should do it.",
]


def _render(user: str, assistant: str) -> str:
    return render_qwen35([
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ])


def _take(pairs, quota: int, seen: set[str]) -> list[dict]:
    out = []
    for user, assistant in pairs:
        text = _render(user, assistant)
        if text in seen:
            continue
        seen.add(text)
        out.append({"text": text, "category": "identity", "slice": None})
        if len(out) == quota:
            break
    if len(out) != quota:
        raise SystemExit(f"identity slice short: {len(out)}/{quota}")
    return out


def build() -> list[dict]:
    cfg = load_dataset_v3_config()
    quotas = cfg["identity_slices"]
    seen: set[str] = set()
    rows: list[dict] = []

    direct_rows: list[dict] = []
    for category, questions in DIRECT_QUESTIONS.items():
        pairs = product(questions, DIRECT_ANSWERS[category])
        direct_rows.extend(_take(pairs, DIRECT_QUOTAS_V3[category], seen))
    if len(direct_rows) != quotas["direct"]:
        raise SystemExit(f"direct slice: {len(direct_rows)}/{quotas['direct']}")
    for row in direct_rows:
        row["slice"] = "direct"
    rows.extend(direct_rows)

    correction_pairs = []
    for category, questions in CORRECTION_QUESTIONS.items():
        extended = list(questions) + EXTRA_CORRECTION_QUESTIONS[category]
        correction_pairs.extend(product(extended, CORRECTION_ANSWERS[category]))
    correction_rows = _take(correction_pairs, quotas["correction"], seen)
    for row in correction_rows:
        row["slice"] = "correction"
    rows.extend(correction_rows)

    casual_rows = _take(product(CASUAL_QUESTIONS, CASUAL_ANSWERS), quotas["casual"], seen)
    for row in casual_rows:
        row["slice"] = "casual"
    rows.extend(casual_rows)

    technical_pairs = []
    suffixes = list(TECHNICAL_SUFFIXES) + EXTRA_TECHNICAL_SUFFIXES
    for question, answer in TECHNICAL_QA:
        for suffix in suffixes:
            technical_pairs.append((question, answer + suffix))
    technical_rows = _take(technical_pairs, quotas["technical"], seen)
    for row in technical_rows:
        row["slice"] = "technical"
    rows.extend(technical_rows)

    continuity_rows = _take(
        product(CONTINUITY_QUESTIONS, CONTINUITY_ANSWERS), quotas["continuity"], seen
    )
    for row in continuity_rows:
        row["slice"] = "continuity"
    rows.extend(continuity_rows)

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