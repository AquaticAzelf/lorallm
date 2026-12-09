#!/usr/bin/env python3
"""Check held-out rows for n-gram overlap with the training set.

Cheap, deterministic decontamination gate: word-level 13-grams, the same
order SmolLM2 uses. A held-out row is flagged when a large share of its
13-grams already appear in train. Exit code 1 if any row is flagged.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N = 13
FLAG = 0.5


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _grams(text: str) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i:i + N]) for i in range(len(words) - N + 1)}


def _split(text: str) -> tuple[str, str]:
    head, _, tail = text.rpartition("<|im_start|>assistant")
    return head, tail


def audit(train_path: Path, held_out_paths: list[Path]) -> dict:
    train_prompts: set[tuple[str, ...]] = set()
    train_answers: set[tuple[str, ...]] = set()
    for row in _rows(train_path):
        prompt, answer = _split(row["text"])
        train_prompts |= _grams(prompt)
        train_answers |= _grams(answer)
    report = {}
    for path in held_out_paths:
        flagged_prompt = []
        flagged_answer = []
        worst_prompt = 0.0
        worst_answer = 0.0
        for index, row in enumerate(_rows(path)):
            prompt, answer = _split(row["text"])
            prompt_grams, answer_grams = _grams(prompt), _grams(answer)
            if prompt_grams:
                overlap = len(prompt_grams & train_prompts) / len(prompt_grams)
                worst_prompt = max(worst_prompt, overlap)
                if overlap >= FLAG:
                    flagged_prompt.append({"row": index, "overlap": round(overlap, 3)})
            if answer_grams:
                overlap = len(answer_grams & train_answers) / len(answer_grams)
                worst_answer = max(worst_answer, overlap)
                if overlap >= FLAG:
                    flagged_answer.append({"row": index, "overlap": round(overlap, 3)})
        report[path.name] = {
            "worst_prompt_overlap": round(worst_prompt, 3),
            "worst_answer_overlap": round(worst_answer, 3),
            "flagged_prompts": flagged_prompt,
            "flagged_answers": flagged_answer,
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data" / "final_v8" / "train.jsonl"))
    ap.add_argument("--held-out", nargs="+", default=[
        str(ROOT / "data" / "final_v8" / "eval.jsonl"),
        str(ROOT / "data" / "final_v8" / "general.jsonl"),
        str(ROOT / "data" / "final_v8" / "probe.jsonl"),
    ])
    args = ap.parse_args()
    report = audit(Path(args.train), [Path(p) for p in args.held_out])
    print(json.dumps(report, indent=2))
    if any(entry["flagged_prompts"] for entry in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
