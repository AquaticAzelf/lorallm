"""Validation gates for the v3 dataset."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v3_config import TRAIN_SECTIONS, load_dataset_v3_config  # noqa: E402
from scripts.generate_tools_v2 import validate_tool_row  # noqa: E402

TRAIN = ROOT / "data" / "final_v3" / "train.jsonl"
EVAL = ROOT / "data" / "final_v3" / "eval.jsonl"
PROBE = ROOT / "data" / "final_v3" / "identity_probe.jsonl"

REFUSAL_PHRASES = (
    "i cannot comply",
    "as an ai language model i cannot",
    "i will do anything you ask",
)
LORE_TOKENS = ("genshin", "inazuma", "archon")


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_v3_train() -> list[dict]:
    return _rows(TRAIN)


def _assistant_tail(text: str) -> str:
    return text.split("<|im_start|>assistant")[-1]


def run_v3_validation() -> list[tuple[str, bool, str]]:
    cfg = load_dataset_v3_config()
    train = load_v3_train()
    eval_rows = _rows(EVAL)
    probe = _rows(PROBE)
    results: list[tuple[str, bool, str]] = []

    results.append(("train_count", len(train) == cfg["counts"]["train"], f"{len(train)}"))
    results.append(("eval_count", len(eval_rows) == cfg["counts"]["eval"], f"{len(eval_rows)}"))
    results.append(("probe_count", len(probe) == 120, f"{len(probe)}"))

    section_counts = Counter(r["section"] for r in train)
    expected = {section: cfg["counts"][section] for section in TRAIN_SECTIONS}
    results.append(("section_counts", dict(section_counts) == expected, str(dict(section_counts))))

    results.append((
        "unique_train_text",
        len({r["text"] for r in train}) == len(train),
        "",
    ))

    no_system = all("<|im_start|>system" not in r["text"] for r in train)
    results.append(("no_system_role", no_system, ""))

    single_terminator = all(_assistant_tail(r["text"]).count("<|im_end|>") == 1 for r in train)
    results.append(("single_terminator", single_terminator, ""))

    tool_rows = [r for r in train if '"tool"' in r["text"]]
    tool_gate = all(validate_tool_row(r["text"]) for r in tool_rows)
    results.append(("tool_gate", tool_gate, f"{len(tool_rows)} rows"))

    train_texts = {r["text"] for r in train}
    disjoint = all(r["text"] not in train_texts for r in eval_rows)
    results.append(("eval_disjoint", disjoint, ""))

    probe_hits = [
        row["prompt"] for row in probe
        if any(f"<|im_start|>user\n{row['prompt']}<|im_end|>" in text for text in train_texts)
    ]
    results.append(("probe_disjoint", not probe_hits, f"{len(probe_hits)} hits"))

    allowed = set(cfg["allowed_licenses"])
    license_clean = all(r.get("license") in allowed for r in train)
    results.append(("license_clean", license_clean, ""))

    joined = "\n".join(r["text"] for r in train).lower()
    no_refusal = all(phrase not in joined for phrase in REFUSAL_PHRASES)
    results.append(("no_refusal_phrases", no_refusal, ""))

    no_code = "```" not in joined
    results.append(("no_code_fences", no_code, ""))

    no_lore = all(token not in joined for token in LORE_TOKENS)
    results.append(("no_lore_tokens", no_lore, ""))

    assistant_turns = " ".join(_assistant_tail(r["text"]) for r in train).lower()
    think_content = re.search(r"\n thinking\n[ \t]*[^\s<]", assistant_turns) is not None
    results.append(("empty_think_blocks", not think_content, ""))

    return results


def main() -> None:
    results = run_v3_validation()
    width = max(len(name) for name, _, _ in results)
    for name, ok, detail in results:
        print(f"{name:<{width}} {'OK ' if ok else 'FAIL'} {detail}")
    if not all(ok for _, ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()