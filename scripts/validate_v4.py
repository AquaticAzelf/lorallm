"""Validation gates for the v4 dataset."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v4_config import TRAIN_SECTIONS, load_dataset_v4_config  # noqa: E402
from scripts.generate_tools_v2 import validate_tool_row  # noqa: E402

TRAIN = ROOT / "data" / "final_v4" / "train.jsonl"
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


def _assistant_tail(text: str) -> str:
    return text.split("<|im_start|>assistant")[-1]


def run_v4_validation() -> list[tuple[str, bool, str]]:
    cfg = load_dataset_v4_config()
    train = _rows(TRAIN)
    eval_rows = _rows(EVAL)
    probe = _rows(PROBE)
    results: list[tuple[str, bool, str]] = []

    results.append(("train_count", len(train) == cfg["counts"]["train"], f"{len(train)}"))
    results.append(("eval_count", len(eval_rows) == cfg["counts"]["eval"], f"{len(eval_rows)}"))
    results.append(("probe_count", len(probe) == 120, f"{len(probe)}"))
    section_counts = Counter(r["section"] for r in train)
    expected = {s: cfg["counts"][s] for s in TRAIN_SECTIONS}
    results.append(("section_counts", dict(section_counts) == expected, str(dict(section_counts))))
    results.append(("unique_train_text", len({r["text"] for r in train}) == len(train), ""))
    results.append(("no_system_role", all("<|im_start|>system" not in r["text"] for r in train), ""))
    results.append(("single_terminator",
                    all(_assistant_tail(r["text"]).count("<|im_end|>") == 1 for r in train), ""))

    tool_rows = [r for r in train if '"tool"' in r["text"]]
    envelope_ok = all(validate_tool_row(r["text"]) for r in tool_rows)
    results.append(("tool_gate", envelope_ok, f"{len(tool_rows)} rows"))
    names_ok = all(r.get("category") != "tool_calls" or r.get("slice") != "general_replay"
                   for r in train)
    results.append(("no_general_replay_in_tools", names_ok, ""))

    train_texts = {r["text"] for r in train}
    results.append(("eval_disjoint", all(r["text"] not in train_texts for r in eval_rows), ""))
    probe_hits = [r["prompt"] for r in probe
                  if any(f"<|im_start|>user\n{r['prompt']}<|im_end|>" in t for t in train_texts)]
    results.append(("probe_disjoint", not probe_hits, f"{len(probe_hits)} hits"))

    allowed = set(cfg["allowed_licenses"])
    results.append(("license_clean", all(r.get("license") in allowed for r in train), ""))

    joined = "\n".join(r["text"] for r in train).lower()
    results.append(("no_refusal_phrases",
                    all(p not in joined for p in REFUSAL_PHRASES), ""))
    results.append(("no_code_fences", "```" not in joined, ""))
    results.append(("no_lore_tokens", all(t not in joined for t in LORE_TOKENS), ""))

    assistant_turns = " ".join(_assistant_tail(r["text"]) for r in train).lower()
    think_content = re.search(r"\n thinking\n[ \t]*[^\s<]", assistant_turns) is not None
    results.append(("empty_think_blocks", not think_content, ""))
    return results


def main() -> None:
    results = run_v4_validation()
    width = max(len(name) for name, _, _ in results)
    for name, ok, detail in results:
        print(f"{name:<{width}} {'OK ' if ok else 'FAIL'} {detail}")
    if not all(ok for _, ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()