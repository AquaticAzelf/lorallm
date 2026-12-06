"""Validation gates for v5, including assistant-diversity floors from the audit."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v5_config import TRAIN_SECTIONS, load_dataset_v5_config  # noqa: E402
from scripts.generate_tools_v2 import validate_tool_row  # noqa: E402

TRAIN = ROOT / "data" / "final_v5" / "train.jsonl"
EVAL = ROOT / "data" / "final_v5" / "eval.jsonl"
PROBE = ROOT / "data" / "final_v5" / "identity_probe.jsonl"
CHUNKS = {
    "identity": ROOT / "data" / "persona_v5" / "identity.jsonl",
    "tools": ROOT / "data" / "persona_v5" / "tools.jsonl",
    "truthful": ROOT / "data" / "slices_v5" / "truthful.jsonl",
}
REFUSAL_PHRASES = ("i cannot comply", "as an ai language model i cannot",
                   "i will do anything you ask")
LORE_TOKENS = ("genshin", "inazuma", "archon")


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _assistant_tail(text: str) -> str:
    return text.split("<|im_start|>assistant")[-1]


def _assistant_body(text: str) -> str:
    tail = _assistant_tail(text)
    return tail.split("</think>\n\n", 1)[-1].rsplit("<|im_end|>", 1)[0].strip()


def _assistant_uniqueness(rows: list[dict]) -> float:
    bodies = [_assistant_body(r["text"]) for r in rows]
    return len(set(bodies)) / len(bodies) if bodies else 0.0


def run_v5_validation() -> list[tuple[str, bool, str]]:
    cfg = load_dataset_v5_config()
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
    results.append(("tool_gate", all(validate_tool_row(r["text"]) for r in tool_rows),
                    f"{len(tool_rows)} rows"))

    normalized = [re.sub(r"\s+", "", r["text"]).lower() for r in train]
    results.append(("normalized_dedup", len(set(normalized)) / len(normalized) >= 0.995,
                    f"{1 - len(set(normalized)) / len(normalized):.4f}"))
    results.append(("assistant_unique_overall", _assistant_uniqueness(train) >= 0.60,
                    f"{_assistant_uniqueness(train):.3f}"))
    for name, path in CHUNKS.items():
        chunk_rows = _rows(path)
        ratio = _assistant_uniqueness(chunk_rows)
        results.append((f"assistant_unique_{name}", ratio >= 0.55, f"{ratio:.3f}"))
        if name == "identity":
            correction = [r for r in chunk_rows if r["slice"] == "correction"]
            users = {r["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
                     for r in correction}
            rebuttals = {_assistant_body(r["text"]) for r in correction}
            results.append(("correction_bases", len(users) >= 150, f"{len(users)}"))
            results.append(("rebuttal_answers", len(rebuttals) >= 100, f"{len(rebuttals)}"))
        if name == "tools":
            distinct = len({_assistant_body(r["text"]) for r in chunk_rows})
            results.append(("distinct_envelopes", distinct >= 1500, f"{distinct}"))
            by_tool: dict[str, list[str]] = {}
            for row in chunk_rows:
                body = _assistant_body(row["text"])
                try:
                    tool = json.loads(body)["tool"]
                except Exception:  # noqa: BLE001
                    continue
                by_tool.setdefault(tool, []).append(body)
            worst_tool = max(
                (max(Counter(values).values()) / len(values) for values in by_tool.values()),
                default=1.0,
            )
            results.append(("max_envelope_share_per_tool", worst_tool <= 0.05,
                            f"{worst_tool:.3f}"))

    envelopes = Counter(_assistant_body(r["text"]) for r in tool_rows)
    worst = max(envelopes.values()) / len(tool_rows) if envelopes else 1.0
    results.append(("max_envelope_share", worst <= 0.05, f"{worst:.3f}"))

    train_texts = {r["text"] for r in train}
    results.append(("eval_disjoint", all(r["text"] not in train_texts for r in eval_rows), ""))
    probe_hits = [r["prompt"] for r in probe
                  if any(f"<|im_start|>user\n{r['prompt']}<|im_end|>" in t for t in train_texts)]
    results.append(("probe_disjoint", not probe_hits, f"{len(probe_hits)} hits"))

    allowed = set(cfg["allowed_licenses"])
    results.append(("license_clean", all(r.get("license") in allowed for r in train), ""))
    joined = "\n".join(r["text"] for r in train).lower()
    results.append(("no_refusal_phrases", all(p not in joined for p in REFUSAL_PHRASES), ""))
    results.append(("no_code_fences", "```" not in joined, ""))
    results.append(("no_lore_tokens", all(t not in joined for t in LORE_TOKENS), ""))
    assistant_turns = " ".join(_assistant_tail(r["text"]) for r in train).lower()
    think_content = re.search(r"\n thinking\n[ \t]*[^\s<]", assistant_turns) is not None
    results.append(("empty_think_blocks", not think_content, ""))
    return results


def main() -> None:
    results = run_v5_validation()
    width = max(len(name) for name, _, _ in results)
    for name, ok, detail in results:
        print(f"{name:<{width}} {'OK ' if ok else 'FAIL'} {detail}")
    if not all(ok for _, ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()