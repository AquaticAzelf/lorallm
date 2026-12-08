"""Validation gates for v7, including the new no-tool conversational gates."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v7_config import TRAIN_SECTIONS, load_dataset_v7_config  # noqa: E402
from scripts.generate_identity_v3 import build as v3_build  # noqa: E402
from scripts.generate_tools_v2 import validate_tool_row  # noqa: E402
from scripts.validate_v5 import (  # noqa: E402
    LORE_TOKENS, REFUSAL_PHRASES, _assistant_body, _assistant_tail,
    _assistant_uniqueness, _rows,
)

TRAIN = ROOT / "data" / "final_v7" / "train.jsonl"
EVAL = ROOT / "data" / "final_v7" / "eval.jsonl"
PROBE = ROOT / "data" / "final_v7" / "identity_probe.jsonl"
CHUNKS = {
    "identity": ROOT / "data" / "persona_v7" / "identity.jsonl",
    "tools": ROOT / "data" / "persona_v7" / "tools.jsonl",
    "truthful": ROOT / "data" / "slices_v5" / "truthful.jsonl",
}


def is_single_turn(text: str) -> bool:
    return (text.count("<|im_start|>user") == 1
            and text.count("<|im_start|>assistant") == 1)


def run_v7_validation() -> list[tuple[str, bool, str]]:
    cfg = load_dataset_v7_config()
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
    ratio = len(set(normalized)) / len(normalized)
    results.append(("normalized_dedup", ratio >= 0.995, f"{1 - ratio:.4f}"))
    results.append(("assistant_unique_overall", _assistant_uniqueness(train) >= 0.60,
                    f"{_assistant_uniqueness(train):.3f}"))
    for name, path in CHUNKS.items():
        chunk_rows = _rows(path)
        unique = _assistant_uniqueness(chunk_rows)
        results.append((f"assistant_unique_{name}", unique >= 0.55, f"{unique:.3f}"))
        if name == "identity":
            correction = [r for r in chunk_rows if r["slice"] == "correction"]
            users = {r["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
                     for r in correction}
            rebuttals = {_assistant_body(r["text"]) for r in correction}
            results.append(("correction_bases", len(users) >= 150, f"{len(users)}"))
            results.append(("rebuttal_answers", len(rebuttals) >= 100, f"{len(rebuttals)}"))
            v3 = {r["text"] for r in v3_build()
                  if r["slice"] in ("direct", "continuity")}
            borrowed = [r for r in chunk_rows if r["slice"] in ("direct", "continuity")]
            results.append(("direct_continuity_verbatim",
                            len(borrowed) == 330 and all(r["text"] in v3 for r in borrowed),
                            f"{len(borrowed)} rows"))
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
            canonical = [r for r in chunk_rows if r["slice"] == "canonical"]
            no_tool = [r for r in chunk_rows if r["slice"] == "no_tool"]
            results.append(("canonical_cap", len(canonical) <= 2600, f"{len(canonical)}"))
            results.append(("no_tool_floor", len(no_tool) >= 100, f"{len(no_tool)}"))

    # These gates guard the rows actually trained on: the conversational slice
    # of the assembled identity chunk, not the standalone generator artifact.
    conversational = [r for r in _rows(CHUNKS["identity"])
                      if r.get("slice") == "conversational"]
    results.append(("conversational_count", len(conversational) == 600,
                    f"{len(conversational)}"))
    results.append(("no_tool_plain_text",
                    all('"tool"' not in _assistant_body(r["text"]) for r in conversational),
                    ""))
    bodies = [_assistant_body(r["text"]) for r in conversational]
    results.append(("no_question_marks", all("?" not in body for body in bodies), ""))
    results.append(("no_fake_turns",
                    all(is_single_turn(r["text"]) for r in conversational), ""))
    results.append(("no_tell_me",
                    all("Tell me" not in body for body in bodies), ""))

    envelopes = Counter(_assistant_body(r["text"]) for r in tool_rows)
    worst = max(envelopes.values()) / len(tool_rows) if envelopes else 1.0
    results.append(("max_envelope_share", worst <= 0.05, f"{worst:.3f}"))

    train_texts = {r["text"] for r in train}
    results.append(("conversational_in_train",
                    all(r["text"] in train_texts for r in conversational), ""))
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
    results = run_v7_validation()
    width = max(len(name) for name, _, _ in results)
    for name, ok, detail in results:
        print(f"{name:<{width}} {'OK ' if ok else 'FAIL'} {detail}")
    if not all(ok for _, ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
