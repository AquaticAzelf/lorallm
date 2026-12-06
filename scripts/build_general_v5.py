"""Build the v5 general chunk: single-turn, ASCII-dominant, no tool envelopes.

Filters target the v3/v4 defects identified by the data audit: 39.7% multi-turn
and 38% non-ASCII rows, plus tool-JSON contamination in the general pool.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dataset_v5_config import load_dataset_v5_config  # noqa: E402
from scripts.assemble import render_qwen35  # noqa: E402

RAW = ROOT / "data" / "general_v2" / "raw" / "all.jsonl"
ENGLISH_MARKERS = ("the", "you", "is", "to", "and", "how", "what", "my", "this", "it")
INSTRUCTION = ROOT / "data" / "slices_v3" / "instruction.jsonl"
EVAL = ROOT / "data" / "final_v5" / "eval.jsonl"
OUT = ROOT / "data" / "general_v5" / "curated.jsonl"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalized(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _ascii_share(text: str) -> float:
    return 1.0 - (sum(ord(c) > 127 for c in text) / max(1, len(text)))


def build() -> list[dict]:
    cfg = load_dataset_v5_config()
    eval_texts = set()
    if EVAL.exists():
        eval_texts = {json.loads(line)["text"] for line in EVAL.read_text(encoding="utf-8").splitlines() if line.strip()}
    instruction_norm = set()
    if INSTRUCTION.exists():
        instruction_norm = {
            _normalized(json.loads(line)["text"])
            for line in INSTRUCTION.read_text(encoding="utf-8").splitlines() if line.strip()
        }

    rows = []
    for line in RAW.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = row["text"]
        if text in eval_texts or _normalized(text) in instruction_norm:
            continue
        if text.count("<|im_start|>user") != 1:
            continue
        if _ascii_share(text) < 0.98:
            continue
        if '"tool"' in text:
            continue
        user_turn = text.split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0].lower()
        if sum(marker in user_turn for marker in ENGLISH_MARKERS) < 2:
            continue
        rows.append(row)

    rows.sort(key=lambda row: _sha(row["text"]))
    need = cfg["counts"]["general"]
    quota = cfg.get("general_buckets", {}).get("factual_qa", 0)
    seen_local: set[str] = set()
    factual = [row for row in rows if row.get("bucket") == "factual_qa"][:quota]
    seen_local.update(r["text"] for r in factual)
    if len(factual) < quota:
        # The v2 factual pool is largely multi-turn; rebuild single-turn factual
        # pairs from its first user/assistant exchange rather than dropping them.
        candidates: list[dict] = []
        raw_rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        for raw_row in raw_rows:
            if raw_row.get("bucket") != "factual_qa" or raw_row["text"] in eval_texts:
                continue
            first = raw_row["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
            if not first or "<|im_start|>" in first:
                continue
            assistant_part = (raw_row["text"].split("<|im_start|>assistant\n", 1)[-1]
                              .split("<|im_end|>", 1)[0].split("</think>\n\n", 1)[-1].strip())
            if not assistant_part or "<|im_start|>" in assistant_part:
                continue
            rendered = render_qwen35([
                {"role": "user", "content": first},
                {"role": "assistant", "content": assistant_part},
            ])
            if rendered in seen_local:
                continue
            seen_local.add(rendered)
            candidates.append({**raw_row, "text": rendered})
        candidates.sort(key=lambda row: _sha(row["text"]))
        factual.extend(candidates[: quota - len(factual)])
    if len(factual) < quota:
        raise SystemExit(f"v5 factual_qa short: {len(factual)}/{quota}")
    rest = [row for row in rows if row not in factual][: need - len(factual)]
    chosen = factual + rest
    if len(chosen) < need:
        raise SystemExit(f"v5 general pool short: {len(chosen)}/{need}")
    return chosen


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8", newline="\n",
    )
    print(f"WROTE {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()