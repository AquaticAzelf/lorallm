"""Fetch the v3 capability slice (1,100 rows) from public HF datasets.

Five adapters, each normalized to a single user/assistant pair rendered with the
pinned Qwen3.5 template. System turns are dropped (no system prompt ever ships),
long answers are rejected, code fences are rejected, and every row is deduped by
its rendered text. The source licence is recorded per row and in a ledger.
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

from scripts.assemble import render_qwen35  # noqa: E402
from scripts.dataset_v3_config import load_dataset_v3_config  # noqa: E402

OUT_PATH = ROOT / "data" / "capability_v3" / "all.jsonl"
LEDGER_PATH = ROOT / "docs" / "data_sources_v3.md"

MAX_ASSISTANT_TOKENS = 512
MAX_USER_TOKENS = 256
SCAN_LIMIT = 60_000

CALC_RE = re.compile(r"<<[^>]*>>")
MCQ_RE = re.compile(r"\bA:\s*\S[\s\S]{0,400}?\n\s*B:\s*\S")


def _is_mcq(text: str) -> bool:
    return bool(MCQ_RE.search(text))


def _est_tokens(text: str) -> int:
    return len(text) // 4 + 1


def _clean(text: str) -> str:
    return " ".join(str(text).split())


def _pair_from_messages(messages) -> tuple[str, str] | None:
    turns = [m for m in messages if m.get("role") != "system"]
    user = next((m.get("content") for m in turns if m.get("role") == "user"), None)
    if not user:
        return None
    seen_user = False
    for message in turns:
        if message.get("role") == "user":
            seen_user = True
        elif message.get("role") == "assistant" and seen_user:
            return _clean(user), _clean(message.get("content") or "")
    return None


def _compact_cot(answer: str) -> str:
    answer = CALC_RE.sub("", answer)
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines:
        return ""
    final = ""
    body = []
    for line in lines:
        if line.startswith("####"):
            final = line.lstrip("#").strip()
            continue
        body.append(line)
    body = body[:4]
    text = " ".join(body)
    if final:
        text = f"{text} The answer is {final}.".strip()
    return _clean(text)


def _natural_reasoning(row):
    return _clean(row.get("question") or ""), _clean(row.get("reference_answer") or "")


def _webinstruct(row):
    return _clean(row.get("question") or ""), _clean(row.get("answer") or "")


def _messages(row):
    return _pair_from_messages(row.get("messages") or [])


def _gsm8k(row):
    return _clean(row.get("question") or ""), _compact_cot(row.get("answer") or "")


SOURCES = {
    "natural_reasoning": {
        "repo": "facebook/natural_reasoning", "config": None, "split": "train",
        "count": 350, "license": "CC-BY-NC-4.0", "adapter": _natural_reasoning,
    },
    "webinstruct_verified": {
        "repo": "TIGER-Lab/WebInstruct-verified", "config": None, "split": "train",
        "count": 400, "license": "Apache-2.0", "adapter": _webinstruct,
    },
    "smoltalk2_science_math": {
        "repo": "HuggingFaceTB/smoltalk2", "config": "SFT",
        "split": "Mixture_of_Thoughts_science_no_think",
        "count": 150, "license": "Apache-2.0", "adapter": _messages,
        "reject_mcq": True,
    },
    "tulu3_if": {
        "repo": "allenai/tulu-3-sft-personas-instruction-following",
        "config": None, "split": "train",
        "count": 100, "license": "ODC-BY-1.0", "adapter": _messages,
    },
    "short_cot_math": {
        "repo": "openai/gsm8k", "config": "main", "split": "train",
        "count": 100, "license": "MIT", "adapter": _gsm8k,
    },
}


def _acceptable(user: str, assistant: str) -> bool:
    if not user or not assistant:
        return False
    if "```" in user or "```" in assistant:
        return False
    if _est_tokens(user) > MAX_USER_TOKENS:
        return False
    if _est_tokens(assistant) > MAX_ASSISTANT_TOKENS:
        return False
    if assistant.count("<|im_end|>") or "<|im_start|>" in assistant:
        return False
    return True


def _load(spec: dict):
    from datasets import load_dataset

    if spec["config"]:
        return load_dataset(spec["repo"], spec["config"], split=spec["split"], streaming=True)
    return load_dataset(spec["repo"], split=spec["split"], streaming=True)


def fetch_source(name: str, spec: dict, seen: set[str]) -> list[dict]:
    rows: list[dict] = []
    dataset = _load(spec)
    for index, row in enumerate(dataset):
        if index >= SCAN_LIMIT:
            break
        pair = spec["adapter"](row)
        if pair is None:
            continue
        user, assistant = pair
        if not _acceptable(user, assistant):
            continue
        if spec.get("reject_mcq") and _is_mcq(user):
            continue
        text = render_qwen35([
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ])
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        rows.append({
            "text": text,
            "category": "capability",
            "bucket": name,
            "source": name,
            "license": spec["license"],
            "source_row_id": f"{name}-{index}",
        })
        if len(rows) == spec["count"]:
            break
    if len(rows) != spec["count"]:
        raise SystemExit(f"capability source {name} short: {len(rows)}/{spec['count']}")
    return rows


def build() -> list[dict]:
    cfg = load_dataset_v3_config()
    targets = cfg["capability_sources"]
    if set(targets) != set(SOURCES):
        raise SystemExit(f"capability sources drift: {sorted(targets)} vs {sorted(SOURCES)}")
    seen: set[str] = set()
    rows: list[dict] = []
    for name, spec in SOURCES.items():
        if spec["count"] != targets[name]:
            raise SystemExit(f"{name}: count {spec['count']} != config {targets[name]}")
        rows.extend(fetch_source(name, spec, seen))
    if len(rows) != cfg["counts"]["capability"]:
        raise SystemExit(f"capability total: {len(rows)}")
    return rows


def write_ledger(rows: list[dict]) -> None:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    lines = ["# Data sources v3", "", "| source | rows | licence |", "|---|---:|---|"]
    for name, spec in SOURCES.items():
        note = spec["license"]
        lines.append(f"| {name} | {counts.get(name, 0)} | {note} |")
    lines += [
        "",
        "`facebook/natural_reasoning` is CC-BY-NC-4.0: private, non-commercial",
        "use only; it is not redistributed. SmolTalk2's card has no explicit licence",
        "field; Apache-2.0 is carried from the v2 pipeline and flagged unverified.",
    ]
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    rows = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_ledger(rows)
    print(f"WROTE {len(rows)} -> {OUT_PATH}")


if __name__ == "__main__":
    main()