"""Assemble, decontaminate, and format the final Qwen3.5 SFT dataset.

Template/EOS provenance — verified 2026-11-28 against the primary source:

* https://huggingface.co/Qwen/Qwen3.5-2B/raw/main/tokenizer_config.json
* https://huggingface.co/huihui-ai/Huihui-Qwen3.5-2B-abliterated/raw/main/tokenizer_config.json

Both pin ``eos_token = "<|im_end|>"`` and serve the same 7,755-byte
``chat_template``, stored verbatim in ``scripts/qwen35_chat_template.jinja``
and hashed below. Rendering goes through that **full pinned Jinja template**
(``jinja2`` installed only in the gitignored local venv), not a hand-rolled
subset, so reasoning_content extraction, the ``<tool_response>`` query-index
exception, the tool-role branch and the system-first check all behave exactly
as upstream. No reasoning content is authored and no ``tool_calls`` are
re-serialized: tool calls stay the pinned raw JSON envelope in assistant
content. The final assistant turn's empty ``<think>\\n\\n</think>\\n\\n`` prefix
is the template's non-thinking shape.

The 100 eval cases use pinned per-facet minimums (ruling 1) instead of a
purely proportional split, so persona consistency can actually be evaluated.

Run from the workspace root::

    python scripts/assemble.py
    python scripts/assemble.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from jinja2 import Environment

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow ``python scripts/assemble.py``
    sys.path.insert(0, str(ROOT))

from scripts.config import BANNED_TERMS, COUNTS, PATHS, SOURCE_ALLOWLIST  # noqa: E402
from scripts.curate_general import largest_remainder  # noqa: E402

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EOS = IM_END
NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"  # template's final-turn prefix
SEED = 20261128

# Full upstream template, fetched verbatim from both pinned primary sources.
TEMPLATE_SOURCE_URLS = (
    "https://huggingface.co/Qwen/Qwen3.5-2B/raw/main/tokenizer_config.json",
    "https://huggingface.co/huihui-ai/Huihui-Qwen3.5-2B-abliterated/raw/main/tokenizer_config.json",
)
TEMPLATE_PATH = Path(__file__).with_name("qwen35_chat_template.jinja")
TEMPLATE_SHA256 = "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"

# Ruling 1: explicit per-facet minimums inside the fixed 100-case eval set.
EVAL_MINIMA = {
    "identity": 8, "memory": 8, "affection": 8, "corrections": 8, "tool_calls": 8,
    "casual": 6, "ambiguous": 6, "research": 6, "documents": 6,
}
EVAL_QUOTAS = {
    **EVAL_MINIMA,
    "general": COUNTS["eval"] - sum(EVAL_MINIMA.values()),
}

_GENERAL_CATEGORIES = {
    "instruction_following", "information_seeking", "code",
    "math", "creative_writing", "reasoning",
}
_PERSONA_COUNTS = {
    name: value for name, value in COUNTS.items()
    if name not in ("general", "eval")
}
_AUTHORS_THINKING = re.compile(r"<think>\n(?!\n</think>)")


def _raise_jinja_exception(message):
    """Back the template's ``raise_exception('...')`` calls upstream uses."""
    raise RuntimeError(message)


def _load_template():
    """Load the byte-pinned upstream template through Jinja, fail-closed on drift."""
    source = TEMPLATE_PATH.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != TEMPLATE_SHA256:
        raise RuntimeError("pinned Qwen3.5 chat template changed")
    env = Environment(autoescape=False)
    env.globals["raise_exception"] = _raise_jinja_exception
    return env.from_string(source)


_TEMPLATE = _load_template()


def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL from disk, ignoring blank lines."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def render_qwen35(messages: list[dict]) -> str:
    """Render messages with the full pinned Qwen3.5 Jinja chat template.

    ``add_generation_prompt=False`` keeps this a completed conversation;
    ``enable_thinking=False`` is the project's non-thinking default. The final
    trailing newline emitted by the template is dropped so the rendered text
    ends on the pinned EOS token itself.
    """
    rendered = _TEMPLATE.render(
        messages=messages,
        add_generation_prompt=False,
        enable_thinking=False,
        add_vision_id=False,
        tools=None,
    )
    return rendered[:-1] if rendered.endswith("\n") else rendered


def normalize_record(record: dict) -> str:
    """Case/whitespace-normalized conversation text for dedup and decontamination."""
    return " ".join(
        " ".join(message["content"].lower().split())
        for message in record["messages"]
    )


def deduplicate(records: list[dict]) -> tuple[list[dict], int]:
    """Drop repeat conversations by normalized text, keeping the first row."""
    seen: set[str] = set()
    unique: list[dict] = []
    dropped = 0
    for record in records:
        key = normalize_record(record)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        unique.append(record)
    return unique, dropped


def stratified_holdout(
    records: list[dict],
    total_eval: int,
    quotas: dict[str, int] | None = None,
    seed: int = SEED,
) -> tuple[list[dict], list[dict]]:
    """Return a deterministic ``(eval_records, train_records)`` split.

    Production passes explicit ``quotas`` (per-facet minimums); without them
    the original largest-remainder proportional split is retained.
    """
    if total_eval < 0 or total_eval > len(records):
        raise ValueError("eval count must be between 0 and the pool size")
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["category"]].append(record)
    if quotas is None:
        quota = largest_remainder(
            {category: len(group) for category, group in groups.items()}, total_eval
        )
    else:
        if sum(quotas.values()) != total_eval:
            raise ValueError("eval quotas must sum to the eval total")
        if set(quotas) - set(groups):
            raise RuntimeError("eval quota names a category with no rows")
        quota = {category: quotas.get(category, 0) for category in groups}
        for category, count in quota.items():
            if count > len(groups[category]):
                raise RuntimeError(
                    f"not enough {category} rows for an eval quota of {count}"
                )
    rng = random.Random(seed)
    evals: list[dict] = []
    train: list[dict] = []
    for category in sorted(groups):
        # Hash order is stable across runs and independent of source file order.
        ordered = sorted(
            groups[category],
            key=lambda record: hashlib.sha256(
                normalize_record(record).encode("utf-8")
            ).hexdigest(),
        )
        take = quota[category]
        evals.extend(ordered[:take])
        train.extend(ordered[take:])
    rng.shuffle(evals)
    rng.shuffle(train)
    return evals, train


def load_sources(root: Path) -> list[dict]:
    """Load and check the Task 3 general pool plus all nine Task 4 persona files."""
    general_path = root / PATHS["curated_general"]
    general = read_jsonl(general_path)
    if len(general) != COUNTS["general"]:
        raise RuntimeError(
            f"expected {COUNTS['general']} curated general rows, got {len(general)}"
        )
    for record in general:
        if record["source_id"] not in SOURCE_ALLOWLIST:
            raise RuntimeError(f"general row outside SOURCE_ALLOWLIST: {record['source_id']}")
        record["category"] = "general"

    persona_dir = root / PATHS["persona"]
    persona_paths = sorted(persona_dir.glob("*.jsonl"))
    if {path.stem for path in persona_paths} != set(_PERSONA_COUNTS):
        raise RuntimeError("persona files do not match the pinned category set")
    persona: list[dict] = []
    for path in persona_paths:
        records = read_jsonl(path)
        expected = _PERSONA_COUNTS[path.stem]
        if len(records) != expected:
            raise RuntimeError(f"{path.stem}: expected {expected} rows, got {len(records)}")
        persona.extend(records)
    return general + persona


def format_record(record: dict) -> dict:
    """Add the rendered Qwen3.5 text while preserving all source fields verbatim."""
    formatted = dict(record)
    formatted["text"] = render_qwen35(record["messages"])
    return formatted


def validate(train: list[dict], evals: list[dict]) -> None:
    """Fail closed on any count, template, decontamination, or envelope defect."""
    expected_train = COUNTS["train_total"] - COUNTS["eval"]
    if len(train) != expected_train or len(evals) != COUNTS["eval"]:
        raise RuntimeError(f"wrong split sizes: train={len(train)}, eval={len(evals)}")
    actual_eval = dict(Counter(record["category"] for record in evals))
    if actual_eval != dict(EVAL_QUOTAS):
        raise RuntimeError(f"eval quotas not met: {actual_eval}")
    all_records = train + evals
    for record in all_records:
        if render_qwen35(record["messages"]) != record["text"]:
            raise RuntimeError("record text does not match the Qwen3.5 template")
        if not record["text"].endswith(EOS):
            raise RuntimeError("record text does not end with the pinned EOS")
        if _AUTHORS_THINKING.search(record["text"]):
            raise RuntimeError("authored thinking content is not allowed")
        if "tool_calls" in record:
            raise RuntimeError("tool calls must stay in assistant content")
        if record["category"] == "tool_calls":
            reply = next(
                message["content"] for message in reversed(record["messages"])
                if message["role"] == "assistant"
            )
            if reply.lstrip().startswith("{"):
                call = json.loads(reply)
                if set(call) != {"tool", "arguments"}:
                    raise RuntimeError("tool envelope lost its pinned shape")
        if record["category"] != "general":
            text = " ".join(message["content"] for message in record["messages"]).lower()
            if any(term.lower() in text for term in BANNED_TERMS):
                raise RuntimeError(f"banned term in persona record: {record['category']}")
        if record["category"] == "general":
            if record["task_category"] not in _GENERAL_CATEGORIES:
                raise RuntimeError(f"unknown general category: {record['task_category']}")
            if record["source_id"] not in SOURCE_ALLOWLIST:
                raise RuntimeError("general row outside SOURCE_ALLOWLIST")
    overlap = set(map(normalize_record, train)) & set(map(normalize_record, evals))
    if overlap:
        raise RuntimeError(f"{len(overlap)} normalized rows leaked from train into eval")


def write_jsonl(records: list[dict], path: Path) -> None:
    """Write deterministic, UTF-8 JSONL with sorted keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")


def build_split(root: Path) -> tuple[list[dict], list[dict], int]:
    """Build and validate a fresh formatted split without writing it to disk."""
    pool, dropped = deduplicate(load_sources(root))
    evals, train = stratified_holdout(pool, COUNTS["eval"], quotas=EVAL_QUOTAS)
    formatted_train = [format_record(record) for record in train]
    formatted_evals = [format_record(record) for record in evals]
    validate(formatted_train, formatted_evals)
    return formatted_train, formatted_evals, dropped


def assemble(root: Path | None = None, check: bool = False) -> dict:
    """Build, validate, and (unless ``check``) write train/eval JSONL files."""
    base = ROOT if root is None else Path(root)
    formatted_train, formatted_evals, dropped = build_split(base)
    if not check:
        write_jsonl(formatted_train, base / PATHS["train"])
        write_jsonl(formatted_evals, base / PATHS["eval"])
    summary = {
        "sources": len(formatted_train) + len(formatted_evals) + dropped,
        "duplicates_dropped": dropped,
        "train": len(formatted_train),
        "eval": len(formatted_evals),
        "eval_by_category": dict(sorted(
            Counter(record["category"] for record in formatted_evals).items()
        )),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate without writing")
    args = parser.parse_args()
    summary = assemble(check=args.check)
    verb = "validated" if args.check else "wrote"
    print(
        f"{verb} {summary['train']} train rows and {summary['eval']} eval rows "
        f"({summary['duplicates_dropped']} duplicates dropped); "
        f"eval by category: {summary['eval_by_category']}"
    )


if __name__ == "__main__":
    main()
