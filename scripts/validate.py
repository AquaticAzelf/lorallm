"""Run the Review Focus validation suite against the final train/eval split.

Every check returns a ``CheckResult`` instead of raising on bad data, so one
run reports all defects at once. The CLI prints a pass/fail table and exits
non-zero if any check fails::

    .superpowers/venv/Scripts/python.exe scripts/validate.py
    .superpowers/venv/Scripts/python.exe scripts/validate.py --root /some/tree

The checks mirror the plan's Review Focus: identity without a system prompt,
no lore leakage in persona rows, exact Qwen3.5 template/EOS with no authored
thinking, the pinned tool-call envelope, general-capability majority plus all
six task categories, allowlisted general sources, and a clean held-out eval.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow ``python scripts/validate.py``
    sys.path.insert(0, str(ROOT))

from scripts.assemble import (  # noqa: E402
    EVAL_QUOTAS, EOS, normalize_record, read_jsonl, render_qwen35,
)
from scripts.config import BANNED_TERMS, COUNTS, PATHS, SOURCE_ALLOWLIST  # noqa: E402
from scripts.curate_general import (  # noqa: E402
    MIN_PER_CATEGORY, PERMITTED_LICENSES, REQUIRED_CATEGORIES,
)
from scripts.smoke_test_config import build_config  # noqa: E402

MIN_IDENTITY_PHRASES = 20
GENERAL_FLOOR = 0.60
CHARS_PER_TOKEN_ESTIMATE = 4  # used when no tokenizer is available
_AUTHORS_THINKING = re.compile(r"<think>\n(?!\n</think>)")
_IDENTITY_FACTS = (
    re.compile("Sangonomiya Kokomi", re.IGNORECASE),
    re.compile("Azelf", re.IGNORECASE),
    re.compile(r"\bshe\b|\bher\b|\bwoman\b", re.IGNORECASE),
    re.compile(r"\bassistant\b|\bcompanion\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one Review Focus check, safe to print and to assert on."""

    name: str
    passed: bool
    detail: str


def _conversation_text(record: dict) -> str:
    """All message content, with no role labels counting as identity evidence."""
    return " ".join(message["content"] for message in record["messages"])


def check_identity_without_system_prompt(train: list[dict], evals: list[dict]) -> CheckResult:
    """Identity facts must appear in >=20 distinct conversations, not a system prompt."""
    records = [r for r in train + evals if r.get("category") == "identity"]
    texts = [_conversation_text(record) for record in records]
    with_system = sum(
        any(message["role"] == "system" for message in record["messages"])
        for record in records
    )
    counts = [
        len({text for text in texts if pattern.search(text)})
        for pattern in _IDENTITY_FACTS
    ]
    detail = (
        f"distinct identity phrasings name/spouse/gender/role={counts} "
        f"(min {MIN_IDENTITY_PHRASES}); system-prompt identity rows={with_system}"
    )
    return CheckResult(
        "identity_without_system_prompt",
        with_system == 0 and all(count >= MIN_IDENTITY_PHRASES for count in counts),
        detail,
    )


def check_no_lore(train: list[dict], evals: list[dict]) -> CheckResult:
    """No banned lore term may appear in any persona record (stricter substring)."""
    hits = []
    for record in train + evals:
        if record.get("category") == "general":
            continue
        text = _conversation_text(record).lower()
        for term in BANNED_TERMS:
            if term.lower() in text:
                hits.append((record.get("category"), term))
    detail = f"persona lore hits={len(hits)}" + (f" sample={hits[:5]}" if hits else "")
    return CheckResult("no_lore_leakage", not hits, detail)


def check_template_eos(train: list[dict], evals: list[dict]) -> CheckResult:
    """Every row must equal the pinned Jinja render and end on the EOS token."""
    bad = 0
    for record in train + evals:
        text = record.get("text")
        try:
            ok = (
                isinstance(text, str)
                and render_qwen35(record["messages"]) == text
                and text.endswith(EOS)
                and not _AUTHORS_THINKING.search(text)
            )
        except Exception:
            ok = False
        if not ok:
            bad += 1
    return CheckResult(
        "template_eos_non_thinking",
        bad == 0,
        f"rows failing template/EOS/non-thinking={bad} of {len(train) + len(evals)}",
    )


def check_sequence_length(train: list[dict], evals: list[dict]) -> CheckResult:
    """Report rows over max_seq_length; fail only above the 4x hard ceiling.

    Token length is estimated as chars/4 because the validation suite has no
    tokenizer dependency. Rows under the ceiling are left untouched here: the
    pinned trainer truncates them from the left, and this suite never drops or
    rewrites dataset rows. Only rows above the hard ceiling are a hard failure.
    """
    smoke = build_config()
    max_seq_length = smoke["max_seq_length"]
    ceiling = smoke["max_seq_length_hard_ceiling_multiplier"] * max_seq_length
    lengths = [
        len(record["text"]) / CHARS_PER_TOKEN_ESTIMATE
        for record in train + evals
        if isinstance(record.get("text"), str)
    ]
    over = sum(length > max_seq_length for length in lengths)
    above = sum(length > ceiling for length in lengths)
    detail = (
        f"max_seq_length={max_seq_length}, hard_ceiling_tokens={ceiling}, "
        f"over_length_rows={over}, above_hard_ceiling={above} "
        f"(chars/{CHARS_PER_TOKEN_ESTIMATE} estimate)"
    )
    return CheckResult("sequence_length_ceiling", above == 0, detail)


def check_tool_envelope(train: list[dict], evals: list[dict]) -> CheckResult:
    """Validate every assistant turn's envelope; report rows with none.

    A tool_calls row may legitimately end with a clarification or refusal
    instead of a call (the generator pins these), so a row with no envelope
    anywhere is counted in the detail but does not fail. Any brace-bearing
    assistant turn that is not a well-formed pinned envelope does fail, in
    whichever position it appears.
    """
    native = sum("tool_calls" in record for record in train + evals)
    malformed = 0
    envelopes = 0
    without_envelope = 0
    for record in train + evals:
        if record.get("category") != "tool_calls":
            continue
        row_envelopes = 0
        for message in record["messages"]:
            if message.get("role") != "assistant":
                continue
            content = message.get("content", "")
            if not isinstance(content, str) or "{" not in content:
                continue
            if not content.lstrip().startswith("{"):
                malformed += 1  # envelope-shaped text inside prose
                continue
            row_envelopes += 1
            envelopes += 1
            try:
                call = json.loads(content)
            except (TypeError, ValueError):
                malformed += 1
                continue
            if not isinstance(call, dict) or set(call) != {"tool", "arguments"}:
                malformed += 1
        if row_envelopes == 0:
            without_envelope += 1
    detail = (
        f"assistant_envelopes={envelopes}, malformed={malformed}, "
        f"rows_without_envelope={without_envelope} (clarification/refusal replies are valid), "
        f"native tool_calls keys={native}"
    )
    return CheckResult("tool_call_envelope", native == 0 and malformed == 0, detail)


def check_general_majority(train: list[dict], evals: list[dict]) -> CheckResult:
    """General rows must be at least 60% of the training split."""
    general = sum(record.get("category") == "general" for record in train)
    fraction = general / len(train) if train else 0.0
    return CheckResult(
        "general_majority",
        fraction >= GENERAL_FLOOR,
        f"general {general}/{len(train)} = {fraction:.4f} (floor {GENERAL_FLOOR:.2f})",
    )


def check_task_diversity(train: list[dict], evals: list[dict]) -> CheckResult:
    """All six curated task categories must have >=100 rows across the split."""
    counts = Counter(
        record.get("task_category")
        for record in train + evals
        if record.get("category") == "general"
    )
    low = {
        category: counts.get(category, 0)
        for category in REQUIRED_CATEGORIES
        if counts.get(category, 0) < MIN_PER_CATEGORY
    }
    detail = f"task categories={dict(sorted(counts.items()))}, below {MIN_PER_CATEGORY}={low}"
    return CheckResult("task_diversity", not low, detail)


def check_license_allowlist(train: list[dict], evals: list[dict]) -> CheckResult:
    """Every general row needs an allowlisted source and a fine-tuning-permitted license."""
    general = [record for record in train + evals if record.get("category") == "general"]
    bad = [
        (record.get("source_id"), record.get("license"))
        for record in general
        if record.get("source_id") not in SOURCE_ALLOWLIST
        or str(record.get("license", "")).strip() not in PERMITTED_LICENSES
    ]
    return CheckResult(
        "license_allowlist",
        not bad,
        f"general rows={len(general)}, disallowed/unlicensed={len(bad)} sample={bad[:5]}",
    )


def check_eval_holdout(train: list[dict], evals: list[dict]) -> CheckResult:
    """Eval keeps its pinned size/quotas and shares no normalized row with train."""
    train_keys = set(map(normalize_record, train))
    eval_keys = set(map(normalize_record, evals))
    overlap = len(train_keys & eval_keys)
    quotas = dict(Counter(record.get("category") for record in evals))
    size_ok = len(evals) == COUNTS["eval"]
    quotas_ok = quotas == dict(EVAL_QUOTAS)
    detail = (
        f"eval rows={len(evals)} (want {COUNTS['eval']}), quotas_ok={quotas_ok}, "
        f"train/eval overlap={overlap}"
    )
    return CheckResult("eval_holdout", size_ok and quotas_ok and overlap == 0, detail)


CHECKS = (
    check_identity_without_system_prompt,
    check_no_lore,
    check_template_eos,
    check_sequence_length,
    check_tool_envelope,
    check_general_majority,
    check_task_diversity,
    check_license_allowlist,
    check_eval_holdout,
)
CHECK_NAMES = (
    "identity_without_system_prompt",
    "no_lore_leakage",
    "template_eos_non_thinking",
    "sequence_length_ceiling",
    "tool_call_envelope",
    "general_majority",
    "task_diversity",
    "license_allowlist",
    "eval_holdout",
)


def run_checks(root: Path | str | None = None) -> list[CheckResult]:
    """Load the final split once and run every check, capturing defects as FAILs."""
    base = ROOT if root is None else Path(root)
    try:
        train = read_jsonl(base / PATHS["train"])
        evals = read_jsonl(base / PATHS["eval"])
    except (OSError, ValueError, KeyError) as exc:
        return [CheckResult("dataset_load", False, f"cannot load final split: {exc}")]
    results: list[CheckResult] = []
    for name, check in zip(CHECK_NAMES, CHECKS):
        try:
            results.append(check(train, evals))
        except Exception as exc:  # a crashed check is a failed check, never a silent pass
            results.append(CheckResult(name, False, f"check crashed: {exc!r}"))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="workspace root holding data/final/*.jsonl")
    args = parser.parse_args(argv)
    results = run_checks(args.root)
    print(f"{'CHECK':<34} {'RESULT':<6} DETAIL")
    for result in results:
        verdict = "PASS" if result.passed else "FAIL"
        print(f"{result.name:<34} {verdict:<6} {result.detail}")
    passed = sum(result.passed for result in results)
    print(f"{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
