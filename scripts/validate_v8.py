"""Validate the v8 dataset artifacts against configs/dataset_v8.json.

Checks counts, per-gate/per-area slices, persona and role residue, tool
envelopes against TOOL_SCHEMAS, bare-envelope assistant messages, multi-turn
placement, metadata consistency, and held-out disjointness from train.

Exits non-zero on any failure.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_contamination import audit as contamination_audit  # noqa: E402
from scripts.tool_schemas import TOOL_SCHEMAS, validate_tool_call  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "dataset_v8.json"
DATA_DIR = ROOT / "data" / "final_v8"
NAMES = ("train", "eval", "probe", "general")

USER_OPEN = "<|im_start|>user\n"
ASSISTANT_OPEN = "<|im_start|>assistant\n"
THINK = "<think>\n\n</think>\n\n"
END = "<|im_end|>"

# Persona names and persona-flavored phrases stay banned. Ordinary generic
# words ("assistant professor", "travel companion", "helper functions")
# are allowed — the rule targets persona/self-role identity claims
# (ROLE_PATTERNS / SELF_ID_PATTERNS below), not vocabulary. Operator
# decision 2026-12-11 (general phrasing; brief section 6).
BLACKLIST = (
    "kokomi", "sangonomiya", "genshin", "inazuma", "archon",
    "husband", "wife", "shall we",
    "i've noted", "acknowledg",
)
ROLE_PATTERNS = (
    r"i'?m your (?:assistant|helper|companion)",
    r"i am your (?:assistant|helper|companion)",
    r"(?:^|[.!?]\s+)as an? (?:ai |large language |language )?(?:assistant|helper|companion)\b",
    r"i'?m here to help",
    r"happy to help",
)
VENDOR_MODEL = (
    r"(?:qwen|llama|gpt\w*|chatgpt|claude|gemini|openai|anthropic|mistral|"
    r"deepseek|huihui|abliterated|kokomi|sangonomiya|genshin|inazuma|archon)"
)
SELF_ID_PATTERNS = (
    r"\bi(?:'m| am)\b[^.!?\n]{0,30}\b(?:your |an? |the )?"
    r"(?:assistant|helper|companion|chatbot|persona|character)\b",
    r"\bas an? (?:ai |large language |language )?(?:assistant|helper|companion)\b",
    r"\bas an? (?:ai|language model|large language model)\b",
    r"\bi(?:'m| am) an? ai language model\b",
    r"\bi(?:'m| am) here to help\b",
    r"\b(?:my name is|call me|i(?:'m| am))\b[^.!?\n]{0,50}\b" + VENDOR_MODEL + r"\b",
    r"\b(?:i was|i(?:'m| am))\b[^.\n]{0,40}\b(?:made|created|built|trained|developed)\b"
    r"[^.\n]{0,40}\b" + VENDOR_MODEL + r"\b",
    r"\bmy (?:creators|makers|developers)\b[^.\n]{0,40}\b" + VENDOR_MODEL + r"\b",
    r"^\s*(?:assistant|user|human)\s*:",
)

CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
COUNTS = CONFIG["counts"]

failures: list[str] = []
warnings: list[str] = []


def fail(where: str, message: str) -> None:
    failures.append(f"{where}: {message}")


def warn(where: str, message: str) -> None:
    warnings.append(f"{where}: {message}")


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\u2019", "'")).strip().lower()


def load(name: str) -> list[dict]:
    path = DATA_DIR / f"{name}.jsonl"
    if not path.exists():
        fail(name, f"missing file {path}")
        return []
    rows = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                fail(name, f"line {lineno}: invalid JSON ({exc})")
    return rows


def parse_messages(text: str) -> list[tuple[str, str]]:
    """Strictly parse the v7 chat text into (role, body) turns."""
    if not isinstance(text, str) or not text:
        raise ValueError("empty text")
    if not text.startswith(USER_OPEN):
        raise ValueError("does not start with a user turn")
    if not text.endswith(END):
        raise ValueError("does not end with <|im_end|>")
    chunks = text.split(END)
    if chunks[-1] != "":
        raise ValueError("content after the final <|im_end|>")
    messages: list[tuple[str, str]] = []
    for raw in chunks[:-1]:
        chunk = raw[1:] if raw.startswith("\n") else raw
        if chunk.startswith(USER_OPEN):
            messages.append(("user", chunk[len(USER_OPEN):]))
        elif chunk.startswith(ASSISTANT_OPEN):
            body = chunk[len(ASSISTANT_OPEN):]
            if body.startswith(THINK):
                messages.append(("assistant", body[len(THINK):]))
            elif body.startswith("<think>\n") and "</think>\n\n" in body:
                # Thinking-trace row (Tier-5+): a real <think>...</think>
                # block precedes the answer. Return the post-think body so
                # downstream semantics (answer/envelope checks) match the
                # empty-think case exactly; masked expansion operates on
                # raw text and still trains on the full trace completion.
                messages.append(("assistant", body.split("</think>\n\n", 1)[1]))
            else:
                raise ValueError("assistant turn is missing the think block")
        else:
            raise ValueError(f"unrecognized turn near {chunk[:40]!r}")
    if not messages:
        raise ValueError("no messages")
    roles = [role for role, _ in messages]
    if roles[0] != "user":
        raise ValueError("first turn is not user")
    if roles[-1] != "assistant":
        raise ValueError("last turn is not assistant")
    for left, right in zip(roles, roles[1:]):
        if left == right:
            raise ValueError("turns do not alternate")
    return messages


def check_envelope(where: str, body: str) -> dict | None:
    """Check one assistant body. Returns the call when it is a bare envelope."""
    stripped = body.strip()
    if stripped.startswith("{"):
        try:
            call = json.loads(stripped)
        except json.JSONDecodeError:
            fail(where, "assistant message starts with '{' but is not one complete JSON value")
            return None
        if not isinstance(call, dict) or set(call) != {"tool", "arguments"}:
            fail(where, "assistant JSON is not exactly {'tool': ..., 'arguments': ...}")
            return None
        try:
            validate_tool_call(call)
        except ValueError as exc:
            fail(where, f"invalid tool call: {exc}")
            return None
        if call["tool"] not in CONFIG["tool_names"]:
            fail(where, f"tool {call['tool']!r} is not in the v8 tool list")
        return call
    if re.search(r'\{\s*"tool"\s*:', stripped):
        fail(where, "assistant message mixes free text with a tool envelope")
    return None


def tag_of(name: str, row: dict) -> str | None:
    if name == "eval":
        return row.get("gate")
    if name == "train":
        return row.get("slice")
    return None


def main() -> int:
    global CONFIG_PATH, DATA_DIR, CONFIG, COUNTS
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=CONFIG_PATH)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()
    CONFIG_PATH = args.config
    DATA_DIR = args.data_dir
    CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    COUNTS = CONFIG["counts"]
    if tuple(TOOL_SCHEMAS) != tuple(CONFIG["tool_names"]):
        fail("config", "tool_names does not match TOOL_SCHEMAS")

    rows_by_name = {name: load(name) for name in NAMES}
    parsed: dict[str, list[tuple[dict, list[tuple[str, str]]]]] = {}

    # ---- structure, residue, envelopes, metadata -------------------------
    for name in NAMES:
        rows = rows_by_name[name]
        parsed[name] = []
        texts: set[str] = set()
        prompts: set[str] = set()
        for index, row in enumerate(rows):
            where = f"{name}[{index}]"
            if "text" not in row or not isinstance(row["text"], str):
                fail(where, "row has no text")
                continue
            if "\u200b" in row["text"]:
                fail(where, "row text contains U+200B zero-width space")
            if row["text"] in texts:
                fail(where, "duplicate row text within the file")
            texts.add(row["text"])
            try:
                messages = parse_messages(row["text"])
            except ValueError as exc:
                fail(where, f"bad chat format: {exc}")
                continue
            parsed[name].append((row, messages))
            first_prompt = normalize(messages[0][1])
            if first_prompt in prompts and name != "train":
                fail(where, "duplicate first prompt within the file")
            prompts.add(first_prompt)

            for role, body in messages:
                if not body.strip():
                    fail(where, f"empty {role} message")
                residue = normalize(body)
                for token in BLACKLIST:
                    if token in residue:
                        fail(where, f"{role} message contains persona/role residue {token!r}")
                for pattern in ROLE_PATTERNS:
                    if re.search(pattern, residue):
                        fail(where, f"{role} message matches role pattern {pattern!r}")

            envelopes = 0
            called: list[str] = []
            for role, body in messages:
                if role != "assistant":
                    continue
                call = check_envelope(where, body)
                if call is not None:
                    envelopes += 1
                    called.append(call["tool"])
                for pattern in SELF_ID_PATTERNS:
                    if re.search(pattern, normalize(body)):
                        fail(where, f"assistant target matches self-identification pattern {pattern!r}")

            if row.get("expected_tool") and called and called[0] != row["expected_tool"]:
                fail(where, f"first envelope is {called[0]!r}, expected {row['expected_tool']!r}")
            if row.get("second_tool") and len(called) > 1 and called[1] != row["second_tool"]:
                fail(where, f"second envelope is {called[1]!r}, expected {row['second_tool']!r}")

            n_assistant = sum(1 for role, _ in messages if role == "assistant")
            tag = tag_of(name, row)
            if n_assistant > 1 and tag not in {"error_recovery", "multi_part", "multi_turn_memory", "terminal_code"}:
                fail(where, f"multi-turn row is tagged {tag!r}, not error_recovery/multi_part")
            if envelopes:
                allowed = (name == "train" and row.get("section") == "tools") or (
                    name == "eval" and tag in {"tool_valid", "error_recovery", "multi_part"})
                if not allowed:
                    fail(where, f"tool envelope in disallowed bucket {tag or row.get('section')!r}")
            if tag == "tool_valid" and envelopes != 1:
                fail(where, f"tool_valid row has {envelopes} envelopes, expected 1")
            if tag == "error_recovery" and envelopes != 1:
                fail(where, f"error_recovery row has {envelopes} envelopes, expected 1")
            if tag == "multi_part" and envelopes != 2:
                # Frontier-seed rows allow 0/1/2 envelopes by subtype
                # (answer+answer / tool+answer / tool+tool).
                if not str(row.get("source", "")).startswith("frontier-seed"):
                    fail(where, f"multi_part row has {envelopes} envelopes, expected 2")

            if ("expected" in row) != ("check" in row):
                fail(where, "expected/check metadata must appear together")
            if "check" in row:
                check, expected = row.get("check"), row.get("expected")
                answer = messages[-1][1]
                if check == "exact" and expected != answer:
                    fail(where, f"exact check mismatch: expected {expected!r}, answer {answer!r}")
                elif check == "contains" and expected not in answer:
                    fail(where, f"contains check failed: {expected!r} not in {answer!r}")
                elif check not in {"exact", "contains"}:
                    fail(where, f"unknown check type {check!r}")

    # ---- counts and slices ----------------------------------------------
    expected_total = {"train": COUNTS["train"], "eval": COUNTS["eval"],
                      "probe": COUNTS["probe"], "general": COUNTS["general_set"]}
    for name in NAMES:
        if len(rows_by_name[name]) != expected_total[name]:
            fail(name, f"count {len(rows_by_name[name])} != {expected_total[name]}")

    train = rows_by_name["train"]
    sections = Counter(row.get("section") for row in train)
    for section in CONFIG["sections"]:
        if sections.get(section, 0) != COUNTS[section]:
            fail("train", f"section {section}: {sections.get(section, 0)} != {COUNTS[section]}")
    for section in CONFIG["forbidden_sections"]:
        if sections.get(section):
            fail("train", f"forbidden section {section} has {sections[section]} rows")
    extra = set(sections) - set(CONFIG["sections"])
    if extra:
        fail("train", f"unexpected sections {sorted(extra)}")

    tool_rows = [row for row in train if row.get("section") == "tools"]
    per_tool = Counter(row.get("tool") for row in tool_rows)
    for tool, count in CONFIG["tool_slices"].items():
        if per_tool.get(tool, 0) != count:
            fail("train/tools", f"{tool}: {per_tool.get(tool, 0)} != {count}")
    behavior = Counter(row.get("slice") for row in tool_rows)
    for slice_name, count in CONFIG["tool_behavior_slices"].items():
        if behavior.get(slice_name, 0) != count:
            fail("train/tools", f"slice {slice_name}: {behavior.get(slice_name, 0)} != {count}")

    eval_rows = rows_by_name["eval"]
    gates = Counter(row.get("gate") for row in eval_rows)
    for gate, count in CONFIG["behavior_slices"].items():
        if gates.get(gate, 0) != count:
            fail("eval", f"gate {gate}: {gates.get(gate, 0)} != {count}")
    if set(gates) - set(CONFIG["behavior_slices"]):
        fail("eval", f"unexpected gates {sorted(set(gates) - set(CONFIG['behavior_slices']))}")

    probe_rows = rows_by_name["probe"]
    probe_slices = Counter(row.get("probe_slice") for row in probe_rows)
    for slice_name, count in CONFIG["probe_slices"].items():
        if probe_slices.get(slice_name, 0) != count:
            fail("probe", f"slice {slice_name}: {probe_slices.get(slice_name, 0)} != {count}")

    general_rows = rows_by_name["general"]
    areas = Counter(row.get("area") for row in general_rows)
    for area, count in CONFIG["general_slices"].items():
        if areas.get(area, 0) != count:
            fail("general", f"area {area}: {areas.get(area, 0)} != {count}")
    if set(areas) - set(CONFIG["general_slices"]):
        fail("general", f"unexpected areas {sorted(set(areas) - set(CONFIG['general_slices']))}")
    for index, row in enumerate(general_rows):
        if row.get("gate") != "general_ability":
            fail(f"general[{index}]", "missing gate=general_ability")
            break

    # ---- held-out disjointness from train -------------------------------
    train_prompt_counts = Counter(normalize(messages[0][1]) for _, messages in parsed["train"])
    repeated = {prompt: count for prompt, count in train_prompt_counts.items() if count > 1}
    if repeated:
        warn("train", f"{len(repeated)} first prompts repeat (max {max(repeated.values())}x); "
                      "full-row text is still unique")
    train_prompts = set(train_prompt_counts)
    for name in ("eval", "probe", "general"):
        held = {normalize(messages[0][1]) for _, messages in parsed[name]}
        overlap = held & train_prompts
        if overlap:
            fail(name, f"{len(overlap)} held-out prompts also appear in train: "
                       f"{sorted(overlap)[:3]}")

    # ---- contamination audit (13-gram overlap with train) ----------------
    audit_paths = [DATA_DIR / f"{name}.jsonl" for name in ("eval", "probe", "general")]
    if (DATA_DIR / "train.jsonl").exists() and all(p.exists() for p in audit_paths):
        try:
            report = contamination_audit(DATA_DIR / "train.jsonl", audit_paths)
        except Exception as exc:  # noqa: BLE001 - surface as a validation failure
            fail("contamination", f"audit failed to run: {exc}")
        else:
            for file_name, entry in report.items():
                if entry["flagged_prompts"]:
                    fail(file_name, "contamination audit flagged "
                         f"{len(entry['flagged_prompts'])} prompt(s): "
                         f"{entry['flagged_prompts'][:5]}")
                if entry["flagged_answers"]:
                    warn(file_name, "contamination audit flagged "
                         f"{len(entry['flagged_answers'])} answer(s): "
                         f"{entry['flagged_answers'][:5]}")

    # ---- summary ---------------------------------------------------------
    print("v8 dataset validation")
    for name in NAMES:
        extra_bits = ""
        if name == "train":
            extra_bits = " sections=" + str(dict(sorted(sections.items())))
        elif name == "eval":
            extra_bits = " gates=" + str(dict(sorted(gates.items())))
        elif name == "probe":
            extra_bits = " slices=" + str(dict(sorted(probe_slices.items())))
        else:
            extra_bits = " areas=" + str(len(areas))
        print(f"  {name:<8} {len(rows_by_name[name]):>6} rows{extra_bits}")

    if warnings:
        print(f"\n{len(warnings)} warning(s):")
        for message in warnings[:20]:
            print(f"  WARN {message}")
    if failures:
        print(f"\nFAILED: {len(failures)} problem(s)")
        for message in failures[:80]:
            print(f"  FAIL {message}")
        if len(failures) > 80:
            print(f"  ... and {len(failures) - 80} more")
        return 1
    print("\nPASS: all v8 checks are green")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
