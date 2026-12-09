"""Tests for scripts/audit_contamination.py (no model, no GPU)."""

import json

from scripts.audit_contamination import audit

LONG = " ".join(f"word{i}" for i in range(40))
OTHER = " ".join(f"term{i}" for i in range(40))


def _write(path, rows):
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in rows),
                    encoding="utf-8")
    return path


def _row(prompt, answer):
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>"


def test_clean_held_out_has_no_prompt_flags(tmp_path):
    train = _write(tmp_path / "train.jsonl", [_row(f"alpha {LONG}", "ok")])
    held = _write(tmp_path / "held.jsonl", [_row(f"beta {OTHER}", "ok")])
    entry = audit(train, [held])["held.jsonl"]
    assert entry["flagged_prompts"] == []


def test_shared_prompt_is_flagged(tmp_path):
    shared = _row(LONG, "ok")
    train = _write(tmp_path / "train.jsonl", [shared])
    held = _write(tmp_path / "held.jsonl", [shared])
    entry = audit(train, [held])["held.jsonl"]
    assert entry["flagged_prompts"], entry


def test_shared_answer_template_is_reported_not_fatal(tmp_path):
    answer = ("It asks for the page contents which I do not have, so I cannot "
              "describe anything from it without fetching the page first")
    train = _write(tmp_path / "train.jsonl", [_row(f"alpha {LONG}", answer)])
    held = _write(tmp_path / "held.jsonl", [_row(f"beta {OTHER}", answer)])
    entry = audit(train, [held])["held.jsonl"]
    assert entry["flagged_prompts"] == []
    assert entry["flagged_answers"]
