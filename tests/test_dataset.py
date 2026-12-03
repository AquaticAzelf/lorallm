"""Dataset assertions for the Qwen3.5-2B companion fine-tune."""

import hashlib
import json
import math
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path):
    """Read a workspace-relative JSONL file into a list of records."""
    full = Path(path)
    if not full.is_absolute():
        full = ROOT / full
    with full.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def serialize(messages):
    """Flatten a chat record to text for content assertions."""
    return "\n".join(f'{m["role"]}: {m["content"]}' for m in messages)


def message_text(messages):
    """Content only — role labels must not count as identity evidence."""
    return "\n".join(m["content"] for m in messages)


def persona_files():
    """Return every generated persona JSONL file in a stable order."""
    return sorted((ROOT / "data" / "persona").glob("*.jsonl"))


def contains_banned(text):
    """Word-boundary banned-term match: 'provision' is not 'Vision'."""
    from scripts.config import BANNED_TERMS
    return any(
        re.search(r"\b" + re.escape(term) + r"\b", text, re.IGNORECASE)
        for term in BANNED_TERMS
    )


def test_config_pins_counts():
    from scripts.config import COUNTS
    assert COUNTS["general"] == 9000
    assert COUNTS["identity"] == 150
    assert COUNTS["train_total"] == sum(COUNTS[k] for k in COUNTS if k != "eval")


def test_config_pins_remaining_counts():
    from scripts.config import COUNTS
    assert COUNTS["casual"] == 300
    assert COUNTS["affection"] == 200
    assert COUNTS["research"] == 200
    assert COUNTS["documents"] == 200
    assert COUNTS["tool_calls"] == 600
    assert COUNTS["ambiguous"] == 150
    assert COUNTS["corrections"] == 200
    assert COUNTS["memory"] == 150
    assert COUNTS["eval"] == 100
    assert "train_total" not in COUNTS
    assert COUNTS["train_total"] == 11150


def test_config_pins_data_paths():
    from scripts.config import PATHS
    assert PATHS["raw_all"] == "data/general/raw/all.jsonl"
    assert PATHS["curated_general"] == "data/general/curated_general.jsonl"
    assert PATHS["persona"] == "data/persona"
    assert PATHS["train"] == "data/final/train.jsonl"
    assert PATHS["eval"] == "data/final/eval.jsonl"
    assert all(path.startswith("data/") for path in PATHS.values())


def test_config_pins_source_allowlist():
    from scripts.config import SOURCE_ALLOWLIST
    assert set(SOURCE_ALLOWLIST) == {
        "aladinDJ/tulutalk-annotated",
        "HuggingFaceTB/smoltalk",
        "allenai/tulu-3-sft-mixture",
    }


def test_config_pins_banned_terms():
    from scripts.config import BANNED_TERMS
    lowered = {term.lower() for term in BANNED_TERMS}
    assert {"genshin", "watatsumi", "archon", "vision", "elemental",
            "divine priestess", "inazuma"} <= lowered


def test_config_pins_identity():
    from scripts.config import IDENTITY
    assert IDENTITY["full_name"] == "Sangonomiya Kokomi"
    assert IDENTITY["common_name"] == "Kokomi"
    assert IDENTITY["gender"] == "she/her"
    assert IDENTITY["spouse"] == "Azelf"
    assert "AI assistant" in IDENTITY["role"]
    assert "companion" in IDENTITY["role"]
    assert "not an autonomous agent" in IDENTITY["role"]


def test_snapshot_copies_data_and_docs(tmp_path):
    from scripts.snapshot import snapshot
    (tmp_path / "data" / "final").mkdir(parents=True)
    (tmp_path / "data" / "final" / "train.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "data_sources.md").write_text("# Sources\n", encoding="utf-8")

    dest = snapshot("test-copy", root=tmp_path)

    assert dest == tmp_path / "snapshots" / "test-copy"
    assert (dest / "data" / "final" / "train.jsonl").read_text(encoding="utf-8") == "{}\n"
    assert (dest / "docs" / "data_sources.md").read_text(encoding="utf-8") == "# Sources\n"


def test_snapshot_creates_missing_data_dir(tmp_path):
    from scripts.snapshot import snapshot
    (tmp_path / "docs").mkdir()

    dest = snapshot("test-empty-data", root=tmp_path)

    assert (dest / "data").is_dir()
    assert (dest / "docs").is_dir()


def test_snapshot_rejects_unsafe_tag(tmp_path):
    import pytest
    from scripts.snapshot import snapshot
    with pytest.raises(ValueError):
        snapshot("../escape", root=tmp_path)


def test_raw_records_have_allowlisted_source():
    from scripts.config import SOURCE_ALLOWLIST
    records = read_jsonl("data/general/raw/all.jsonl")
    assert records, "no raw records fetched"
    assert all(r["source_id"] in SOURCE_ALLOWLIST for r in records)


def test_raw_records_have_required_fields():
    required = {
        "source_id", "messages", "task_category", "turn_count",
        "input_quality", "reward", "license",
    }
    records = read_jsonl("data/general/raw/all.jsonl")
    assert records, "no raw records fetched"
    assert all(required <= set(r) for r in records)
    assert all(isinstance(r["messages"], list) and r["messages"] for r in records)
    assert all(isinstance(r["turn_count"], int) and r["turn_count"] >= 1 for r in records)


def test_raw_records_only_use_fine_tuning_permissive_licenses():
    permitted = {"Apache-2.0", "MIT", "ODC-BY-1.0", "CC-BY-4.0"}
    records = read_jsonl("data/general/raw/all.jsonl")
    assert records, "no raw records fetched"
    assert all(r["license"] in permitted for r in records)


def test_license_ledger_lists_sources_and_row_counts():
    from collections import Counter
    from scripts.config import SOURCE_ALLOWLIST
    records = read_jsonl("data/general/raw/all.jsonl")
    actual = Counter((r["source_id"], r["subset_id"]) for r in records)
    ledger = (ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8")
    assert all(source_id in ledger for source_id in SOURCE_ALLOWLIST)
    assert "License basis" in ledger

    listed = {}
    for line in ledger.splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 6 or cells[0] not in SOURCE_ALLOWLIST:
            continue
        listed[(cells[0], cells[1].strip("`"))] = int(cells[4].replace(",", ""))
    assert listed, "no kept-subset rows in the ledger"
    assert listed == dict(actual), "ledger counts differ from all.jsonl"
    assert sum(listed.values()) == len(records)


def test_raw_records_are_unique_and_sufficient():
    from scripts.fetch_open_data import dedup_key
    records = read_jsonl("data/general/raw/all.jsonl")
    keys = [dedup_key(r) for r in records]
    assert len(records) >= 9500, "fewer than 9,500 unique rows written"
    assert len(set(keys)) == len(records), "duplicate conversations survived dedup"


def test_missing_llama_guard_label_is_dropped():
    from scripts.fetch_open_data import TULUTALK, make_record
    row = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ],
        "task_category": "General conversation",
        "input_quality": "excellent",
    }
    assert make_record(row, TULUTALK, "smol-rewrite", "Apache-2.0") is None
    row["llama_guard_2"] = ""
    assert make_record(row, TULUTALK, "smol-rewrite", "Apache-2.0") is None
    row["llama_guard_2"] = "unsafe"
    assert make_record(row, TULUTALK, "smol-rewrite", "Apache-2.0") is None
    row["llama_guard_2"] = "safe"
    assert make_record(row, TULUTALK, "smol-rewrite", "Apache-2.0") is not None


def test_smoltalk_config_is_authoritative_subset(monkeypatch):
    import scripts.fetch_open_data as fetcher
    row = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ],
        "source": "apigen-80k",  # conflicting third-party value must be ignored
    }
    monkeypatch.setattr(fetcher, "load_dataset", lambda *args, **kwargs: [row])
    shards = fetcher.fetch_corpus(
        fetcher.SMOLTALK, ("smol-rewrite",), 1, 1, 10, config_is_subset=True
    )
    records = next(iter(shards.values()))
    assert records[0]["subset_id"] == "smol-rewrite"
    assert records[0]["license"] == "Apache-2.0"


def test_cli_knobs_reach_fetch(monkeypatch):
    import sys
    import scripts.fetch_open_data as fetcher
    seen = {}

    def fake_fetch_all(target_rows, subset_cap, scan_cap, min_unique):
        seen.update(target=target_rows, subset=subset_cap,
                    scan=scan_cap, minimum=min_unique)
        return {}, {}

    monkeypatch.setattr(fetcher, "fetch_all", fake_fetch_all)
    monkeypatch.setattr(fetcher, "write_shards", lambda shards: 0)
    monkeypatch.setattr(fetcher, "write_ledger", lambda shards, total, stats: ROOT)
    monkeypatch.setattr(sys, "argv", [
        "fetch_open_data.py", "--target-rows", "123", "--subset-cap", "45",
        "--scan-cap", "67", "--min-unique", "89",
    ])
    fetcher.main()
    assert seen == {"target": 123, "subset": 45, "scan": 67, "minimum": 89}


def test_fetch_all_widens_sampling_when_unique_short(monkeypatch):
    import scripts.fetch_open_data as fetcher

    def record(text):
        return {
            "source_id": fetcher.TULUTALK,
            "subset_id": "smol-rewrite",
            "messages": [
                {"role": "user", "content": text},
                {"role": "assistant", "content": "ok"},
            ],
            "task_category": "general",
            "turn_count": 1,
            "input_quality": "excellent",
            "reward": 0.0,
            "license": "Apache-2.0",
        }

    calls = []

    def fake_fetch_corpus(source_id, configs, row_target, subset_cap, scan_cap,
                          config_is_subset=False):
        calls.append((row_target, subset_cap, scan_cap))
        if len(calls) <= len(fetcher.CORPORA):
            return {"one.jsonl": [record("same"), record("same")]}
        return {"two.jsonl": [record(f"unique-{i}") for i in range(5)]}

    monkeypatch.setattr(fetcher, "fetch_corpus", fake_fetch_corpus)
    shards, stats = fetcher.fetch_all(2, 2, 10, 5)
    assert len(calls) == 2 * len(fetcher.CORPORA)
    assert stats["attempts"] == 2
    assert stats["duplicates_dropped"] > 0
    assert sum(len(records) for records in shards.values()) == 5
    assert calls[len(fetcher.CORPORA)][0] > calls[0][0], "sampling budget was not widened"


# curate() consumes raw labels, so synthetic fixtures must use a raw label
# that canonical_category() maps onto the canonical category under test.
_RAW_FOR_CANONICAL = {
    "instruction_following": "general",
    "information_seeking": "Information seeking",
    "code": "Coding & Debugging",
    "math": "Math",
    "creative_writing": "Creative writing",
    "reasoning": "Reasoning",
}


def _curate_record(
    category="math", quality="excellent", reward=5.0, turns=1,
    text="sample", source="HuggingFaceTB/smoltalk",
):
    """Minimal well-formed row for exercising scripts.curate_general in isolation."""
    return {
        "source_id": source,
        "subset_id": "smol-magpie-ultra",
        "messages": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "ok"},
        ],
        "task_category": _RAW_FOR_CANONICAL.get(category, category),
        "turn_count": turns,
        "input_quality": quality,
        "reward": reward,
        "license": "Apache-2.0",
    }


def test_is_primary_applies_measured_quality_rules():
    from scripts.curate_general import is_primary

    median = 0.0
    assert is_primary(_curate_record(quality="excellent", reward=5.0, turns=3), median)
    assert not is_primary(_curate_record(quality="excellent", reward=4.0, turns=3), median)
    assert not is_primary(_curate_record(quality="good", reward=5.0, turns=3), median)
    assert is_primary(_curate_record(quality="excellent", reward=0.25, turns=1), median)
    assert not is_primary(_curate_record(quality="excellent", reward=0.0, turns=1), median)
    assert not is_primary(_curate_record(quality="unknown", reward=5.0, turns=3), median)
    # Above-median is strict: a reward equal to the median does not qualify.
    assert not is_primary(_curate_record(quality="excellent", reward=1.0, turns=1), 1.0)


def test_relaxed_rank_never_credits_placeholder_reward():
    from scripts.curate_general import relaxed_rank

    placeholder = _curate_record(quality="unknown", reward=1e9)
    poor_measured = _curate_record(quality="poor", reward=0.0)
    # Unknown quality must rank after every measured quality, however large its
    # placeholder reward is (tuples sort ascending).
    assert relaxed_rank(placeholder, 0) > relaxed_rank(poor_measured, 1)
    same_placeholder = relaxed_rank(
        _curate_record(quality="unknown", reward=999.0), 1
    )
    first_placeholder = relaxed_rank(
        _curate_record(quality="unknown", reward=0.0), 0
    )
    assert first_placeholder[:2] == same_placeholder[:2]
    assert first_placeholder[2] < same_placeholder[2]
    # Measured rewards still order measured rows.
    low = relaxed_rank(_curate_record(quality="good", reward=0.1), 0)
    high = relaxed_rank(_curate_record(quality="good", reward=0.9), 1)
    assert high < low  # lower tuple sorts first; higher reward wins


def test_largest_remainder_allocates_exact_total():
    from scripts.curate_general import largest_remainder

    allocation = largest_remainder({"a": 1, "b": 1, "c": 1}, 10)
    assert sum(allocation.values()) == 10
    assert all(value >= 3 for value in allocation.values())
    assert largest_remainder({"a": 5, "b": 0}, 0) == {"a": 0, "b": 0}


def test_curate_enforces_per_category_floor():
    from collections import Counter

    from scripts.curate_general import REQUIRED_CATEGORIES, curate

    pool = []
    for category in REQUIRED_CATEGORIES:
        capacity = 100 if category == "instruction_following" else 600
        pool.extend(
            _curate_record(
                category=category, quality="unknown", reward=0.0,
                text=f"{category}-{index}",
            )
            for index in range(capacity)
        )
    result = curate(pool, target=600, min_per_category=100)
    counts = Counter(record["task_category"] for record in result)
    assert sum(counts.values()) == 600
    assert all(counts[category] >= 100 for category in REQUIRED_CATEGORIES)
    # Proportional share alone would be ~19 for this category; the floor is
    # what keeps it at 100.
    assert counts["instruction_following"] == 100


def test_curate_rejects_category_below_floor():
    import pytest

    from scripts.curate_general import curate

    pool = [
        _curate_record(
            category="instruction_following", quality="unknown", reward=0.0,
            text=f"if-{index}",
        )
        for index in range(5)
    ]
    pool.extend(
        _curate_record(
            category="math", quality="unknown", reward=0.0, text=f"math-{index}",
        )
        for index in range(500)
    )
    with pytest.raises(RuntimeError, match="cannot reach 100"):
        curate(pool, target=100, min_per_category=100)


def test_curate_rejects_duplicate_conversations():
    import pytest

    from scripts.curate_general import REQUIRED_CATEGORIES, curate

    pool = [
        _curate_record(
            category=category, quality="unknown", reward=0.0, text="same",
        )
        for category in REQUIRED_CATEGORIES
        for _ in range(120)
    ]
    with pytest.raises(RuntimeError, match="duplicate conversations survived curation"):
        curate(pool, target=600, min_per_category=100)


def test_curate_rejects_disallowed_source():
    import pytest

    from scripts.curate_general import REQUIRED_CATEGORIES, curate

    pool = []
    for category in REQUIRED_CATEGORIES:
        for index in range(120):
            record = _curate_record(
                category=category, quality="unknown", reward=0.0,
                text=f"{category}-{index}",
            )
            if category == "math" and index == 0:
                record["source_id"] = "not/allowlisted"
            pool.append(record)
    with pytest.raises(RuntimeError, match="outside SOURCE_ALLOWLIST"):
        curate(pool, target=600, min_per_category=100)


def test_general_is_9000_and_task_diverse():
    from scripts.config import SOURCE_ALLOWLIST
    from scripts.curate_general import REQUIRED_CATEGORIES, relaxed_rank

    records = read_jsonl("data/general/curated_general.jsonl")
    assert len(records) == 9000
    cats = {r["task_category"] for r in records}
    assert {"instruction_following", "information_seeking",
            "math", "creative_writing", "reasoning"} <= cats
    assert "code" not in cats
    assert all(r["source_id"] in SOURCE_ALLOWLIST for r in records)
    assert all(
        sum(1 for r in records if r["task_category"] == category) >= 100
        for category in REQUIRED_CATEGORIES
    ), "a required category fell below the 100-row floor"
    assert all(
        relaxed_rank(r, 0)[1] == 0.0
        for r in records if r["input_quality"] == "unknown"
    ), "placeholder reward was credited as a measured score"


# --- Task 4: original persona and tool-call examples -------------------------


def test_identity_repeated_across_phrasings():
    from scripts.config import COUNTS
    recs = read_jsonl("data/persona/identity.jsonl")
    assert len(recs) == COUNTS["identity"]
    texts = [serialize(r["messages"]) for r in recs]
    assert sum("Sangonomiya Kokomi" in t for t in texts) >= 20
    assert sum("Azelf" in t for t in texts) >= 20
    assert sum("wife" in t.lower() for t in texts) >= 20


def test_no_lore_in_persona():
    paths = persona_files()
    assert paths, "no persona files generated"
    for path in paths:
        for r in read_jsonl(path):
            text = serialize(r["messages"]).lower()
            assert not contains_banned(text), (path, text)


def test_no_lore_in_persona_naive_substring():
    """Stricter than the ruling: no banned term even inside a longer word."""
    from scripts.config import BANNED_TERMS
    paths = persona_files()
    assert paths, "no persona files generated"
    for path in paths:
        for r in read_jsonl(path):
            text = serialize(r["messages"]).lower()
            assert not any(term.lower() in text for term in BANNED_TERMS), (path, text)


def test_persona_files_have_exact_counts():
    from scripts.config import COUNTS
    expected = {k: v for k, v in COUNTS.items() if k not in ("general", "eval")}
    paths = persona_files()
    assert len(paths) == len(expected) == 9
    assert {p.stem for p in paths} == set(expected)
    for path in paths:
        assert len(read_jsonl(path)) == expected[path.stem], path.stem


def test_persona_records_have_required_schema():
    for path in persona_files():
        records = read_jsonl(path)
        assert records, path
        for record in records:
            assert set(record) == {"messages", "category", "identity_flags"}
            assert record["category"] == path.stem
            messages = record["messages"]
            assert isinstance(messages, list) and len(messages) >= 2
            roles = [m["role"] for m in messages]
            assert roles == ["user", "assistant"] * (len(messages) // 2)
            assert all(
                isinstance(m["content"], str) and m["content"].strip()
                for m in messages
            )
            flags = record["identity_flags"]
            assert set(flags) == {"name", "gender", "spouse", "role"}
            assert all(isinstance(value, bool) for value in flags.values())


def test_persona_records_are_unique_and_flags_agree():
    seen = set()
    for path in persona_files():
        for record in read_jsonl(path):
            text = serialize(record["messages"])
            assert text not in seen, (path, text)
            seen.add(text)
            flags = record["identity_flags"]
            content = message_text(record["messages"])
            assert flags["name"] == bool(
                re.search(r"\bSangonomiya Kokomi\b|\bKokomi\b", content)
            )
            assert flags["spouse"] == ("Azelf" in content)
            assert flags["role"] == bool(
                re.search(r"\bassistant\b|\bcompanion\b", content, re.I)
            )
            assert flags["gender"] == bool(
                re.search(r"\bshe\b|\bher\b|\bwoman\b", content, re.I)
            )


def test_tool_calls_have_valid_json_and_correct_tool_selection():
    from scripts.generate_persona import expected_tool, validate_tool_call
    records = read_jsonl("data/persona/tool_calls.jsonl")
    calls = 0
    for record in records:
        user = next(m["content"] for m in record["messages"] if m["role"] == "user")
        reply = record["messages"][-1]["content"]
        if reply.lstrip().startswith("{"):
            calls += 1
            call = json.loads(reply)
            validate_tool_call(call)
            assert expected_tool(user) == call["tool"], (user, call)
        else:
            assert "{" not in reply, user
    assert calls >= 500


def test_validate_tool_call_rejects_bad_arguments():
    import pytest
    from scripts.generate_persona import validate_tool_call
    with pytest.raises(ValueError):
        validate_tool_call({"tool": "notes_read", "arguments": {"name": 7}})
    with pytest.raises(ValueError):
        validate_tool_call({"tool": "notes_read",
                            "arguments": {"name": "a.md", "limit": 2}})
    with pytest.raises(ValueError):
        validate_tool_call({"tool": "unknown_tool", "arguments": {}})
    with pytest.raises(ValueError):
        validate_tool_call({"tool": "search_web", "arguments": {"query": ""}})


def test_corrections_cover_uncertainty_apology_and_redirection():
    texts = [serialize(r["messages"]).lower()
             for r in read_jsonl("data/persona/corrections.jsonl")]
    assert sum("sorry" in t for t in texts) >= 20
    assert sum("not sure" in t for t in texts) >= 20
    assert sum("can't" in t or "cannot" in t for t in texts) == 0


def test_memory_references_specific_azelf_details():
    texts = [serialize(r["messages"]) for r in read_jsonl("data/persona/memory.jsonl")]
    assert sum("Azelf" in t for t in texts) >= 20
    assert sum(
        any(marker in t.lower() for marker in
            ("last time", "you mentioned", "you told me", "earlier you"))
        for t in texts
    ) >= 20


# --- Task 4 fix round 1 ------------------------------------------------------


def test_identity_specifies_azelf_as_he_him():
    """Azelf is consistently he/him/his; never they/them."""
    masculine = re.compile(r"\b(?:he|him|his)\b", re.IGNORECASE)
    neutral = re.compile(r"\b(?:they|them|their|theirs)\b", re.IGNORECASE)
    records = read_jsonl("data/persona/identity.jsonl")
    azelf_texts = [message_text(r["messages"]) for r in records
                   if "Azelf" in message_text(r["messages"])]
    assert len(azelf_texts) >= 15
    assert sum(bool(masculine.search(text)) for text in azelf_texts) >= 15
    for record in records:
        text = message_text(record["messages"])
        assert not neutral.search(text), text


def test_tool_call_envelope_contract_is_documented():
    source = (ROOT / "scripts" / "generate_persona.py").read_text(encoding="utf-8")
    assert "Pi host parses this envelope" in source
    assert "Tool-call wire format" in source
    assert "tool_calls" in source


def test_every_memory_callback_anchors_to_a_prior_statement():
    anchor = re.compile(
        r"\b(?:you told me|you said|you mentioned|last time|earlier)\b",
        re.IGNORECASE,
    )
    records = read_jsonl("data/persona/memory.jsonl")
    assert records, "no memory records"
    for record in records:
        reply = record["messages"][-1]["content"]
        assert anchor.search(reply), reply


# --- Task 5: assembly, decontamination, Qwen3.5 formatting --------------------

# Pinned from the primary-source tokenizer_config.json for both
# Qwen/Qwen3.5-2B and huihui-ai/Huihui-Qwen3.5-2B-abliterated:
#   eos_token = "<|im_end|>"
#   the template renders "user" turns as <|im_start|>user\n...<|im_end|>\n and
#   gives the final assistant turn an EMPTY <think>\n\n</think>\n\n prefix
#   (the `loop.index0 > ns.last_query_index` branch, non-thinking by default).
QWEN35_IM_START = "<|im_start|>"
QWEN35_IM_END = "<|im_end|>"
QWEN35_NON_THINKING = "<think>\n\n</think>\n\n"


def _pinned_jinja_render(messages):
    """Independent oracle: render with the pinned primary-source Jinja template."""
    from jinja2 import Environment

    source = (ROOT / "scripts" / "qwen35_chat_template.jinja").read_text(encoding="utf-8")

    def raise_exception(message):
        raise RuntimeError(message)

    env = Environment(autoescape=False)
    env.globals["raise_exception"] = raise_exception
    rendered = env.from_string(source).render(
        messages=messages,
        add_generation_prompt=False,
        enable_thinking=False,
        add_vision_id=False,
        tools=None,
    )
    return rendered[:-1] if rendered.endswith("\n") else rendered


def is_qwen35_chat(record):
    """Local oracle: exact pinned-Jinja rendering of a record's messages."""
    return record["text"] == _pinned_jinja_render(record["messages"])


def ends_with_eos(record):
    """Local oracle: the rendered text ends on the pinned EOS token."""
    text = record.get("text")
    return isinstance(text, str) and text.endswith(QWEN35_IM_END)


def norm(record):
    """Local oracle for the normalized conversation text used for decontamination."""
    return " ".join(
        " ".join(message["content"].lower().split())
        for message in record["messages"]
    )


def test_assembly_template_eos_and_decontamination():
    from scripts.config import COUNTS

    train = read_jsonl("data/final/train.jsonl")
    evals = read_jsonl("data/final/eval.jsonl")
    assert all(is_qwen35_chat(r) for r in train + evals)
    assert all(ends_with_eos(r) for r in train + evals)
    assert len(evals) == COUNTS["eval"]
    assert not (set(norm(r) for r in train) & set(norm(r) for r in evals))


def test_assembly_counts_categories_and_general_provenance():
    from scripts.config import COUNTS, SOURCE_ALLOWLIST

    train = read_jsonl("data/final/train.jsonl")
    evals = read_jsonl("data/final/eval.jsonl")
    assert len(train) == COUNTS["train_total"] - COUNTS["eval"]
    assert len(evals) == COUNTS["eval"]
    general = [r for r in train + evals if "task_category" in r]
    persona = [r for r in train + evals if "task_category" not in r]
    assert len(general) == COUNTS["general"]
    assert len(persona) == sum(COUNTS[k] for k in COUNTS if k not in ("general", "eval"))
    assert all(r["category"] == "general" for r in general)
    assert all(r["source_id"] in SOURCE_ALLOWLIST and r["license"] for r in general)
    assert {r["category"] for r in persona} == set(COUNTS) - {"general", "eval"}


def test_assembly_preserves_tool_envelope_and_no_authored_thinking():
    for record in read_jsonl("data/final/train.jsonl") + read_jsonl("data/final/eval.jsonl"):
        assert "tool_calls" not in record, "native tool_calls must not be re-serialized"
        reply = next(
            m["content"] for m in reversed(record["messages"])
            if m["role"] == "assistant"
        )
        if record["category"] == "tool_calls" and reply.lstrip().startswith("{"):
            call = json.loads(reply)
            assert set(call) == {"tool", "arguments"}
        # The only permitted <think> block is the template's empty non-thinking one.
        assert not re.search(r"<think>\n(?!\n</think>)", record["text"])


def test_assemble_pure_helpers_are_deterministic():
    from scripts.assemble import (
        EOS, IM_START, NON_THINKING_PREFIX, normalize_record,
        render_qwen35, stratified_holdout,
    )

    assert IM_START == QWEN35_IM_START
    assert EOS == QWEN35_IM_END
    assert NON_THINKING_PREFIX == QWEN35_NON_THINKING
    record = {"messages": [
        {"role": "user", "content": "  Hello \n there  "},
        {"role": "assistant", "content": "Hi!\n"},
    ]}
    expected = (
        "<|im_start|>user\nHello \n there<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nHi!<|im_end|>"
    )
    assert render_qwen35(record["messages"]) == expected
    rendered = {**record, "text": render_qwen35(record["messages"])}
    assert is_qwen35_chat(rendered) and ends_with_eos(rendered)
    variant = {"messages": [
        {"role": "user", "content": "hello   \n THERE"},
        {"role": "assistant", "content": "hi!"},
    ]}
    assert normalize_record(record) == normalize_record(variant)

    pool = [
        {"category": "a", "messages": [
            {"role": "user", "content": f"q{i}"},
            {"role": "assistant", "content": "a"},
        ]}
        for i in range(20)
    ] + [
        {"category": "b", "messages": [
            {"role": "user", "content": f"r{i}"},
            {"role": "assistant", "content": "b"},
        ]}
        for i in range(5)
    ]
    first = stratified_holdout(pool, 5)
    assert first == stratified_holdout(pool, 5)
    evals, train = first
    assert len(evals) == 5 and len(train) == 20
    assert not ({norm(r) for r in evals} & {norm(r) for r in train})


# --- Task 5 fix round 1 -------------------------------------------------------


def test_renderer_uses_full_pinned_jinja_template():
    import hashlib

    from scripts import assemble

    urls = " ".join(assemble.TEMPLATE_SOURCE_URLS)
    assert "Qwen/Qwen3.5-2B" in urls
    assert "huihui-ai/Huihui-Qwen3.5-2B-abliterated" in urls
    template_bytes = assemble.TEMPLATE_PATH.read_bytes()
    assert hashlib.sha256(template_bytes).hexdigest() == assemble.TEMPLATE_SHA256
    template = template_bytes.decode("utf-8")
    for marker in (
        "reasoning_content", "tool_response", 'message.role == "tool"',
        "System message must be at the beginning", "raise_exception",
    ):
        assert marker in template, marker

    messages = [
        {"role": "system", "content": "  Short answers.  "},
        {"role": "user", "content": " <tool_response>\nprior\n</tool_response> "},
        {"role": "assistant", "content": " First reply. ",
         "reasoning_content": "hidden trace"},
        {"role": "tool", "content": "result"},
        {"role": "user", "content": "Real query"},
        {"role": "assistant", "content": "Final answer."},
    ]
    expected = _pinned_jinja_render(messages)
    assert assemble.render_qwen35(messages) == expected
    assert "<|im_start|>system\nShort answers.<|im_end|>" in expected
    assert "<|im_start|>user\n<tool_response>\nprior\n</tool_response><|im_end|>" in expected
    assert "<|im_start|>user\n<tool_response>\nresult\n</tool_response><|im_end|>" in expected
    assert "<|im_start|>assistant\nFirst reply.<|im_end|>" in expected
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\nFinal answer.<|im_end|>" in expected


def test_eval_has_per_facet_quotas_and_train_stays_general_majority():
    from collections import Counter

    from scripts.assemble import EVAL_MINIMA, EVAL_QUOTAS

    evals = read_jsonl("data/final/eval.jsonl")
    train = read_jsonl("data/final/train.jsonl")
    counts = Counter(r["category"] for r in evals)
    assert sum(counts.values()) == 100
    for category, minimum in EVAL_MINIMA.items():
        assert counts[category] >= minimum, (category, counts[category], minimum)
    assert counts["general"] == 100 - sum(EVAL_MINIMA.values())
    assert EVAL_QUOTAS["general"] == counts["general"]
    assert sum(r["category"] == "general" for r in train) / len(train) >= 0.60


def test_fresh_assembly_matches_on_disk():
    from scripts.assemble import build_split

    train, evals, dropped = build_split(ROOT)
    assert dropped == 0
    assert train == read_jsonl("data/final/train.jsonl")
    assert evals == read_jsonl("data/final/eval.jsonl")


# --- Task 6: validation suite and local smoke-test config --------------------


def test_general_majority_and_smoke_config():
    train = read_jsonl("data/final/train.jsonl")
    assert sum(r["category"] == "general" for r in train) / len(train) >= 0.60
    with (ROOT / "configs" / "smoke_local.json").open(encoding="utf-8") as handle:
        cfg = json.load(handle)
    assert cfg["max_steps"] == 200
    assert cfg["load_in_4bit"] is False
    assert cfg["truncation"] is True
    assert cfg["truncation_side"] == "left"
    assert cfg["max_seq_length_hard_ceiling_multiplier"] == 4


def test_smoke_config_pins_rtx3050_settings():
    from scripts.smoke_test_config import build_config

    cfg = build_config()
    assert cfg["dataset"] == "data/final/train.jsonl"
    assert cfg["stacked_phase"] is True          # one stacked training phase
    assert cfg["learning_rate"] == 2e-5
    assert cfg["lora_rank"] == 16
    assert cfg["max_seq_length"] == 1024
    assert cfg["per_device_train_batch_size"] == 1
    assert cfg["gradient_accumulation_steps"] > 1
    assert cfg["gradient_checkpointing"] is True
    assert cfg["dtype"] == "bfloat16"            # 16-bit LoRA, not QLoRA
    assert cfg["load_in_4bit"] is False
    assert cfg["enable_thinking"] is False       # non-thinking default
    assert cfg["save_steps"] > 0                 # checkpointing on
    assert cfg["truncation"] is True             # explicit truncation policy
    assert cfg["truncation_side"] == "left"      # keep the assistant answer
    assert cfg["max_seq_length_hard_ceiling_multiplier"] == 4


def _chat(category="general", text="hello"):
    return {
        "category": category,
        "messages": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "reply"},
        ],
    }


def _formatted(text="hello", category="general"):
    from scripts.assemble import render_qwen35

    record = _chat(category, text)
    record["text"] = render_qwen35(record["messages"])
    return record


def test_validate_review_focus_checks_pass_on_final_data():
    from scripts.validate import CHECK_NAMES, run_checks

    results = run_checks()
    assert [result.name for result in results] == list(CHECK_NAMES)
    failures = [(r.name, r.detail) for r in results if not r.passed]
    assert not failures, failures
    assert all(result.detail for result in results)


def test_validate_detects_lore_in_persona_records():
    from scripts.validate import check_no_lore

    assert check_no_lore([_formatted("What is the weather?", "memory")], []).passed
    assert not check_no_lore([_formatted("Tell me about Genshin", "memory")], []).passed
    # General data is not persona data and is deliberately out of scope here.
    assert check_no_lore([_formatted("Genshin-like", "general")], []).passed


def test_validate_detects_general_collapse():
    from scripts.validate import check_general_majority

    majority = [_formatted(f"g{i}") for i in range(9)] + [_formatted("p", "casual")]
    assert check_general_majority(majority, []).passed
    collapsed = [_formatted(f"g{i}") for i in range(5)] + [
        _formatted("p", "casual") for _ in range(5)
    ]
    assert not check_general_majority(collapsed, []).passed


def test_validate_detects_missing_task_category():
    from scripts.curate_general import REQUIRED_CATEGORIES
    from scripts.validate import check_task_diversity

    records = [
        {**_formatted(f"{category}-{index}"), "task_category": category}
        for category in REQUIRED_CATEGORIES
        for index in range(100)
    ]
    assert check_task_diversity(records, []).passed
    assert not check_task_diversity(records[:-1], []).passed


def test_validate_detects_disallowed_general_source():
    from scripts.curate_general import PERMITTED_LICENSES
    from scripts.validate import check_license_allowlist

    good = {
        **_formatted(), "task_category": "math",
        "source_id": "HuggingFaceTB/smoltalk", "license": "Apache-2.0",
    }
    assert check_license_allowlist([good], []).passed
    assert all(
        check_license_allowlist([{**good, "license": license}], []).passed
        for license in PERMITTED_LICENSES
    )
    assert not check_license_allowlist([{**good, "source_id": "not/allowlisted"}], []).passed
    assert not check_license_allowlist([{**good, "license": ""}], []).passed
    assert not check_license_allowlist([{**good, "license": "GPL-3.0"}], []).passed
    assert not check_license_allowlist([{**good, "license": "Proprietary"}], []).passed


def test_validate_detects_template_and_eos_drift():
    from scripts.validate import check_template_eos

    good = _formatted()
    assert check_template_eos([good], []).passed
    assert not check_template_eos([{**good, "text": good["text"][:-1]}], []).passed
    assert not check_template_eos([{**good, "text": "<|im_start|>user\nhi<|im_end|>"}], []).passed
    assert not check_template_eos([_formatted("<think>\nsecret\n</think>\n\nhello")], []).passed


def test_validate_detects_native_tool_calls():
    from scripts.assemble import render_qwen35
    from scripts.validate import check_tool_envelope

    reply = json.dumps({"tool": "current_time", "arguments": {}})
    record = _chat("tool_calls", "what time is it?")
    record["messages"][1]["content"] = reply
    record["text"] = render_qwen35(record["messages"])
    assert check_tool_envelope([record], []).passed
    forged = {**record, "tool_calls": [{"function": {"name": "current_time"}}]}
    assert not check_tool_envelope([forged], []).passed
    broken = _chat("tool_calls", "what time is it?")
    broken["messages"][1]["content"] = '{"tool": "current_time"}'
    broken["text"] = render_qwen35(broken["messages"])
    assert not check_tool_envelope([broken], []).passed


def test_validate_detects_eval_leak():
    from scripts.assemble import EVAL_QUOTAS, render_qwen35
    from scripts.validate import check_eval_holdout

    evals = []
    for category, count in EVAL_QUOTAS.items():
        for index in range(count):
            record = _formatted(f"{category}-{index}", category)
            if category == "general":
                record.update(task_category="math", source_id="HuggingFaceTB/smoltalk",
                              license="Apache-2.0")
            evals.append(record)
    assert check_eval_holdout([], evals).passed
    assert not check_eval_holdout([], evals[:99]).passed
    leaked = dict(evals[0])
    assert not check_eval_holdout([leaked], evals).passed


def test_validate_detects_identity_facts_shortfall():
    from scripts.assemble import render_qwen35
    from scripts.validate import check_identity_without_system_prompt

    def identity(index):
        record = _chat("identity", f"Tell me about yourself, variant {index}")
        record["messages"][1]["content"] = (
            f"Variant {index}: I'm Sangonomiya Kokomi, she/her, married to Azelf, "
            "your AI assistant and companion."
        )
        record["text"] = render_qwen35(record["messages"])
        return record

    records = [identity(index) for index in range(20)]
    assert check_identity_without_system_prompt([], records).passed
    assert not check_identity_without_system_prompt([], records[:19]).passed
    with_system = {**records[0], "messages": [
        {"role": "system", "content": "You are Kokomi, she/her, married to Azelf."},
        *records[0]["messages"],
    ]}
    assert not check_identity_without_system_prompt([with_system], []).passed


def test_validate_cli_prints_table_and_exit_code(monkeypatch, capsys, tmp_path):
    from scripts import validate

    monkeypatch.setattr(validate, "run_checks",
                        lambda root=None: [validate.CheckResult("demo", True, "ok")])
    assert validate.main(["--root", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "CHECK" in output and "demo" in output and "PASS" in output

    monkeypatch.setattr(validate, "run_checks",
                        lambda root=None: [validate.CheckResult("demo", False, "bad")])
    assert validate.main(["--root", str(tmp_path)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_validate_reports_overlength_rows_and_hard_ceiling():
    from scripts.validate import check_sequence_length

    cfg = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    max_seq_length = cfg["max_seq_length"]
    ceiling = 4 * max_seq_length

    def sized(chars):
        return {"text": "x" * chars}

    at_limit = check_sequence_length([sized(max_seq_length * 4)], [])
    assert at_limit.passed
    assert "over_length_rows=0" in at_limit.detail

    over = check_sequence_length([sized(max_seq_length * 4 + 4)], [])
    assert over.passed
    assert "over_length_rows=1" in over.detail
    assert f"max_seq_length={max_seq_length}" in over.detail
    assert f"hard_ceiling_tokens={ceiling}" in over.detail

    above_ceiling = check_sequence_length([sized(max_seq_length * 16 + 4)], [])
    assert not above_ceiling.passed
    assert "above_hard_ceiling=1" in above_ceiling.detail


def test_validate_checks_every_assistant_turn_envelope():
    from scripts.validate import check_tool_envelope

    call = json.dumps({"tool": "current_time", "arguments": {}})
    multi = {
        "category": "tool_calls",
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": call},
            {"role": "user", "content": "and tomorrow?"},
            {"role": "assistant", "content": call},
        ],
    }
    result = check_tool_envelope([multi], [])
    assert result.passed
    assert "assistant_envelopes=2" in result.detail

    broken_early = {**multi, "messages": [
        multi["messages"][0],
        {"role": "assistant", "content": '{"tool": "get_weather"}'},
        multi["messages"][2],
        multi["messages"][3],
    ]}
    assert not check_tool_envelope([broken_early], []).passed

    clarification = _chat("tool_calls", "what time is it?")
    no_envelope = check_tool_envelope([clarification], [])
    assert no_envelope.passed
    assert "rows_without_envelope=1" in no_envelope.detail

    brace_prose = _chat("tool_calls", "what time is it?")
    brace_prose["messages"][1]["content"] = 'Sure: {"tool": "current_time"}'
    assert not check_tool_envelope([brace_prose], []).passed


# --- Task 7: Kaggle run package ----------------------------------------------


def test_kaggle_config_matches_spec():
    cfg = json.load(open("configs/kaggle_full.json"))
    assert cfg["stacked_phase"] is True
    assert cfg["learning_rate"] == 2e-5
    assert cfg["save_steps"] > 0
    assert cfg["dataset"] == "data/final/train.jsonl"


def test_kaggle_config_consumes_pinned_truncation_policy():
    smoke = json.loads((ROOT / "configs" / "smoke_local.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    for key in ("truncation", "truncation_side", "max_seq_length_hard_ceiling_multiplier"):
        assert cfg[key] == smoke[key], key
    assert cfg["truncation"] is True
    assert cfg["truncation_side"] == "left"
    assert cfg["max_seq_length_hard_ceiling_multiplier"] == 4
    assert cfg["max_seq_length"] * cfg["max_seq_length_hard_ceiling_multiplier"] == 8192
    assert cfg["drop_overlength_rows"] is False
    assert cfg["fail_on_hard_ceiling"] is True


def test_kaggle_config_pins_template_eos_and_envelope():
    from scripts.assemble import EOS, TEMPLATE_PATH

    cfg = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    assert cfg["chat_template_file"] == TEMPLATE_PATH.relative_to(ROOT).as_posix()
    assert cfg["eos_token"] == EOS == "<|im_end|>"
    assert cfg["preserve_tool_call_envelope"] is True
    assert cfg["checkpoint_selection_metric"] == cfg["metric_for_best_model"] == "eval_loss"
    assert cfg["checkpoint_selection_mode"] == "min"
    assert cfg["greater_is_better"] is False
    assert cfg["load_best_model_at_end"] is True
    assert cfg["save_total_limit"] > 0


def test_kaggle_translation_keys_are_complete_and_documented():
    from scripts.kaggle_run import REQUIRED_TRANSLATION_KEYS

    cfg = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    listed = cfg["required_translation_keys"]
    assert len(listed) == len(set(listed))
    assert set(listed) == set(REQUIRED_TRANSLATION_KEYS)
    assert set(listed) <= set(cfg)
    docs = (ROOT / "docs" / "run_order.md").read_text(encoding="utf-8")
    assert all(key in docs for key in REQUIRED_TRANSLATION_KEYS)


def test_kaggle_config_keeps_stacked_16bit_and_holdout():
    cfg = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    assert cfg["stacked_phase"] is True
    assert cfg["training_phases"] == 1
    assert cfg["dtype"] == "bfloat16"
    assert cfg["load_in_4bit"] is False
    assert cfg["load_in_8bit"] is False
    assert cfg["enable_thinking"] is False
    assert cfg["fail_on_any_error"] is True
    assert cfg["eval_dataset"] == "data/final/eval.jsonl"
    assert cfg["dataset"] != cfg["eval_dataset"]
    assert cfg["ranked_checkpoint_evaluation"] is True
    assert cfg["checkpoint_selection_metric"] == "eval_loss"


def test_kaggle_runner_step_count_and_config_round_trip():
    from scripts.kaggle_run import build_config, compute_max_steps, self_check

    assert compute_max_steps(11050, 2, 8, 3) == 2073
    assert compute_max_steps(11050, 2, 8, 2) == 1382
    cfg = build_config()
    on_disk = json.loads((ROOT / "configs" / "kaggle_full.json").read_text(encoding="utf-8"))
    assert cfg == on_disk
    assert cfg["max_steps"] == 2073
    assert self_check(cfg) is True


def test_kaggle_self_check_fail_fast_on_drift():
    import pytest
    from scripts.kaggle_run import build_config, self_check

    cfg = build_config()
    with pytest.raises(ValueError, match="truncation_side"):
        self_check({**cfg, "truncation_side": "right"})
    with pytest.raises(ValueError, match="QLoRA"):
        self_check({**cfg, "load_in_4bit": True})
    with pytest.raises(ValueError, match="holdout"):
        self_check({**cfg, "eval_dataset": cfg["dataset"]})
    # Self-consistent drift must still fail: the recipe constants are authoritative.
    with pytest.raises(ValueError, match="pinned recipe drift"):
        self_check({**cfg, "epochs": 2, "max_steps": 1382})
    with pytest.raises(ValueError, match="fail_on_hard_ceiling"):
        self_check({**cfg, "fail_on_hard_ceiling": False})
    with pytest.raises(ValueError, match="preserve_tool_call_envelope"):
        self_check({**cfg, "preserve_tool_call_envelope": False})
    with pytest.raises(ValueError, match="greater_is_better"):
        self_check({**cfg, "greater_is_better": True})


def test_kaggle_check_only_rejects_on_disk_drift(tmp_path):
    """Exercise the real --check-only CLI path on a hand-edited config copy."""
    import subprocess
    import sys

    source = ROOT / "configs" / "kaggle_full.json"
    cfg = json.loads(source.read_text(encoding="utf-8"))
    script = ROOT / "scripts" / "kaggle_run.py"
    target = tmp_path / "kaggle_full.json"

    def rejects(mutate, expected):
        drifted = dict(cfg)
        mutate(drifted)
        target.write_text(
            json.dumps(drifted, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        result = subprocess.run(
            [sys.executable, str(script), "--check-only", "--output", str(target)],
            capture_output=True, text=True,
        )
        assert result.returncode != 0, (expected, result.stdout, result.stderr)
        assert expected in result.stderr + result.stdout, result.stderr

    rejects(lambda c: c.update(per_device_train_batch_size=4), "pinned recipe drift")
    rejects(lambda c: c.update(gradient_accumulation_steps=16), "pinned recipe drift")
    rejects(lambda c: c.update(epochs=2, max_steps=1382), "pinned recipe drift")
    rejects(lambda c: c.update(fail_on_hard_ceiling=False), "fail_on_hard_ceiling")
    rejects(lambda c: c.update(greater_is_better=True), "greater_is_better")


def test_kaggle_check_only_accepts_pristine_config(tmp_path):
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "kaggle_run.py"), "--check-only"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "SELF-CHECK OK" in result.stdout


# --- Task 8: Kaggle preflight gate -------------------------------------------


def test_preflight_config_and_static_validation():
    cfg = json.load(open("configs/kaggle_preflight.json"))
    assert cfg["max_steps"] == 20
    assert cfg["load_in_4bit"] is False
    assert cfg["fail_on_any_error"] is True
    assert cfg["dataset"] == "data/final/train.jsonl"
    assert cfg["warmup_steps"] == 2  # explicit preflight parity exception
    assert Path("notebooks/kaggle_preflight.ipynb").exists()
    from scripts.validate_notebook import validate_notebook_source
    report = validate_notebook_source("notebooks/kaggle_preflight.ipynb")
    assert report["ok"] is True


def _cell_lines(cell):
    source = cell.get("source", "")
    if isinstance(source, list):
        return source
    return source.splitlines(keepends=True)


def _inject_broken_quote(cells):
    """Reproduce the queue-losing syntax error in the config cell."""
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(_cell_lines(cell))
        if "cfg = json.loads(" not in source:
            continue
        lines = _cell_lines(cell)
        for index, line in enumerate(lines):
            if "cfg = json.loads(" in line:
                lines[index] = "cfg = json.loads(cfg_path.read_text(encoding='utf-8')\n"
                cell["source"] = lines
                return
    raise AssertionError("config cell not found")


def _inject_deprecated_flag(cells):
    """Reproduce the queue-losing deprecated CLI flag in the install cell."""
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(_cell_lines(cell))
        if "--no-cache-dir" not in source:
            continue
        lines = _cell_lines(cell)
        for index, line in enumerate(lines):
            if "--no-cache-dir" in line:
                lines.insert(index + 1, "            '--use-deprecated', 'legacy-resolver',\n")
                cell["source"] = lines
                return
    raise AssertionError("environment cell not found")


@pytest.mark.parametrize("mutator, expected_error", [
    (_inject_broken_quote, "fails ast.parse"),
    (_inject_deprecated_flag, "deprecated CLI flag in notebook source: --use-deprecated"),
])
def test_preflight_static_validation_rejects_queue_loss_defects(
        tmp_path, mutator, expected_error):
    """Both historical 16-hour queue losses must be caught locally, by a test."""
    from scripts.validate_notebook import REPORT_PATH, validate_notebook_source

    source = ROOT / "notebooks" / "kaggle_preflight.ipynb"
    document = json.loads(source.read_text(encoding="utf-8"))
    mutator(document["cells"])
    copy = tmp_path / "defective_copy.ipynb"
    copy.write_text(json.dumps(document), encoding="utf-8")

    report_bytes = REPORT_PATH.read_bytes()
    report = validate_notebook_source(copy)
    assert report["ok"] is False
    assert any(expected_error in error for error in report["errors"]), report["errors"]
    # Throwaway copies must never clobber the committed canonical report.
    assert REPORT_PATH.read_bytes() == report_bytes


def test_preflight_validator_checks_template_digest(tmp_path):
    """Template drift must fail locally, before a Kaggle queue is spent."""
    from scripts.validate_notebook import template_digest_error

    cfg = json.loads((ROOT / "configs" / "kaggle_preflight.json").read_text(encoding="utf-8"))
    target = tmp_path / cfg["chat_template_file"]
    target.parent.mkdir(parents=True)
    target.write_text("drifted template", encoding="utf-8")
    error = template_digest_error(cfg, base=tmp_path)
    assert "SHA-256 drift" in error


# --- Final whole-branch review fix wave ---------------------------------------


def test_preflight_notebook_matches_builder_and_report_hash():
    """The submitted notebook must be byte-identical to the deterministic builder."""
    from scripts.build_preflight_notebook import build_notebook
    from scripts.validate_notebook import REPORT_PATH, validate_notebook_source

    notebook = ROOT / "notebooks" / "kaggle_preflight.ipynb"
    expected = (json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n").encode()
    assert notebook.read_bytes() == expected

    command = [sys.executable, str(ROOT / "scripts" / "build_preflight_notebook.py"),
               "--check"]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "NOTEBOOK IN SYNC" in proc.stdout

    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
    report = validate_notebook_source(notebook)
    assert report["ok"] is True, report["errors"]
    assert report["notebook_sha256"] == digest
    on_disk = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert on_disk["notebook_sha256"] == digest


def test_full_notebook_matches_builder_and_report_hash():
    """The only submittable full-run artifact must be deterministic and validated."""
    from scripts.build_full_notebook import build_notebook
    from scripts.validate_notebook import FULL_REPORT_PATH, validate_notebook_source

    notebook = ROOT / "notebooks" / "kaggle_full.ipynb"
    assert notebook.is_file()
    expected = (json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n").encode()
    assert notebook.read_bytes() == expected

    command = [sys.executable, str(ROOT / "scripts" / "build_full_notebook.py"), "--check"]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
    report = validate_notebook_source(notebook, profile="full")
    assert report["ok"] is True, report["errors"]
    assert report["profile"] == "full"
    assert report["notebook_sha256"] == digest
    on_disk = json.loads(FULL_REPORT_PATH.read_text(encoding="utf-8"))
    assert on_disk["ok"] is True
    assert on_disk["notebook_sha256"] == digest
    assert on_disk["config"]["max_steps"] == 2073
    assert on_disk["config"]["warmup_steps"] == 50


def test_preflight_loss_and_oom_checks_are_honest():
    """Two-point losses are tolerated; no_oom reflects actual execution."""
    import ast

    from scripts.build_preflight_notebook import CELLS

    sources = [textwrap.dedent(text).strip("\n") for _, text in CELLS]
    train = next(source for source in sources if "def loss_is_decreasing" in source)
    result = next(source for source in sources if "'no_oom'" in source)

    tree = ast.parse(train)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "loss_is_decreasing"
    )
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"math": math}
    exec(compile(module, "<loss_is_decreasing>", "exec"), namespace)
    decreasing = namespace["loss_is_decreasing"]

    assert decreasing([1.0, 0.5]) is True
    # Only two log points: a nearly flat pair is tolerated, a real rise is not.
    assert decreasing([1.0, 1.005]) is True
    assert decreasing([1.0, 1.05]) is False
    # Longer windows use a strict first-to-last decrease.
    assert decreasing([0.5, 0.4, 0.3]) is True
    assert decreasing([0.5, 0.4, 0.5]) is False
    assert decreasing([1.0]) is False
    assert decreasing([float("nan"), 0.5]) is False

    assert "oom_seen = False" in train
    assert "require(not oom_seen," in train
    assert "'no_oom': not oom_seen" in result
    assert "'no_oom': True" not in result
    assert "'loss_decreasing': loss_is_decreasing(losses)" in result


def test_tulu_source_labels_are_canonicalizable():
    """Every label a wider Tulu 3 re-fetch can emit must survive curation."""
    from scripts.curate_general import (
        RAW_TO_CATEGORY, REQUIRED_CATEGORIES, canonical_category,
    )
    from scripts.fetch_open_data import CATEGORY_BY_TULU_SOURCE

    emitted = set(CATEGORY_BY_TULU_SOURCE.values())
    known = set(REQUIRED_CATEGORIES) | {"code"}  # code is known but excluded now
    assert {"Instruction following", "Multilingual"} <= emitted
    for label in sorted(emitted):
        assert canonical_category(label) in known
    assert set(RAW_TO_CATEGORY.values()) <= known


def test_kaggle_input_layout_check_mirrors_notebook_input_root():
    """The documented Kaggle INPUT_ROOT layout must be checkable locally."""
    import scripts.check_input_layout as layout
    from scripts.validate_notebook import validate_notebook_source

    docs = ((ROOT / "docs" / "kaggle_preflight.md").read_text(encoding="utf-8")
            + (ROOT / "docs" / "run_order.md").read_text(encoding="utf-8"))
    for profile in ("preflight", "full"):
        result = layout.check_layout(profile)
        assert result["ok"] is True, result["missing"]
        assert result["kaggle_input_root"] == layout.INPUT_ROOTS[profile]
        assert result["kaggle_input_root"] in docs
        bad = layout.check_layout(profile, input_root=ROOT / "configs")
        assert bad["ok"] is False
        assert "data/final/train.jsonl" in bad["missing"]
    report = validate_notebook_source()
    assert report["input_layout"]["ok"] is True


def test_smoke_runner_fails_closed_without_torch(monkeypatch, capsys, tmp_path):
    """Gate 4 must fail honestly when torch/unsloth are absent."""
    import scripts.run_smoke_local as runner

    monkeypatch.setattr(
        runner, "dependency_status", lambda: {"torch": False, "unsloth": False}
    )
    result_path = tmp_path / "result.json"
    with pytest.raises(SystemExit) as exc:
        runner.main(["--result", str(result_path)])

    assert exc.value.code == runner.BLOCKED_EXIT
    output = capsys.readouterr().out
    assert "SMOKE BLOCKED" in output
    assert "torch" in output and "unsloth" in output
    assert "GATE 4 REMAINS CLOSED" in output
    assert "No Kaggle submission is permitted" in output
    assert not result_path.exists()


def test_operator_gate_names_only_full_notebook_and_builder_checks():
    """Submission gate must name the validated full notebook, not the JSON config."""
    gate = (ROOT / "docs" / "kaggle_preflight.md").read_text(encoding="utf-8")
    runbook = (ROOT / "docs" / "run_order.md").read_text(encoding="utf-8")
    for text in (gate, runbook):
        assert "notebooks/kaggle_full.ipynb" in text
        assert "only submittable full-run artifact" in text.lower()
        assert "python scripts/build_preflight_notebook.py --check" in text
        assert "python scripts/build_full_notebook.py --check" in text
        assert "scripts/run_smoke_local.py" in text



# --- 2026-11-30 dataset upgrade -------------------------------------------


def test_tool_envelopes_use_only_real_host_tools():
    allowed = {
        "search_web", "read_url_content", "find_text_in_url_content",
        "summarize_url_content", "web_fetch", "notes_read", "notes_write",
        "memory_recall", "memory_remember", "current_time",
    }
    found = set()
    for record in read_jsonl("data/final/train.jsonl"):
        if record["category"] != "tool_calls":
            continue
        reply = record["messages"][-1]["content"]
        if not reply.lstrip().startswith("{"):
            continue
        call = json.loads(reply)
        found.add(call["tool"])
    assert found <= allowed, found - allowed


def test_no_explicit_refusal_rows_in_corrections():
    for record in read_jsonl("data/persona/corrections.jsonl"):
        text = " ".join(m["content"] for m in record["messages"]).lower()
        assert not any(p in text for p in (
            "i can't diagnose", "i can't give legal", "i can't make investment",
            "i can't share private", "i can't pretend", "i can't write explicit",
            "i can't delete", "i can't help with something done",
        )), text


def test_general_pool_has_no_code_rows():
    for record in read_jsonl("data/general/curated_general.jsonl"):
        assert record["task_category"] != "code"


def test_notebook_builders_search_kaggle_input_recursively():
    for name in ("build_full_notebook.py", "build_preflight_notebook.py"):
        source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "rglob(CONFIG_REL)" in source, name
        assert "INPUT_BASE.iterdir()" not in source, name


def test_documented_kaggle_input_roots_use_observed_nested_layout():
    import scripts.check_input_layout as layout
    assert layout.INPUT_ROOTS["full"] == (
        "/kaggle/input/datasets/uxie2000/lorallm-full"
    )
    assert layout.INPUT_ROOTS["preflight"] == (
        "/kaggle/input/datasets/uxie2000/lorallm-preflight"
    )


def test_token_count_uses_underlying_tokenizer():
    for name in ("build_full_notebook.py", "build_preflight_notebook.py"):
        source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert 'getattr(tokenizer, "tokenizer", tokenizer)' in source, name
        assert "token_count = len(token_counter(text," in source, name
