"""Dataset assertions for the Qwen3.5-2B companion fine-tune."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path):
    """Read a workspace-relative JSONL file into a list of records."""
    full = Path(path)
    if not full.is_absolute():
        full = ROOT / full
    with full.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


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


def test_general_is_9000_and_task_diverse():
    from scripts.config import SOURCE_ALLOWLIST

    records = read_jsonl("data/general/curated_general.jsonl")
    assert len(records) == 9000
    cats = {r["task_category"] for r in records}
    assert {"instruction_following", "information_seeking", "code",
            "math", "creative_writing", "reasoning"} <= cats
    assert all(r["source_id"] in SOURCE_ALLOWLIST for r in records)
