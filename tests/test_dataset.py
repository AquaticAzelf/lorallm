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
    from scripts.config import SOURCE_ALLOWLIST
    ledger = (ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8")
    assert all(source_id in ledger for source_id in SOURCE_ALLOWLIST)
    assert "License" in ledger
    assert "Rows" in ledger
