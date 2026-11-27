"""Dataset assertions for the Qwen3.5-2B companion fine-tune."""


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
