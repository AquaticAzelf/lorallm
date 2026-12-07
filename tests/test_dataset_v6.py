"""Dataset v6 assertions — config, chunks, gates, assembly, notebook gates."""


def test_v6_config_counts():
    from scripts.dataset_v6_config import EXPECTED_V6, load_dataset_v6_config
    cfg = load_dataset_v6_config()
    assert cfg["counts"] == EXPECTED_V6
    assert cfg["counts"]["train"] == 12300
    assert cfg["counts"]["eval"] == 140


def test_v6_config_slice_sums():
    from scripts.dataset_v6_config import SLICE_KEYS, TRAIN_SECTIONS, load_dataset_v6_config
    cfg = load_dataset_v6_config()
    for key, section in SLICE_KEYS.items():
        assert sum(cfg[key].values()) == cfg["counts"][section]
    assert sum(cfg["counts"][s] for s in TRAIN_SECTIONS) == cfg["counts"]["train"]


def test_v6_config_forbids_refusal_sections():
    from scripts.dataset_v6_config import load_dataset_v6_config
    cfg = load_dataset_v6_config()
    assert not set(cfg["sections"]) & set(cfg["forbidden_sections"])
    assert "boundary" not in cfg["sections"] and "compliance" not in cfg["sections"]
