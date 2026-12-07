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


def test_v6_conversational_count():
    from scripts.generate_conversational_v6 import build
    rows = build()
    assert len(rows) == 600
    assert {r["slice"] for r in rows} == {"conversational"}


def test_v6_conversational_no_tool_json():
    from scripts.validate_v5 import _assistant_body
    from scripts.generate_conversational_v6 import build
    for row in build():
        body = _assistant_body(row["text"])
        assert '"tool"' not in body
        assert body.strip()


def test_v6_conversational_probe_disjoint():
    from scripts.build_eval_v3 import build_probe
    from scripts.generate_conversational_v6 import build
    probe = {p["prompt"] for p in build_probe()}
    for row in build():
        user = row["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
        assert user not in probe
