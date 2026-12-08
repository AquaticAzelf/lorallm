"""Dataset v7 assertions — config, chunks, gates, assembly, notebook gates."""

from collections import Counter
from pathlib import Path


def _rows(path):
    return [__import__("json").loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def test_v7_config_counts():
    from scripts.dataset_v7_config import EXPECTED_V7, load_dataset_v7_config
    cfg = load_dataset_v7_config()
    assert cfg["counts"] == EXPECTED_V7
    assert cfg["counts"]["train"] == 12800
    assert cfg["counts"]["eval"] == 140


def test_v7_config_slice_sums():
    from scripts.dataset_v7_config import SLICE_KEYS, TRAIN_SECTIONS, load_dataset_v7_config
    cfg = load_dataset_v7_config()
    for key, section in SLICE_KEYS.items():
        assert sum(cfg[key].values()) == cfg["counts"][section]
    assert sum(cfg["counts"][s] for s in TRAIN_SECTIONS) == cfg["counts"]["train"]


def test_v7_config_forbids_refusal_sections():
    from scripts.dataset_v7_config import load_dataset_v7_config
    cfg = load_dataset_v7_config()
    assert not set(cfg["sections"]) & set(cfg["forbidden_sections"])


def test_v7_conversational_count():
    from scripts.generate_conversational_v7 import build
    rows = build()
    assert len(rows) == 600
    assert {r["slice"] for r in rows} == {"conversational"}


def test_v7_conversational_pure_acknowledgments():
    from scripts.generate_conversational_v7 import build
    for row in build():
        body = row["text"].split("<|im_start|>assistant")[-1].rsplit("<|im_end|>", 1)[0]
        assert "?" not in body
        assert "Tell me" not in body
        assert '"tool"' not in body
        assert "<|im_start|>user" not in body


def test_v7_conversational_has_no_identity_prompts():
    from scripts.generate_conversational_v7 import PROMPTS
    for prompt in PROMPTS:
        low = prompt.lower()
        for marker in ("who are you", "your name", "call you", "speaking with",
                       "do you do here", "help me", "who is kokomi", "about yourself"):
            assert marker not in low, f"identity prompt in conversational bank: {prompt}"


def test_v7_single_turn_detector():
    from scripts.validate_v7 import is_single_turn
    good = "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\ny<|im_end|>"
    bad = ("<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\ny<|im_end|>\n"
           "<|im_start|>user\nz<|im_end|>\n<|im_start|>assistant\nw<|im_end|>")
    assert is_single_turn(good)
    assert not is_single_turn(bad)


def test_v7_validation_has_no_tell_me_gate():
    from scripts.validate_v7 import run_v7_validation
    names = {name for name, _, _ in run_v7_validation()}
    assert "no_tell_me" in names


def test_v7_every_conversational_row_is_single_turn():
    rows = [r for r in _rows("data/final_v7/train.jsonl")
            if r.get("slice") == "conversational"]
    assert rows
    for row in rows:
        assert row["text"].count("<|im_start|>user") == 1
        assert row["text"].count("<|im_start|>assistant") == 1


def test_v7_conversational_probe_disjoint():
    from scripts.build_eval_v3 import build_probe
    from scripts.generate_conversational_v7 import build
    probe = {p["prompt"] for p in build_probe()}
    for row in build():
        user = row["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
        assert user not in probe


def test_v7_identity_counts():
    from scripts.dataset_v7_config import load_dataset_v7_config
    from scripts.generate_identity_v7 import build
    cfg = load_dataset_v7_config()
    rows = build()
    assert len(rows) == 2100
    assert dict(Counter(r["slice"] for r in rows)) == {k: int(v) for k, v in cfg["identity_slices"].items()}


def test_v7_direct_continuity_verbatim_from_v3():
    from scripts.generate_identity_v3 import build as v3_build
    from scripts.generate_identity_v7 import build as v7_build
    v3 = {r["text"] for r in v3_build() if r["slice"] in ("direct", "continuity")}
    v6 = [r for r in v7_build() if r["slice"] in ("direct", "continuity")]
    assert len(v6) == 330
    assert all(r["text"] in v3 for r in v6)


def test_v7_correction_diversity():
    from scripts.validate_v5 import _assistant_body
    from scripts.generate_identity_v7 import build
    rows = [r for r in build() if r["slice"] == "correction"]
    users = {r["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0] for r in rows}
    assert len(users) >= 150
    assert len({_assistant_body(r["text"]) for r in rows}) >= 100


def test_v7_tool_counts():
    from scripts.dataset_v7_config import load_dataset_v7_config
    from scripts.generate_tools_v7 import build
    cfg = load_dataset_v7_config()
    rows = build()
    assert len(rows) == 4000
    assert dict(Counter(r["slice"] for r in rows)) == {k: int(v) for k, v in cfg["tool_slices"].items()}


def test_v7_canonical_cap():
    from scripts.dataset_v7_config import load_dataset_v7_config
    cfg = load_dataset_v7_config()
    assert cfg["tool_slices"]["canonical"] == 2600
    assert cfg["tool_slices"]["no_tool"] == 100


def test_v7_tools_match_v5():
    import hashlib
    from pathlib import Path
    a = Path("data/persona_v5/tools.jsonl").read_bytes()
    b = Path("data/persona_v7/tools.jsonl").read_bytes()
    assert hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest()


def test_v7_assembled_counts():
    from scripts.assemble_v7 import build
    rows = build()
    assert len(rows) == 12800
    assert len({r["text"] for r in rows}) == len(rows)
    assert Counter(r["section"] for r in rows) == Counter(
        {"general": 3000, "identity": 2100, "tools": 4000, "reasoning": 1200,
         "capability": 1000, "instruction": 800, "truthful": 700})


def test_v7_eval_and_probe_counts():
    assert len(_rows("data/final_v7/eval.jsonl")) == 140
    assert len(_rows("data/final_v7/identity_probe.jsonl")) == 120


def test_v7_assembled_gates():
    from scripts.validate_v7 import run_v7_validation
    failed = [name for name, ok, _ in run_v7_validation() if not ok]
    assert not failed, failed


def test_v7_kaggle_steps_and_paths():
    from scripts.kaggle_run_v7 import EXPECTED_V7_STEPS, build_full_config_v7
    cfg = build_full_config_v7()
    assert cfg["max_steps"] == EXPECTED_V7_STEPS == 1600
    assert cfg["dataset"] == "data/final_v7/train.jsonl"
    assert cfg["eval_dataset"] == "data/final_v7/eval.jsonl"


def test_v7_benchmark_harness_accepts_v7():
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "harness/benchmark/eval_v2.py", "--help"],
                         capture_output=True, text=True)
    assert "v7" in out.stdout


def test_v7_notebook_is_byte_identical_to_builder():
    import json
    from scripts.build_full_notebook_v7 import build_notebook
    expected = json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"
    actual = Path("notebooks/kaggle_full_v7.ipynb").read_text(encoding="utf-8")
    assert actual == expected
