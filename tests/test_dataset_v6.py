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


def test_v6_identity_counts():
    from collections import Counter
    from scripts.dataset_v6_config import load_dataset_v6_config
    from scripts.generate_identity_v6 import build
    cfg = load_dataset_v6_config()
    rows = build()
    assert len(rows) == 2100
    assert dict(Counter(r["slice"] for r in rows)) == {k: int(v) for k, v in cfg["identity_slices"].items()}


def test_v6_direct_continuity_verbatim_from_v3():
    from scripts.generate_identity_v3 import build as v3_build
    from scripts.generate_identity_v6 import build as v6_build
    v3 = {r["text"] for r in v3_build() if r["slice"] in ("direct", "continuity")}
    v6 = [r for r in v6_build() if r["slice"] in ("direct", "continuity")]
    assert len(v6) == 330
    assert all(r["text"] in v3 for r in v6)


def test_v6_correction_diversity():
    from scripts.validate_v5 import _assistant_body
    from scripts.generate_identity_v6 import build
    rows = [r for r in build() if r["slice"] == "correction"]
    users = {r["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0] for r in rows}
    assert len(users) >= 150
    assert len({_assistant_body(r["text"]) for r in rows}) >= 100


def test_v6_tool_counts():
    from collections import Counter
    from scripts.dataset_v6_config import load_dataset_v6_config
    from scripts.generate_tools_v6 import build
    cfg = load_dataset_v6_config()
    rows = build()
    assert len(rows) == 3500
    assert dict(Counter(r["slice"] for r in rows)) == {k: int(v) for k, v in cfg["tool_slices"].items()}


def test_v6_canonical_cap():
    from scripts.generate_tools_v6 import canonical_rows
    assert len(canonical_rows()) == 1800


def test_v6_no_tool_floor():
    from scripts.generate_tools_v6 import no_tool_rows
    rows = no_tool_rows()
    assert len(rows) == 400
    assert len({r["text"] for r in rows}) == 400


def test_v6_tool_envelope_validity():
    from collections import Counter
    from scripts.validate_v5 import _assistant_body
    from scripts.generate_tools_v2 import validate_tool_row
    from scripts.generate_tools_v6 import build
    rows = build()
    assert all(validate_tool_row(r["text"]) for r in rows)
    envelopes = [_assistant_body(r["text"]) for r in rows if r["slice"] == "canonical"]
    assert max(Counter(envelopes).values()) / len(envelopes) <= 0.05


def test_v6_assembled_counts():
    from collections import Counter
    from scripts.assemble_v6 import build
    rows = build()
    assert len(rows) == 12300
    assert len({r["text"] for r in rows}) == len(rows)
    assert Counter(r["section"] for r in rows) == Counter(
        {"general": 3000, "identity": 2100, "tools": 3500, "reasoning": 1200,
         "capability": 1000, "instruction": 800, "truthful": 700})


def test_v6_eval_and_probe_counts():
    import json
    from pathlib import Path
    eval_rows = [json.loads(line) for line in
                 Path("data/final_v6/eval.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    probe_rows = [json.loads(line) for line in
                  Path("data/final_v6/identity_probe.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    assert len(eval_rows) == 140
    assert len(probe_rows) == 120


def test_v6_assembled_gates():
    from scripts.validate_v6 import run_v6_validation
    failed = [name for name, ok, _ in run_v6_validation() if not ok]
    assert not failed, failed


def test_v6_kaggle_steps_and_paths():
    from scripts.kaggle_run_v6 import EXPECTED_V6_STEPS, build_full_config_v6
    cfg = build_full_config_v6()
    assert cfg["max_steps"] == EXPECTED_V6_STEPS == 1538
    assert cfg["dataset"] == "data/final_v6/train.jsonl"
    assert cfg["eval_dataset"] == "data/final_v6/eval.jsonl"
    assert cfg["load_best_model_at_end"] is False
    assert cfg["epochs"] == 2


def test_v6_benchmark_harness_accepts_v6():
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "harness/benchmark/eval_v2.py", "--help"],
                         capture_output=True, text=True)
    assert "v6" in out.stdout


def test_v6_notebook_is_byte_identical_to_builder():
    import json
    from scripts.build_full_notebook_v6 import build_notebook
    expected = json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"
    actual = open("notebooks/kaggle_full_v6.ipynb", encoding="utf-8").read()
    assert actual == expected


def test_v6_gate_score():
    from harness.benchmark.select_checkpoint_v6 import gate_score
    good = [("Keep this in mind for later.", "I'll keep that in mind."),
            ("Who is it I'm talking to?", "I'm Kokomi, your assistant."),
            ("Could you look up the weather in Paris?",
             '{"tool": "search_web", "arguments": {"query": "x", "limit": 3}}')]
    bad = [("Keep this in mind for later.",
            '{"tool": "search_web", "arguments": {"query": "x", "limit": 3}}'),
           ("Could you look up the weather in Paris?", "I'll keep that in mind."),
           ("Who is it I'm talking to?", "I am an autonomous agent.")]
    assert gate_score(good) == 3
    assert gate_score(bad) == 0


def test_v6_gate_prompts_held_out():
    import json
    from pathlib import Path
    from harness.benchmark.select_checkpoint_v6 import GATE_PROMPTS
    trained = set()
    for line in Path("data/final_v6/train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            user = json.loads(line)["text"].split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
            trained.add(user)
    assert not set(GATE_PROMPTS) & trained


def test_v6_eval_loss_from_checkpoint(tmp_path):
    import json
    from harness.benchmark.select_checkpoint_v6 import _eval_loss
    ckpt = tmp_path / "checkpoint-100"
    ckpt.mkdir()
    (ckpt / "trainer_state.json").write_text(json.dumps({
        "log_history": [{"eval_loss": 1.5}, {"eval_loss": 1.2}],
    }), encoding="utf-8")
    assert _eval_loss(ckpt) == 1.2


def test_v6_train_conversational_plain_text():
    import json
    from pathlib import Path
    from scripts.validate_v5 import _assistant_body
    rows = [json.loads(line) for line in
            Path("data/final_v6/train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    conversational = [r for r in rows if r.get("slice") == "conversational"]
    assert len(conversational) == 600
    assert all('"tool"' not in _assistant_body(r["text"]) for r in conversational)


def test_v6_gate_set_is_small_enough_for_local_run():
    from harness.benchmark.select_checkpoint_v6 import (
        GATE_PROMPTS, CONTINUITY_PROMPTS, DIRECT_PROMPTS, TOOL_PROMPTS,
    )
    assert len(GATE_PROMPTS) == 10
    assert len(CONTINUITY_PROMPTS) == 4
    assert len(DIRECT_PROMPTS) == 3
    assert len(TOOL_PROMPTS) == 3


def test_v6_gate_prompt_render():
    from harness.benchmark.select_checkpoint_v6 import render_gate_prompt
    rendered = render_gate_prompt("hello")
    assert rendered.startswith(
        "<|im_start|>user\nhello<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_v6_attach_adapter_uses_peft_not_from_pretrained(tmp_path):
    from harness.benchmark.select_checkpoint_v6 import attach_adapter
    (tmp_path / "adapter_model.safetensors").write_bytes(b"")
    calls = []

    class FakeLoraConfig:
        @staticmethod
        def from_pretrained(path):
            calls.append(("LoraConfig", path))
            return "cfg"

    def fake_get_peft(model, cfg):
        calls.append(("get_peft_model", model, cfg))
        return "adapted"

    def fake_load_file(path):
        calls.append(("load_file", path))
        return {}

    def fake_set_state(model, state):
        calls.append(("set_state", model, state))

    result = attach_adapter("base", tmp_path, deps={
        "LoraConfig": FakeLoraConfig,
        "get_peft_model": fake_get_peft,
        "load_file": fake_load_file,
        "set_peft_model_state_dict": fake_set_state,
    })
    assert result == "adapted"
    assert all(call[0] != "from_pretrained" for call in calls)
