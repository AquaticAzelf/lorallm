"""Pure grader/slicing tests for scripts/frontier_lite.py (no network).

Code-execution tests run tiny local subprocesses with the venv
interpreter; everything else is in-process. No model is ever loaded.
"""

import base64
import json
import pickle
import zlib
from collections import Counter

import pytest

from scripts import frontier_lite as F


# --------------------------------------------------------------------------
# Prompt rendering
# --------------------------------------------------------------------------

def test_render_prompt_ends_with_empty_think():
    prompt = F.render_prompt("What is 2 + 2?")
    assert prompt.endswith(F.THINK_OPEN)
    assert prompt.endswith("<think>\n\n</think>\n\n")
    assert "What is 2 + 2?" in prompt
    assert prompt.startswith("<|im_start|>user\n")


# --------------------------------------------------------------------------
# MCQ extraction
# --------------------------------------------------------------------------

def test_mcq_last_answer_wins():
    text = "First thought.\nAnswer: A\nLet me reconsider.\nAnswer: C"
    assert F.extract_mcq_letter(text) == "C"


def test_mcq_answer_variants():
    assert F.extract_mcq_letter("Reasoning...\nAnswer: **B**") == "B"
    assert F.extract_mcq_letter("the answer is D.") == "D"
    assert F.extract_mcq_letter("work work\nAnswer: I") == "I"


def test_mcq_boxed_paren_bold_and_standalone():
    assert F.extract_mcq_letter(r"So the result is \boxed{E}") == "E"
    assert F.extract_mcq_letter("I choose (F) here") == "F"
    assert F.extract_mcq_letter("my pick is **G**") == "G"
    assert F.extract_mcq_letter("reasoning\nH\n") == "H"
    assert F.extract_mcq_letter("reasoning\nj.") == "J"


def test_mcq_priority_answer_over_boxed():
    # "Answer: X" tier beats boxed even when boxed appears later.
    assert F.extract_mcq_letter(r"Answer: A ... \boxed{B}") == "A"


def test_mcq_none_and_boundary():
    assert F.extract_mcq_letter("no answer here at all") is None
    assert F.extract_mcq_letter("Answer: AB") is None  # not a single letter
    assert F.extract_mcq_letter("") is None


# --------------------------------------------------------------------------
# Boxed / competition grading
# --------------------------------------------------------------------------

def test_extract_boxed_nested_fraction():
    assert F.extract_boxed(r"The answer is \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert F.extract_boxed(r"\boxed{\sqrt{2}}") == r"\sqrt{2}"
    assert F.extract_boxed(r"\boxed{3} then \boxed{4}") == "4"  # last wins
    assert F.extract_boxed("no box here") is None


def test_grade_competition_numeric_equivalences():
    assert F.grade_competition(r"\boxed{\frac{1}{2}}", "0.5")
    assert F.grade_competition(r"\boxed{0.5}", r"\frac{1}{2}")
    assert F.grade_competition(r"\boxed{277}", 277)
    assert F.grade_competition(r"\boxed{1,266}", "1266")
    assert F.grade_competition(r"\boxed{-\frac{1}{21}}", r"-\frac{1}{21}")


def test_grade_competition_numeric_boundaries():
    assert not F.grade_competition(r"\boxed{7}", "17")
    assert not F.grade_competition(r"\boxed{17}", "7")
    assert not F.grade_competition(r"\boxed{70}", "7")
    assert not F.grade_competition(r"\boxed{7}", "70")
    assert not F.grade_competition("no boxed answer", "7")


# --------------------------------------------------------------------------
# GSM8K grading
# --------------------------------------------------------------------------

def test_grade_gsm_with_commas():
    assert F.grade_gsm("work...\n#### 1266", "1,266")
    assert F.grade_gsm("work...\n#### 1,266", "1266")
    assert F.grade_gsm("#### 18", "18")


def test_grade_gsm_boundaries_and_missing():
    assert not F.grade_gsm("#### 17", "7")
    assert not F.grade_gsm("#### 1267", "1,266")
    assert not F.grade_gsm("the answer is 18", "18")  # #### required
    assert not F.grade_gsm("#### ", "18")


def test_gsm_last_marker_wins():
    assert F.grade_gsm("#### 3\nrevised...\n#### 9", "9")


# --------------------------------------------------------------------------
# Code block extraction + execution
# --------------------------------------------------------------------------

def test_extract_code_block_python_first():
    text = "Here:\n```python\ndef f():\n    return 1\n```\n```python\ndef g():\n    return 2\n```"
    assert F.extract_code_block(text) == "def f():\n    return 1"


def test_extract_code_block_generic_and_raw():
    assert F.extract_code_block("```\nx = 1\n```") == "x = 1"
    assert F.extract_code_block("def f():\n    return 3\n") == "def f():\n    return 3"
    assert F.extract_code_block("") == ""


def test_scrubbed_env_removes_secrets(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-hf")
    monkeypatch.setenv("SOME_API_KEY", "secret-key")
    monkeypatch.setenv("PLAIN_SETTING", "keep-me")
    env = F.scrubbed_env()
    assert "HF_TOKEN" not in env
    assert "SOME_API_KEY" not in env
    assert env.get("PLAIN_SETTING") == "keep-me"


def test_run_code_items_timeout_and_failure():
    assert F.run_code_items("print('ok')\n", timeout=5)
    assert not F.run_code_items("raise SystemExit(3)\n", timeout=5)
    assert not F.run_code_items("import time\ntime.sleep(30)\n", timeout=1)


def test_humaneval_grader_pass_and_fail():
    meta = {
        "source_prompt": "def add(a, b):\n    \"\"\"Add numbers.\"\"\"\n",
        "entry_point": "add",
        "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
    }
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    assert F.grade_humaneval_output(good, meta)
    assert not F.grade_humaneval_output("```python\ndef add(a, b):\n    return a - b\n```", meta)
    assert not F.grade_humaneval_output("no code here just prose", meta)


def test_humaneval_body_only_completion():
    # Model returns only the indented body: prompt+completion must still run.
    meta = {
        "source_prompt": "def add(a, b):\n    \"\"\"Add numbers.\"\"\"\n",
        "entry_point": "add",
        "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
    }
    assert F.grade_humaneval_output("    return a + b\n", meta)


def test_lcb_grader_solution_class():
    meta = {
        "func_name": "countSeniors",
        "tests": [
            {"input": '["7868190130M7522", "5303914400F9211"]', "output": "2"},
            {"input": '["1313579440F2036"]', "output": "0"},
        ],
    }
    good = (
        "```python\nfrom typing import List\nclass Solution:\n"
        "    def countSeniors(self, details: List[str]) -> int:\n"
        "        return sum(1 for d in details if 60 <= int(d[11:13]) <= 99)\n```"
    )
    assert F.grade_lcb_output(good, meta)
    bad = "```python\nclass Solution:\n    def countSeniors(self, details):\n        return 0\n```"
    assert not F.grade_lcb_output(bad, meta)


def test_lcb_grader_top_level_function_multi_arg():
    meta = {
        "func_name": "add",
        "tests": [{"input": "2\n3", "output": "5"}],
    }
    assert F.grade_lcb_output("def add(a, b):\n    return a + b\n", meta)
    assert not F.grade_lcb_output("def add(a, b):\n    return a * b\n", meta)


def test_lcb_private_decode_without_unpickling():
    payload = json.dumps([{"input": "[1]", "output": "2", "testtype": "functional"}])
    blob = base64.b64encode(zlib.compress(pickle.dumps(payload))).decode()
    decoded = F._decode_lcb_private_safe(blob)
    assert decoded == [{"input": "[1]", "output": "2", "testtype": "functional"}]
    func_name, tests, reason = F.parse_lcb_tests(
        {
            "metadata": '{"func_name": "f"}',
            "public_test_cases": '[{"input": "[1]", "output": "2", "testtype": "functional"}]',
            "private_test_cases": blob,
        }
    )
    assert reason is None
    assert func_name == "f"
    assert len(tests) == 1  # duplicate private test de-duplicated


def test_parse_lcb_tests_rejects_unusable_rows():
    func_name, tests, reason = F.parse_lcb_tests(
        {"metadata": "{}", "public_test_cases": "[]", "starter_code": "x"}
    )
    assert func_name is None and tests == [] and reason
    func_name, tests, reason = F.parse_lcb_tests(
        {
            "metadata": '{"func_name": "f"}',
            "public_test_cases": '[{"input": "1", "output": "1", "testtype": "stdin"}]',
        }
    )
    assert reason and "functional" in reason


# --------------------------------------------------------------------------
# BFCL parsing + grading
# --------------------------------------------------------------------------

GT_SIMPLE = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]


def test_bfcl_parse_json_list_canonical():
    calls = F.parse_bfcl_calls(
        '[{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}]'
    )
    assert calls == [("calculate_triangle_area", {"base": 10, "height": 5})]


def test_bfcl_parse_single_key_and_tool_call_forms():
    assert F.parse_bfcl_calls('[{"calculate_triangle_area": {"base": 10, "height": 5}}]') == [
        ("calculate_triangle_area", {"base": 10, "height": 5})
    ]
    tool_form = (
        '<tool_call>{"name": "calculate_triangle_area", '
        '"arguments": {"base": 10, "height": 5}}</tool_call>'
    )
    assert F.parse_bfcl_calls(tool_form) == [
        ("calculate_triangle_area", {"base": 10, "height": 5})
    ]
    assert F.parse_bfcl_calls("[]") == []
    assert F.parse_bfcl_calls("not json at all") is None


def test_bfcl_grade_exact_and_allowed_values():
    assert F.grade_bfcl(
        '[{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}]',
        GT_SIMPLE,
    )
    assert F.grade_bfcl(
        '[{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5, "unit": "units"}}]',
        GT_SIMPLE,
    )  # unit omitted or "units" both allowed
    assert not F.grade_bfcl(
        '[{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 6}}]',
        GT_SIMPLE,
    )
    assert not F.grade_bfcl(
        '[{"name": "other_fn", "arguments": {"base": 10, "height": 5}}]', GT_SIMPLE
    )
    assert not F.grade_bfcl(
        '[{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5, "extra": 1}}]',
        GT_SIMPLE,
    )
    assert not F.grade_bfcl(
        '[{"name": "calculate_triangle_area", "arguments": {"base": 10}}]', GT_SIMPLE
    )  # required height missing


def test_bfcl_irrelevance_empty_list_is_correct():
    assert F.grade_bfcl("[]", [])
    assert F.grade_bfcl("<tool_call>[]</tool_call>", [])
    assert not F.grade_bfcl('[{"name": "math.sum", "arguments": {"numbers": [1, 2]}}]', [])
    assert not F.grade_bfcl("I cannot call any function here.", [])


def test_bfcl_tool_call_form_grades():
    out = '<tool_call>{"calculate_triangle_area": {"base": 10, "height": 5}}</tool_call>'
    assert F.grade_bfcl(out, GT_SIMPLE)


def test_bfcl_file_discovery_v4_layout(tmp_path):
    data_dir = tmp_path / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "BFCL_v4_simple_python.json").write_text("{}\n", encoding="utf-8")
    found = F.find_bfcl_file(tmp_path, "simple_python")
    assert found.name == "BFCL_v4_simple_python.json"


def test_bfcl_loader_from_synthetic_clone(tmp_path):
    base = tmp_path / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data"
    (base / "possible_answer").mkdir(parents=True)
    (base / "BFCL_v4_simple_python.json").write_text(
        json.dumps(
            {
                "id": "simple_python_0",
                "question": [[{"role": "user", "content": "area of triangle base 10 height 5"}]],
                "function": [{"name": "calculate_triangle_area", "parameters": {}}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (base / "possible_answer" / "BFCL_v4_simple_python.json").write_text(
        json.dumps({"id": "simple_python_0", "ground_truth": GT_SIMPLE}) + "\n",
        encoding="utf-8",
    )
    (base / "BFCL_v4_multiple.json").write_text("{}\n", encoding="utf-8")
    (base / "possible_answer" / "BFCL_v4_multiple.json").write_text("{}\n", encoding="utf-8")
    (base / "BFCL_v4_irrelevance.json").write_text(
        json.dumps(
            {
                "id": "irrelevance_0",
                "question": [[{"role": "user", "content": "hello there"}]],
                "function": [{"name": "math.sum", "parameters": {}}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    items = F.load_bfcl({"gorilla_repo": str(tmp_path), "seed": F.SEED, "revisions": {}})
    by_id = {item["id"]: item for item in items}
    assert by_id["simple_python_0"]["expected"] == GT_SIMPLE
    assert "calculate_triangle_area" in by_id["simple_python_0"]["prompt"]
    assert by_id["irrelevance_0"]["expected"] == []


# --------------------------------------------------------------------------
# Stratified slicing determinism
# --------------------------------------------------------------------------

def _synthetic_rows():
    rows = []
    for category, count in (("math", 60), ("physics", 30), ("history", 10)):
        for i in range(count):
            rows.append({"question_id": f"{category}-{i}", "category": category})
    return rows


def test_stratified_proportional_counts_and_determinism():
    rows = _synthetic_rows()
    first = F.stratified_proportional(rows, lambda r: r["category"], 20, seed=99)
    second = F.stratified_proportional(rows, lambda r: r["category"], 20, seed=99)
    assert [r["question_id"] for r in first] == [r["question_id"] for r in second]
    counts = Counter(r["category"] for r in first)
    assert counts == {"math": 12, "physics": 6, "history": 2}


def test_seeded_sample_determinism():
    rows = _synthetic_rows()
    a = F.seeded_sample(rows, 10, seed=7)
    b = F.seeded_sample(rows, 10, seed=7)
    assert [r["question_id"] for r in a] == [r["question_id"] for r in b]
    assert len({r["question_id"] for r in a}) == 10


def test_min_per_category_selection():
    rows = []
    for category, count in (("count", 50), ("format", 5), ("words", 20)):
        for i in range(count):
            rows.append({"id": f"{category}-{i}", "instruction_id_list": [f"{category}:x"]})
    chosen = F.select_with_min_per_category(
        rows, lambda r: r["instruction_id_list"][0].split(":")[0], 30, 8, seed=3
    )
    counts = Counter(r["instruction_id_list"][0].split(":")[0] for r in chosen)
    assert len(chosen) == 30
    assert counts["format"] == 5  # capped by availability
    assert counts["count"] >= 8 and counts["words"] >= 8
    again = F.select_with_min_per_category(
        rows, lambda r: r["instruction_id_list"][0].split(":")[0], 30, 8, seed=3
    )
    assert [r["id"] for r in chosen] == [r["id"] for r in again]


def test_mmlu_items_from_rows_proportional_sorted_ids():
    rows = []
    qid = 0
    for category, count in (("math", 50), ("history", 25), ("business", 25)):
        for _ in range(count):
            rows.append(
                {
                    "question_id": qid,
                    "question": f"Q{qid}?",
                    "options": ["a", "b", "c", "d"],
                    "answer": "B",
                    "answer_index": 1,
                    "category": category,
                }
            )
            qid += 1
    items = F.items_from_mmlu_rows(rows, total=20, seed=5)
    assert len(items) == 20
    assert [it["id"] for it in items] == sorted(it["id"] for it in items)
    assert Counter(it["meta"]["category"] for it in items) == {
        "math": 10,
        "history": 5,
        "business": 5,
    }
    assert all(it["expected"] == "B" for it in items)
    assert "A. a" in items[0]["prompt"] and "Answer: X" in items[0]["prompt"]


def test_gpqa_items_ids_are_hashes_only():
    rows = [
        {
            "Question": "What is 2+2?",
            "Correct Answer": "4",
            "Incorrect Answer 1": "3",
            "Incorrect Answer 2": "5",
            "Incorrect Answer 3": "22",
            "High-level domain": "Physics",
            "Subdomain": "Mechanics",
        }
    ]
    items = F.items_from_gpqa_rows(rows, seed=1)
    assert len(items) == 1
    assert len(items[0]["id"]) == 64 and all(c in "0123456789abcdef" for c in items[0]["id"])
    assert items[0]["expected"] in "ABCD"
    assert "What is 2+2?" not in items[0]["meta"].values()


def test_lcb_items_backfill_when_tests_unusable():
    def row(qid, func="f", good=True):
        return {
            "question_id": qid,
            "contest_date": "2025-01-01T00:00:00",
            "starter_code": "def f(x):\n    pass\n" if good else "def f(x):\n    pass\n",
            "difficulty": "easy",
            "platform": "leetcode",
            "question_content": f"Problem {qid}",
            "metadata": f'{{"func_name": "{func}"}}' if good else "{}",
            "public_test_cases": '[{"input": "1", "output": "1", "testtype": "functional"}]',
            "private_test_cases": "",
        }

    rows = [row("bad1", good=False), row("ok1"), row("ok2"), row("ok3")]
    # older row must be filtered out by date
    old = row("old")
    old["contest_date"] = "2023-01-01T00:00:00"
    rows.append(old)
    items, skips = F.items_from_lcb_rows(rows, total=2, seed=4)
    assert len(items) == 2
    assert all(it["id"] != "lcb_old" for it in items)
    assert skips and all(s["reason"] for s in skips)


# --------------------------------------------------------------------------
# Aggregation + loader isolation (GPQA skip simulation)
# --------------------------------------------------------------------------

def test_summarize_records_cis_and_samples():
    records = [
        {"id": "a", "category": "x", "correct": True, "parsed": True, "truncated": False, "output": "ok"},
        {"id": "b", "category": "x", "correct": False, "parsed": True, "truncated": False, "output": "wrong"},
        {"id": "c", "category": "y", "correct": False, "parsed": False, "truncated": True, "output": "partial"},
    ]
    stats = F.summarize_records(records)
    assert stats["n"] == 3 and stats["correct"] == 1 and stats["parsed"] == 2
    assert stats["truncated_or_unparseable"] == 1
    lo, hi = stats["wilson_ci"]
    assert 0.0 <= lo < stats["rate"] < hi <= 1.0
    assert stats["per_category"]["x"] == {"n": 2, "correct": 1, "rate": 0.5}
    assert [s["id"] for s in stats["samples"]] == ["b", "c"]
    assert "overall" not in stats and "blended" not in stats


def test_gpqa_loader_failure_recorded_and_suite_continues():
    def bad_gpqa(ctx):
        raise RuntimeError("401 Unauthorized: gated dataset, no token")

    def good_gsm(ctx):
        return [F._item("gsm8k_test_0", "gsm8k_canary_60", "q", "18", {}, 384)]

    loader_map = {
        "gpqa_diamond_full198": bad_gpqa,
        "gsm8k_canary_60": good_gsm,
    }
    loaded, skipped, _ = F.load_all_benchmarks(
        ["gpqa_diamond_full198", "gsm8k_canary_60"], F._new_ctx(), loader_map=loader_map
    )
    assert "gsm8k_canary_60" in loaded
    assert skipped["gpqa_diamond_full198"].startswith("skipped_gated:")
    assert "401" in skipped["gpqa_diamond_full198"]


def test_generic_loader_failure_recorded_not_silent():
    def boom(ctx):
        raise ValueError("schema changed")

    loaded, skipped, _ = F.load_all_benchmarks(
        ["gsm8k_canary_60"], F._new_ctx(), loader_map={"gsm8k_canary_60": boom}
    )
    assert loaded == {}
    assert skipped["gsm8k_canary_60"].startswith("load_failed:")
    assert "schema changed" in skipped["gsm8k_canary_60"]


def test_ifbench_grader_import_failure_is_recorded(tmp_path):
    grader, errors, mode = F.load_ifbench_grader(tmp_path)
    assert grader is None
    assert mode is None
    assert errors and any("evaluation_lib" in e for e in errors)


def test_grade_item_dispatch():
    ctx = {}
    mcq = F._item("x", "mmlu_pro_180", "q", "C", {"category": "math"}, 192)
    assert F.grade_item(mcq, "Answer: C", ctx) == (True, True)
    assert F.grade_item(mcq, "Answer: A", ctx) == (False, True)
    gsm = F._item("y", "gsm8k_canary_60", "q", "1,266", {}, 384)
    assert F.grade_item(gsm, "#### 1266", ctx) == (True, True)
    comp = F._item("z", "aime2026_30", "q", "277", {}, 1024)
    assert F.grade_item(comp, r"\boxed{277}", ctx) == (True, True)
    bfcl = F._item("b", "bfcl_lite_100", "q", [], {"category": "irrelevance"}, 256)
    assert F.grade_item(bfcl, "[]", ctx) == (True, True)
    assert F.grade_item(bfcl, '[{"name": "f", "arguments": {}}]', ctx) == (False, True)


def test_caps_and_counts_documented():
    assert F.CAPS["mmlu_pro_180"] == 192
    assert F.CAPS["gsm8k_canary_60"] == 384
    assert F.CAPS["aime2026_30"] == 1024
    assert F.CAPS["lcb_latest60"] == 768
    assert F.CAPS["ifbench_100"] == 640
    # Explicit task breakdown (name bfcl_lite_100 kept; see module docstring).
    assert F.BFCL_COUNTS == {"simple_python": 40, "multiple": 30, "irrelevance": 30}


class _FakeTensor:
    def __init__(self, total):
        self._total = total

    def detach(self):
        return self

    def abs(self):
        return self

    def float(self):
        return self

    def sum(self):
        return self._total


class _FakeModel:
    def __init__(self, params):
        self._params = params

    def named_parameters(self):
        return iter(self._params)


def test_assert_adapter_loaded_rejects_zero_lora_b():
    # Regression (frontier-control 2026-12-10): PEFT missing-key load left
    # B at zero-init, silently evaluating the untuned base model.
    model = _FakeModel([
        ("base_model.model.x.lora_B.weight", _FakeTensor(0.0)),
        ("base_model.model.x.lora_A.weight", _FakeTensor(3.0)),
    ])
    with pytest.raises(RuntimeError, match="identity adapter"):
        F._assert_adapter_loaded(model)


def test_assert_adapter_loaded_accepts_nonzero_lora_b():
    model = _FakeModel([("base_model.model.x.lora_B.weight", _FakeTensor(1.5))])
    F._assert_adapter_loaded(model)  # must not raise
    assert F._lora_b_abs_sums(model) == [1.5]


def test_assert_adapter_loaded_rejects_missing_lora_b():
    model = _FakeModel([("base_model.model.x.weight", _FakeTensor(1.0))])
    with pytest.raises(RuntimeError, match="no lora_B"):
        F._assert_adapter_loaded(model)


def test_render_prompt_default_is_pinned_closed_think():
    rendered = F.render_prompt("Hello?")
    assert rendered.endswith(F.ASSISTANT + F.THINK_OPEN)
    assert "</think>" in rendered


def test_render_prompt_thinking_opens_think():
    rendered = F.render_prompt("Hello?", thinking=True)
    assert rendered.endswith(F.ASSISTANT + "<think>\n")
    assert "</think>" not in rendered


def test_run_benchmark_thinking_raises_cap_and_renders_open_think(monkeypatch):
    captured = {}

    def fake_generate(model, tok, prompts, cap, batch_size, max_seq_len=2048):
        captured["cap"] = cap
        captured["prompts"] = prompts
        return [("Answer: 1", False) for _ in prompts]

    monkeypatch.setattr(F, "generate_texts", fake_generate)
    item = F._item("gsm8k_test_0", "gsm8k_canary_60", "What is 1+0?", "1", {}, 384)
    F.run_benchmark(object(), object(), "gsm8k_canary_60", [item], {}, thinking=True)
    assert captured["cap"] >= 1536
    assert captured["prompts"][0].endswith("<think>\n")
