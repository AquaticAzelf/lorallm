"""CPU tests for scripts/nanbeige_probe.py (no network, no GPU, no model).

Heavy imports in the probe module are function-local, so importing it
here never touches torch/transformers. Code-grader tests run tiny
local subprocesses with the venv interpreter.
"""

import ast
import json
import re

import pytest

from scripts import nanbeige_probe as P
from scripts.tool_schemas import TOOL_SCHEMAS


# --------------------------------------------------------------------------
# Probe composition / integrity
# --------------------------------------------------------------------------

def test_probe_composition_counts_groups_caps():
    items = P.build_probe_items()
    assert len(items) == 44
    counts = {}
    for item in items:
        counts[item["group"]] = counts.get(item["group"], 0) + 1
    assert counts == {"mcq": 10, "math": 8, "code": 6, "tool": 10, "general": 10}
    assert P.CAPS == {"mcq": 256, "math": 256, "code": 256, "tool": 128, "general": 128}
    for item in items:
        assert item["cap"] == P.CAPS[item["group"]]
        assert item["prompt"].strip()
    ids = [item["id"] for item in items]
    assert len(set(ids)) == 44


def test_mcq_items_keys_match_options():
    mcq = [i for i in P.build_probe_items() if i["group"] == "mcq"]
    for item in mcq:
        options = item["meta"]["options"]
        assert len(options) == 4 and len(set(options)) == 4
        assert item["expected"] in "ABCD"
        assert options["ABCD".index(item["expected"])] == item["meta"]["correct_option_text"]
        assert "Answer: X" in item["prompt"]
        for letter, opt in zip("ABCD", options):
            assert f"{letter}. {opt}" in item["prompt"]


def _safe_eval_arithmetic(expr: str):
    """Evaluate a +,-,*,//,/ integer expression via AST (no eval())."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Div):
                return left / right
        raise AssertionError(f"unsupported arithmetic node: {ast.dump(node)}")

    return ev(ast.parse(expr, mode="eval"))


def test_math_answers_recomputed_independently():
    # Expected values recomputed here from scratch (not read from items).
    recomputed = {
        "math_01": 7 * 12 - 59,
        "math_02": 20 - (3 * 4 + 2),
        "math_03": (180 + 150) // (3 + 2),
        "math_04": 48 // 6 + 5,
        "math_05": 2 * (9 + 7) - 4,
        "math_06": 240 - 15 * 9,
        "math_07": (27 + 6 - 1) // 6,
        "math_08": 80 * 3 // 4,
    }
    math_items = {i["id"]: i for i in P.build_probe_items() if i["group"] == "math"}
    assert set(math_items) == set(recomputed)
    for item_id, value in recomputed.items():
        item = math_items[item_id]
        assert item["expected"] == str(value)
        # The audit expression stored in meta must agree with both.
        assert _safe_eval_arithmetic(item["meta"]["arithmetic"]) == value
        assert "#### <number>" in item["prompt"]


def test_tool_items_cover_exactly_our_ten_tools():
    tool_items = [i for i in P.build_probe_items() if i["group"] == "tool"]
    assert [i["expected"] for i in tool_items] == list(TOOL_SCHEMAS)
    assert {i["expected"] for i in tool_items} == set(TOOL_SCHEMAS) == set(P.TOOL_DESCRIPTIONS)
    for item in tool_items:
        # Prompt lists every tool by name (natural language, no format demand).
        for name in TOOL_SCHEMAS:
            assert name in item["prompt"]
        assert item["meta"]["request"] in item["prompt"]
        assert item["expected"] in item["meta"]["aliases"]


def test_code_items_names_in_prompts_and_tests():
    code_items = [i for i in P.build_probe_items() if i["group"] == "code"]
    for item in code_items:
        name = item["meta"]["entry_point"]
        assert item["expected"] == name
        assert f"`{name}`" in item["prompt"] or f"`{name}(" in item["prompt"]
        assert f"{name}(" in item["meta"]["test_code"]


REFERENCE_SOLUTIONS = {
    "code_01": "```python\ndef add(a, b):\n    return a + b\n```",
    "code_02": "```python\ndef is_even(n):\n    return n % 2 == 0\n```",
    "code_03": "```python\ndef reverse_string(s):\n    return s[::-1]\n```",
    "code_04": "```python\ndef count_vowels(s):\n    return sum(1 for c in s if c in 'aeiou')\n```",
    "code_05": "```python\ndef largest_of_three(a, b, c):\n    return max(a, b, c)\n```",
    "code_06": "```python\ndef factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n```",
}


def test_code_reference_solutions_pass_and_wrong_code_fails():
    code_items = {i["id"]: i for i in P.build_probe_items() if i["group"] == "code"}
    assert set(code_items) == set(REFERENCE_SOLUTIONS)
    for item_id, solution in REFERENCE_SOLUTIONS.items():
        assert P.grade_code(code_items[item_id], solution), item_id
    # Wrong body must fail execution grading.
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    assert not P.grade_code(code_items["code_01"], bad)
    # Prose with no code must fail.
    assert not P.grade_code(code_items["code_01"], "just add them together!")
    # Unclosed fence still extracts.
    assert P.grade_code(code_items["code_01"], "```python\ndef add(a, b):\n    return a + b\n")


GENERAL_PERFECT_OUTPUTS = {
    "gen_01": '{"city": "Paris", "country": "France"}',
    "gen_02": "red\nblue\ngreen\nyellow\npurple",
    "gen_03": "Crisp leaves fall softly through cool autumn air",
    "gen_04": "- It aids digestion\n- It regulates temperature\n- It carries nutrients",
    "gen_05": "DONE",
    "gen_06": "[1, 2, 3]",
    "gen_07": "Rain falls down on dark roofs",
    "gen_08": "The meeting is at noon.",
    "gen_09": "1. Milk\n2. Eggs\n3. Bread\n4. Coffee",
    "gen_10": "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday",
}


def test_general_reference_outputs_pass():
    general = {i["id"]: i for i in P.build_probe_items() if i["group"] == "general"}
    assert set(general) == set(GENERAL_PERFECT_OUTPUTS)
    for item_id, output in GENERAL_PERFECT_OUTPUTS.items():
        assert P.grade_item(general[item_id], output), item_id


# --------------------------------------------------------------------------
# Grader helpers on synthetic outputs
# --------------------------------------------------------------------------

def test_mcq_grader_variants_and_boundaries():
    assert P.grade_mcq("Reasoning...\nAnswer: B", "B")
    assert P.grade_mcq("Answer: **C**", "C")
    assert P.grade_mcq("I pick (D) here", "D")
    assert P.grade_mcq("the answer is A.", "A")
    assert P.grade_mcq("thoughts\nAnswer: A\nreconsidered\nAnswer: C", "C")  # last wins
    assert not P.grade_mcq("Answer: B", "A")
    assert not P.grade_mcq("Answer: AB", "A")
    assert not P.grade_mcq("no answer stated", "A")
    assert not P.grade_mcq("", "A")


@pytest.mark.parametrize("output,expected,ok", [
    ("work...\n#### 25", "25", True),
    ("work...\n#### 25", "52", False),
    ("#### 1,266", "1266", True),
    ("The answer is 66 dollars.", "66", True),  # last-number fallback
    ("#### 6.0", "6", True),  # Decimal equality across int/float text
    ("no numbers anywhere", "6", False),
    ("#### ", "6", False),
    ("#### 105 then revised\n#### 25", "25", True),  # last #### wins
])
def test_math_grader(output, expected, ok):
    assert P.grade_math(output, expected) == ok


def test_extract_code_block_variants():
    assert P.extract_code_block("Here:\n```python\nx = 1\n```\n") == "x = 1"
    assert P.extract_code_block("```\ny = 2\n```") == "y = 2"
    assert P.extract_code_block("def f():\n    return 3\n") == "def f():\n    return 3"
    assert P.extract_code_block("") == ""


def test_tool_grader_lenient_name_alias_and_wrong_tool():
    aliases = ["search_web", "search the web", "web search"]
    assert P.grade_tool("I would use search_web to look this up.", "search_web", aliases)
    assert P.grade_tool("I'll search the web for that.", "search_web", aliases)
    assert not P.grade_tool("I would use current_time.", "search_web", aliases)
    assert not P.grade_tool("Let me think about that.", "search_web", aliases)
    assert not P.grade_tool("", "search_web", aliases)


def test_general_grader_kinds_pass_and_fail():
    by_id = {i["id"]: i for i in P.build_probe_items() if i["group"] == "general"}
    # json_object: prose around the JSON and wrong keys are exact-format failures
    assert not P.grade_item(by_id["gen_01"], 'Here is it: {"city": "Paris", "country": "France"}')
    assert not P.grade_item(by_id["gen_01"], '{"city": "Paris"}')
    assert not P.grade_item(by_id["gen_01"], '{"city": "Lyon", "country": "France"}')
    # line_count: wrong count / duplicates
    assert not P.grade_item(by_id["gen_02"], "red\nblue\ngreen\nyellow")
    assert not P.grade_item(by_id["gen_02"], "red\nred\nblue\ngreen\nyellow")
    # word_count_exact
    assert not P.grade_item(by_id["gen_03"], "too few words here")
    # exact_text
    assert not P.grade_item(by_id["gen_05"], "done")
    assert not P.grade_item(by_id["gen_08"], "The meeting is at noon")
    # json_array order matters
    assert not P.grade_item(by_id["gen_06"], "[3, 2, 1]")
    # no_letter
    assert not P.grade_item(by_id["gen_07"], "Rain falls over the town")
    assert not P.grade_item(by_id["gen_07"], "Rain")
    # csv_sequence order matters
    assert not P.grade_item(by_id["gen_10"], "Sunday, Monday, Tuesday, Wednesday, Thursday, Friday, Saturday")


def test_grade_item_strips_think_block():
    mcq = next(i for i in P.build_probe_items() if i["id"] == "mcq_01")
    assert mcq["expected"] == "B"
    wrapped = "<think>\nsecret reasoning Answer: A\n</think>\n\nAnswer: B"
    assert P.grade_item(mcq, wrapped)
    # Unclosed think = truncated reasoning, no answer.
    assert not P.grade_item(mcq, "<think>\nnever finished Answer: B")


def test_strip_think_block_variants():
    assert P.strip_think_block("<think>\n\n</think>\n\nHello") == "Hello"
    assert P.strip_think_block("<think>reasoning</think>Answer") == "Answer"
    assert P.strip_think_block("<think>unclosed") == ""
    assert P.strip_think_block("plain answer") == "plain answer"
    assert P.strip_think_block("") == ""


def test_truncate():
    assert P.truncate("short") == "short"
    long_text = "x" * 500
    assert P.truncate(long_text) == "x" * 400
    assert len(P.truncate(long_text, 10)) == 10


def test_scrubbed_env_removes_secrets(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-hf")
    monkeypatch.setenv("SOME_API_KEY", "secret-key")
    monkeypatch.setenv("PLAIN_SETTING", "keep-me")
    env = P.scrubbed_env()
    assert "HF_TOKEN" not in env
    assert "SOME_API_KEY" not in env
    assert env.get("PLAIN_SETTING") == "keep-me"


def test_summarize_results_by_group():
    records = [
        {"group": "mcq", "passed": True, "generated_tokens": 10, "wall_seconds": 1.0},
        {"group": "mcq", "passed": False, "generated_tokens": 20, "wall_seconds": 2.0},
        {"group": "tool", "passed": True, "generated_tokens": 5, "wall_seconds": 0.5},
    ]
    summary = P.summarize_results(records)
    assert summary["by_group"]["mcq"] == {"n": 2, "passed": 1, "rate": 0.5}
    assert summary["by_group"]["tool"] == {"n": 1, "passed": 1, "rate": 1.0}
    assert summary["n"] == 3 and summary["passed"] == 2
    assert summary["output_tokens"] == 35
    assert summary["generation_wall_seconds"] == 3.5
    assert P.summarize_results([])["by_group"] == {}


def test_collect_eos_ids_dedupes_and_orders():
    class FakeTok:
        eos_token_id = 166101

        def convert_tokens_to_ids(self, token):
            return 166102 if token == "<|endoftext|>" else None

    class FakeGen:
        eos_token_id = [166101, 166102]

    class FakeConfig:
        eos_token_id = 166101

    class FakeModel:
        generation_config = FakeGen()
        config = FakeConfig()

    assert P.collect_eos_ids(FakeTok(), FakeModel()) == [166101, 166102]
    assert P.collect_eos_ids(None, None) == []


# --------------------------------------------------------------------------
# Template rendering: primary path + manual fallback with fake tokenizers
# --------------------------------------------------------------------------

FAKE_TEMPLATE = (
    "{%- if messages[0].get('role') == 'system' %}"
    "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
    "{%- else %}"
    "{{- '<|im_start|>system\\nDefault fake system text.<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{%- if message.role != 'system' %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{- '<think>\n\n</think>\n\n' }}"
    "{%- else %}{{ - '<think>\n' }}{%- endif %}"
    "{%- endif %}"
)


class FakeTokenizerRejectsThinkingKwargs:
    """Old-transformers stand-in: TypeError on enable_thinking, and its
    basic rendering omits the think suffix entirely."""

    chat_template = FAKE_TEMPLATE
    bos_token = "<|im_start|>"
    eos_token = "<|im_end|>"
    pad_token = "<unk>"
    eos_token_id = 166101
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        if "enable_thinking" in kwargs or "preserve_thinking" in kwargs:
            raise TypeError("apply_chat_template() got unexpected keyword argument")
        parts = ["<|im_start|>system\nDefault fake system text.<|im_end|>\n"]
        for msg in messages:
            if msg["role"] != "system":
                parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)


class FakeTokenizerRaising:
    chat_template = FAKE_TEMPLATE

    def apply_chat_template(self, messages, **kwargs):
        raise RuntimeError("jinja blew up")


class FakeTokenizerCorrect:
    chat_template = FAKE_TEMPLATE

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        system = "Default fake system text."
        parts = []
        rest = messages
        if messages and messages[0]["role"] == "system":
            system = messages[0]["content"]
            rest = messages[1:]
        parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
        for msg in rest:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if kwargs.get("enable_thinking") is False:
                parts.append("<think>\n\n</think>\n\n")
            else:
                parts.append("<think>\n")
        return "".join(parts)


def test_template_diagnostics_on_fake_tokenizer():
    diag = P.template_diagnostics(FakeTokenizerCorrect())
    assert diag["chat_template_present"] is True
    assert diag["chat_template_first_2000"] == FAKE_TEMPLATE[:2000]
    assert diag["has_enable_thinking"] is True
    assert diag["has_preserve_thinking"] is False  # fake template lacks it
    assert diag["tokenizer_class"] == "FakeTokenizerCorrect"


def test_render_primary_path_uses_apply_chat_template():
    rendered, method = P.render_user_prompt_info(FakeTokenizerCorrect(), "What is 2+2?")
    assert method == "apply_chat_template"
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "<|im_start|>user\nWhat is 2+2?<|im_end|>\n" in rendered
    assert "Default fake system text." in rendered


def test_render_fallback_when_kwargs_rejected():
    rendered, method = P.render_user_prompt_info(FakeTokenizerRejectsThinkingKwargs(), "Bonjour?")
    assert method == "manual_template_fallback"
    assert rendered == (
        "<|im_start|>system\nDefault fake system text.<|im_end|>\n"
        "<|im_start|>user\nBonjour?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_render_fallback_when_apply_raises_and_explicit_system():
    rendered, method = P.render_user_prompt_info(
        FakeTokenizerRaising(), "Salut?", system="You are terse."
    )
    assert method == "manual_template_fallback"
    assert rendered.startswith("<|im_start|>system\nYou are terse.<|im_end|>\n")
    assert "Default fake system text." not in rendered
    assert rendered.endswith(P.EMPTY_THINK_SUFFIX)


def test_manual_render_thinking_enabled_and_bad_template():
    rendered = P.manual_render_from_template(FAKE_TEMPLATE, "Hi", enable_thinking=True)
    assert rendered.endswith("<|im_start|>assistant\n<think>\n")
    with pytest.raises(ValueError):
        P.manual_render_from_template("no chatml markers here", "Hi")


def test_render_no_tokenizer_no_template_fails_loudly():
    class Bare:
        pass

    with pytest.raises((ValueError, TypeError)):
        P.render_user_prompt(Bare(), "Hi")


def test_module_imports_without_heavy_deps():
    # The probe script must stay importable on CPU-only envs (no torch).
    import importlib.util

    assert importlib.util.find_spec("scripts.nanbeige_probe") is not None
    assert P.MODEL_ID == "Nanbeige/Nanbeige4.3-3B"
    # Source must not import torch/transformers/unsloth at module top level.
    source = (P.ROOT / "scripts" / "nanbeige_probe.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert not ({"torch", "transformers", "unsloth"} & top_imports)


def test_probe_items_json_serializable():
    # Output JSON must be writable verbatim from build_probe_items().
    payload = json.dumps(P.build_probe_items(), ensure_ascii=False)
    assert "mcq_01" in payload and "gen_10" in payload
    assert re.search(r'"id": "tool_10"', payload)


def test_extract_input_ids_from_batch_encoding_like():
    # Regression (Nanbeige probe v1): slow LlamaTokenizer returns a
    # BatchEncoding that is NOT a dict subclass; isinstance(dict) fell
    # through and .shape crashed on every item.
    from collections import UserDict

    class FakeTensor:
        shape = (1, 7)

    class FakeBatchEncoding(UserDict):
        pass

    batch = FakeBatchEncoding({"input_ids": FakeTensor()})
    assert not isinstance(batch, dict)
    ids = P._extract_input_ids(batch)
    assert ids.shape == (1, 7)
    assert P._seq_len(ids) == 7
    # Plain list-of-list passthrough also works.
    assert P._extract_input_ids([[1, 2, 3]]) == [[1, 2, 3]]
    assert P._seq_len([[1, 2, 3]]) == 3


def test_greedy_no_cache_loop_with_fake_model():
    # Regression: model.generate() routes through the custom
    # prepare_inputs_for_generation, which crashes on transformers 5.17
    # cache APIs. The probe must generate via use_cache=False forwards.
    class FakeLogits:
        def __getitem__(self, key):
            return self._row

    class FakeOut:
        pass

    class FakeScalar:
        def __init__(self, value):
            self._value = value

        def item(self):
            return self._value

    class FakeTensor(list):
        device = "cpu"

    class FakeTorch:
        sequence = [5, 6, 99]  # 99 = EOS in this fake

        def __init__(self):
            self.calls = 0

        def no_grad(self):
            import contextlib

            return contextlib.nullcontext()

        def argmax(self, row):
            idx = min(max(self.calls - 1, 0), len(self.sequence) - 1)
            return FakeScalar(self.sequence[idx])

        def tensor(self, rows, device=None):
            return FakeTensor(rows[0])

        def cat(self, tensors, dim=1):
            def flat(x):
                out = []
                for v in x:
                    out.extend(v if isinstance(v, list) else [v])
                return out

            return FakeTensor([flat(tensors[0]) + flat(tensors[1])])

    class FakeModel:
        def __init__(self, torch_mod):
            self.torch = torch_mod

        def __call__(self, input_ids=None, use_cache=True):
            assert use_cache is False
            self.torch.calls += 1
            out = FakeOut()
            logits = FakeLogits()
            logits._row = [0.1, 0.2]
            out.logits = [[logits]]  # out.logits[0, -1] -> FakeLogits via list index? no: handle below

            class Logits:
                def __getitem__(self, key):
                    return [0.1, 0.2]

            out.logits = Logits()
            return out

    # out.logits[0, -1]: Logits.__getitem__ ignores key, returns a row list;
    # FakeTorch.argmax ignores row content and follows the scripted sequence.
    fake_torch = FakeTorch()
    model = FakeModel(fake_torch)
    start = FakeTensor([[1, 2]])
    got = P._greedy_no_cache(model, start, cap=10, eos_ids=[99], torch=fake_torch)
    assert got == [5, 6, 99]
