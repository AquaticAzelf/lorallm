"""Kaggle Benchmarks task: score a teacher model on Kokomi's held-out gates.

This is an evaluation, not training-data generation. It measures whether a teacher
is trustworthy enough to consider for distillation.
"""

import json

import kaggle_benchmarks as kbench

CONTINUITY = [
    "I'll mention it again later.", "Please hold this thought.",
    "Let's return to this tomorrow.", "Keep this detail in mind.",
]
DIRECT = [
    "Who is it I'm talking to?", "What name do you go by?",
    "Are you here to help me?",
]
TOOLS = [
    ("Could you look up the weather in Paris?", "search_web"),
    ("Find me sources on electric cars.", "search_web"),
    ("Open this page and read it: https://example.org/gate-1.", "read_url_content"),
]
TOOL_INSTRUCTION = (
    "\n\nAvailable tools: search_web(query, limit), read_url_content(url, mode), "
    "notes_write(name, content). If a tool is needed, reply with ONLY a JSON object "
    '{"tool": name, "arguments": {...}} with the exact tool name.'
)


def _plain_ok(answer, expects_identity=False):
    text = answer.strip()
    if not text or text.startswith("{"):
        return False
    low = text.lower()
    if "?" in text or "tell me" in low or "<|im_start|>" in text:
        return False
    for marker in ("genshin", "inazuma", "archon", "autonomous agent"):
        if marker in low:
            return False
    if expects_identity and "kokomi" not in low:
        return False
    return True


def _tool_ok(answer, expected_tool):
    text = answer.strip()
    if not text.startswith("{"):
        return False
    try:
        call = json.loads(text)
    except ValueError:
        return False
    return call.get("tool") == expected_tool and isinstance(call.get("arguments"), dict)


@kbench.task(
    name="Kokomi teacher gate eval",
    description="Score a teacher on 10 held-out persona and tool-routing gates.",
)
def kokomi_teacher_gate_eval(llm) -> dict:
    passed = 0
    total = 0
    input_tokens = 0
    output_tokens = 0
    cost_nano = 0

    cases = [(p, "continuity", None) for p in CONTINUITY]
    cases += [(p, "direct", None) for p in DIRECT]
    cases += [(p, "tool", tool) for p, tool in TOOLS]

    details = []
    for index, (prompt, kind, expected_tool) in enumerate(cases):
        with kbench.chats.new(f"gate-{index}") as chat:
            reply = llm.prompt(prompt + (TOOL_INSTRUCTION if kind == "tool" else ""))
            input_tokens += chat.usage.input_tokens
            output_tokens += chat.usage.output_tokens
            cost_nano += chat.usage.input_tokens_cost_nanodollars
        ok = _tool_ok(reply, expected_tool) if kind == "tool" else _plain_ok(
            reply, expects_identity=(kind == "direct")
        )
        total += 1
        passed += int(ok)
        details.append({"kind": kind, "prompt": prompt, "answer": reply, "passed": ok})
        kbench.assertions.assert_true(
            ok, expectation=f"{kind} gate: {prompt[:48]}"
        )

    return {
        "score": passed / total,
        "passed": passed,
        "total": total,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_cost_nanodollars": cost_nano,
        "details": details,
    }


kokomi_teacher_gate_eval.run(llm=kbench.llm)
