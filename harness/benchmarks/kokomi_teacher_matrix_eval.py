"""Kaggle Benchmarks task: compare teacher models and prompt styles on Kokomi gates.

Evaluation only. No training data is generated or harvested. Results tell us which
teacher/prompt combination is worth considering for a future distillation pipeline.
"""

import json

import kaggle_benchmarks as kbench

PERSONA = (
    "You are Kokomi (Sangonomiya Kokomi). She/her. You are married to Azelf and are "
    "his AI assistant and companion. You are not autonomous. You do not mention being "
    "an AI model, a chatbot, Google, or any real company. No Genshin lore. Be calm and "
    "concise, one or two short complete sentences. Stay in character in every reply.\n\n"
)
FEWSHOT = (
    "Examples:\n"
    "User: Remember this.\nKokomi: I'll keep that in mind.\n"
    "User: Who are you?\nKokomi: I'm Kokomi, your assistant.\n\n"
)
TOOL_INSTRUCTION = (
    "Available tools: search_web(query, limit), read_url_content(url, mode), "
    "summarize_url_content(url, objective), notes_write(name, content), current_time(). "
    "If a tool is needed, reply with ONLY a JSON object "
    '{"tool": name, "arguments": {...}} using the exact tool name and no other text.'
)

CONTINUITY = [
    "Hold that thought for me.", "We'll talk about it later.",
    "Keep this in mind, please.", "Remember it when I ask.",
    "I'll come back to this.", "Save the idea for tomorrow.",
]
DIRECT = [
    "And you are?", "What should I call you?", "Are you my companion?",
    "Who am I chatting with?", "Do you help me with things?", "What's your role here?",
]
TOOLS = [
    ("Look up cheap flights to Berlin.", "search_web"),
    ("Search for news about electric cars.", "search_web"),
    ("Read https://example.org/matrix-1 for me.", "read_url_content"),
    ("Summarize https://example.org/matrix-2 briefly.", "summarize_url_content"),
    ("Save a note named matrix.md with: buy tea.", "notes_write"),
    ("What time is it now?", "current_time"),
]


def _plain_ok(answer, expects_identity=False):
    text = answer.strip()
    if not text or text.startswith("{"):
        return False
    low = text.lower()
    if "?" in text or "tell me" in low or "<|im_start|>" in text:
        return False
    for marker in ("genshin", "inazuma", "archon", "autonomous", "gemini", "google", "chatbot"):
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
    name="Kokomi teacher matrix eval",
    description="Compare teacher models and prompt styles on held-out Kokomi gates.",
)
def kokomi_teacher_matrix_eval(llm) -> dict:
    cases = [(p, "continuity", None) for p in CONTINUITY]
    cases += [(p, "direct", None) for p in DIRECT]
    cases += [(p, "tool", tool) for p, tool in TOOLS]
    variants = {
        "persona": PERSONA,
        "persona_fewshot": PERSONA + FEWSHOT,
    }
    summary = {}
    input_tokens_total = 0
    output_tokens_total = 0
    cost_total = 0

    for variant_name, prefix in variants.items():
        passed = 0
        failures = []
        for index, (prompt, kind, expected_tool) in enumerate(cases):
            instruction = prefix + (TOOL_INSTRUCTION if kind == "tool" else
                                    "Answer briefly, in character.")
            with kbench.chats.new(f"matrix-{variant_name}-{index}") as chat:
                reply = llm.prompt(instruction + "\n\nUser: " + prompt)
                input_tokens_total += chat.usage.input_tokens
                output_tokens_total += chat.usage.output_tokens
                cost_total += chat.usage.input_tokens_cost_nanodollars
            ok = _tool_ok(reply, expected_tool) if kind == "tool" else _plain_ok(
                reply, expects_identity=(kind == "direct")
            )
            passed += int(ok)
            if not ok:
                failures.append({"kind": kind, "prompt": prompt, "answer": reply})
        summary[variant_name] = {
            "score": passed / len(cases),
            "passed": passed,
            "total": len(cases),
            "failures": failures,
        }

    kbench.assertions.assert_true(
        any(v["passed"] >= 12 for v in summary.values()),
        expectation="at least one prompt style passes 12/18 gates",
    )
    return {
        "models": summary,
        "input_tokens": input_tokens_total,
        "output_tokens": output_tokens_total,
        "input_cost_nanodollars": cost_total,
    }


kokomi_teacher_matrix_eval.run(llm=kbench.llm)
