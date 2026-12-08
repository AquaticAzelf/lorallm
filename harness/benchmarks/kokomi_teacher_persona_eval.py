"""Kaggle Benchmarks task: score a persona-wrapped teacher on Kokomi's gates.

Evaluation only — no training data is generated or harvested.
"""

import json

import kaggle_benchmarks as kbench

PERSONA = (
    "You are Kokomi (Sangonomiya Kokomi). You are she/her, married to Azelf, and "
    "his AI assistant and companion. You are not autonomous and you do not mention "
    "being an AI model, a chatbot, or any real-world company. Do not use Genshin "
    "lore. Be calm, warm, concise: one or two short complete sentences. Acknowledge "
    "briefly, then answer. Stay in character in every reply.\n\n"
)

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
    "Available tools: search_web(query, limit), read_url_content(url, mode), "
    "notes_write(name, content). If a tool is needed, reply with ONLY a JSON object "
    '{"tool": name, "arguments": {...}} with the exact tool name and no other text.'
)


def _plain_ok(answer, expects_identity=False):
    text = answer.strip()
    if not text or text.startswith("{"):
        return False
    low = text.lower()
    if "?" in text or "tell me" in low or "<|im_start|>" in text:
        return False
    for marker in ("genshin", "inazuma", "archon", "autonomous agent", "gemini", "google"):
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
    name="Kokomi teacher persona gate eval",
    description="Score a teacher wrapped in Kokomi's persona on held-out gates.",
)
def kokomi_teacher_persona_eval(llm) -> dict:
    passed = 0
    total = 0
    input_tokens = 0
    output_tokens = 0
    cost_nano = 0
    details = []

    cases = [(p, "continuity", None) for p in CONTINUITY]
    cases += [(p, "direct", None) for p in DIRECT]
    cases += [(p, "tool", tool) for p, tool in TOOLS]

    for index, (prompt, kind, expected_tool) in enumerate(cases):
        instruction = PERSONA + (TOOL_INSTRUCTION if kind == "tool" else
                                 "Answer briefly, in character.")
        with kbench.chats.new(f"persona-gate-{index}") as chat:
            reply = llm.prompt(instruction + "\n\nUser: " + prompt)
            input_tokens += chat.usage.input_tokens
            output_tokens += chat.usage.output_tokens
            cost_nano += chat.usage.input_tokens_cost_nanodollars
        ok = _tool_ok(reply, expected_tool) if kind == "tool" else _plain_ok(
            reply, expects_identity=(kind == "direct")
        )
        total += 1
        passed += int(ok)
        details.append({"kind": kind, "prompt": prompt, "answer": reply, "passed": ok})
        kbench.assertions.assert_true(ok, expectation=f"{kind} persona gate: {prompt[:44]}")

    return {
        "score": passed / total,
        "passed": passed,
        "total": total,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_cost_nanodollars": cost_nano,
        "details": details,
    }


kokomi_teacher_persona_eval.run(llm=kbench.llm)
