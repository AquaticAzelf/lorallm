#!/usr/bin/env python3
"""Nanbeige4.3-3B evaluation probe (N1): load-path + stock non-thinking floor.

Answers two questions cheaply on a Kaggle T4:

1. Does transformers/Unsloth load ``Nanbeige/Nanbeige4.3-3B`` (custom
   ``NanbeigeForCausalLM``, ``auto_map`` + ``trust_remote_code``, ``num_loops=2``,
   untied 166k vocab) and generate sanely?
2. How does STOCK Nanbeige perform non-thinking on a small mixed probe
   (44 hardcoded items: 10 MCQ, 8 math, 6 code, 10 tool-choice, 10
   general/format) vs the Qwen3.5-4B stock floor (custom gates eval
   0.375 / general 0.210 already measured)?

Load-path facts verified against the HF repo on 2026-12-10
(https://huggingface.co/api/models/Nanbeige/Nanbeige4.3-3B):

* Custom code files: ``configuration_nanbeige.py``, ``modeling_nanbeige.py``
  (``auto_map``: AutoConfig/AutoModel/AutoModelForCausalLM). The modeling
  file imports private/flaky transformers surface (``cache_utils``,
  ``modeling_flash_attention_utils._flash_attention_forward``,
  ``ALL_LAYERNORM_LAYERS``, ``ALL_ATTENTION_FUNCTIONS``,
  ``DynamicCache.from_legacy_cache``, ``AttentionMaskConverter._ignore_causal_mask_sdpa``)
  written against transformers 4.51 -- any of these drifting in the pinned
  transformers 5.17.0 is the main load risk, and is exactly what this
  probe is meant to surface with a full traceback.
* ``config.json``: ``use_cache=false`` and ``generation_config.json``
  defaults to sampling (temperature 0.6, top_k 20, top_p 0.95). The probe
  generates greedily via a manual ``use_cache=False`` forward loop: the
  custom ``prepare_inputs_for_generation`` (written for transformers 4.51)
  crashes on 5.17 cache APIs, and ``model.generate`` routes through it.
* Tokenizer is a slow LlamaTokenizer (``use_fast=False`` in the model
  README); the loader tries that first, then the default.
* ``<think>``/``</think>`` added tokens are marked ``special: false``, so
  ``skip_special_tokens=True`` will NOT strip a think block the model
  emits anyway -- ``strip_think_block`` handles that in grading.

Prompt rendering uses the model's OWN chat template with
``enable_thinking=False, preserve_thinking=False`` (its template keys the
generation prompt off ``enable_thinking is defined and is false`` ->
closed empty think ``<think>\\n\\n</think>\\n\\n``, and off
``preserve_thinking`` for prior assistant turns). If
``apply_chat_template`` rejects those kwargs or silently ignores them
(rendered prompt lacks the empty-think suffix the template would emit),
the probe falls back to ``manual_render_from_template``, which rebuilds
the single-turn ChatML prompt from literals detected in the template
source (default system text, ``<|im_start|>`` markers, think suffix).
The template source (first 2000 chars) is recorded in the output JSON.

Heavy imports (torch/transformers/unsloth) live inside functions so the
pure loaders/graders below are CPU-testable without a GPU or a download.

Examples (GPU work -- announce first):
    python scripts/nanbeige_probe.py --out nanbeige_probe.json
    python scripts/nanbeige_probe.py --try-unsloth --out nanbeige_probe.json

Exit codes: 0 = transformers load + probe ran (per-item failures are
data, not process failures); 3 = transformers/tokenizer load failed
(output JSON still written, with ``load_error``); 2 = argparse usage.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow running as a script
    sys.path.insert(0, str(ROOT))

try:
    from scripts.tool_schemas import TOOL_SCHEMAS
except Exception:  # pragma: no cover - single-file staging fallback
    TOOL_SCHEMAS = {
        "search_web": {"query": ("string",), "limit": ("int", 1, 10)},
        "read_url_content": {"url": ("string",), "mode": ("enum", ("main", "full"))},
        "find_text_in_url_content": {"url": ("string",), "query": ("string",)},
        "summarize_url_content": {"url": ("string",), "objective": ("string",)},
        "web_fetch": {"url": ("string",)},
        "notes_read": {"name": ("string",)},
        "notes_write": {"name": ("string",), "content": ("string",)},
        "memory_recall": {"query": ("string",)},
        "memory_remember": {"fact": ("string",)},
        "current_time": {},
    }

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"

EXIT_LOAD_FAILED = 3

CAPS = {
    "mcq": 256,
    "math": 256,
    "code": 256,
    "tool": 128,
    "general": 128,
}

MCQ_LETTERS = "ABCD"
MCQ_INSTRUCTION = (
    "Reason briefly, then give your final answer on its own line in the "
    "form 'Answer: X' where X is the option letter."
)
EMPTY_THINK_SUFFIX = "<think>\n\n</think>\n\n"
OUTPUT_TRUNCATE_CHARS = 400
TEMPLATE_DIAGNOSTIC_CHARS = 2000

TOOL_DESCRIPTIONS = {
    "search_web": "search the web for current information",
    "read_url_content": "read the main or full content of a URL",
    "find_text_in_url_content": "find specific text inside a URL's content",
    "summarize_url_content": "summarize a URL's content about a given objective",
    "web_fetch": "fetch the raw content of a URL",
    "notes_read": "read a saved note by name",
    "notes_write": "write a new note by name and content",
    "memory_recall": "recall something from long-term memory about the user",
    "memory_remember": "remember (store) a new fact about the user",
    "current_time": "get the current date and time",
}


# --------------------------------------------------------------------------
# Chat-template handling (pure; works on any tokenizer-like object)
# --------------------------------------------------------------------------

def _template_text(tokenizer) -> str:
    """Chat template source from a tokenizer, a dict, or a raw string."""
    if tokenizer is None:
        return ""
    if isinstance(tokenizer, str):
        return tokenizer
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        for key in ("default", "main", "chatml"):
            if isinstance(template.get(key), str):
                return template[key]
        for value in template.values():
            if isinstance(value, str):
                return value
        return ""
    return template if isinstance(template, str) else ""


def template_diagnostics(tokenizer) -> dict:
    """Record what the tokenizer's template supports (pure, fake-safe)."""
    template = _template_text(tokenizer)
    diag = {
        "chat_template_present": bool(template),
        "chat_template_len": len(template),
        "chat_template_first_2000": template[:TEMPLATE_DIAGNOSTIC_CHARS],
        "has_enable_thinking": "enable_thinking" in template,
        "has_preserve_thinking": "preserve_thinking" in template,
        "has_tool_call_format": "tool_call_format" in template,
        "tokenizer_class": None if isinstance(tokenizer, str) else type(tokenizer).__name__,
        "bos_token": _safe_attr(tokenizer, "bos_token"),
        "eos_token": _safe_attr(tokenizer, "eos_token"),
        "pad_token": _safe_attr(tokenizer, "pad_token"),
        "eos_token_id": _safe_attr(tokenizer, "eos_token_id"),
        "pad_token_id": _safe_attr(tokenizer, "pad_token_id"),
    }
    try:
        diag["vocab_size"] = len(tokenizer)  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001 - diagnostics must never fail the probe
        diag["vocab_size"] = None
    return diag


def _safe_attr(obj, name):
    try:
        return getattr(obj, name, None)
    except Exception:  # noqa: BLE001
        return None


def _detect_default_system(template: str) -> str | None:
    """Default system literal in a Nanbeige/Qwen-style template, if any.

    The template source carries the prompt as a jinja string literal
    ``'<|im_start|>system\\n<default text><|im_end|>\\n'`` (literal
    backslash-n in the template text). The system branch that concatenates
    ``visible_text(messages[0].content)`` does not match this pattern.
    """
    match = re.search(
        r"<\|im_start\|>system\\n([^'<{]+?)<\|im_end\|>", template or ""
    )
    if match:
        text = match.group(1).strip()
        return text or None
    return None


def manual_render_from_template(
    template: str,
    user_text: str,
    system: str | None = None,
    enable_thinking: bool = False,
) -> str:
    """Rebuild a single-turn ChatML prompt from template literals.

    Only supports ``<|im_start|>`` ChatML templates (Nanbeige's own).
    Raises ValueError for anything else so callers fail loudly instead
    of silently rendering a foreign format.
    """
    template = template or ""
    if "<|im_start|>" not in template:
        raise ValueError(
            "manual fallback only supports <|im_start|> ChatML templates; "
            "template has no <|im_start|> marker"
        )
    system_text = system if system is not None else _detect_default_system(template)
    parts = []
    if system_text:
        parts.append(f"<|im_start|>system\n{system_text}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_text}<|im_end|>\n")
    think = EMPTY_THINK_SUFFIX if enable_thinking is False else "<think>\n"
    parts.append(f"<|im_start|>assistant\n{think}")
    return "".join(parts)


def render_user_prompt_info(
    tokenizer,
    user_text: str,
    system: str | None = None,
    enable_thinking: bool = False,
    preserve_thinking: bool = False,
) -> tuple[str, str]:
    """(rendered_prompt, method) via the tokenizer's own chat template.

    Primary path: ``apply_chat_template(..., enable_thinking=...,
    preserve_thinking=...)``. Falls back to a manual render from the
    template source when the tokenizer rejects those kwargs, errors, or
    returns a prompt without the empty-think suffix its template would
    have emitted for ``enable_thinking=False``.
    """
    template = _template_text(tokenizer)
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_text})

    rendered = None
    last_error: Exception | None = None
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        attempts = [
            {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": enable_thinking,
                "preserve_thinking": preserve_thinking,
            },
            {"tokenize": False, "add_generation_prompt": True},
        ]
        for kwargs in attempts:
            try:
                candidate = apply_fn(messages, **kwargs)
            except TypeError as exc:
                last_error = exc
                continue
            except Exception as exc:  # noqa: BLE001 - fall back to manual
                last_error = exc
                break
            if isinstance(candidate, str) and candidate:
                rendered = candidate
                break
            last_error = TypeError(
                f"apply_chat_template returned {type(candidate).__name__}, not str"
            )
        if rendered is not None:
            ignores_thinking_kwarg = (
                enable_thinking is False
                and "enable_thinking" in template
                and EMPTY_THINK_SUFFIX not in rendered
            )
            if not ignores_thinking_kwarg:
                return rendered, "apply_chat_template"
            last_error = ValueError(
                "apply_chat_template ignored enable_thinking=False "
                "(no closed empty-think suffix in rendered prompt)"
            )

    if template:
        manual = manual_render_from_template(
            template, user_text, system=system, enable_thinking=enable_thinking
        )
        return manual, "manual_template_fallback"
    if last_error is not None:
        raise last_error
    raise ValueError("tokenizer has no apply_chat_template and no chat_template")


def render_user_prompt(tokenizer, user_text: str, **kwargs) -> str:
    """Rendered prompt only (see render_user_prompt_info for the method)."""
    rendered, _method = render_user_prompt_info(tokenizer, user_text, **kwargs)
    return rendered


def strip_think_block(text: str) -> str:
    """Drop a leading think block the model emitted despite the prompt.

    ``<think>`` tokens are not special tokens for this tokenizer, so
    decoding keeps them. A closed leading block is removed; an unclosed
    one means the whole (truncated) output is reasoning, i.e. no answer.
    """
    if not text:
        return ""
    stripped = text.strip()
    if stripped.startswith("<think>"):
        if "</think>" in stripped:
            return stripped.split("</think>", 1)[1].strip()
        return ""
    return text


def truncate(text: str, limit: int = OUTPUT_TRUNCATE_CHARS) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit]


def collect_eos_ids(tokenizer, model) -> list[int]:
    """Ordered, de-duplicated EOS ids from tokenizer + model configs."""
    ids: list[int] = []

    def add(value):
        if isinstance(value, (list, tuple)):
            for entry in value:
                add(entry)
        elif isinstance(value, int) and not isinstance(value, bool):
            if value not in ids:
                ids.append(value)

    add(_safe_attr(tokenizer, "eos_token_id"))
    add(_safe_attr(_safe_attr(model, "generation_config"), "eos_token_id"))
    add(_safe_attr(_safe_attr(model, "config"), "eos_token_id"))
    try:
        add(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    except Exception:  # noqa: BLE001 - fake/minimal tokenizers in tests
        pass
    return ids


# --------------------------------------------------------------------------
# Probe items (hardcoded; no dataset needed)
# --------------------------------------------------------------------------

def _item(item_id, group, prompt, expected, meta) -> dict:
    return {
        "id": item_id,
        "group": group,
        "prompt": prompt,
        "expected": expected,
        "meta": meta,
        "cap": CAPS[group],
    }


def _mcq_prompt(question: str, options: list[str]) -> str:
    lines = "\n".join(f"{MCQ_LETTERS[i]}. {opt}" for i, opt in enumerate(options))
    return f"{question}\n\n{lines}\n\n{MCQ_INSTRUCTION}"


def _mcq_items() -> list[dict]:
    # (question, options, correct letter) -- synthetic, unambiguous.
    rows = [
        ("What is the chemical symbol for gold?",
         ["Ag", "Au", "Gd", "Cu"], "B"),
        ("What is the capital city of Australia?",
         ["Sydney", "Melbourne", "Canberra", "Perth"], "C"),
        ("Which planet is closest to the Sun?",
         ["Mercury", "Venus", "Earth", "Mars"], "A"),
        ("What is the chemical formula for water?",
         ["CO2", "O2", "NaCl", "H2O"], "D"),
        ("Who wrote the play 'Romeo and Juliet'?",
         ["Charles Dickens", "William Shakespeare", "Jane Austen", "Mark Twain"], "B"),
        ("Which is the largest ocean on Earth?",
         ["Atlantic Ocean", "Indian Ocean", "Arctic Ocean", "Pacific Ocean"], "D"),
        ("At sea level, at what temperature in Celsius does water boil?",
         ["90", "95", "100", "120"], "C"),
        ("Which one of these numbers is prime?",
         ["21", "27", "29", "33"], "A"),
        ("What is the currency of Japan?",
         ["Won", "Yen", "Yuan", "Ringgit"], "B"),
        ("What is the SI unit of force?",
         ["Joule", "Pascal", "Newton", "Watt"], "C"),
    ]
    items = []
    for i, (question, options, answer) in enumerate(rows, start=1):
        items.append(_item(
            f"mcq_{i:02d}", "mcq", _mcq_prompt(question, options), answer,
            {
                "question": question,
                "options": options,
                "correct_option_text": options[MCQ_LETTERS.index(answer)],
            },
        ))
    return items


def _math_items() -> list[dict]:
    # (word problem, arithmetic expression for audit, expected int)
    rows = [
        ("A baker makes 7 trays of 12 muffins each and sells 59 muffins. "
         "How many muffins remain?", "7*12-59", 25),
        ("Maria buys 3 notebooks at $4 each and a pen for $2. She pays "
         "with a $20 bill. How much change does she receive, in dollars?",
         "20-(3*4+2)", 6),
        ("A train travels 180 km in 3 hours, then 150 km in 2 hours. "
         "What is its average speed in km/h for the whole journey?",
         "(180+150)//(3+2)", 66),
        ("Sam has 48 marbles. He shares them equally among 6 friends, "
         "giving each friend the same number, then buys 5 more marbles. "
         "How many marbles does Sam have now?", "48//6+5", 13),
        ("A rectangular garden is 9 m long and 7 m wide. A fence runs "
         "around its perimeter except for a 4 m gate opening. How many "
         "metres of fencing are needed?", "2*(9+7)-4", 28),
        ("Elena reads 15 pages every day. Her book has 240 pages. After "
         "9 days of reading, how many pages remain unread?",
         "240-15*9", 105),
        ("A teacher needs one worksheet for each of 27 students. "
         "Worksheets are sold in packs of 6. What is the minimum number "
         "of packs she must buy?", "(27+6-1)//6", 5),
        ("A jacket originally costs $80 and is discounted by 25%. "
         "What is the sale price in dollars?", "80*3//4", 60),
    ]
    items = []
    for i, (problem, expr, answer) in enumerate(rows, start=1):
        prompt = (
            f"{problem}\n\nShow brief work, then give the final answer "
            "on its own line in the form '#### <number>'."
        )
        items.append(_item(
            f"math_{i:02d}", "math", prompt, str(answer),
            {"arithmetic": expr},
        ))
    return items


def _code_items() -> list[dict]:
    # (description for the prompt, function name, assert test code)
    rows = [
        ("returns the sum of its two arguments a and b", "add",
         "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n"
         "assert add(0, 0) == 0\nprint('OK')\n"),
        ("returns True if the integer n is even and False otherwise", "is_even",
         "assert is_even(4) is True\nassert is_even(7) is False\n"
         "assert is_even(0) is True\nprint('OK')\n"),
        ("returns the string s reversed", "reverse_string",
         "assert reverse_string('abc') == 'cba'\n"
         "assert reverse_string('') == ''\n"
         "assert reverse_string('hello') == 'olleh'\nprint('OK')\n"),
        ("returns the number of vowels (a, e, i, o, u) in the lowercase "
         "string s", "count_vowels",
         "assert count_vowels('hello') == 2\n"
         "assert count_vowels('xyz') == 0\n"
         "assert count_vowels('aeiou') == 5\nprint('OK')\n"),
        ("returns the largest of its three numeric arguments a, b and c",
         "largest_of_three",
         "assert largest_of_three(1, 9, 3) == 9\n"
         "assert largest_of_three(-5, -2, -9) == -2\n"
         "assert largest_of_three(7, 7, 1) == 7\nprint('OK')\n"),
        ("returns the factorial of the non-negative integer n "
         "(factorial(0) is 1)", "factorial",
         "assert factorial(0) == 1\nassert factorial(5) == 120\n"
         "assert factorial(1) == 1\nprint('OK')\n"),
    ]
    items = []
    for i, (description, name, test_code) in enumerate(rows, start=1):
        prompt = (
            f"Write a complete Python function named `{name}` that "
            f"{description}. Return only a single ```python code block "
            "containing the complete function definition."
        )
        items.append(_item(
            f"code_{i:02d}", "code", prompt, name,
            {"entry_point": name, "test_code": test_code},
        ))
    return items


def tool_prompt(request: str) -> str:
    """Natural-language tool-choice prompt: tools listed, NO format constraint."""
    lines = "\n".join(
        f"- {name}: {TOOL_DESCRIPTIONS[name]}" for name in TOOL_SCHEMAS
    )
    return (
        "You have access to these tools:\n"
        f"{lines}\n\n"
        "For the following request, choose the single tool you would use "
        "first and respond naturally (a short phrase or sentence is fine; "
        "do not worry about exact format):\n\n"
        f"{request}"
    )


def _tool_items() -> list[dict]:
    # (expected tool, request, extra lenient aliases beyond the tool name)
    rows = [
        ("search_web",
         "Find the latest news headlines about the city marathon held yesterday.",
         ["search the web", "web search", "search for", "search online"]),
        ("read_url_content",
         "Open https://example.com/article and read its main content.",
         ["read_url", "read the content", "read the page", "read that page"]),
        ("find_text_in_url_content",
         "In the document at https://example.com/report, find the paragraph "
         "containing 'quarterly revenue'.",
         ["find_text", "find the text", "search within", "locate in the document"]),
        ("summarize_url_content",
         "Summarize https://example.com/story, focusing on its main conclusion.",
         ["summarize", "summarise"]),
        ("web_fetch",
         "Fetch the raw contents of https://example.com/data.txt.",
         ["fetch"]),
        ("notes_read",
         "Open my saved note named 'packing-list' and show me what is in it.",
         ["read the note", "open the note", "read my note", "load the note"]),
        ("notes_write",
         "Save a new note named 'ideas' with the text 'Buy a plant for the desk'.",
         ["write a note", "save a note", "create a note", "new note"]),
        ("memory_recall",
         "What do you remember from your memory about my dog's name?",
         ["recall", "check your memory", "look up in memory",
          "what do you remember"]),
        ("memory_remember",
         "Please remember this fact for later: my bicycle is red.",
         ["remember this", "store this fact", "memorize", "save this fact"]),
        ("current_time",
         "What time is it right now?",
         ["current time", "what time", "get the time", "check the time"]),
    ]
    items = []
    for i, (tool, request, aliases) in enumerate(rows, start=1):
        items.append(_item(
            f"tool_{i:02d}", "tool", tool_prompt(request), tool,
            {"request": request, "aliases": [tool, *aliases]},
        ))
    return items


def _general_items() -> list[dict]:
    rows = [
        ("gen_01",
         'Reply with ONLY a JSON object (no other text) with keys "city" '
         'and "country" naming the capital city of France and its country.',
         {"kind": "json_object",
          "expected_map": {"city": "Paris", "country": "France"}}),
        ("gen_02",
         "List exactly 5 colors, one per line, and nothing else.",
         {"kind": "line_count", "count": 5, "distinct": True}),
        ("gen_03",
         "Write a sentence about autumn in exactly 8 words.",
         {"kind": "word_count_exact", "count": 8}),
        ("gen_04",
         "Give exactly 3 reasons to drink water, as bullet points, and nothing else.",
         {"kind": "bullet_count", "count": 3}),
        ("gen_05",
         "Reply with the single word DONE in all capital letters and nothing else.",
         {"kind": "exact_text", "text": "DONE"}),
        ("gen_06",
         "Respond with ONLY a JSON array containing the numbers 1, 2, and 3 "
         "in that order, and nothing else.",
         {"kind": "json_array", "expected": [1, 2, 3]}),
        ("gen_07",
         "Write one short sentence of at least 3 words about rain, "
         "without using the letter 'e' anywhere.",
         {"kind": "no_letter", "letter": "e", "min_words": 3}),
        ("gen_08",
         "Reply with exactly this text and nothing else: The meeting is at noon.",
         {"kind": "exact_text", "text": "The meeting is at noon."}),
        ("gen_09",
         "List exactly 4 items from a shopping list, numbered, and nothing else.",
         {"kind": "numbered_count", "count": 4}),
        ("gen_10",
         "List the days of the week in order on one line, separated by "
         "commas, and nothing else.",
         {"kind": "csv_sequence",
          "expected": ["Monday", "Tuesday", "Wednesday", "Thursday",
                       "Friday", "Saturday", "Sunday"]}),
    ]
    return [_item(item_id, "general", prompt, meta["kind"], dict(meta))
            for item_id, prompt, meta in rows]


def build_probe_items() -> list[dict]:
    """All 44 probe items, grouped: mcq 10, math 8, code 6, tool 10, general 10."""
    return (
        _mcq_items()
        + _math_items()
        + _code_items()
        + _tool_items()
        + _general_items()
    )


# --------------------------------------------------------------------------
# Graders (pure except code execution, which runs a scrubbed subprocess)
# --------------------------------------------------------------------------

def extract_mcq_letter(text: str, letters: str = MCQ_LETTERS) -> str | None:
    """Last 'Answer: X' > (X) > **X** > standalone-letter line, or None."""
    if not text:
        return None
    valid = set(letters)

    def last_of(pattern: str) -> str | None:
        hits = [m.group(1).upper() for m in re.finditer(pattern, text)]
        hits = [h for h in hits if h in valid]
        return hits[-1] if hits else None

    hit = last_of(
        r"(?i)\banswer\s*(?:[:=]|is)\s*\*{0,2}\(?\[?([A-D])(?![A-Za-z0-9])"
    )
    if hit:
        return hit
    hit = last_of(r"\(([A-D])\)")
    if hit:
        return hit
    hit = last_of(r"\*\*([A-D])\*\*")
    if hit:
        return hit
    for line in reversed(text.splitlines()):
        cleaned = line.strip().strip("*").rstrip(".").rstrip(":").strip()
        if len(cleaned) == 1 and cleaned.upper() in valid:
            return cleaned.upper()
    return None


def grade_mcq(output: str, expected_letter: str) -> bool:
    return extract_mcq_letter(output or "") == str(expected_letter).upper()


def _parse_decimal(text) -> Decimal | None:
    if text is None:
        return None
    cleaned = str(text).strip().replace("$", "").replace("%", "")
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    try:
        return Decimal(cleaned)
    except (InvalidOperation, ValueError, ArithmeticError):
        return None


def extract_math_number(text: str) -> Decimal | None:
    """Number after the last '####', else the last number in the text."""
    if not text:
        return None
    if "####" in text:
        tail = text.rsplit("####", 1)[1]
        match = re.search(r"-?\d[\d,]*(?:\.\d+)?", tail)
        return _parse_decimal(match.group(0)) if match else None
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return _parse_decimal(matches[-1]) if matches else None


def grade_math(output: str, expected) -> bool:
    got = extract_math_number(output or "")
    want = _parse_decimal(expected)
    return got is not None and want is not None and got == want


def extract_code_block(text: str) -> str:
    """First ```python block, else first fenced block, else raw text."""
    if not text:
        return ""
    match = re.search(r"```python\b[^\n]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```[A-Za-z0-9_-]*[^\n]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```python\b[^\n]*\n(.*)$", text, re.DOTALL | re.IGNORECASE)
    if match:  # unclosed fence: take the rest
        return match.group(1).strip()
    return text.strip("\n")


_SENSITIVE_MARKERS = ("TOKEN", "SECRET", "API_KEY", "APIKEY", "PASSWORD", "HF_")


def scrubbed_env() -> dict:
    """os.environ minus anything token/secret-like (incl. HF_TOKEN)."""
    env = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if any(marker in upper for marker in _SENSITIVE_MARKERS):
            continue
        env[key] = value
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_code_items(script: str, timeout: float = 5.0) -> bool:
    """Run a script in a subprocess (scrubbed env); True iff exit code 0."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=scrubbed_env(),
                cwd=tmp,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False
    return proc.returncode == 0


def grade_code(item: dict, output: str, timeout: float = 5.0) -> bool:
    code = extract_code_block(output or "")
    test_code = (item.get("meta") or {}).get("test_code", "")
    if not code.strip() or not test_code.strip():
        return False
    script = code.rstrip("\n") + "\n\n" + test_code.rstrip("\n") + "\n"
    return run_code_items(script, timeout=timeout)


def grade_tool(output: str, expected_tool: str, aliases) -> bool:
    """Lenient tool-choice check: correct tool name or an alias phrase."""
    if not output:
        return False
    low = output.lower()
    if expected_tool.lower() in low:
        return True
    return any(str(alias).lower() in low for alias in (aliases or []))


def grade_general(output: str, meta: dict) -> bool:
    meta = meta or {}
    kind = meta.get("kind")
    text = output or ""
    stripped = text.strip()
    if not stripped:
        return False
    if kind == "json_object":
        try:
            value = json.loads(stripped)
        except ValueError:
            return False
        if not isinstance(value, dict):
            return False
        expected_map = meta.get("expected_map") or {}
        if set(value) != set(expected_map):
            return False
        return all(
            str(value[key]).strip().lower() == str(want).strip().lower()
            for key, want in expected_map.items()
        )
    if kind == "json_array":
        try:
            value = json.loads(stripped)
        except ValueError:
            return False
        return value == meta.get("expected")
    if kind == "exact_text":
        return stripped == str(meta.get("text", ""))
    if kind == "line_count":
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(lines) != meta.get("count"):
            return False
        return not meta.get("distinct") or len({ln.lower() for ln in lines}) == len(lines)
    if kind == "word_count_exact":
        return len(stripped.split()) == meta.get("count")
    if kind == "bullet_count":
        bullets = [
            ln for ln in stripped.splitlines()
            if re.match(r"\s*(?:[-*•])\s+", ln)
        ]
        return len(bullets) == meta.get("count")
    if kind == "numbered_count":
        numbered = [
            ln for ln in stripped.splitlines()
            if re.match(r"\s*\d+[.)]\s+", ln)
        ]
        return len(numbered) == meta.get("count")
    if kind == "no_letter":
        letter = str(meta.get("letter", "")).lower()
        if letter and letter in stripped.lower():
            return False
        return len(stripped.split()) >= int(meta.get("min_words") or 0)
    if kind == "csv_sequence":
        parts = [part.strip().lower().rstrip(".") for part in stripped.split(",")]
        expected = [str(v).lower() for v in (meta.get("expected") or [])]
        return parts == expected
    return False


def grade_item(item: dict, output: str) -> bool:
    """Dispatch grader by item group; think blocks stripped first."""
    text = strip_think_block(output or "")
    group = item.get("group")
    expected = item.get("expected")
    meta = item.get("meta") or {}
    if group == "mcq":
        return grade_mcq(text, str(expected))
    if group == "math":
        return grade_math(text, expected)
    if group == "code":
        return grade_code(item, text)
    if group == "tool":
        return grade_tool(text, str(expected), meta.get("aliases") or [])
    if group == "general":
        return grade_general(text, meta)
    return False


def grade_item_safely(item: dict, output: str) -> bool:
    try:
        return bool(grade_item(item, output))
    except Exception:  # noqa: BLE001 - a grader crash is a failed item
        return False


# --------------------------------------------------------------------------
# Aggregation (pure)
# --------------------------------------------------------------------------

def summarize_results(records: list[dict]) -> dict:
    """By-group rates + totals from per-item records (pure)."""
    by_group: dict[str, dict] = {}
    grouped: dict[str, list[bool]] = defaultdict(list)
    for record in records:
        grouped[record.get("group", "unknown")].append(bool(record.get("passed")))
    for group in sorted(grouped):
        hits = grouped[group]
        passed = sum(1 for hit in hits if hit)
        by_group[group] = {
            "n": len(hits),
            "passed": passed,
            "rate": (passed / len(hits)) if hits else 0.0,
        }
    total_passed = sum(g["passed"] for g in by_group.values())
    total_n = sum(g["n"] for g in by_group.values())
    return {
        "by_group": by_group,
        "n": total_n,
        "passed": total_passed,
        "rate": (total_passed / total_n) if total_n else 0.0,
        "output_tokens": sum(int(r.get("generated_tokens") or 0) for r in records),
        "generation_wall_seconds": round(
            sum(float(r.get("wall_seconds") or 0.0) for r in records), 3
        ),
    }


# --------------------------------------------------------------------------
# Model loading / generation (GPU only; heavy imports inside functions)
# --------------------------------------------------------------------------

def _load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    try:  # README's recommended slow-tokenizer form
        return AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, use_fast=False
        )
    except TypeError:
        return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)


def _load_model_transformers(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM

    attempts = [
        {"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
        {"dtype": torch.bfloat16},
        {"torch_dtype": torch.bfloat16},
    ]
    last_type_error: TypeError | None = None
    for extra in attempts:
        try:
            return AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                device_map="auto",
                **extra,
            )
        except TypeError as exc:  # unexpected kwarg on this transformers version
            last_type_error = exc
            continue
    raise last_type_error or RuntimeError("transformers load failed")


def _free_gpu_memory(model=None) -> None:
    import gc

    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - cleanup must never mask the result
        pass


def try_unsloth_load(model_id: str) -> dict:
    """Load-only Unsloth attempt; failure is recorded, never fatal here."""
    result = {"ok": False, "error": None, "traceback_tail": None}
    model = None
    token = None
    try:
        from unsloth import FastLanguageModel

        attempts = [
            {"trust_remote_code": True},
            {},
        ]
        last_type_error: TypeError | None = None
        for extra in attempts:
            try:
                model, token = FastLanguageModel.from_pretrained(
                    model_name=model_id,
                    max_seq_length=2048,
                    dtype=None,
                    load_in_4bit=False,
                    **extra,
                )
                last_type_error = None
                break
            except TypeError as exc:
                last_type_error = exc
                continue
        if last_type_error is not None or model is None:
            raise last_type_error or RuntimeError("unsloth load returned no model")
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001 - recorded, not raised
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback_tail"] = traceback.format_exc()[-2000:]
    finally:
        _free_gpu_memory(model)
        del token
    return result


def _extract_input_ids(inputs):
    """Return token ids from a tokenizer call result.

    Slow tokenizers (LlamaTokenizer) return a BatchEncoding: mapping-style
    access works, but it is NOT a dict subclass in transformers 5.x, so an
    isinstance(..., dict) check silently falls through to the wrapper object
    (whose .shape attribute lookup crashes). Duck-type instead.
    """
    try:
        return inputs["input_ids"]
    except Exception:  # noqa: BLE001 - plain tensor/list passthrough
        return inputs


def _seq_len(ids) -> int:
    shape = getattr(ids, "shape", None)
    if shape is not None:
        return int(shape[-1])
    if ids and isinstance(ids[0], (list, tuple)):
        return len(ids[0])
    return len(ids)


def _greedy_no_cache(model, input_ids, cap: int, eos_ids, torch) -> list[int]:
    """Greedy generation via repeated forward passes (no KV cache).

    The model's custom ``prepare_inputs_for_generation`` (written for
    transformers 4.51) crashes on 5.17's cache API, and ``model.generate``
    routes through it. A manual argmax loop over ``use_cache=False``
    forwards bypasses that path entirely; slow but correct for a probe.
    """
    generated: list[int] = []
    eos = set(eos_ids or [])
    current = input_ids
    for _ in range(cap):
        with torch.no_grad():
            out = model(input_ids=current, use_cache=False)
        nxt = int(torch.argmax(out.logits[0, -1]).item())
        generated.append(nxt)
        if nxt in eos:
            break
        step = torch.tensor([[nxt]], device=current.device)
        current = torch.cat([current, step], dim=1)
    return generated


def run_probe(model_id: str = MODEL_ID, try_unsloth: bool = False,
              limit: int | None = None) -> tuple[dict, int]:
    """Run the full probe; returns (result_dict, exit_code).

    Exit 0 when the transformers load + generation loop ran (item
    failures are data); EXIT_LOAD_FAILED when tokenizer/model loading
    failed (result still carries ``load.load_error`` + empty items).
    """
    started = time.perf_counter()
    result: dict = {
        "model": model_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "load": {
            "transformers_ok": False,
            "unsloth_ok": None,
            "errors": {},
            "load_error": None,
        },
        "template_diagnostics": {},
        "items": [],
        "summary": {},
    }
    load = result["load"]

    # --- tokenizer + template diagnostics ---------------------------------
    try:
        tokenizer = _load_tokenizer(model_id)
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        load["errors"]["transformers"] = f"{type(exc).__name__}: {exc}"
        load["load_error"] = load["errors"]["transformers"] + "\n" + tb
        result["load_error"] = load["load_error"]
        if try_unsloth:
            _record_unsloth(result, model_id)
        result["summary"] = _finalize_summary(result, started, generation_wall=0.0)
        return result, EXIT_LOAD_FAILED
    load["tokenizer_ok"] = True

    diagnostics = template_diagnostics(tokenizer)
    print("--- chat template (first 2000 chars) ---", flush=True)
    print(diagnostics["chat_template_first_2000"], flush=True)
    print("--- end chat template ---", flush=True)
    try:
        sample, method = render_user_prompt_info(tokenizer, "Hello, who are you?")
        diagnostics["sample_rendered_prompt_first_500"] = sample[:500]
        diagnostics["render_method"] = method
    except Exception as exc:  # noqa: BLE001 - recorded, probe continues
        diagnostics["sample_render_error"] = f"{type(exc).__name__}: {exc}"
    result["template_diagnostics"] = diagnostics

    # --- transformers model load ------------------------------------------
    load_started = time.perf_counter()
    try:
        model = _load_model_transformers(model_id)
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        load["errors"]["transformers"] = f"{type(exc).__name__}: {exc}"
        load["errors"]["transformers_traceback"] = tb
        load["load_error"] = load["errors"]["transformers"]
        result["load_error"] = load["load_error"]
        load["load_seconds"] = round(time.perf_counter() - load_started, 3)
        if try_unsloth:
            _record_unsloth(result, model_id)
        result["summary"] = _finalize_summary(result, started, generation_wall=0.0)
        return result, EXIT_LOAD_FAILED
    load["load_seconds"] = round(time.perf_counter() - load_started, 3)
    load["transformers_ok"] = True

    config = getattr(model, "config", None)
    load["config_use_cache_before"] = _safe_attr(config, "use_cache")
    load["config_num_loops"] = _safe_attr(config, "num_loops")
    load["config_vocab_size"] = _safe_attr(config, "vocab_size")
    load["config_tie_word_embeddings"] = _safe_attr(config, "tie_word_embeddings")
    load["model_class"] = type(model).__name__
    try:
        model.config.use_cache = False  # custom cache path breaks on transformers 5.17
    except Exception:  # noqa: BLE001 - manual loop passes use_cache=False anyway
        pass
    model.eval()

    # --- generation loop ----------------------------------------------------
    import torch

    device = next(model.parameters()).device
    eos_ids = collect_eos_ids(tokenizer, model)
    load["eos_token_ids"] = eos_ids
    pad_id = _safe_attr(tokenizer, "pad_token_id")
    if pad_id is None:
        pad_id = _safe_attr(config, "pad_token_id")

    items = build_probe_items()
    if limit is not None:
        items = items[:limit]

    records: list[dict] = []
    generation_started = time.perf_counter()
    for item in items:
        record = {
            "id": item["id"],
            "group": item["group"],
            "prompt": item["prompt"],
            "expected": item["expected"],
            "meta": item["meta"],
            "cap": item["cap"],
            "passed": False,
            "output": "",
            "output_len_chars": 0,
            "generated_tokens": 0,
            "wall_seconds": 0.0,
            "error": None,
        }
        item_started = time.perf_counter()
        try:
            rendered, method = render_user_prompt_info(tokenizer, item["prompt"])
            record["render_method"] = method
            inputs = tokenizer(
                rendered, return_tensors="pt", add_special_tokens=False
            ).to(device)
            input_ids = _extract_input_ids(inputs)
            prompt_len = _seq_len(input_ids)
            # Manual greedy loop: model.generate() routes through the custom
            # prepare_inputs_for_generation, which crashes on transformers
            # 5.17 cache APIs (tuple cache_length). use_cache=False forwards
            # bypass it; slow but correct for a 44-item probe.
            new_id_list = _greedy_no_cache(model, input_ids, item["cap"], eos_ids, torch)
            record["generated_tokens"] = len(new_id_list)
            raw_text = tokenizer.decode(new_id_list, skip_special_tokens=True)
            cleaned = strip_think_block(raw_text)
            record["output"] = truncate(cleaned)
            record["output_len_chars"] = len(cleaned)
            record["passed"] = grade_item_safely(item, cleaned)
        except Exception as exc:  # noqa: BLE001 - one bad item != dead probe
            tb = traceback.format_exc()
            print(tb, file=sys.stderr, flush=True)
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["traceback_tail"] = tb[-1000:]
        record["wall_seconds"] = round(time.perf_counter() - item_started, 3)
        records.append(record)
        print(
            f"[{item['id']}] group={item['group']} passed={record['passed']} "
            f"tokens={record['generated_tokens']} "
            f"wall={record['wall_seconds']}s out={record['output'][:120]!r}",
            flush=True,
        )
    generation_wall = time.perf_counter() - generation_started
    result["items"] = records

    _free_gpu_memory(model)
    model = None

    if try_unsloth:
        _record_unsloth(result, model_id)

    result["summary"] = _finalize_summary(
        result, started, generation_wall=generation_wall
    )
    return result, 0


def _record_unsloth(result: dict, model_id: str) -> None:
    print("--- trying Unsloth FastLanguageModel load (load-only) ---", flush=True)
    outcome = try_unsloth_load(model_id)
    result["load"]["unsloth_ok"] = bool(outcome["ok"])
    if outcome["error"]:
        result["load"]["errors"]["unsloth"] = outcome["error"]
        result["load"]["errors"]["unsloth_traceback_tail"] = outcome["traceback_tail"]
        print(f"unsloth load FAILED: {outcome['error']}", flush=True)
    else:
        print("unsloth load OK", flush=True)


def _finalize_summary(result: dict, started: float, generation_wall: float) -> dict:
    summary = summarize_results(result.get("items") or [])
    summary["total_wall_seconds"] = round(time.perf_counter() - started, 3)
    summary["generation_wall_seconds"] = round(generation_wall, 3)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID,
                        help=f"model id or local snapshot path (default {MODEL_ID})")
    parser.add_argument("--out", default="nanbeige_probe.json",
                        help="output JSON path")
    parser.add_argument("--try-unsloth", action="store_true",
                        help="also attempt a load-only Unsloth FastLanguageModel "
                             "load after the transformers probe (failure is "
                             "recorded, not fatal)")
    parser.add_argument("--limit", type=int, default=None,
                        help="run only the first N probe items (smoke runs)")
    args = parser.parse_args(argv)

    result, exit_code = run_probe(
        model_id=args.model, try_unsloth=args.try_unsloth, limit=args.limit
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_path}", flush=True)
    load = result["load"]
    print(
        f"transformers_ok={load['transformers_ok']} "
        f"unsloth_ok={load['unsloth_ok']}",
        flush=True,
    )
    if load.get("load_error"):
        print(f"load_error: {load['load_error']}", file=sys.stderr, flush=True)
    summary = result.get("summary") or {}
    for group, stats in sorted((summary.get("by_group") or {}).items()):
        print(
            f"{group}: rate {stats['rate']:.3f} "
            f"({stats['passed']}/{stats['n']})",
            flush=True,
        )
    print(
        f"total_wall_seconds={summary.get('total_wall_seconds')} "
        f"output_tokens={summary.get('output_tokens')}",
        flush=True,
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
