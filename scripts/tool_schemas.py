"""Canonical tool schemas and envelope validation (single source of truth).

Extracted from the legacy scripts/generate_persona.py so v8+ code does not
import a persona generator to validate tool calls. generate_persona
re-exports these names for its legacy builders.
"""

from __future__ import annotations

import re
from datetime import date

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


def _is_date(value) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def validate_tool_call(call) -> dict:
    """Reject any call with wrong tools, extra keys, or wrong value types."""
    if not isinstance(call, dict) or set(call) != {"tool", "arguments"}:
        raise ValueError("a tool call must have exactly 'tool' and 'arguments'")
    tool = call["tool"]
    if tool not in TOOL_SCHEMAS:
        raise ValueError(f"unknown tool: {tool!r}")
    args = call["arguments"]
    if not isinstance(args, dict) or set(args) != set(TOOL_SCHEMAS[tool]):
        raise ValueError(f"arguments for {tool} do not match the schema")
    for key, spec in TOOL_SCHEMAS[tool].items():
        value = args[key]
        kind = spec[0]
        if kind == "string":
            ok = isinstance(value, str) and bool(value.strip())
        elif kind == "enum":
            ok = isinstance(value, str) and value in spec[1]
        elif kind == "int":
            ok = (isinstance(value, int) and not isinstance(value, bool)
                  and spec[1] <= value <= spec[2])
        elif kind == "number":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif kind == "date":
            ok = _is_date(value)
        elif kind == "date_or_null":
            ok = value is None or _is_date(value)
        elif kind == "arithmetic":
            ok = (isinstance(value, str)
                  and bool(re.fullmatch(r"[0-9+\-*/().\s]+", value))
                  and bool(re.search(r"\d", value)))
        else:  # pragma: no cover - a schema typo should fail loudly
            ok = False
        if not ok:
            raise ValueError(f"bad {tool}.{key}: {value!r}")
    return call
