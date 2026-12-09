"""Tests for scripts/tool_schemas.py and the generate_persona re-export."""

import pytest

from scripts.tool_schemas import TOOL_SCHEMAS, validate_tool_call


def test_schemas_cover_ten_tools():
    assert len(TOOL_SCHEMAS) == 10
    assert TOOL_SCHEMAS["memory_recall"] == {"query": ("string",)}
    assert TOOL_SCHEMAS["memory_remember"] == {"fact": ("string",)}
    assert TOOL_SCHEMAS["current_time"] == {}


def test_validate_accepts_and_rejects():
    call = {"tool": "search_web", "arguments": {"query": "tea", "limit": 2}}
    assert validate_tool_call(call) is call
    with pytest.raises(ValueError):
        validate_tool_call({"tool": "search_web", "arguments": {"query": "tea"}},
                           )
    with pytest.raises(ValueError):
        validate_tool_call({"tool": "nope", "arguments": {}})


def test_generate_persona_reexports_same_objects():
    from scripts import generate_persona

    assert generate_persona.TOOL_SCHEMAS is TOOL_SCHEMAS
    assert generate_persona.validate_tool_call is validate_tool_call
