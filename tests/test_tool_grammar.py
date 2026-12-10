"""Tests for scripts/tool_grammar.py (pure, no network/GPU)."""

from scripts.tool_grammar import build_tool_gbnf, build_tool_json_schema
from scripts.tool_schemas import TOOL_SCHEMAS


def test_schema_has_one_branch_per_tool():
    schema = build_tool_json_schema()
    branches = schema["oneOf"]
    assert len(branches) == len(TOOL_SCHEMAS) == 10
    by_tool = {b["properties"]["tool"]["const"]: b for b in branches}
    assert set(by_tool) == set(TOOL_SCHEMAS)
    for tool, args in TOOL_SCHEMAS.items():
        branch = by_tool[tool]
        assert branch["required"] == ["tool", "arguments"]
        assert branch["additionalProperties"] is False
        arg_schema = branch["properties"]["arguments"]
        assert arg_schema["required"] == list(args.keys())
        assert arg_schema["additionalProperties"] is False


def test_schema_arg_types():
    schema = build_tool_json_schema()
    by_tool = {b["properties"]["tool"]["const"]: b for b in schema["oneOf"]}
    search = by_tool["search_web"]["properties"]["arguments"]["properties"]
    assert search == {
        "query": {"type": "string", "minLength": 1},
        "limit": {"type": "integer", "minimum": 1, "maximum": 10},
    }
    mode = by_tool["read_url_content"]["properties"]["arguments"]["properties"]["mode"]
    assert mode == {"type": "string", "enum": ["main", "full"]}


def test_gbnf_covers_all_tools_and_keys():
    gbnf = build_tool_gbnf()
    for tool, args in TOOL_SCHEMAS.items():
        assert f'\\"{tool}\\"' in gbnf or f'"{tool}"' in gbnf
        for key in args:
            assert f'\\"{key}\\"' in gbnf
    assert "root ::=" in gbnf
    assert 'string ::= "\\"" char* "\\""' in gbnf


def test_gbnf_couples_tool_name_with_its_arguments():
    # Regression (2026-12-11): independent tool-name/arguments alternations
    # let llama.cpp satisfy arguments via another tool's branch, dropping
    # required keys (search_web emitted without `limit` despite grammar).
    gbnf = build_tool_gbnf()
    assert "tool-name" not in gbnf
    root_line = next(line for line in gbnf.splitlines() if line.startswith("root ::="))
    alternatives = [part.strip() for part in root_line.split("::=", 1)[1].split("|")]
    assert len(alternatives) == len(TOOL_SCHEMAS)
    for tool in TOOL_SCHEMAS:
        slug = tool.replace("_", "-")
        assert slug + "-call" in alternatives
        assert f'\\"{tool}\\""' in gbnf
        assert f"{slug}-args" in gbnf


def test_gbnf_enum_and_empty_args():
    gbnf = build_tool_gbnf()
    # enum values for read_url_content.mode
    assert '\\"main\\"' in gbnf and '\\"full\\"' in gbnf
    # current_time takes an empty arguments object
    assert 'current-time-args ::= "{" space "}"' in gbnf
