"""Tests for scripts/selfgen_pilot.py (pure prompt/verifier logic, no torch)."""

import json

import pytest

from scripts import selfgen_pilot as S
from scripts.tool_schemas import TOOL_SCHEMAS, validate_tool_call
from scripts.validate_v8 import parse_messages

EXPECTED = {
    "tool": "search_web",
    "arguments": {"query": "copper rain chain for a downspout", "limit": 2},
    "required": ["query", "limit"],
}


def test_make_tool_prompts_counts_coverage_and_valid():
    prompts = S.make_tool_prompts(seed=7, per_tool=3)
    assert len(prompts) == 30
    assert {p["tool"] for p in prompts} == set(TOOL_SCHEMAS)
    assert len({p["prompt"] for p in prompts}) == 30
    for p in prompts:
        validate_tool_call({"tool": p["tool"], "arguments": p["arguments"]})


def test_make_tool_prompts_deterministic():
    a = S.make_tool_prompts(seed=11, per_tool=2)
    b = S.make_tool_prompts(seed=11, per_tool=2)
    assert [p["prompt"] for p in a] == [p["prompt"] for p in b]


def test_verify_accepts_exact_and_reordered_query():
    exact = json.dumps({"tool": "search_web", "arguments": {
        "query": "copper rain chain for a downspout", "limit": 2}})
    ok, _ = S.verify_envelope(exact, EXPECTED)
    assert ok
    reordered = json.dumps({"tool": "search_web", "arguments": {
        "query": "downspout copper rain chain for a", "limit": 2}})
    ok, _ = S.verify_envelope(reordered, EXPECTED)
    assert ok


def test_verify_rejects_bad_outputs():
    cases = [
        json.dumps({"tool": "current_time", "arguments": {}}),  # wrong tool
        json.dumps({"tool": "search_web", "arguments": {
            "query": "copper rain chain for a downspout"}}),  # missing limit
        json.dumps({"tool": "search_web", "arguments": {
            "query": "copper rain chain for a downspout", "limit": 3}}),  # wrong limit
        json.dumps({"tool": "search_web", "arguments": {
            "query": "garden hose pipe", "limit": 2}}),  # wrong query
        "Here is the call: " + json.dumps({"tool": "search_web", "arguments": {
            "query": "copper rain chain for a downspout", "limit": 2}}),  # preamble
        "not json at all " * 30,  # too long / not json
        json.dumps({"tool": "fetch_url_contents", "arguments": {
            "query": "copper rain chain for a downspout", "limit": 2}}),  # invented tool
    ]
    for output in cases:
        ok, reason = S.verify_envelope(output, EXPECTED)
        assert not ok, (output, reason)
        assert reason != "ok"


def test_build_row_roundtrips():
    output = json.dumps({"tool": "search_web", "arguments": {
        "query": "copper rain chain for a downspout", "limit": 2}})
    row = S.build_row("Search the web for a copper rain chain for a downspout, "
                      "showing at most 2 results.", output, "search_web")
    messages = parse_messages(row["text"])
    assert [role for role, _ in messages] == ["user", "assistant"]
    body = messages[-1][1]
    envelope = json.loads(body.split("</think>")[-1].strip())
    validate_tool_call(envelope)
    assert row["section"] == "tools" and row["tool"] == "search_web"


def test_render_prompt_ends_with_open_assistant():
    rendered = S.render_prompt("Hello?")
    assert rendered.startswith("<|im_start|>user\nHello?<|im_end|>")
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
