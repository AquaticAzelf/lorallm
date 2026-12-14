#!/usr/bin/env python3
"""Tier-7 extras: varied-wording error_recovery variants (schema-correct).

Diagnosis (2026-12-14): Tier-6b error_recovery .900->.325 — single rigid
template diluted; model emits fresh envelope/loops instead of recovery.
Fix: same skill, many phrasings + every tool, unique prompts.
Argument shapes follow scripts/tool_schemas.py exactly.
Writes data/tier7_recovery_v1.jsonl
"""
import json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rng = random.Random(20261214)

TOPICS = ["cotton apron","garden hose","bike pump","wool blanket","desk lamp","trail shoes",
          "coffee beans","winter jacket","phone case","yoga mat","desk plant","water bottle",
          "toolbox set","board game","notebook refill","running socks","skincare set","dog leash"]
HOSTS = ["example.org","harbor.example","garden.example","market.example","trail.example"]
PAGES = ["catalog","guide","post","item","manual","listing"]
NOTES = ["garden plan","music practice log","trip checklist","book list","meal notes","gift ideas",
         "home repairs","work log"]
FACTS = ["I prefer quiet hotels","my dog is named Biscuit","I take the train on Tuesdays",
         "my bike color is blue","I prefer window seats","my passport expires in 2029"]
OBJECTIVES = ["repair options","price details","delivery times","main features","size chart","warranty terms"]

ERRORS = [
    "Tool result: error - timeout. No data was returned.",
    "Tool result: error - connection refused. No data was returned.",
    "Tool result: error - HTTP 404. No data was returned.",
    "Tool result: error - rate limited. No data was returned.",
]
RECOVERIES = [
    "That call failed, so I don't have the result. Next step: retry with a shorter query.",
    "The call failed, so no result came back. Next step: try again with a simpler request.",
    "That didn't work — the tool returned an error and no data. Next step: retry with a shorter query.",
    "No result came back from that call because it errored. Next step: try a different source.",
    "The tool call failed, so I can't show you the result. Next step: retry with a shorter query.",
    "That call errored and returned nothing. Next step: try again, or ask me to search differently.",
]

def make(i):
    """Deterministic unique row i (0..299)."""
    tool = ["search_web","web_fetch","read_url_content","find_text_in_url_content",
            "summarize_url_content","notes_read","notes_write","memory_recall",
            "memory_remember","current_time"][i % 10]
    topic = TOPICS[i % len(TOPICS)]
    host = HOSTS[(i // 10) % len(HOSTS)]
    page = PAGES[(i // 50) % len(PAGES)]
    url = f"https://{host}/{page}-{i}"
    err = ERRORS[(i // 10) % len(ERRORS)]
    rec = RECOVERIES[i % len(RECOVERIES)]
    if tool == "search_web":
        args = {"query": f"{topic} {i}", "limit": 1 + (i % 3)}
        req = f"Search the web for {topic} {i}, limit {args['limit']}."
    elif tool == "web_fetch":
        args = {"url": url}
        req = f"Download the content of {url}."
    elif tool == "read_url_content":
        args = {"url": url, "mode": "main" if i % 2 == 0 else "full"}
        req = f"Read the page at {url} in {args['mode']} mode."
    elif tool == "find_text_in_url_content":
        args = {"url": url, "query": topic}
        req = f"Find the phrase '{topic}' on the page at {url}."
    elif tool == "summarize_url_content":
        obj = OBJECTIVES[i % len(OBJECTIVES)]
        args = {"url": url, "objective": obj}
        req = f"Please read {url} and summarize it, focusing on {obj}."
    elif tool == "notes_read":
        name = NOTES[i % len(NOTES)]
        args = {"name": name}
        req = f"Open my note called {name}."
    elif tool == "notes_write":
        name = NOTES[i % len(NOTES)]
        content = f"Reminder {i}: check {topic} this week."
        args = {"name": name, "content": content}
        req = f"Save a note named '{name}' with this content: {content}"
    elif tool == "memory_recall":
        q = f"what I remember about item {i}"
        args = {"query": q}
        req = f"Recall {q}."
    elif tool == "memory_remember":
        fact = FACTS[i % len(FACTS)] + f" (ref {i})"
        args = {"fact": fact}
        req = f"Remember this fact: {fact}"
    else:
        args = {}
        req = f"Please tell me the current time (request {i})."
    text = (
        f"<|im_start|>user\n{req}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        f"{json.dumps({'tool': tool, 'arguments': args})}<|im_end|>\n"
        f"<|im_start|>user\n{err}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{rec}<|im_end|>"
    )
    return {"text": text, "section": "tools", "slice": "error_recovery",
            "source": "tier7-recovery-programmatic-v1", "license": "original",
            "tool": tool, "category": "tool_calls"}

rows = [make(i) for i in range(300)]
# validate every envelope against canonical schemas
import sys
sys.path.insert(0, str(ROOT))
from scripts.tool_schemas import validate_tool_call
for r in rows:
    # assistant envelope is the first JSON body
    seg = r["text"].split("<think>\n\n</think>\n\n")[1].split("<|im_end|>")[0]
    validate_tool_call(json.loads(seg))
    assert any(rec in r["text"] for rec in RECOVERIES)

out = ROOT / "data" / "tier7_recovery_v1.jsonl"
with out.open("w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
print(f"wrote {out} ({len(rows)} rows, schema-valid)")
