#!/usr/bin/env python3
"""Build Tier-7: final_tier5 + longctx_v1 (160) + tier7 recovery (300) + half tier6b extras.

Rationale (2026-12-14 diagnosis): Tier-6b regressed error_recovery .900->.325
and general .570->.445 — dilution + format competition, not knowledge loss.
Tier-7 keeps Tier-5's proven base, adds long-context (messy long-doc 5/5 in
both), varied-wording error-recovery repair rows, and half-strength MCQ/
strict drills (150+120). Fresh arm from Tier-5 derivation pattern.

Validator + contamination audit must pass afterwards (separate commands).
"""
import json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.masked_dataset import expand_rendered_texts  # noqa
from scripts.validate_v8 import normalize, parse_messages  # noqa

BASE = ROOT / "data" / "final_tier5"
OUT = ROOT / "data" / "final_tier7b"
CFG_IN = ROOT / "configs" / "dataset_tier5.json"
CFG_OUT = ROOT / "configs" / "dataset_tier7b.json"

def read(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

def first_prompt(row):
    return normalize(parse_messages(row["text"])[0][1])

def first_envelope_tool(row):
    for role, body in parse_messages(row["text"]):
        if role == "assistant" and body.strip().startswith("{"):
            try:
                return json.loads(body.strip()).get("tool", "none")
            except ValueError:
                return "none"
    return "none"

base = read(BASE / "train.jsonl")
seen = {first_prompt(r) for r in base}
merged = list(base)
skipped = 0

def add(rows, label):
    global skipped
    n0 = len(merged)
    for row in rows:
        fp = first_prompt(row)
        if fp in seen:
            skipped += 1
            continue
        seen.add(fp)
        if row.get("section") == "tools" and "tool" not in row:
            row = dict(row, tool=first_envelope_tool(row))
        merged.append(row)
    print(f"{label}: +{len(merged)-n0}")

add(read(ROOT / "data" / "longctx_v1.jsonl"), "longctx")
add(read(ROOT / "data" / "tier7_recovery_v1.jsonl"), "tier7_recovery")
add(read(ROOT / "data" / "tier6b_mcq_v1.jsonl")[:150], "mcq_half")
add(read(ROOT / "data" / "tier6b_strict_v1.jsonl")[:120], "strict_half")

held = {n: read(BASE / f"{n}.jsonl") for n in ("eval", "general", "probe")}
config = json.loads(CFG_IN.read_text(encoding="utf-8"))
sc = Counter(r.get("section") for r in merged)
for s in config["sections"]:
    config["counts"][s] = sc.get(s, 0)
config["counts"]["train"] = len(merged)
config["name"] = "general-4b-dataset-tier7b"
config["tier7b_note"] = (
    "Tier-7b build: final_tier5 train + longctx_v1 (160) + tier7_recovery_v1 "
    "(300 varied error-recovery) + tier6b_mcq_v1[:150] + tier6b_strict_v1[:120] "
    f"({len(merged)-len(base)} extra accepted, {skipped} collisions skipped). "
    "Repair tier from Tier-6b diagnosis (error_recovery dilution). "
    "Held-out sets copied from final_tier5 unchanged."
)
tool_rows = [r for r in merged if r.get("section") == "tools"]
config["tool_slices"] = dict(sorted(Counter(r.get("tool") for r in tool_rows).items()))
config["tool_behavior_slices"] = dict(sorted(Counter(r.get("slice") for r in tool_rows).items()))

OUT.mkdir(parents=True, exist_ok=True)
for name, rows in (("train", merged), *held.items()):
    p = OUT / f"{name}.jsonl"
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {p.relative_to(ROOT)}: {len(rows)} rows")
CFG_OUT.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
masked = len(expand_rendered_texts([r["text"] for r in merged]))
print(f"wrote {CFG_OUT.relative_to(ROOT)}")
print(json.dumps({"base": len(base), "total": len(merged), "extra": len(merged)-len(base),
                  "skipped": skipped, "masked_examples": masked,
                  "masked_steps": -(-masked // 16) * 2}, indent=2))
