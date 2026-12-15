#!/usr/bin/env python3
"""Tier-8final: Tier-22 minus audit exclusions/extras + Tier-7b repair rows.

Exclusions (2026-12-15 audits, all measured):
- programmatic-if-v1 (144, 87% off-topic), natural_reasoning (347, stubs),
  terminal-programmatic-v1 (80, invented listings), openscad_code (69, CAD,
  never rendered), all creation extras (svg/mermaid/threejs/mpl/frontend/sql/html),
  agentic material rows (28, invented URLs), nanbeige-thinking strata (131, meta-style),
  webinstruct bare-letter (46) + 2 wrong, GSM confirmed-wrong (2323,6166 + review 3584),
  truncated summaries (20), tulu3 exact-sentence violations (7), frontier-math 13856.
Additions: tier7 recovery (273), tier6b-mcq arith+geo-fixed (100-4), tier6b-strict good (46),
longctx already in Tier-22 (160).
Writes data/final_tier8final/ + configs/dataset_tier8final.json. Validate+audit after.
"""
import json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.masked_dataset import expand_rendered_texts  # noqa
from scripts.validate_v8 import normalize, parse_messages  # noqa

BASE22 = ROOT / "data" / "final_tier22"
OUT = ROOT / "data" / "final_tier8final"
CFG_IN = ROOT / "configs" / "dataset_tier22.json"
CFG_OUT = ROOT / "configs" / "dataset_tier8final.json"

def read(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

DROP_SOURCES = {"programmatic-if-v1", "natural_reasoning", "terminal-programmatic-v1",
                "openscad-programmatic-v1", "nanbeige-thinking-v1", "nanbeige-thinking-v2",
                "nanbeige-thinking-v3"}
DROP_SLICES_EXTRA = {"svg_code", "mermaid_code", "openscad_code", "threejs_code",
                     "matplotlib_code", "frontend_code", "sql_code", "html_code"}
# row indices (0-based in Tier-22 train) confirmed wrong formats
DROP_IDX = {2323, 6166, 3584, 13856,
            296, 699, 1856, 3142, 3481, 4994, 5102,
            186, 929, 1085, 1502, 2226, 2369, 2651, 4511, 4790, 5089, 5645, 167, 934, 5050,
            1275, 2881, 3173, 3325, 3415, 4484, 4586, 5224}

def first_prompt(r):
    return normalize(parse_messages(r["text"])[0][1])

t22 = read(BASE22 / "train.jsonl")
kept, dropped = [], Counter()
for idx, r in enumerate(t22):
    src = str(r.get("source") or "")
    sl = str(r.get("slice") or "")
    if idx in DROP_IDX:
        dropped["confirmed_bad_row"] += 1; continue
    if src in DROP_SOURCES:
        dropped[f"source:{src}"] += 1; continue
    if sl in DROP_SLICES_EXTRA:
        dropped[f"slice:{sl}"] += 1; continue
    if src.startswith("agentic") and "material" in r["text"].lower().split("<|im_start|>assistant")[0]:
        dropped["agentic_material"] += 1; continue
    if src == "webinstruct_verified":
        # drop bare single-letter answers
        try:
            ans = r["text"].split("</think>\n\n")[-1].replace("<|im_end|>", "").strip()
        except Exception:
            ans = ""
        if len(ans) == 1 and ans.isalpha():
            dropped["webinstruct_letter"] += 1; continue
    kept.append(r)

seen = {first_prompt(r) for r in kept}
def add(rows, label):
    n0 = len(kept); sk = 0
    for r in rows:
        fp = first_prompt(r)
        if fp in seen:
            sk += 1; continue
        seen.add(fp); kept.append(r)
    print(f"{label}: +{len(kept)-n0} (skipped {sk})"); return sk

sk = 0
sk += add(read(ROOT/"data/tier7_recovery_v1.jsonl"), "tier7_recovery")
# mcq: arith (kind=arith) + geo fixed spelling, drop order kind
mcq = [r for r in read(ROOT/"data/tier6b_mcq_v1.jsonl") if r.get("kind") in ("arith",)]
geo = [r for r in read(ROOT/"data/tier6b_mcq_v1.jsonl") if r.get("kind") == "geo"]
geo_fixed = []
for r in geo:
    r2 = dict(r); r2["text"] = r["text"].replace("Braslia", "Brasilia"); geo_fixed.append(r2)
sk += add(mcq + geo_fixed, "mcq_arith_geo")
# strict good: exact lines/caps/exclamation kinds (exclude word-count fragment kind)
strict_all = read(ROOT/"data/tier6b_strict_v1.jsonl")
strict_good = [r for r in strict_all if r.get("check") in ("exact", "contains") and "code word" not in r["text"]]
sk += add(strict_good, "strict_good")

held = {n: read(BASE22 / f"{n}.jsonl") for n in ("eval", "general", "probe")}
config = json.loads(CFG_IN.read_text(encoding="utf-8"))
sc = Counter(r.get("section") for r in kept)
for s in config["sections"]:
    config["counts"][s] = sc.get(s, 0)
config["counts"]["train"] = len(kept)
config["name"] = "general-4b-dataset-tier8final"
config["tier8final_note"] = (
    "Tier-8final: Tier-22 minus audit exclusions (programmatic-if, natural_reasoning, "
    "terminal-programmatic, openscad/CAD, all creation extras, agentic-material, "
    "nanbeige-thinking strata, webinstruct letters, GSM confirmed-wrong, truncated "
    "summaries, tulu3 sentence violations) + Tier-7b repair rows (273 recovery, "
    "MCQ arith/geo-fixed, strict-good). Held-out copied unchanged."
)
tool_rows = [r for r in kept if r.get("section") == "tools"]
config["tool_slices"] = dict(sorted(Counter(r.get("tool") for r in tool_rows).items()))
config["tool_behavior_slices"] = dict(sorted(Counter(r.get("slice") for r in tool_rows).items()))

OUT.mkdir(parents=True, exist_ok=True)
for name, rows in (("train", kept), *held.items()):
    p = OUT / f"{name}.jsonl"
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {p.relative_to(ROOT)}: {len(rows)} rows")
CFG_OUT.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
masked = len(expand_rendered_texts([r["text"] for r in kept]))
print("dropped:", dict(dropped))
print(json.dumps({"t22": len(t22), "total": len(kept), "masked_examples": masked,
                  "masked_steps": -(-masked // 16) * 2}, indent=2))
