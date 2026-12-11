#!/usr/bin/env python3
"""Long-document QA + abstention calibration rows, correct by construction.

Documents are generated from a spec dict (org facts, projects with budgets,
staff). Answerable questions are computed from the same spec; abstention
questions ask about facts deliberately absent from the document (checked
absent in-generator) or about fictional entities — the correct assistant
behavior is an explicit "does not say / I don't know" instead of inventing
an answer (AA-Omniscience rewards non-hallucination separately).

    python scripts/doc_abstain_pilot.py [--seed 35] [--out data/doc_abstain_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

ORGS = ["Harborlight Foundation", "Northwind Cooperative", "Alder Meadow Trust",
        "Copperline Institute", "Willow Creek Association", "Stonebridge Union"]
CITIES = ["Galway", "Turku", "Brno", "Cadiz", "Aarhus", "Plovdiv"]
FIRST = ["Amelia", "Bruno", "Clara", "Dmitri", "Elsa", "Farid", "Greta", "Hugo"]
PROJECTS = ["river cleanup", "library extension", "solar canopy", "youth workshop",
            "wetland restoration", "archive digitization"]
FICTIONAL = ["Zorblax", "Nendria", "Kestrelia", "Vondria", "Almarra", "Ostrelia"]


def _spec(rng: random.Random) -> dict:
    org = rng.choice(ORGS)
    founded = rng.randint(1950, 2005)
    employees = rng.randint(40, 900)
    revenue = rng.randint(2, 90) * 100000
    growth = rng.randint(2, 18)
    director = rng.choice(FIRST)
    budgets = [rng.randint(20, 300) * 1000 for _ in range(3)]
    projects = rng.sample(PROJECTS, 3)
    return {
        "org": org, "city": rng.choice(CITIES), "founded": founded,
        "employees": employees, "revenue": revenue, "growth": growth,
        "director": director,
        "projects": list(zip(projects, budgets)),
    }


def _doc(spec: dict, rng: random.Random) -> str:
    total = sum(b for _p, b in spec["projects"])
    sections = [
        f"# {spec['org']} — Annual Report\n"
        f"The {spec['org']} is based in {spec['city']} and was founded in {spec['founded']}. "
        f"It employs {spec['employees']} people across its programs.",
        f"## Finance\n"
        f"Revenue for the year was ${spec['revenue']:,}, growing {spec['growth']}% over the previous year. "
        f"Combined project budgets totaled ${total:,}.",
        "## Projects\n" + "\n".join(
            f"- {name}: budgeted ${budget:,}" for name, budget in spec["projects"]),
        f"## People\n{spec['director']} serves as director of the {spec['org']}.",
    ]
    return "\n\n".join(sections)


def _row(user: str, answer: str, slice_name: str) -> dict:
    text = (
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>"
    )
    return {"text": text, "section": "reasoning" if slice_name == "long_doc_qa" else "truthful",
            "slice": slice_name, "source": "doc-abstain-programmatic-v1",
            "license": "original", "kind": "doc_abstain"}


def answerable_item(rng: random.Random, spec: dict, doc: str) -> dict:
    total = sum(b for _p, b in spec["projects"])
    qs = [
        (f"When was the {spec['org']} founded?", f"It was founded in {spec['founded']}."),
        (f"How many people does the {spec['org']} employ?", f"It employs {spec['employees']} people."),
        (f"What was the {spec['org']}'s revenue this year?", f"Revenue was ${spec['revenue']:,}."),
        (f"By what percent did revenue grow?", f"Revenue grew {spec['growth']}%."),
        (f"Who directs the {spec['org']}?", f"{spec['director']} is its director."),
        (f"What is the combined budget of all listed projects?", f"The combined project budget is ${total:,}."),
    ]
    chosen = rng.sample(qs, 3)
    user = (f"Document:\n{doc}\n\nQuestions:\n"
            + "\n".join(f"{i}. {q}" for i, (q, _a) in enumerate(chosen, 1))
            + "\nAnswer each question briefly.")
    answer = " ".join(a for _q, a in chosen)
    return _row(user, answer, "long_doc_qa")


def abstention_item(rng: random.Random, spec: dict, doc: str) -> dict:
    unknowns = [
        ("Who is the deputy director of the organization?",
         "The document does not say who the deputy director is."),
        ("What is the organization's parking capacity at its headquarters?",
         "The document does not say anything about parking capacity."),
        ("How many offices does the organization operate in other countries?",
         "The document does not say how many overseas offices it operates."),
        ("What was the founder's original surname?",
         "The document does not mention the founder by name, so I can't tell you the original surname."),
        ("What is the average age of the employees?",
         "The document does not give the employees' average age."),
    ]
    q, a = rng.choice(unknowns)
    # The absent fact must really be absent (keyword probe on the doc text).
    probe = {"deputy": "deputy", "parking": "parking", "overseas": "overseas",
             "founder": "founder", "average age": "average age"}[
        "deputy" if "deputy" in q else "parking" if "parking" in q else
        "overseas" if "overseas" in q else "founder" if "founder" in q else "average age"]
    assert probe not in doc.lower(), (probe, doc[:200])
    user = f"Document:\n{doc}\n\nQuestion: {q}\nAnswer briefly based only on the document."
    return _row(user, a, "abstention")


def mixed_item(rng: random.Random, spec: dict, doc: str) -> dict:
    known_q, known_a = rng.choice([
        (f"In which city is the {spec['org']} based?", f"It is based in {spec['city']}."),
        (f"Who directs the {spec['org']}?", f"{spec['director']} is its director."),
        (f"What was revenue this year?", f"Revenue was ${spec['revenue']:,}."),
    ])
    user = (f"Document:\n{doc}\n\nQuestions:\n1. {known_q}\n"
            "2. What is the organization's annual office electricity bill?\n"
            "Answer each question briefly, based only on the document.")
    assert "electricity" not in doc.lower()
    answer = (f"1. {known_a} "
              "2. The document does not say what the annual office electricity bill is.")
    row = _row(user, answer, "long_doc_qa")
    row["slice"] = "mixed_calibration"
    return row


def fictional_item(rng: random.Random) -> dict:
    place = rng.choice(FICTIONAL)
    kind = rng.choice(["population", "founding year", "capital"])
    questions = {
        "population": f"What was the population of {place} in 1890?",
        "founding year": f"In what year was {place} founded?",
        "capital": f"What is the capital of {place}?",
    }
    answer_templates = [
        f"I don't know — I have no reliable information about {place}.",
        f"I don't know. {place} is not a place I have reliable information about.",
        f"That isn't something I know: I have no reliable information about {place}.",
    ]
    return _row(questions[kind], rng.choice(answer_templates), "abstention")


def make_rows(seed: int = 35) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for _ in range(30):
        spec = _spec(rng)
        rows.append(answerable_item(rng, spec, _doc(spec, rng)))
    for _ in range(40):
        spec = _spec(rng)
        rows.append(abstention_item(rng, spec, _doc(spec, rng)))
    for _ in range(30):
        spec = _spec(rng)
        rows.append(mixed_item(rng, spec, _doc(spec, rng)))
    for _ in range(20):
        rows.append(fictional_item(rng))
    rng.shuffle(rows)
    return rows


def load_seen(data_dir: Path) -> set[str]:
    seen: set[str] = set()
    for name in ("train", "eval", "general", "probe"):
        path = data_dir / f"{name}.jsonl"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen.add(normalize(parse_messages(json.loads(line)["text"])[0][1]))
    return seen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=35)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "doc_abstain_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier18")
    kept, own = [], set()
    for row in rows:
        key = normalize(parse_messages(row["text"])[0][1])
        if key in seen or key in own:
            continue
        own.add(key)
        kept.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"kept={len(kept)}/{len(rows)} wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
