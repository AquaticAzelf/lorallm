#!/usr/bin/env python3
"""Mermaid diagram pilot rows: diagrams correct by construction.

Flowcharts (linear chain + decision branch), sequence diagrams, and pie
charts generated from explicit specs in the prompt; every row is
re-verified structurally (diagram type, node/edge/message counts and
labels against the spec) before writing.

    python scripts/mermaid_pilot.py [--seed 17] [--out data/mermaid_v1.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_v8 import normalize, parse_messages  # noqa: E402

STEPS = [
    ["Start", "Enter order", "Check stock", "Take payment", "Pack box", "Ship", "Done"],
    ["Wake up", "Make tea", "Open laptop", "Read mail", "Write report", "Send report"],
    ["Collect wood", "Sharpen axe", "Chop logs", "Stack wood", "Clean up"],
    ["Open book", "Read chapter", "Take notes", "Review notes", "Close book"],
    ["Buy ticket", "Board train", "Find seat", "Enjoy ride", "Arrive"],
]
ACTORS = ["User", "App", "Database", "Cache", "Logger"]
MESSAGES = [
    "sends a request", "validates input", "saves record", "returns result",
    "logs the event", "checks cache", "fetches data",
]


def _flowchart(rng: random.Random) -> tuple[str, str, dict]:
    steps = rng.choice(STEPS)[: rng.randint(4, 6)]
    decision = "In stock?"
    prompt = (f"Create a Mermaid flowchart of this process: {' -> '.join(steps)}. "
              f"Include a decision step '{decision}' after the second step, branching Yes to the next step and No to a 'Stop' end node. "
              "Reply with only Mermaid code in a ```mermaid block.")
    lines = ["flowchart TD"]
    for i, label in enumerate(steps):
        lines.append(f'    S{i}["{label}"]')
    lines.append(f'    D{{"{decision}"}}')
    lines.append('    X["Stop"]')
    for i in range(len(steps) - 1):
        if i == 1:
            lines.append(f"    S{i} --> D")
            lines.append(f"    D -->|Yes| S{i + 1}")
            lines.append("    D -->|No| X")
        else:
            lines.append(f"    S{i} --> S{i + 1}")
    code = "\n".join(lines)
    return prompt, code, {"kind": "flowchart", "steps": steps}


def _sequence(rng: random.Random) -> tuple[str, str, dict]:
    actors = rng.sample(ACTORS, 3)
    msgs = rng.sample(MESSAGES, 3)
    prompt = (f"Create a Mermaid sequence diagram between {actors[0]}, {actors[1]}, and {actors[2]} "
              f"where {actors[0]} {msgs[0]} {actors[1]}, then {actors[1]} {msgs[1]} {actors[2]}, "
              f"then {actors[2]} {msgs[2]} {actors[0]}. Reply with only Mermaid code in a ```mermaid block.")
    code = "\n".join([
        "sequenceDiagram",
        f"    participant {actors[0]}",
        f"    participant {actors[1]}",
        f"    participant {actors[2]}",
        f"    {actors[0]}->>{actors[1]}: {msgs[0]}",
        f"    {actors[1]}->>{actors[2]}: {msgs[1]}",
        f"    {actors[2]}->>{actors[0]}: {msgs[2]}",
    ])
    return prompt, code, {"kind": "sequence", "actors": actors, "messages": msgs}


def _pie(rng: random.Random) -> tuple[str, str, dict]:
    labels = rng.sample(["Apples", "Oranges", "Pears", "Plums", "Figs"], rng.randint(3, 4))
    values = [rng.randint(5, 40) for _ in labels]
    data_text = ", ".join(f"{label}={value}" for label, value in zip(labels, values))
    prompt = (f"Create a Mermaid pie chart titled 'Fruit share' for this data: {data_text}. "
              "Reply with only Mermaid code in a ```mermaid block.")
    lines = ['pie title Fruit share']
    lines += [f'    "{label}" : {value}' for label, value in zip(labels, values)]
    spec = {"kind": "pie", "data": dict(zip(labels, values))}
    return prompt, "\n".join(lines), spec


BUILDERS = [(_flowchart, 40), (_sequence, 30), (_pie, 30)]


def verify_mermaid(code: str, spec: dict) -> bool:
    if spec["kind"] == "flowchart":
        if not code.startswith("flowchart TD"):
            return False
        if code.count("-->") != len(spec["steps"]) + 1:
            return False
        return all(label in code for label in spec["steps"])
    if spec["kind"] == "sequence":
        if not code.startswith("sequenceDiagram"):
            return False
        arrows = re.findall(r"->>", code)
        return len(arrows) == 3 and all(m in code for m in spec["messages"])
    if spec["kind"] == "pie":
        if not code.startswith("pie title"):
            return False
        for label, value in spec["data"].items():
            if f'"{label}" : {value}' not in code:
                return False
        return True
    return False


def make_rows(seed: int = 17) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for builder, count in BUILDERS:
        for _ in range(count):
            prompt, code, spec = builder(rng)
            assert verify_mermaid(code, spec), code[:150]
            text = (
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n```mermaid\n{code}\n```<|im_end|>"
            )
            rows.append({"text": text, "section": "general", "slice": "mermaid_code",
                         "source": "mermaid-programmatic-v1", "license": "original", "kind": "mermaid"})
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
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "mermaid_v1.jsonl")
    args = ap.parse_args(argv)

    rows = make_rows(args.seed)
    seen = load_seen(ROOT / "data" / "final_tier10")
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
