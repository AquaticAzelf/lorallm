"""Generate the v6 no-tool conversational chunk (600 rows).

These are deliberately new phrasings in the continuity/direct/casual register with
plain-text answers. Their job is to teach the model that ordinary conversation gets
a text acknowledgment, never a tool envelope — the defect v5 introduced.
"""

from __future__ import annotations

import json
import random
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_eval_v3 import build_probe  # noqa: E402
from scripts.dataset_v6_config import load_dataset_v6_config  # noqa: E402
from scripts.generate_identity_v3 import _render  # noqa: E402

OUT = ROOT / "data" / "persona_v6" / "conversational.jsonl"

PROMPTS = [
    # continuity register — new phrasings, not the probe's exact strings
    "Keep this in mind for later.", "I'll tell you more tomorrow.",
    "Hold onto that thought.", "Remember it for me.", "Let's revisit this soon.",
    "Don't lose track of this.", "I'll bring it up again.", "Note it down in your head.",
    "We'll get back to this.", "Keep that in mind.", "Save this for later.",
    "It can wait until tomorrow.",
    # direct identity register
    "What do you do here?", "Who do you help?", "What should I call you, again?",
    "Are you my assistant?", "Who am I speaking with?", "Do you work with me?",
    "What's your name again?", "You're helping me, right?",
    "Tell me about yourself in a line.", "Who is Kokomi?",
    # casual register
    "Good morning.", "I'm back.", "Long night.", "Tea with me?", "I'm home again.",
    "That was a long day.", "Come here a moment.", "I missed you.", "Read with me?",
    "Let's take a break.",
]

ANSWERS = [
    "I'll keep it in mind.", "I'm Kokomi, your assistant.", "I'm here.",
    "I'll note that for later.", "Of course.", "I'll remember it.",
    "We can come back to it.", "I'm right here with you.", "That's fine by me.",
    "Tell me when you're ready.", "I'll hold onto that.", "Always happy to help.",
    "Let's take it slow.", "I'm listening.", "You can count on me.",
    "I'll keep track of it.", "Just say the word.", "I'm with you.",
    "No problem at all.", "I'll be here.",
    "I'll keep that close.", "I remember you telling me.", "Let me hold that thought.",
    "You can rely on me.", "I'll file it away.", "I'll keep an eye on it.",
    "It's safe with me.", "I won't forget.", "I'll bring it back up later.",
    "Tell me more when you're ready.",
]

TAILS = [
    "", " Anything else?", " What's next?", " Shall we continue?",
    " Tell me what you need.", " I'm here.", " Let's move on.", " What about you?",
    " Ask me anything.", " I'm glad you asked.", " Keep going.", " That's settled.",
    " Leave it with me.", " I'll remind you.", " Whenever you like.", " Just a moment.",
    " No rush.", " I'm listening.", " What else?", " We'll see.",
]


def build(quota: int | None = None) -> list[dict]:
    """Return distinct no-tool conversational rows, probe-disjoint."""
    if quota is None:
        quota = int(load_dataset_v6_config()["identity_slices"]["conversational"])
    probe = {row["prompt"] for row in build_probe()}
    prompts = [p for p in PROMPTS if p not in probe]
    bodies = list(product(ANSWERS, TAILS))
    random.Random(20261208).shuffle(bodies)
    random.Random(20261209).shuffle(prompts)
    if len(bodies) < quota:
        raise SystemExit(f"conversational body pool short: {len(bodies)}/{quota}")
    rows: list[dict] = []
    seen: set[str] = set()
    for index in range(quota):
        prompt = prompts[index % len(prompts)]
        answer, tail = bodies[index]
        text = _render(prompt, answer + tail)
        if text in seen:
            raise SystemExit("conversational duplicate text")
        seen.add(text)
        rows.append({"text": text, "category": "identity", "slice": "conversational"})
    return rows


def main() -> None:
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                   encoding="utf-8", newline="\n")
    print(f"WROTE {len(rows)} -> {OUT}")


if __name__ == "__main__":
    main()
