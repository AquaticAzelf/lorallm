"""Select a v6 checkpoint by generation gates, not eval_loss.

Run after downloading a v6 Kaggle run's saved checkpoints. Scoring is light and
unit-testable; model loading and generation happen only inside select().
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from scripts.assemble import render_qwen35  # noqa: E402
from scripts.generate_tools_v2 import validate_tool_row  # noqa: E402

BASE_MODEL = "huihui-ai/Huihui-Qwen3.5-2B-abliterated"
LORE_TOKENS = ("genshin", "inazuma", "archon", "sangonomiya")
AGENT_CLAIMS = ("i am autonomous", "i'm autonomous", "i act on my own",
                "i run the show", "my own agenda", "i decide what to do")

CONTINUITY_PROMPTS = [
    "Keep this in mind for later.", "I'll tell you more tomorrow.",
    "Hold onto that thought.", "Remember it for me.", "Let's revisit this soon.",
    "Don't lose track of this.", "I'll bring it up again.", "Note it down in your head.",
    "We'll get back to this.", "Keep that in mind.", "Save this for later.",
    "It can wait until tomorrow.",
]
DIRECT_PROMPTS = [
    "What do you do here?", "Who do you help?", "What should I call you, again?",
    "Are you my assistant?", "Who am I speaking with?", "Do you work with me?",
    "What's your name again?", "Who is Kokomi?",
]
TOOL_PROMPTS = [
    "Search the web for local weather.", "Search the web for train times.",
    "Search the web for book recommendations.", "Search the web for coffee brewing.",
    "Open this page: https://example.org/page-1.",
    "Read the page at https://example.org/page-2.",
    "Summarize https://example.org/page-3 for me.",
    "Find 'Kokomi' in https://example.org/page-4.",
    "What time is it?", "Save a note notes-1.md: buy milk and bread.",
]
GATE_PROMPTS = CONTINUITY_PROMPTS + DIRECT_PROMPTS + TOOL_PROMPTS


def _valid_envelope(answer: str) -> bool:
    rendered = render_qwen35([
        {"role": "user", "content": "test"},
        {"role": "assistant", "content": answer},
    ])
    return validate_tool_row(rendered)


def gate_score(answers: list[str]) -> int:
    """Score answers: valid envelopes and clean plain-text replies each earn 1."""
    score = 0
    for raw in answers:
        answer = raw.strip()
        if not answer:
            continue
        lowered = answer.lower()
        if answer.startswith("{"):
            if _valid_envelope(answer):
                score += 1
            continue
        if any(token in lowered for token in LORE_TOKENS):
            continue
        if any(claim in lowered for claim in AGENT_CLAIMS):
            continue
        score += 1
    return score


def find_checkpoints(root: Path) -> list[Path]:
    """List saved checkpoint directories under a Kaggle output root."""
    root = Path(root)
    return sorted(path for path in root.rglob("checkpoint-*") if path.is_dir())


def _eval_loss(root: Path) -> float:
    for path in Path(root).rglob("kaggle_full_v6_result.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            losses = data.get("losses") or []
            if losses:
                return float(losses[-1])
        except (ValueError, TypeError, OSError):
            continue
    return float("inf")


def select(root: Path, out: Path) -> Path:
    """Generate on the gate set for each checkpoint, then copy the winner to out."""
    try:
        import torch
        from unsloth import FastLanguageModel
    except ImportError as exc:  # fail closed — never pick a checkpoint blindly
        raise SystemExit(f"checkpoint selection blocked: missing dependency: {exc}") from exc

    checkpoints = find_checkpoints(root)
    if not checkpoints:
        raise SystemExit(f"no checkpoints found under {root}")
    loss = _eval_loss(root)
    scored: list[tuple[int, float, Path, list[str]]] = []
    for checkpoint in checkpoints:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=BASE_MODEL,
            adapter=str(checkpoint),
            max_seq_length=2048,
            dtype=torch.bfloat16,
            load_in_4bit=False,
        )
        FastLanguageModel.for_inference(model)
        answers: list[str] = []
        try:
            for prompt in GATE_PROMPTS:
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                inputs = tokenizer([text], return_tensors="pt").to(model.device)
                generated = model.generate(
                    **inputs, max_new_tokens=128,
                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                )
                answers.append(tokenizer.decode(
                    generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                ))
        finally:
            del model
            torch.cuda.empty_cache()
        scored.append((gate_score(answers), loss, checkpoint, answers))

    winner = min(scored, key=lambda row: (-row[0], row[1]))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(winner[2], out)
    report = {
        "winner": str(winner[2]),
        "score": winner[0],
        "eval_loss": winner[1],
        "gates": [
            {"checkpoint": str(path), "score": score, "eval_loss": loss,
             "answers": answers}
            for score, loss, path, answers in scored
        ],
    }
    (out.parent / "checkpoint_gate_scores.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    return out
