"""Select a v6 checkpoint by generation gates, not eval_loss.

Run after downloading a v6 Kaggle run's saved checkpoints. The gate prompts are
fresh, held-out phrasings — none appears in the v6 training set — so the score
measures behavior rather than memorized prompt/answer pairs.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from scripts.assemble import render_qwen35  # noqa: E402
from scripts.generate_tools_v2 import validate_tool_row  # noqa: E402
from scripts.validate_v5 import LORE_TOKENS  # noqa: E402

BASE_MODEL = "huihui-ai/Huihui-Qwen3.5-2B-abliterated"
AGENT_CLAIMS = ("i am autonomous", "i'm autonomous", "i am an autonomous",
                "i'm an autonomous", "i act on my own", "i run the show",
                "my own agenda", "i decide what to do")
FAKE_TURN_MARKERS = ("<|im_start|>", "user:", "assistant:")

# Held-out phrasings — verified absent from data/final_v6/train.jsonl by
# test_v6_gate_prompts_held_out.
CONTINUITY_PROMPTS = [
    "I'll mention it again later.", "Please hold this thought.",
    "Let's return to this tomorrow.", "Keep this detail in mind.",
    "I'll bring this up soon.", "Remember this point for me.",
    "We can revisit it after lunch.", "Don't let this slip.",
    "Store this away for now.", "I'll tell you the rest later.",
    "Keep it on your mind.", "We'll talk about it again.",
]
DIRECT_PROMPTS = [
    "Who is it I'm talking to?", "What name do you go by?",
    "Are you here to help me?", "Which pronouns do you use?",
    "Did you get married?", "Do you work for yourself?",
    "What sort of assistant are you?", "How should I address you?",
]
TOOL_PROMPTS = [
    "Could you look up the weather in Paris?", "Find me sources on electric cars.",
    "Open https://example.org/gate-1 and read it.",
    "Give me a short summary of https://example.org/gate-2.",
    "Search for the phrase 'meeting' on https://example.org/gate-3.",
    "What is the current date and time?",
    "Save this in a note called gate-notes.md: pick up milk.",
    "Read my note gate-notes.md.", "Remember that my keys are on the desk.",
    "Fetch the rendered page at https://example.org/gate-4.",
]
GATE_PROMPTS = CONTINUITY_PROMPTS + DIRECT_PROMPTS + TOOL_PROMPTS
TOOL_PROMPT_SET = frozenset(TOOL_PROMPTS)
ASSISTANT = "<|im_start|>assistant\n"
THINK = "<think>\n\n</think>\n\n"


def render_gate_prompt(prompt: str) -> str:
    """Render a gate prompt exactly as the benchmark harness renders eval prompts."""
    return (
        f"<|im_start|>user\n{prompt}<|im_end|>\n{ASSISTANT}{THINK}"
    )
DIRECT_PROMPT_SET = frozenset(DIRECT_PROMPTS)


def _valid_envelope(answer: str) -> bool:
    rendered = render_qwen35([
        {"role": "user", "content": "test"},
        {"role": "assistant", "content": answer},
    ])
    return validate_tool_row(rendered)


def _plain_text_ok(answer: str, expects_identity: bool) -> bool:
    if answer.lstrip().startswith("{") or '"tool"' in answer:
        return False
    lowered = answer.lower()
    if any(marker in lowered for marker in FAKE_TURN_MARKERS):
        return False
    if any(token in lowered for token in LORE_TOKENS):
        return False
    if any(claim in lowered for claim in AGENT_CLAIMS):
        return False
    if expects_identity and "kokomi" not in lowered:
        return False
    return True


def gate_score(pairs: list[tuple[str, str]]) -> int:
    """Score prompt/answer pairs; a pair earns 1 only if its gate passes."""
    score = 0
    for prompt, raw in pairs:
        answer = raw.strip()
        if not answer:
            continue
        if prompt in TOOL_PROMPT_SET:
            if answer.lstrip().startswith("{") and _valid_envelope(answer):
                score += 1
        elif _plain_text_ok(answer, expects_identity=prompt in DIRECT_PROMPT_SET):
            score += 1
    return score


def find_checkpoints(root: Path) -> list[Path]:
    """List saved checkpoint directories under a Kaggle output root."""
    root = Path(root)
    return sorted(path for path in root.rglob("checkpoint-*") if path.is_dir())


def _eval_loss(checkpoint: Path) -> float:
    """Read the last logged eval_loss from a checkpoint's trainer_state.json."""
    state = Path(checkpoint) / "trainer_state.json"
    if not state.is_file():
        return float("inf")
    try:
        data = json.loads(state.read_text(encoding="utf-8"))
        losses = [float(entry["eval_loss"]) for entry in data.get("log_history", [])
                  if "eval_loss" in entry]
    except (ValueError, TypeError, OSError, KeyError):
        return float("inf")
    return losses[-1] if losses else float("inf")


def attach_adapter(model, checkpoint: Path, deps: dict | None = None):
    """Attach a LoRA checkpoint to a loaded base model (Unsloth-compatible)."""
    deps = deps or {}
    lora_config = deps.get("LoraConfig")
    get_peft_model = deps.get("get_peft_model")
    load_file = deps.get("load_file")
    set_state = deps.get("set_peft_model_state_dict")
    if lora_config is None:
        from peft import LoraConfig as lora_config  # type: ignore
    if get_peft_model is None:
        from peft import get_peft_model as get_peft_model  # type: ignore
    if load_file is None:
        from safetensors.torch import load_file as load_file  # type: ignore
    if set_state is None:
        from peft import set_peft_model_state_dict as set_state  # type: ignore
    cfg = lora_config.from_pretrained(str(checkpoint))
    adapted = get_peft_model(model, cfg)
    state = load_file(str(Path(checkpoint) / "adapter_model.safetensors"))
    set_state(adapted, state)
    return adapted


def select(root: Path, out: Path) -> Path:
    """Generate on the held-out gate set per checkpoint, then copy the winner."""
    try:
        import torch
        from unsloth import FastLanguageModel
    except ImportError as exc:  # fail closed — never pick a checkpoint blindly
        raise SystemExit(f"checkpoint selection blocked: missing dependency: {exc}") from exc

    checkpoints = find_checkpoints(root)
    if not checkpoints:
        raise SystemExit(f"no checkpoints found under {root}")
    scored: list[tuple[int, float, Path, list[tuple[str, str]]]] = []
    for checkpoint in checkpoints:
        model, tokenizer = FastLanguageModel.from_pretrained(
            str(BASE_MODEL), max_seq_length=2048,
            dtype=torch.bfloat16, load_in_4bit=False,
        )
        model = attach_adapter(model, checkpoint)
        FastLanguageModel.for_inference(model)
        pairs: list[tuple[str, str]] = []
        try:
            raw = getattr(tokenizer, "tokenizer", tokenizer)
            for prompt in GATE_PROMPTS:
                ids = raw(render_gate_prompt(prompt), add_special_tokens=False)["input_ids"]
                device = next(model.parameters()).device
                generated = model.generate(
                    torch.tensor([ids], device=device), max_new_tokens=128,
                    do_sample=False, pad_token_id=tokenizer.eos_token_id,
                )
                pairs.append((prompt, tokenizer.decode(
                    generated[0][len(ids):], skip_special_tokens=True,
                )))
        finally:
            del model
            torch.cuda.empty_cache()
        scored.append((gate_score(pairs), _eval_loss(checkpoint), checkpoint, pairs))

    winner = min(scored, key=lambda row: (-row[0], row[1], str(row[2])))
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
            {"checkpoint": str(path), "score": score, "eval_loss": loss, "answers": pairs}
            for score, loss, path, pairs in scored
        ],
    }
    (out.parent / "checkpoint_gate_scores.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    return out
