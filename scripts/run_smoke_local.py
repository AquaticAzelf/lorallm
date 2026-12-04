"""Executable 200-step local smoke run from ``configs/smoke_local.json``.

This is the local training runner for Step 4 gate 4. It fails *honestly* when
``torch`` or ``unsloth`` is absent (exit 2) and writes no result file: gate 4
remains closed and no Kaggle submission is permitted. A result file is written
only when the run completes and every pinned check passes.

Run from the workspace root::

    python scripts/run_smoke_local.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "smoke_local.json"
RESULT_PATH = ROOT / "data" / "smoke_local_result.json"
TEMPLATE_PATH = ROOT / "scripts" / "qwen35_chat_template.jinja"

BLOCKED_EXIT = 2
FAILED_EXIT = 1
BLOCKER = "GATE 4 REMAINS CLOSED. No Kaggle submission is permitted."


def dependency_status(find_spec=None) -> dict:
    """Report availability of the two required training dependencies."""
    finder = find_spec if find_spec is not None else importlib.util.find_spec
    return {name: finder(name) is not None for name in ("torch", "unsloth")}


def row_to_text(row: dict, template, enable_thinking: bool, eos_token: str) -> str:
    """Return the rendered text for a row, accepting messages or pre-rendered text."""
    if "messages" in row:
        if template is None:
            raise ValueError("a template is required for a messages row")
        text = template.render(
            messages=row["messages"],
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
            add_vision_id=False,
            tools=None,
        )
        if text.endswith("\n"):
            text = text[:-1]
        if text != row.get("text"):
            raise RuntimeError("rendered text does not match pinned template")
    else:
        text = row.get("text")
    if not isinstance(text, str) or not text:
        raise RuntimeError("row has neither messages nor text")
    if not text.endswith(eos_token):
        raise RuntimeError("pinned EOS missing from rendered text")
    return text


def load_config(path: str | Path | None = None) -> dict:
    cfg = json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))
    if cfg.get("max_steps") != 200:
        raise ValueError("smoke config must pin max_steps=200")
    if cfg.get("fail_on_any_error") is not True:
        raise ValueError("smoke config must pin fail_on_any_error=true")
    if cfg.get("load_in_4bit") is not False or cfg.get("load_in_8bit") is not False:
        raise ValueError("QLoRA is forbidden in the smoke run")
    return cfg


def loss_is_decreasing(values) -> bool:
    """Strict decrease over a logged loss window; finite inputs required."""
    if len(values) < 2:
        return False
    values = [float(value) for value in values]
    if not all(math.isfinite(value) for value in values):
        return False
    return values[-1] < values[0]


def run_smoke(cfg: dict) -> dict:
    """Run the pinned 200-step smoke training and return a verified result."""
    import torch
    from jinja2 import Environment
    from trl import SFTConfig, SFTTrainer
    from datasets import Dataset
    from unsloth import FastLanguageModel

    eos_token = "<|im_end|>"

    def require(condition, message):
        if not condition:
            raise RuntimeError(message)

    require(cfg["fail_on_any_error"] is True, "fail_on_any_error must be true")

    with (ROOT / cfg["dataset"]).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()][: cfg["max_steps"]]
    require(len(rows) == cfg["max_steps"], "need 200 train rows")

    env = Environment(autoescape=False)
    env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(
        RuntimeError(message)
    )
    template = env.from_string(TEMPLATE_PATH.read_text(encoding="utf-8"))
    rendered = [
        row_to_text(row, template, cfg["enable_thinking"], eos_token) for row in rows
    ]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"],
        max_seq_length=cfg["max_seq_length"],
        dtype=getattr(torch, cfg["dtype"]),
        load_in_4bit=cfg["load_in_4bit"],
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_rank"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth" if cfg["gradient_checkpointing"] else False,
        random_state=cfg["seed"],
    )

    tokenizer.truncation_side = cfg["truncation_side"]
    train_dataset = Dataset.from_list([{"text": text} for text in rendered])
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=cfg["max_seq_length"],
            packing=False,
            per_device_train_batch_size=cfg["per_device_train_batch_size"],
            gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
            warmup_steps=cfg["warmup_steps"],
            max_steps=cfg["max_steps"],
            learning_rate=cfg["learning_rate"],
            logging_steps=cfg["logging_steps"],
            optim=cfg["optim"],
            seed=cfg["seed"],
            gradient_checkpointing=cfg["gradient_checkpointing"],
            save_steps=cfg["save_steps"],
            output_dir=str(ROOT / "data" / "smoke_trainer"),
            report_to="none",
        ),
    )

    oom_seen = False
    oom_message = ""
    try:
        trainer.train()
    except torch.cuda.OutOfMemoryError as exc:
        oom_seen = True
        oom_message = str(exc)
    require(not oom_seen, "CUDA out of memory: " + oom_message)

    losses = [float(row["loss"]) for row in trainer.state.log_history if "loss" in row]
    require(len(losses) >= 2, "need at least two logged losses")
    require(all(math.isfinite(value) for value in losses), "non-finite loss")
    require(loss_is_decreasing(losses), "loss did not decrease")

    adapter_dir = ROOT / "data" / "smoke_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    require((adapter_dir / "adapter_config.json").is_file(), "adapter_config.json missing")

    checks = {
        "no_oom": not oom_seen,
        "template_parses": len(rendered) == cfg["max_steps"],
        "eos_present": all(text.endswith(eos_token) for text in rendered),
        "loss_finite": all(math.isfinite(value) for value in losses),
        "loss_decreasing": loss_is_decreasing(losses),
        "adapter_saved": (adapter_dir / "adapter_config.json").is_file(),
    }
    require(all(checks.values()), "one or more smoke checks failed")
    return {
        "name": cfg["name"],
        "ok": True,
        "max_steps": cfg["max_steps"],
        "losses": losses,
        "checks": checks,
        "adapter_dir": str(adapter_dir),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--result", type=Path, default=RESULT_PATH)
    args = parser.parse_args(argv)

    status = dependency_status()
    missing = [name for name, available in status.items() if not available]
    if missing:
        print("SMOKE BLOCKED: missing required dependencies: " + ", ".join(missing))
        print(BLOCKER)
        raise SystemExit(BLOCKED_EXIT)

    cfg = load_config(args.config)
    try:
        result = run_smoke(cfg)
    except Exception as exc:
        print(f"SMOKE FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(BLOCKER, file=sys.stderr)
        raise SystemExit(FAILED_EXIT)

    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"SMOKE PASS: {args.result} (steps={result['max_steps']}, "
          f"checks={result['checks']})")


if __name__ == "__main__":
    main()
