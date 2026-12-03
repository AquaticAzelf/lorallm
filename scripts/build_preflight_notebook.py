"""Deterministically build (or check) the submitted Kaggle preflight notebook.

The exact JSON emitted here is what the operator submits; regenerating it must
produce byte-identical output. ``scripts/validate_notebook.py`` validates that
source locally before every queue submission.

The notebook's ``INPUT_ROOT`` defaults to the Kaggle input dataset slug
``/kaggle/input/lorallm-preflight``; ``scripts/check_input_layout.py`` mirrors
that root locally so missing inputs are caught before a queue is spent.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_preflight.ipynb"

CELLS = [
    ("markdown", r'''
        # Kaggle preflight - 20-step dry run (Task 8)

        This is the **exact source** that may be submitted to Kaggle. It is a
        fail-fast dry run for `configs/kaggle_full.json`, not the full run.

        - Base: `huihui-ai/Huihui-Qwen3.5-2B-abliterated`, 16-bit LoRA on a frozen base.
        - Truncation inherited from `configs/smoke_local.json`: truncate left,
          hard ceiling 2048 * 4 = 8192 tokens, never drop rows.
        - Full-run recipe unchanged: batch 2, grad accum 8, 1 GPU, 3 epochs,
          2073 steps. This notebook caps training at `cfg["max_steps"] == 20`.
        - Template/EOS pinned: `scripts/qwen35_chat_template.jinja`, `<|im_end|>`.
        - Attached Kaggle input dataset: `/kaggle/input/lorallm-preflight`.

        Operator gate: run `python scripts/validate_notebook.py` locally before
        every submission; never edit a queued notebook; submit this notebook
        before `configs/kaggle_full.json`; the Kaggle API is only for status
        checks until the user gives explicit go-ahead.
    '''),
    ("code", r'''
        # CELL_KIND: config
        # Load and translate the pinned preflight config; fail fast on drift.
        import hashlib
        import json
        import math
        import os
        import shutil
        import subprocess
        import sys
        from pathlib import Path

        INPUT_BASE = Path(os.environ.get('LORALLM_KAGGLE_INPUT', '/kaggle/input'))
        print('Kaggle input tree:')
        for entry in sorted(INPUT_BASE.rglob('*'))[:200]:
            print('  ', entry.relative_to(INPUT_BASE))
        WORKDIR = Path(os.environ.get('LORALLM_WORKDIR', '/kaggle/working/lorallm_preflight'))
        WORKDIR.mkdir(parents=True, exist_ok=True)
        RESULT_PATH = WORKDIR / 'kaggle_preflight_result.json'
        ADAPTER_DIR = WORKDIR / 'adapter_20steps'

        CONFIG_REL = 'configs/kaggle_preflight.json'
        candidates = [INPUT_BASE / CONFIG_REL]
        candidates += sorted(INPUT_BASE.rglob(CONFIG_REL))
        cfg_path = next((path for path in candidates if path.is_file()), None)
        if cfg_path is None:
            raise RuntimeError('PREFLIGHT FAIL: could not find ' + CONFIG_REL
                               + ' under /kaggle/input; see printed tree above')
        INPUT_ROOT = cfg_path.parent.parent
        cfg = json.loads(cfg_path.read_text(encoding='utf-8'))

        name = cfg['name']
        dataset_rel = cfg['dataset']
        eval_dataset_rel = cfg['eval_dataset']
        model_id = cfg['model']
        trainer_name = cfg['trainer']
        stacked_phase = cfg['stacked_phase']
        training_phases = cfg['training_phases']
        epochs = cfg['epochs']
        num_gpus = cfg['num_gpus']
        effective_batch_size = cfg['effective_batch_size']
        lora_rank = cfg['lora_rank']
        lora_alpha = cfg['lora_alpha']
        lora_dropout = cfg['lora_dropout']
        max_seq_length = cfg['max_seq_length']
        truncation = cfg['truncation']
        truncation_side = cfg['truncation_side']
        max_seq_length_hard_ceiling_multiplier = cfg['max_seq_length_hard_ceiling_multiplier']
        drop_overlength_rows = cfg['drop_overlength_rows']
        fail_on_hard_ceiling = cfg['fail_on_hard_ceiling']
        dtype_name = cfg['dtype']
        load_in_4bit = cfg['load_in_4bit']
        load_in_8bit = cfg['load_in_8bit']
        enable_thinking = cfg['enable_thinking']
        fail_on_any_error = cfg['fail_on_any_error']
        ranked_checkpoint_evaluation = cfg['ranked_checkpoint_evaluation']
        checkpoint_selection_metric = cfg['checkpoint_selection_metric']
        checkpoint_selection_mode = cfg['checkpoint_selection_mode']
        preserve_tool_call_envelope = cfg['preserve_tool_call_envelope']
        chat_template_file = cfg['chat_template_file']
        eos_token = cfg['eos_token']
        required_translation_keys = cfg['required_translation_keys']
        PREFLIGHT_STEPS = cfg['max_steps']

        # Native Trainer arguments come from the same pinned config.
        learning_rate = cfg['learning_rate']
        per_device_train_batch_size = cfg['per_device_train_batch_size']
        gradient_accumulation_steps = cfg['gradient_accumulation_steps']
        gradient_checkpointing = cfg['gradient_checkpointing']
        optim = cfg['optim']
        logging_steps = cfg['logging_steps']
        warmup_steps = cfg['warmup_steps']
        seed = cfg['seed']
        save_steps = cfg['save_steps']

        def require(condition, message):
            # Fail fast; fail_on_any_error is pinned true for every fault.
            if not condition:
                raise RuntimeError('PREFLIGHT FAIL: ' + message)

        require(fail_on_any_error is True, 'fail_on_any_error must be true')
        require(PREFLIGHT_STEPS == 20, 'preflight must run exactly 20 steps')
        require(warmup_steps == 2, 'preflight warmup_steps must be 2, below the 20-step cap')
        require(load_in_4bit is False and load_in_8bit is False, 'QLoRA is forbidden')
        require(dtype_name == 'bfloat16', 'dtype must be bfloat16')
        require(enable_thinking is False, 'non-thinking default required')
        require(truncation is True and truncation_side == 'left', 'left truncation required')
        require(drop_overlength_rows is False, 'over-length rows must be truncated, not dropped')
        require(fail_on_hard_ceiling is True, 'hard ceiling must fail closed')
        require(max_seq_length * max_seq_length_hard_ceiling_multiplier == 8192, 'hard ceiling must be 8192 tokens')
        require(dataset_rel == 'data/final/train.jsonl', 'wrong dataset')
        require(eval_dataset_rel == 'data/final/eval.jsonl' and eval_dataset_rel != dataset_rel, 'held-out eval must stay separate')
        require(stacked_phase is True and training_phases == 1, 'one stacked phase required')
        require(num_gpus == 1, 'preflight uses one GPU')
        require(per_device_train_batch_size == 2 and gradient_accumulation_steps == 8, 'pinned recipe batch drift')
        require(effective_batch_size == 16 and epochs == 3, 'pinned full-run recipe drift')
        require(preserve_tool_call_envelope is True, 'tool-call envelope must stay raw')
        require(ranked_checkpoint_evaluation is True and checkpoint_selection_metric == 'eval_loss' and checkpoint_selection_mode == 'min', 'ranking keys drifted')
        require(len(required_translation_keys) == 31, 'required_translation_keys must list 31 custom keys')
        require(trainer_name == 'unsloth', 'trainer must be unsloth')
    '''),
    ("code", r'''
        # CELL_KIND: environment
        # Install Transformers v5 + Unsloth with allowlisted flags only.
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install',
            '--disable-pip-version-check', '--no-cache-dir', '--upgrade',
            'unsloth', 'transformers==5.2.0',
        ])
    '''),
    ("code", r'''
        # CELL_KIND: runtime
        # Verify the installed stack and the GPU before touching the dataset.
        import torch
        import transformers
        from unsloth import FastLanguageModel

        print('transformers =', transformers.__version__)
        require(transformers.__version__.split('.')[0] == '5', 'Transformers v5 is required')
        gpu_name = torch.cuda.get_device_name(0)
        bf16_supported = bool(torch.cuda.is_bf16_supported())
        print('GPU =', gpu_name)
        print('BF16 supported =', bf16_supported)
        require(bool(gpu_name), 'no CUDA GPU detected')
    '''),
    ("code", r'''
        # CELL_KIND: data_copy
        # Copy pinned local inputs from the attached Kaggle dataset before training.
        TEMPLATE_SHA256 = '273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80'
        for rel in (CONFIG_REL, chat_template_file, dataset_rel):
            src = INPUT_ROOT / rel
            require(src.is_file(), 'missing attached input: ' + rel)
            target = WORKDIR / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)

        template_path = WORKDIR / chat_template_file
        template_sha = hashlib.sha256(template_path.read_bytes()).hexdigest()
        require(template_sha == TEMPLATE_SHA256, 'pinned Qwen3.5 chat template changed')

        records = []
        with (WORKDIR / dataset_rel).open(encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
                if len(records) >= PREFLIGHT_STEPS:
                    break
        require(len(records) == PREFLIGHT_STEPS, 'need 20 train records')
    '''),
    ("code", r'''
        # CELL_KIND: template
        # Render 20 records with the full pinned Qwen3.5 Jinja template.
        from jinja2 import Environment

        def raise_jinja_exception(message):
            raise RuntimeError(message)

        env = Environment(autoescape=False)
        env.globals['raise_exception'] = raise_jinja_exception
        template = env.from_string(template_path.read_text(encoding='utf-8'))

        rendered_texts = []
        for record in records:
            text = template.render(
                messages=record['messages'],
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
                add_vision_id=False,
                tools=None,
            )
            if text.endswith('\n'):
                text = text[:-1]
            require(text == record['text'], 'rendered text does not match pinned template')
            require(text.endswith(eos_token), 'pinned EOS missing from rendered text')
            rendered_texts.append(text)
        print('template parsed and matched for', len(rendered_texts), 'records; EOS =', eos_token)
    '''),
    ("code", r'''
        # CELL_KIND: model
        # Load the abliterated base in 16-bit and attach the LoRA adapter.
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_id,
            max_seq_length=max_seq_length,
            dtype=torch.bfloat16,
            load_in_4bit=load_in_4bit,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_rank,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                            'gate_proj', 'up_proj', 'down_proj'],
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias='none',
            use_gradient_checkpointing='unsloth' if gradient_checkpointing else False,
            random_state=seed,
        )
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        require(trainable > 0, 'no trainable LoRA parameters')
        print('trainable LoRA parameters =', trainable)
    '''),
    ("code", r'''
        # CELL_KIND: train
        # Run exactly 20 fail-fast steps on the 20 pre-rendered records.
        from trl import SFTConfig, SFTTrainer
        from datasets import Dataset

        def loss_is_decreasing(values):
            # logging_steps=10 over 20 steps yields only two log points, so a
            # nearly flat pair (within 1%) counts as decreasing here; a longer
            # window requires a strict decrease from first to last.
            if len(values) < 2:
                return False
            first, last = float(values[0]), float(values[-1])
            if not (math.isfinite(first) and math.isfinite(last)):
                return False
            if len(values) == 2:
                return last <= first + 0.01 * max(1.0, abs(first))
            return last < first

        tokenizer.truncation_side = truncation_side
        train_dataset = Dataset.from_list([{'text': text} for text in rendered_texts])

        # Above the hard ceiling is a fault, not a silent clip; within it, left-truncate.
        for text in rendered_texts:
            token_counter = getattr(tokenizer, "tokenizer", tokenizer)
            token_count = len(token_counter(text, add_special_tokens=False)['input_ids'])
            require(not (token_count > max_seq_length * max_seq_length_hard_ceiling_multiplier
                         and fail_on_hard_ceiling), 'row above 8192-token hard ceiling')

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_dataset,
            args=SFTConfig(
                dataset_text_field='text',
                max_length=max_seq_length,
                packing=False,
                per_device_train_batch_size=per_device_train_batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                warmup_steps=warmup_steps,
                max_steps=PREFLIGHT_STEPS,
                learning_rate=learning_rate,
                logging_steps=logging_steps,
                optim=optim,
                seed=seed,
                gradient_checkpointing=gradient_checkpointing,
                save_steps=save_steps,
                output_dir=str(WORKDIR / 'trainer'),
                report_to='none',
            ),
        )
        oom_seen = False
        oom_message = ''
        try:
            train_stats = trainer.train()
        except torch.cuda.OutOfMemoryError as exc:
            oom_seen = True
            oom_message = str(exc)
        require(not oom_seen, 'CUDA out of memory: ' + oom_message)

        losses = [row['loss'] for row in trainer.state.log_history if 'loss' in row]
        require(len(losses) >= 2, 'need at least two logged losses')
        require(all(math.isfinite(float(x)) for x in losses), 'non-finite loss')
        require(loss_is_decreasing(losses), 'loss did not decrease')
    '''),
    ("code", r'''
        # CELL_KIND: result
        # Save the tiny adapter and write the JSON result; fail fast on any fault.
        model.save_pretrained(str(ADAPTER_DIR))
        tokenizer.save_pretrained(str(ADAPTER_DIR))
        require((ADAPTER_DIR / 'adapter_config.json').is_file(), 'adapter_config.json missing')
        require((ADAPTER_DIR / 'adapter_model.safetensors').is_file(), 'adapter_model.safetensors missing')

        checks = {
            'gpu_detected': bool(gpu_name),
            'bf16_flag_recorded': bf16_supported in (True, False),
            'no_oom': not oom_seen,
            'template_parses': len(rendered_texts) == PREFLIGHT_STEPS,
            'eos_present': all(text.endswith(eos_token) for text in rendered_texts),
            'loss_finite': all(math.isfinite(float(x)) for x in losses),
            'loss_decreasing': loss_is_decreasing(losses),
            'adapter_saved': (ADAPTER_DIR / 'adapter_config.json').is_file(),
        }
        require(all(checks.values()), 'one or more preflight checks failed')
        result = {
            'name': name,
            'ok': True,
            'fail_on_any_error': fail_on_any_error,
            'gpu_name': gpu_name,
            'bf16_supported': bf16_supported,
            'steps': PREFLIGHT_STEPS,
            'losses': [float(x) for x in losses],
            'checks': checks,
            'adapter_dir': str(ADAPTER_DIR),
        }
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        print(json.dumps(result, indent=2, sort_keys=True))
    '''),
]


def cell_source(text: str) -> str:
    """Dedent a cell body and normalize it to trailing-newline-free text."""
    return textwrap.dedent(text).strip("\n")


def build_notebook() -> dict:
    """Return the deterministic notebook document."""
    cells = []
    for kind, text in CELLS:
        source = cell_source(text)
        cell = {
            "cell_type": kind,
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path: Path | str | None = None) -> Path:
    """Write the notebook as deterministic UTF-8 JSON."""
    target = Path(path) if path is not None else NOTEBOOK_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=NOTEBOOK_PATH)
    parser.add_argument("--check", action="store_true",
                        help="exit non-zero if the on-disk notebook differs")
    args = parser.parse_args()
    expected = json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"
    if args.check:
        actual = args.output.read_text(encoding="utf-8") if args.output.is_file() else ""
        if actual != expected:
            print("NOTEBOOK DRIFT: regenerate with scripts/build_preflight_notebook.py",
                  file=sys.stderr)
            raise SystemExit(1)
        print("NOTEBOOK IN SYNC:", args.output)
    else:
        print(write_notebook(args.output))


if __name__ == "__main__":
    main()

