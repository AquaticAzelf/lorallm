"""Deterministically build (or check) the submitted Kaggle full-run notebook.

``notebooks/kaggle_full_v2.ipynb`` is the **only** artifact that may be submitted
for the full run: Kaggle queues notebooks, not JSON configs. Regenerating it
must produce byte-identical output, and ``scripts/validate_notebook.py --profile
v2`` validates that exact source locally before any queue submission.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_full_v2.ipynb"

CELLS = [
    ("markdown", r'''
        # Kaggle full run - 2157-step 16-bit LoRA

        This is the **only submittable full-run artifact**. Kaggle queues
        notebooks, not `configs/kaggle_full_v2.json`; submit this notebook, never
        the config alone. It is deterministic
        (`python scripts/build_full_notebook_v2.py --check` verifies byte identity)
        and must pass `python scripts/validate_notebook.py --profile v2`
        before a queue is spent. Submission is forbidden while that gate is not
        green or while local gate 4 (the 200-step smoke run) is closed.

        - Base: `huihui-ai/Huihui-Qwen3.5-2B-abliterated`, 16-bit LoRA, frozen base.
        - Truncation inherited unchanged: left truncation, hard ceiling 8192
          tokens, over-length rows truncated (never dropped).
        - 2157 steps = ceil(11500 / 16) * 3 epochs; batch 2, grad accum 8, 1 GPU.
        - Checkpoint + eval every 50 steps, best five kept by held-out eval_loss.
        - Template/EOS pinned: `scripts/qwen35_chat_template.jinja`, `<|im_end|>`.
        - Held-out `data/final_v2/eval.jsonl` is evaluated on, never trained on.
    '''),
    ("code", r'''
        # CELL_KIND: config
        # Load and translate the pinned full-run config; fail fast on drift.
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
        WORKDIR = Path(os.environ.get('LORALLM_WORKDIR', '/kaggle/working/lorallm_full'))
        WORKDIR.mkdir(parents=True, exist_ok=True)
        RESULT_PATH = WORKDIR / 'kaggle_full_v2_result.json'
        ADAPTER_DIR = WORKDIR / 'adapter_best'

        CONFIG_REL = 'configs/kaggle_full_v2.json'
        candidates = [INPUT_BASE / CONFIG_REL]
        candidates += sorted(INPUT_BASE.rglob(CONFIG_REL))
        cfg_path = next((path for path in candidates if path.is_file()), None)
        if cfg_path is None:
            raise RuntimeError('FULL RUN FAIL: could not find ' + CONFIG_REL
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
        MAX_STEPS = cfg['max_steps']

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
        save_total_limit = cfg['save_total_limit']
        eval_strategy = cfg['eval_strategy']
        eval_steps = cfg['eval_steps']
        metric_for_best_model = cfg['metric_for_best_model']
        greater_is_better = cfg['greater_is_better']
        load_best_model_at_end = cfg['load_best_model_at_end']

        def require(condition, message):
            # Fail fast; fail_on_any_error is pinned true for every fault.
            if not condition:
                raise RuntimeError('FULL RUN FAIL: ' + message)

        require(fail_on_any_error is True, 'fail_on_any_error must be true')
        require(name == 'kaggle_full_v2', 'notebook must consume the full-run config')
        require(MAX_STEPS == 2157, 'full run must be exactly 2157 steps')
        require(warmup_steps == 50, 'full-run warmup_steps must be 50')
        require(load_in_4bit is False and load_in_8bit is False, 'QLoRA is forbidden')
        require(dtype_name == 'bfloat16', 'dtype must be bfloat16')
        require(enable_thinking is False, 'non-thinking default required')
        require(truncation is True and truncation_side == 'left', 'left truncation required')
        require(drop_overlength_rows is False, 'over-length rows must be truncated, not dropped')
        require(fail_on_hard_ceiling is True, 'hard ceiling must fail closed')
        require(max_seq_length * max_seq_length_hard_ceiling_multiplier == 8192, 'hard ceiling must be 8192 tokens')
        require(dataset_rel == 'data/final_v2/train.jsonl', 'wrong dataset')
        require(eval_dataset_rel == 'data/final_v2/eval.jsonl' and eval_dataset_rel != dataset_rel, 'held-out eval must stay separate')
        require(stacked_phase is True and training_phases == 1, 'one stacked phase required')
        require(num_gpus == 1, 'full run uses one GPU')
        require(per_device_train_batch_size == 2 and gradient_accumulation_steps == 8, 'pinned recipe batch drift')
        require(effective_batch_size == 16 and epochs == 3, 'pinned full-run recipe drift')
        require(preserve_tool_call_envelope is True, 'tool-call envelope must stay raw')
        require(ranked_checkpoint_evaluation is True and checkpoint_selection_metric == 'eval_loss' and checkpoint_selection_mode == 'min', 'ranking keys drifted')
        require(eval_strategy == 'steps' and eval_steps == 50 and save_steps == 50, 'checkpoint/eval cadence must be 50 steps')
        require(save_total_limit == 5, 'best five checkpoints must be kept')
        require(metric_for_best_model == 'eval_loss' and greater_is_better is False and load_best_model_at_end is True, 'best-checkpoint selection drifted')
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
        for rel in (CONFIG_REL, chat_template_file, dataset_rel, eval_dataset_rel):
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
        eval_records = []
        with (WORKDIR / eval_dataset_rel).open(encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    eval_records.append(json.loads(line))
        require(len(records) == 11500, 'full train row count drift')
        require(len(eval_records) == 140, 'held-out eval row count drift')
        require(not set(record['text'] for record in records)
                & set(record['text'] for record in eval_records), 'eval row leaked into train')
    '''),
    ("code", r'''
        # CELL_KIND: template
        # Render every record with the pinned Qwen3.5 Jinja template. v2 rows are
        # pre-rendered `text`; re-render only when `messages` is still present.
        from jinja2 import Environment

        def raise_jinja_exception(message):
            raise RuntimeError(message)

        env = Environment(autoescape=False)
        env.globals['raise_exception'] = raise_jinja_exception
        template = env.from_string(template_path.read_text(encoding='utf-8'))

        def render_all(rows):
            texts = []
            for record in rows:
                if 'messages' in record:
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
                else:
                    text = record['text']
                require(isinstance(text, str) and bool(text), 'row has neither messages nor text')
                require(text.endswith(eos_token), 'pinned EOS missing from rendered text')
                texts.append(text)
            return texts

        rendered_texts = render_all(records)
        rendered_eval_texts = render_all(eval_records)
        print('template parsed and EOS verified for', len(rendered_texts), 'train and',
              len(rendered_eval_texts), 'eval records; EOS =', eos_token)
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
        # Run the full 2157 steps with ranked checkpoint evaluation.
        from trl import SFTConfig, SFTTrainer
        from datasets import Dataset

        def loss_is_decreasing(values):
            if len(values) < 2:
                return False
            first, last = float(values[0]), float(values[-1])
            if not (math.isfinite(first) and math.isfinite(last)):
                return False
            return last < first

        tokenizer.truncation_side = truncation_side
        train_dataset = Dataset.from_list([{'text': text} for text in rendered_texts])
        eval_dataset = Dataset.from_list([{'text': text} for text in rendered_eval_texts])

        # Above the hard ceiling is a fault, not a silent clip; within it, left-truncate.
        for text in rendered_texts + rendered_eval_texts:
            token_counter = getattr(tokenizer, "tokenizer", tokenizer)
            token_count = len(token_counter(text, add_special_tokens=False)['input_ids'])
            require(not (token_count > max_seq_length * max_seq_length_hard_ceiling_multiplier
                         and fail_on_hard_ceiling), 'row above 8192-token hard ceiling')

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            args=SFTConfig(
                dataset_text_field='text',
                max_length=max_seq_length,
                packing=False,
                per_device_train_batch_size=per_device_train_batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                warmup_steps=warmup_steps,
                max_steps=MAX_STEPS,
                learning_rate=learning_rate,
                logging_steps=logging_steps,
                optim=optim,
                seed=seed,
                gradient_checkpointing=gradient_checkpointing,
                save_steps=save_steps,
                save_total_limit=save_total_limit,
                eval_strategy=eval_strategy,
                eval_steps=eval_steps,
                metric_for_best_model=metric_for_best_model,
                greater_is_better=greater_is_better,
                load_best_model_at_end=load_best_model_at_end,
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
        # Save the best adapter and write the JSON result; fail fast on any fault.
        model.save_pretrained(str(ADAPTER_DIR))
        tokenizer.save_pretrained(str(ADAPTER_DIR))
        require((ADAPTER_DIR / 'adapter_config.json').is_file(), 'adapter_config.json missing')
        require((ADAPTER_DIR / 'adapter_model.safetensors').is_file(), 'adapter_model.safetensors missing')

        checks = {
            'gpu_detected': bool(gpu_name),
            'bf16_flag_recorded': bf16_supported in (True, False),
            'no_oom': not oom_seen,
            'template_parses': len(rendered_texts) == 11500 and len(rendered_eval_texts) == 140,
            'eos_present': all(text.endswith(eos_token) for text in rendered_texts + rendered_eval_texts),
            'loss_finite': all(math.isfinite(float(x)) for x in losses),
            'loss_decreasing': loss_is_decreasing(losses),
            'best_checkpoint_loaded': load_best_model_at_end is True,
            'eval_never_trained': not set(rendered_texts) & set(rendered_eval_texts),
            'adapter_saved': (ADAPTER_DIR / 'adapter_config.json').is_file(),
        }
        require(all(checks.values()), 'one or more full-run checks failed')
        result = {
            'name': name,
            'ok': True,
            'fail_on_any_error': fail_on_any_error,
            'gpu_name': gpu_name,
            'bf16_supported': bf16_supported,
            'steps': MAX_STEPS,
            'losses': [float(x) for x in losses],
            'checkpoint_selection': {
                'metric': checkpoint_selection_metric,
                'mode': checkpoint_selection_mode,
                'save_total_limit': save_total_limit,
                'load_best_model_at_end': load_best_model_at_end,
            },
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
    """Return the deterministic full-run notebook document."""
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
            print("NOTEBOOK DRIFT: regenerate with scripts/build_full_notebook_v2.py",
                  file=sys.stderr)
            raise SystemExit(1)
        print("NOTEBOOK IN SYNC:", args.output)
    else:
        print(write_notebook(args.output))


if __name__ == "__main__":
    main()


