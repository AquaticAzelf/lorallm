"""Static, local validation of the exact Kaggle notebook source to be submitted.

This is the direct defense against the two prior 16-hour queue losses (a broken
quote in a code cell and a deprecated CLI flag). It never contacts Kaggle. It:

* parses every code cell with :func:`ast.parse`;
* rejects any CLI flag outside a small allowlist of primary-source-verified flags;
* verifies cell ordering (config/setup and data-copy cells before training);
* verifies every workspace-relative path referenced by the notebook exists;
* checks config parity against ``configs/kaggle_preflight.json``, the pinned full
  run config, and the pinned smoke truncation policy;
* verifies the byte-pinned Qwen3.5 template SHA-256 locally;
* checks that all 31 custom keys are actually consumed by the notebook.

The canonical report is written only when validating the default notebook, or
when ``--report`` is explicitly supplied; throwaway ``--path`` copies never
clobber it. Parity exceptions are ``name``, ``max_steps`` (20), and
``warmup_steps`` (2); every other key must equal the pinned full config.

CLI flag allowlist — every entry verified against a primary source on 2026-11-28:

* ``-m``: https://docs.python.org/3/using/cmdline.html (``python -m module-name``)
* ``--disable-pip-version-check``, ``--no-cache-dir``:
  https://pip.pypa.io/en/stable/cli/pip/ (General Options)
* ``--upgrade``: https://pip.pypa.io/en/stable/cli/pip_install/ (Options)

``--use-deprecated`` is intentionally excluded: pip documents it as enabling
functionality that will be removed in the future. Unknown flags fail closed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow ``python scripts/validate_notebook.py``
    sys.path.insert(0, str(ROOT))
PREFLIGHT_CONFIG_PATH = ROOT / "configs" / "kaggle_preflight.json"
FULL_CONFIG_PATH = ROOT / "configs" / "kaggle_full.json"
SMOKE_CONFIG_PATH = ROOT / "configs" / "smoke_local.json"
NOTEBOOK_PATH = ROOT / "notebooks" / "kaggle_preflight.ipynb"
REPORT_PATH = ROOT / "docs" / "kaggle_preflight_static_report.json"

ALLOWED_CLI_FLAGS = frozenset({
    "-m",
    "--disable-pip-version-check",
    "--no-cache-dir",
    "--upgrade",
})
DEPRECATED_CLI_FLAGS = frozenset({"--use-deprecated"})

# Cell kinds are explicit markers so ordering is checked deterministically.
EXPECTED_CELL_KINDS = (
    "config", "environment", "runtime", "data_copy", "template",
    "model", "train", "result",
)

# Substrings the submitted source must contain for the operator checklist.
REQUIRED_SOURCE_MARKERS = (
    "torch.cuda.get_device_name(0)",
    "torch.cuda.is_bf16_supported()",
    "FastLanguageModel.from_pretrained",
    "load_in_4bit=load_in_4bit",
    "FastLanguageModel.get_peft_model",
    "SFTTrainer(",
    "SFTConfig(",
    "trainer.train()",
    "torch.cuda.OutOfMemoryError",
    "math.isfinite",
    "model.save_pretrained",
    "RESULT_PATH.write_text",
    "raise RuntimeError",
    "PREFLIGHT_STEPS == 20",
    "warmup_steps == 2",
    "template_path.read_text",
    "eos_token",
)

FLAG_RE = re.compile(r"(?<![\w/])(--[A-Za-z][A-Za-z0-9-]*|-[A-Za-z])(?![A-Za-z0-9])")
PATH_RE = re.compile(
    r"(?<![\w./-])((?:configs|scripts|data|docs|notebooks)/[A-Za-z0-9_][A-Za-z0-9_./-]*)"
)
CELL_KIND_RE = re.compile(r"(?m)^\s*#\s*CELL_KIND:\s*([a-z_]+)\s*$")
CONFIG_VAR_NAMES = frozenset({"cfg", "config"})
PINNED_TRUNCATION_KEYS = (
    "truncation", "truncation_side", "max_seq_length_hard_ceiling_multiplier",
)
PARITY_EXCEPTIONS = frozenset({"name", "max_steps", "warmup_steps"})
PREFLIGHT_WARMUP_STEPS = 2


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (ROOT / candidate).resolve()


def _cell_source(cell: dict) -> str:
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def _string_constants(tree: ast.AST) -> list[str]:
    return [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def _config_keys(tree: ast.AST) -> set[str]:
    """Collect cfg['key'] / config['key'] reads from parsed source (AST-based)."""
    keys: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in CONFIG_VAR_NAMES
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)):
            keys.add(node.slice.value)
    return keys


def template_digest_error(cfg: dict, base: Path = ROOT) -> str | None:
    """Fail closed on Qwen3.5 template drift, using the assembler's pinned hash."""
    from scripts.assemble import TEMPLATE_SHA256  # primary source, not re-typed

    rel = cfg.get("chat_template_file")
    if not isinstance(rel, str) or not rel:
        return "chat_template_file missing from preflight config"
    path = base / rel
    if not path.is_file():
        return f"pinned chat template missing: {rel}"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TEMPLATE_SHA256:
        return (
            f"pinned Qwen3.5 chat template SHA-256 drift: {digest} "
            f"!= {TEMPLATE_SHA256}"
        )
    return None


def _config_parity(preflight: dict, full: dict, smoke: dict) -> tuple[dict, list[str]]:
    """Preflight must equal the pinned full config except name/steps/warmup."""
    errors: list[str] = []
    expected = dict(full)
    expected["name"] = "kaggle_preflight"
    expected["max_steps"] = 20
    expected["warmup_steps"] = PREFLIGHT_WARMUP_STEPS

    for key in sorted(set(expected) | set(preflight)):
        if key in PARITY_EXCEPTIONS:
            continue
        if expected.get(key) != preflight.get(key):
            errors.append(
                f"config parity drift: {key}={preflight.get(key)!r} "
                f"!= {expected.get(key)!r}"
            )
    if preflight.get("name") != "kaggle_preflight":
        errors.append("preflight name must be 'kaggle_preflight'")
    if preflight.get("max_steps") != 20:
        errors.append("preflight max_steps must be 20")
    if preflight.get("warmup_steps") != PREFLIGHT_WARMUP_STEPS:
        errors.append(
            f"preflight warmup_steps must be {PREFLIGHT_WARMUP_STEPS}, "
            "below the 20-step cap"
        )
    for key in PINNED_TRUNCATION_KEYS:
        if preflight.get(key) != smoke.get(key):
            errors.append(f"truncation pin drift: {key} differs from smoke config")
    if preflight.get("load_in_4bit") is not False:
        errors.append("QLoRA is forbidden: load_in_4bit must be false")
    if preflight.get("fail_on_any_error") is not True:
        errors.append("fail_on_any_error must be true")
    if preflight.get("dataset") != "data/final/train.jsonl":
        errors.append("preflight dataset must be data/final/train.jsonl")

    listed = preflight.get("required_translation_keys")
    if not isinstance(listed, list) or len(listed) != 31 or len(set(listed)) != 31:
        errors.append("required_translation_keys must list 31 unique custom keys")
    if set(listed or ()) != set(full.get("required_translation_keys") or ()):
        errors.append("required_translation_keys must match kaggle_full.json exactly")
    if set(listed or ()) - set(preflight):
        errors.append("required_translation_keys references keys absent from config")

    summary = {
        "max_steps": preflight.get("max_steps"),
        "name": preflight.get("name"),
        "dataset": preflight.get("dataset"),
        "chat_template_file": preflight.get("chat_template_file"),
        "eos_token": preflight.get("eos_token"),
        "warmup_steps": preflight.get("warmup_steps"),
        "translation_keys": len(listed) if isinstance(listed, list) else None,
        "full_recipe": {
            "warmup_steps": full.get("warmup_steps"),
            "per_device_train_batch_size": full.get("per_device_train_batch_size"),
            "gradient_accumulation_steps": full.get("gradient_accumulation_steps"),
            "num_gpus": full.get("num_gpus"),
            "epochs": full.get("epochs"),
            "max_steps": full.get("max_steps"),
            "effective_batch_size": full.get("effective_batch_size"),
        },
    }
    return summary, errors


def validate_notebook_source(path: str | Path | None = None,
                             report_path: str | Path | None = None) -> dict:
    """Validate the exact notebook at ``path`` and return a pass/fail report.

    The canonical report is written only when the default notebook is validated,
    or when ``report_path`` is explicitly supplied. Throwaway copies passed via
    ``path`` never overwrite ``docs/kaggle_preflight_static_report.json``.
    """
    notebook_path = _resolve(path if path is not None else NOTEBOOK_PATH)
    errors: list[str] = []
    code_cells = 0
    cell_kinds: dict[str, int] = {}
    flags_found: set[str] = set()
    referenced_paths: set[str] = set()
    consumed_keys: set[str] = set()
    notebook_sha256 = ""
    config_summary: dict = {}
    template_digest: str | None = None
    template_error: str | None = None

    if not notebook_path.is_file():
        errors.append(f"notebook missing: {notebook_path}")
    else:
        raw = notebook_path.read_bytes()
        notebook_sha256 = hashlib.sha256(raw).hexdigest()
        try:
            notebook = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"notebook is not valid UTF-8 JSON: {exc}")
            notebook = None

        if notebook is not None:
            if notebook.get("nbformat") != 4:
                errors.append("notebook nbformat must be 4")
            cells = notebook.get("cells")
            if not isinstance(cells, list):
                errors.append("notebook has no cells list")
                cells = []

            all_sources: list[str] = []
            for index, cell in enumerate(cells, start=1):
                if cell.get("cell_type") != "code":
                    continue
                code_cells += 1
                source = _cell_source(cell)
                all_sources.append(source)

                try:
                    tree = ast.parse(source, filename=f"cell-{index}")
                except SyntaxError as exc:
                    errors.append(
                        f"cell {index} fails ast.parse: {exc.msg} "
                        f"(line {exc.lineno}, col {exc.offset})"
                    )
                    continue

                kinds = CELL_KIND_RE.findall(source)
                if len(kinds) != 1:
                    errors.append(
                        f"cell {index} must carry exactly one # CELL_KIND marker "
                        f"(found {kinds})"
                    )
                else:
                    kind = kinds[0]
                    if kind in cell_kinds:
                        errors.append(f"duplicate CELL_KIND {kind!r} at cell {index}")
                    cell_kinds[kind] = index

                consumed_keys.update(_config_keys(tree))
                for value in _string_constants(tree):
                    flags_found.update(FLAG_RE.findall(value))
                    referenced_paths.update(PATH_RE.findall(value))

            source = "\n".join(all_sources)
            for flag in sorted(flags_found):
                if flag in DEPRECATED_CLI_FLAGS:
                    errors.append(f"deprecated CLI flag in notebook source: {flag}")
                elif flag not in ALLOWED_CLI_FLAGS:
                    errors.append(f"CLI flag not on pinned allowlist: {flag}")

            # Cell ordering: setup, then data copy, then training, then result.
            for kind in EXPECTED_CELL_KINDS:
                if kind not in cell_kinds:
                    errors.append(f"missing required CELL_KIND: {kind}")
            found = [cell_kinds[k] for k in EXPECTED_CELL_KINDS if k in cell_kinds]
            if found != sorted(found):
                errors.append(f"cell ordering drift: {cell_kinds}")
            if "data_copy" in cell_kinds and "train" in cell_kinds:
                if cell_kinds["data_copy"] >= cell_kinds["train"]:
                    errors.append("data-copy cells must precede training cells")

            for marker in REQUIRED_SOURCE_MARKERS:
                if marker not in source:
                    errors.append(f"required source marker missing: {marker!r}")

    # Config parity is checked even when the notebook itself is broken, so the
    # report always says something useful about the submitted artifacts.
    try:
        preflight = _load_json(PREFLIGHT_CONFIG_PATH)
        full = _load_json(FULL_CONFIG_PATH)
        smoke = _load_json(SMOKE_CONFIG_PATH)
        config_summary, parity_errors = _config_parity(preflight, full, smoke)
        errors.extend(parity_errors)

        # Paths pinned by config values are local references too.
        for key in ("dataset", "eval_dataset", "chat_template_file"):
            value = preflight.get(key)
            if isinstance(value, str) and value:
                referenced_paths.add(value)

        # Local byte-pin check: template drift must fail before a queue is spent.
        template_error = template_digest_error(preflight)
        if template_error is not None:
            errors.append(template_error)
            template_digest = "MISMATCH"
        else:
            from scripts.assemble import TEMPLATE_SHA256
            template_digest = TEMPLATE_SHA256

        try:
            from scripts.kaggle_run import self_check
            if self_check(full) is not True:
                errors.append("kaggle_full.json failed its own self_check")
        except Exception as exc:  # fail closed on any self-check problem
            errors.append(f"kaggle_full.json self_check raised: {exc}")

        # Every custom key must actually be consumed by the notebook source.
        for key in full.get("required_translation_keys", []):
            if key not in consumed_keys:
                errors.append(f"notebook does not consume config key: {key}")
        if "max_steps" not in consumed_keys:
            errors.append("notebook does not consume cfg['max_steps']")
    except Exception as exc:  # unreadable config is a hard failure
        errors.append(f"config parity check failed: {exc}")

    for rel in sorted(referenced_paths):
        if ".." in Path(rel).parts:
            errors.append(f"referenced path escapes workspace: {rel}")
        elif not (ROOT / rel).is_file():
            errors.append(f"referenced local path does not exist: {rel}")

    if report_path is not None:
        destination = _resolve(report_path)
    elif notebook_path == _resolve(NOTEBOOK_PATH):
        destination = REPORT_PATH
    else:
        destination = None

    report = {
        "ok": not errors,
        "notebook": notebook_path.relative_to(ROOT).as_posix()
        if notebook_path.is_relative_to(ROOT) else str(notebook_path),
        "notebook_sha256": notebook_sha256,
        "code_cells": code_cells,
        "cell_kinds": cell_kinds,
        "flags_found": sorted(flags_found),
        "allowed_cli_flags": sorted(ALLOWED_CLI_FLAGS),
        "referenced_paths": sorted(referenced_paths),
        "consumed_config_keys": sorted(consumed_keys),
        "config": config_summary,
        "template_sha256": template_digest,
        "template_sha256_ok": template_error is None,
        "report_written": destination is not None,
        "errors": errors,
    }

    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=NOTEBOOK_PATH,
                        help="notebook to statically validate")
    parser.add_argument("--report", type=Path, default=None,
                        help="explicit report destination (default: canonical "
                             "report only for the default notebook)")
    args = parser.parse_args()
    report = validate_notebook_source(args.path, report_path=args.report)
    destination = args.report if args.report is not None else (
        REPORT_PATH if report["report_written"] else "none (copy validation)"
    )
    if report["ok"]:
        print(f"STATIC VALIDATION OK: {report['notebook']} "
              f"(sha256={report['notebook_sha256'][:12]}, "
              f"cells={report['code_cells']}, report={destination})")
    else:
        print(f"STATIC VALIDATION FAILED ({len(report['errors'])} errors):",
              file=sys.stderr)
        for error in report["errors"]:
            print("  - " + error, file=sys.stderr)
        print(f"report: {destination}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
