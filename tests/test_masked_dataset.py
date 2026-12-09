"""CPU tests for scripts/masked_dataset.py (v9 masked-loss expansion).

Pure-string tests always run. Tokenizer tests use the real
huihui-ai/Huihui-Qwen3.5-4B-abliterated tokenizer from the local HF cache
(env ``LORALLM_TEST_TOKENIZER_SNAPSHOT``, else globbed 4B snapshots):
directly via transformers when importable, otherwise by shelling out to
.superpowers/train-venv (which has transformers but no pytest; this venv
has pytest but no transformers). They skip gracefully when neither the
tokenizer snapshot nor a usable interpreter is available.

Labels replicate TRL 1.15's prompt-completion masking: tokenize prompt and
prompt+completion separately, take the common prefix length, label the
prefix -100 (completion_only_loss=True).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.masked_dataset import (  # noqa: E402
    ASSISTANT_MARKER,
    expand_rendered_text,
    expand_rendered_texts,
)

def _find_tokenizer_snapshot() -> Path:
    env_snapshot = os.environ.get("LORALLM_TEST_TOKENIZER_SNAPSHOT")
    if env_snapshot:
        return Path(env_snapshot)
    hub_roots: list[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        hub_roots.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        hub_roots.append(Path(os.environ["HF_HOME"]) / "hub")
    hub_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    model_dir = "models--huihui-ai--Huihui-Qwen3.5-4B-abliterated"
    for hub_root in hub_roots:
        snapshots_dir = hub_root / model_dir / "snapshots"
        if snapshots_dir.is_dir():
            dirs = sorted(p for p in snapshots_dir.glob("*") if p.is_dir())
            with_tokenizer = [
                p for p in dirs
                if (p / "tokenizer_config.json").is_file()
                or (p / "tokenizer.json").is_file()
            ]
            candidates = with_tokenizer or dirs
            if candidates:
                preferred = snapshots_dir / "5581467dfd52bf338c782006a6cdce05c42594be"
                if preferred in candidates:
                    return preferred
                return candidates[0]
    return hub_roots[-1] / model_dir / "snapshots" / "5581467dfd52bf338c782006a6cdce05c42594be"


SNAPSHOT = _find_tokenizer_snapshot()
TRAIN_PY = ROOT / ".superpowers" / "train-venv" / "Scripts" / "python.exe"
if not TRAIN_PY.is_file():
    TRAIN_PY = ROOT / ".superpowers" / "train-venv" / "bin" / "python"
V8_TRAIN = ROOT / "data" / "final_v8" / "train.jsonl"
V8_EVAL = ROOT / "data" / "final_v8" / "eval.jsonl"
EOS = "<|im_end|>"
THINK = "<think>\n\n</think>\n\n"


def _turn(role: str, body: str) -> str:
    return f"<|im_start|>{role}\n{body}{EOS}"


SINGLE = (
    _turn("user", "UNIQUEUSERPHRASE what is 2 + 2?")
    + "\n"
    + _turn("assistant", THINK + "The answer is 4.")
)
MULTI2 = (
    _turn("user", "Search the web for widgets, limit 1.")
    + "\n"
    + _turn("assistant", THINK + '{"tool": "search_web", "arguments": {"query": "widgets", "limit": 1}}')
    + "\n"
    + _turn("user", "Tool result: error - timeout. No data was returned.")
    + "\n"
    + _turn("assistant", THINK + "That call failed. Next step: retry shorter.")
)
MULTI3 = (
    _turn("user", "Look up alpha and beta.")
    + "\n"
    + _turn("assistant", THINK + '{"tool": "search_web", "arguments": {"query": "alpha"}}')
    + "\n"
    + _turn("user", "Tool result: alpha facts.")
    + "\n"
    + _turn("assistant", THINK + "Alpha is done; checking beta next.")
    + "\n"
    + _turn("user", "And beta?")
    + "\n"
    + _turn("assistant", THINK + "Beta is done too. Summary complete.")
)


# --------------------------------------------------------------------------
# Pure-string expansion tests
# --------------------------------------------------------------------------

def test_single_turn_prompt_plus_completion_is_exact_original():
    (example,) = expand_rendered_text(SINGLE)
    assert example["prompt"] + example["completion"] == SINGLE
    assert example["prompt"].endswith(ASSISTANT_MARKER)
    assert example["completion"].startswith(THINK)
    assert example["completion"].endswith(EOS)
    assert "UNIQUEUSERPHRASE" in example["prompt"]


def test_multi_turn_expands_one_example_per_assistant_turn():
    examples = expand_rendered_text(MULTI3)
    assert len(examples) == 3
    # First envelope (tool call) trains in its own example.
    assert examples[0]["completion"] == (
        THINK + '{"tool": "search_web", "arguments": {"query": "alpha"}}' + EOS
    )
    first_turn_end = (
        MULTI3.index(EOS, MULTI3.index(ASSISTANT_MARKER)) + len(EOS)
    )
    assert examples[0]["prompt"] + examples[0]["completion"] == MULTI3[:first_turn_end]
    # Later examples carry the full rendered prefix, masked by TRL.
    assert examples[1]["prompt"].endswith(ASSISTANT_MARKER)
    assert "Tool result: alpha facts." in examples[1]["prompt"]
    assert '{"query": "alpha"}' in examples[1]["prompt"]
    assert examples[1]["completion"] == THINK + "Alpha is done; checking beta next." + EOS
    assert examples[2]["prompt"].startswith(MULTI3[: len(examples[2]["prompt"])])
    assert "And beta?" in examples[2]["prompt"]
    assert examples[2]["completion"] == THINK + "Beta is done too. Summary complete." + EOS
    assert examples[2]["prompt"] + examples[2]["completion"] == MULTI3


def test_error_recovery_first_envelope_trains():
    examples = expand_rendered_text(MULTI2)
    assert len(examples) == 2
    assert '"tool": "search_web"' in examples[0]["completion"]
    assert "retry shorter" in examples[1]["completion"]


def test_expand_rejects_rows_without_assistant_or_eos():
    with pytest.raises(ValueError):
        expand_rendered_text(_turn("user", "no assistant here"))
    with pytest.raises(ValueError):
        expand_rendered_text("")
    with pytest.raises(ValueError):
        expand_rendered_text("<|im_start|>assistant\nanswer without eos")


def _load_texts(path: Path) -> list[str]:
    return [
        json.loads(line)["text"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.mark.skipif(not V8_TRAIN.is_file(), reason="v8 data not present")
def test_real_v8_rows_expand_to_expected_counts_and_exact_singles():
    train_texts = _load_texts(V8_TRAIN)
    examples = expand_rendered_texts(train_texts)
    assert len(train_texts) == 13100
    assert len(examples) == 14000
    for text in train_texts:
        rows = expand_rendered_text(text)
        if len(rows) == 1:
            assert rows[0]["prompt"] + rows[0]["completion"] == text
        for example in rows:
            assert example["prompt"].endswith(ASSISTANT_MARKER)
            assert example["completion"].endswith(EOS)
            assert text.startswith(example["prompt"])
    if V8_EVAL.is_file():
        assert len(expand_rendered_texts(_load_texts(V8_EVAL))) == 440


# --------------------------------------------------------------------------
# Tokenizer-backed label tests (real HF tokenizer, CPU)
# --------------------------------------------------------------------------

_DIRECT_TOKENIZER = None
_BACKEND_UNAVAILABLE = False


def _direct_tokenizer():
    global _DIRECT_TOKENIZER, _BACKEND_UNAVAILABLE
    if _DIRECT_TOKENIZER is not None:
        return _DIRECT_TOKENIZER
    if _BACKEND_UNAVAILABLE:
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError:
        _BACKEND_UNAVAILABLE = True
        return None
    _DIRECT_TOKENIZER = AutoTokenizer.from_pretrained(
        str(SNAPSHOT), local_files_only=True
    )
    return _DIRECT_TOKENIZER


def _train_venv_call(payload: dict):
    code = (
        "import json,sys\n"
        "from transformers import AutoTokenizer\n"
        "p=json.load(sys.stdin)\n"
        "tok=AutoTokenizer.from_pretrained(p['snapshot'], local_files_only=True)\n"
        "if 'encode' in p:\n"
        "    out=tok(p['encode'], add_special_tokens=False)['input_ids']\n"
        "else:\n"
        "    out=[tok.decode(ids) for ids in p['decode']]\n"
        "json.dump(out, sys.stdout)\n"
    )
    proc = subprocess.run(
        [str(TRAIN_PY), "-c", code],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"train-venv tokenizer call failed: {proc.stderr[-500:]}")
    return json.loads(proc.stdout)


def _encode(texts: list[str]) -> list[list[int]]:
    if not SNAPSHOT.is_dir():
        pytest.skip("HF tokenizer snapshot not in local cache")
    tok = _direct_tokenizer()
    if tok is not None:
        return tok(list(texts), add_special_tokens=False)["input_ids"]
    if not TRAIN_PY.is_file():
        pytest.skip("no transformers in this interpreter and no train-venv")
    return _train_venv_call({"snapshot": str(SNAPSHOT), "encode": list(texts)})


def _decode(id_lists: list[list[int]]) -> list[str]:
    tok = _direct_tokenizer()
    if tok is not None:
        return [tok.decode(ids) for ids in id_lists]
    if not TRAIN_PY.is_file():
        pytest.skip("no transformers in this interpreter and no train-venv")
    return _train_venv_call({"snapshot": str(SNAPSHOT), "decode": id_lists})


def _trl_labels(prompt_ids: list[int], full_ids: list[int]) -> list[int]:
    """TRL completion_only_loss labels (common-prefix masking)."""
    prefix = 0
    for prompt_tok, full_tok in zip(prompt_ids, full_ids):
        if prompt_tok != full_tok:
            break
        prefix += 1
    return [-100] * prefix + full_ids[prefix:]


def _check_example_labels(prompt: str, completion: str) -> None:
    prompt_ids, full_ids = _encode([prompt, prompt + completion])
    # Clean token boundary: tokenized prompt is an exact prefix.
    assert full_ids[: len(prompt_ids)] == prompt_ids
    labels = _trl_labels(prompt_ids, full_ids)
    assert len(labels) == len(full_ids)
    # Every prompt (system/user/tool-result/earlier-assistant) token masked.
    assert labels[: len(prompt_ids)] == [-100] * len(prompt_ids)
    # Every completion token trains with its own id as label.
    assert labels[len(prompt_ids):] == full_ids[len(prompt_ids):]
    trained = [tok for tok, lab in zip(full_ids, labels) if lab != -100]
    assert _decode([trained])[0] == completion
    assert _decode([full_ids[: len(prompt_ids)]])[0] == prompt


def test_tokenized_labels_single_turn_mask_user_train_completion():
    (example,) = expand_rendered_text(SINGLE)
    _check_example_labels(example["prompt"], example["completion"])
    (trained_text,) = _decode([_encode([example["completion"]])[0]])
    assert "UNIQUEUSERPHRASE" not in trained_text


def test_tokenized_labels_multi_turn_mask_tool_and_earlier_turns():
    for example in expand_rendered_text(MULTI3):
        _check_example_labels(example["prompt"], example["completion"])
    # Tool-result text only ever appears in masked prompts.
    for example in expand_rendered_text(MULTI3)[1:]:
        (completion_text,) = _decode([_encode([example["completion"]])[0]])
        assert "Tool result" not in completion_text


@pytest.mark.skipif(not V8_TRAIN.is_file(), reason="v8 data not present")
def test_tokenized_boundary_on_real_row_sample():
    texts = _load_texts(V8_TRAIN)
    sample = (
        texts[:20]
        + [t for t in texts if t.count(ASSISTANT_MARKER) == 2][:5]
        + [t for t in texts if t.count(ASSISTANT_MARKER) == 3][:5]
    )
    pairs = []
    for text in sample:
        for example in expand_rendered_text(text):
            pairs.append((example["prompt"], example["completion"]))
    encoded = _encode(
        [p for p, _ in pairs] + [p + c for p, c in pairs]
    )
    prompt_ids_list, full_ids_list = encoded[: len(pairs)], encoded[len(pairs):]
    for prompt_ids, full_ids in zip(prompt_ids_list, full_ids_list):
        assert full_ids[: len(prompt_ids)] == prompt_ids


def test_masked_notebook_enables_completion_only_loss_and_pins():
    notebook = json.loads(
        (ROOT / "notebooks" / "kaggle_full_v9_masked_r16.ipynb").read_text(
            encoding="utf-8"
        )
    )
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "completion_only_loss=True" in source
    assert "assistant_only_loss=False" in source
    assert "expand_rendered_texts" in source
    assert "len(train_examples) == 14000" in source
    for pin in (
        "unsloth==2026.11.12",
        "transformers==5.17.0",
        "trl==1.15.0",
        "peft==0.22.0",
    ):
        assert pin in source
    # Contrast: v8 notebook has no masked-loss setting.
    v8 = json.loads(
        (ROOT / "notebooks" / "kaggle_full_v8.ipynb").read_text(encoding="utf-8")
    )
    v8_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in v8["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "completion_only_loss=True" not in v8_source
