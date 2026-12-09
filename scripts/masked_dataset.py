"""Expand rendered ChatML rows into masked prompt/completion examples.

Why this exists (v9 masked-loss decision, code review finding C1):
v8 trained on full rendered text, so loss covered user/tool-result tokens
even though the docs claimed assistant-only loss. For v9 the loss is masked
intentionally: every non-assistant token gets label -100, and EVERY
assistant turn trains (including the first tool-call envelope in
multi-turn error_recovery/multi_part rows).

Method chosen (after investigating the installed TRL 1.15.0 in
.superpowers/train-venv):

* TRL's ``SFTConfig.assistant_only_loss=True`` is only supported for
  *conversational* (messages) datasets and needs ``{% generation %}``
  markers in the chat template. The pinned template
  (``scripts/qwen35_chat_template.jinja``) has none. TRL 1.15 can patch
  templates that are byte-identical to its known list -- the pinned file
  *is* byte-identical to its ``qwen3_5_nothink`` template, and the patched
  training template does reproduce stored v8 text -- but v8 rows carry
  only rendered ``text`` (no ``messages``), so that path would require
  inverse-parsing text back into messages and depending on TRL's
  template-patch table. It also renders differently from the pinned
  template on multi-turn rows (the pinned full-conversation render drops
  the empty think block on non-final assistant turns).
* Instead, each rendered row is expanded into one plain-text
  prompt/completion example per assistant turn: ``prompt`` is the rendered
  prefix up to (and including) ``<|im_start|>assistant\\n`` and
  ``completion`` is that turn's rendered answer plus its EOS
  (``<|im_end|>``). TRL's native prompt-completion masking
  (``completion_only_loss=True``) then labels every prompt token -100.
  This is byte-exact by construction -- for single-turn rows
  ``prompt + completion`` is exactly the original rendered text -- and it
  is independent of chat-template patching. On v8 data the split sits on
  a clean token boundary (prompt ends with the ``"\\n"`` token after
  ``assistant``; every v8 completion starts with the ``<think>`` special
  token), so TRL's tokenized prompt is an exact prefix of the tokenized
  prompt+completion (asserted in tests/test_masked_dataset.py).

Assumptions (verified for data/final_v8 by the tests): the EOS string does
not occur inside assistant content, and rendered rows end at the final
turn's EOS (the trailing separator newline after an intermediate EOS is
not part of any expanded example).
"""

from __future__ import annotations

ASSISTANT_MARKER = "<|im_start|>assistant\n"
DEFAULT_EOS_TOKEN = "<|im_end|>"


def expand_rendered_text(
    text: str, *, eos_token: str = DEFAULT_EOS_TOKEN
) -> list[dict[str, str]]:
    """Return one prompt/completion example per assistant turn in ``text``.

    ``prompt`` ends with ``ASSISTANT_MARKER``; ``completion`` is the
    assistant answer for that turn (including any think block) plus the
    turn's EOS token. For a single-turn row ending in EOS,
    ``prompt + completion == text``.
    """
    if not isinstance(text, str) or not text:
        raise ValueError("rendered text must be a non-empty string")
    if not eos_token:
        raise ValueError("eos_token must be non-empty")
    examples: list[dict[str, str]] = []
    pos = 0
    while True:
        marker_at = text.find(ASSISTANT_MARKER, pos)
        if marker_at < 0:
            break
        answer_start = marker_at + len(ASSISTANT_MARKER)
        eos_at = text.find(eos_token, answer_start)
        if eos_at < 0:
            raise ValueError(
                "assistant turn without EOS token "
                f"{eos_token!r} in rendered text"
            )
        completion_end = eos_at + len(eos_token)
        examples.append(
            {
                "prompt": text[:answer_start],
                "completion": text[answer_start:completion_end],
            }
        )
        pos = completion_end
    if not examples:
        raise ValueError(
            f"no assistant turn ({ASSISTANT_MARKER!r}) in rendered text"
        )
    return examples


def expand_rendered_texts(
    texts, *, eos_token: str = DEFAULT_EOS_TOKEN
) -> list[dict[str, str]]:
    """Expand many rendered rows, preserving row/turn order."""
    examples: list[dict[str, str]] = []
    for text in texts:
        examples.extend(expand_rendered_text(text, eos_token=eos_token))
    return examples
