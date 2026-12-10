"""Grammar/schema generation for constrained tool-call decoding (Exp A).

Deployment experiment from the beat-Nanbeige campaign: in llama.cpp, pass
``build_tool_json_schema()`` as ``response_format.json_schema`` (or the GBNF
from ``build_tool_gbnf()`` as ``grammar``) so every emitted envelope is
syntactically valid and uses canonical tool names/argument keys. A grammar
guarantees *shape*, not correctness: the client must still validate ranges
and semantics (see scripts/tool_schemas.validate_tool_call).

Note the known llama.cpp JSON-schema subset limits (properties+oneOf mixing
can be flaky): if the schema route misbehaves on the target build, use the
GBNF grammar, whose per-tool argument objects pin key order and names.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tool_schemas import TOOL_SCHEMAS  # noqa: E402


def _arg_schema(spec: tuple) -> dict:
    kind = spec[0]
    if kind == "string":
        return {"type": "string", "minLength": 1}
    if kind == "int":
        return {"type": "integer", "minimum": spec[1], "maximum": spec[2]}
    if kind == "number":
        return {"type": "number"}
    if kind == "enum":
        return {"type": "string", "enum": list(spec[1])}
    raise ValueError(f"unsupported TOOL_SCALARS spec: {spec!r}")


def build_tool_json_schema() -> dict:
    """One-of schema: exactly one branch per canonical tool."""
    branches = []
    for tool, args in TOOL_SCHEMAS.items():
        branches.append({
            "type": "object",
            "required": ["tool", "arguments"],
            "additionalProperties": False,
            "properties": {
                "tool": {"const": tool},
                "arguments": {
                    "type": "object",
                    "required": list(args.keys()),
                    "additionalProperties": False,
                    "properties": {key: _arg_schema(spec) for key, spec in args.items()},
                },
            },
        })
    return {"oneOf": branches}


_STRING_RULE = (
    'string ::= "\\"" char* "\\""\n'
    'char ::= [^"\\\\\\x00-\\x1f] | "\\\\" (["\\\\/bfnrt] | "u" [0-9a-fA-F]{4})\n'
)


def _slug(tool: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", tool).strip("-")


def build_tool_gbnf() -> str:
    """GBNF grammar for exactly one bare envelope with canonical names.

    Argument objects list keys in TOOL_SCHEMAS order (JSON object order is
    irrelevant to parsers). Integer ranges are not enforced by the grammar;
    validate client-side.
    """
    # Name and arguments MUST be coupled per tool: independent alternations
    # let the sampler satisfy `arguments` via another tool's branch
    # (e.g. search_web name with query-only args, dropping `limit`).
    lines = [
        'space ::= [ \\t\\n]{0,20}',
    ]
    root_alts = []
    for tool, args in TOOL_SCHEMAS.items():
        slug = _slug(tool)
        root_alts.append(
            f'{slug}-call ::= "{{" space "\\"tool\\"" space ":" space "\\"{tool}\\"" '
            f'space "," space "\\"arguments\\"" space ":" space {slug}-args space "}}"'
        )
        if not args:
            lines.append(f'{slug}-args ::= "{{" space "}}"')
            continue
        parts = ['"{" space']
        for i, (key, spec) in enumerate(args.items()):
            comma = ' space "," space' if i else ""
            value_rule = f"{slug}-{key}"
            parts.append(f'{comma} "\\"{key}\\"" space ":" space {value_rule}')
            kind = spec[0]
            if kind == "string":
                lines.append(f'{value_rule} ::= string')
            elif kind == "int":
                lines.append(f'{value_rule} ::= "-"? [0-9]+')
            elif kind == "number":
                lines.append(f'{value_rule} ::= "-"? [0-9]+ ("." [0-9]+)?')
            elif kind == "enum":
                enum_alt = " | ".join(f'"\\"{v}\\""' for v in spec[1])
                lines.append(f'{value_rule} ::= {enum_alt}')
            else:
                raise ValueError(f"unsupported spec for GBNF: {tool}.{key}={spec!r}")
        parts.append(' space "}"')
        lines.append(f"{slug}-args ::= " + "".join(parts))
    lines.append("root ::= " + " | ".join(f"{_slug(t)}-call" for t in TOOL_SCHEMAS))
    lines.extend(root_alts)
    return "\n".join(lines) + "\n" + _STRING_RULE


if __name__ == "__main__":
    import json

    print(json.dumps(build_tool_json_schema(), indent=2))
    print(build_tool_gbnf())
