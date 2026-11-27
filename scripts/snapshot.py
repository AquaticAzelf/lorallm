"""Copy the working ``data/`` and ``docs/`` trees into ``snapshots/<tag>/``."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_TAG_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def snapshot(tag: str, root: Path | str | None = None) -> Path:
    """Snapshot ``data/`` and ``docs/`` and return the destination directory.

    ``root`` is optional and exists only so tests can use a temporary tree;
    normal calls use the repository root inferred from this file.
    """
    if not isinstance(tag, str) or not _TAG_PATTERN.fullmatch(tag) or ".." in tag:
        raise ValueError(f"invalid snapshot tag: {tag!r}")

    base = Path(root) if root is not None else ROOT
    destination = base / "snapshots" / tag
    destination.mkdir(parents=True, exist_ok=True)

    for name in ("data", "docs"):
        source_dir = base / name
        target_dir = destination / name
        if source_dir.is_dir():
            shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)
        else:
            target_dir.mkdir(parents=True, exist_ok=True)

    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="snapshot directory name")
    args = parser.parse_args()
    print(snapshot(args.tag))


if __name__ == "__main__":
    main()
