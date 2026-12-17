#!/usr/bin/env python3
"""Validate System Map card frontmatter and verification metadata."""

from __future__ import annotations

import re
import sys
from pathlib import Path


REQUIRED = {
    "object": ("type", "cluster", "universe", "status", "entity"),
    "process": ("type", "status", "consumes", "produces"),
}


def frontmatter(text: str) -> dict[str, str]:
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    result: dict[str, str] = {}
    for line in text[3:end].splitlines():
        match = re.match(r"^([A-Za-z_][\w-]*):\s*(.*?)\s*$", line)
        if match:
            result[match.group(1)] = match.group(2).strip("\"'")
    return result


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    errors: list[str] = []
    checked = 0
    for folder in (root / "objects", root / "processes"):
        for path in sorted(folder.glob("*.md")):
            if path.name == "_index.md":
                continue
            data = frontmatter(path.read_text(encoding="utf-8-sig"))
            if not data:
                errors.append(f"{path.relative_to(root)}: missing frontmatter")
                continue
            checked += 1
            kind = data.get("type", "").split()[0]
            for key in REQUIRED.get(kind, ()):
                if not data.get(key):
                    errors.append(f"{path.relative_to(root)}: missing {key}")
            if data.get("status") == "verified" and not data.get("verified_at"):
                errors.append(f"{path.relative_to(root)}: verified card needs verified_at")
            if kind not in REQUIRED:
                errors.append(f"{path.relative_to(root)}: unsupported type {kind!r}")
    for error in errors:
        print(error)
    print(f"{checked} cards checked, {len(errors)} schema errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
