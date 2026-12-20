"""Load optional deployment/runtime env files into the process environment."""

from __future__ import annotations

import os
from pathlib import Path

_LOADED = False


def _load_file(path: Path) -> None:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        normalized_key = key.strip()
        normalized_value = value.strip().strip('"').strip("'")
        # systemd EnvironmentFile entries are often present but empty.
        # Treat an empty process value as unset so a colocated, operator-
        # owned `.env` can provide an opt-in diagnostic or endpoint value.
        # Non-empty process values remain authoritative.
        if not os.environ.get(normalized_key, "").strip():
            os.environ[normalized_key] = normalized_value


def load_env() -> None:
    global _LOADED
    if _LOADED:
        return
    here = Path(__file__).resolve().parent
    # Optional staged deployment runtime env (for example an operator
    # configured mobile min-share override); repo-local `.env` remains the
    # development fallback. Process environment values always win.
    for name in ("runtime.env", ".env"):
        for path in (here / name, here.parent / name):
            if not path.is_file():
                continue
            _load_file(path)
            break
    _LOADED = True


def env(name: str, default: str = "") -> str:
    load_env()
    return os.environ.get(name, default).strip()
