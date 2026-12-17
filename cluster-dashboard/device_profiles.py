#!/usr/bin/env python3
"""Persistent device / backend profiles for Adaptive Layer Scheduler.

Stores measured host capabilities under cluster-dashboard/data/device_profiles.json.
Never invents missing measurements — unknown fields stay null/None.

Profiles must be measured (Stage B / bench_matrix or equivalent). Do not assign
one aggregate decode rate to each device or invent ``layer_ms``. After model,
context, runtime, network, or hardware changes, call the invalidate helpers so
stale timing fields are cleared to null until re-measured.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"
PROFILES_PATH = DATA_DIR / "device_profiles.json"

# Fields callers may set. Unspecified keys are left as None (never invented).
BACKEND_FIELDS = (
    "backend_id",
    "cpu_id",
    "gpu_id",
    "ram_mib",
    "vram_mib",
    "shared_memory_group",
    "rpc_compatible",
    "engine_version",
    "prompt_tok_s",
    "decode_tok_s",
    "layer_ms",
    "rtt_ms",
    "sustained_notes",
    "thermal",
    "last_benchmark_at",
)

# Timing / perf fields that become invalid when model, ctx, runtime, network,
# or hardware changes. Cleared to None by invalidate_* — never replaced with
# invented layer_ms or tok/s.
MEASURED_PERF_FIELDS = (
    "prompt_tok_s",
    "decode_tok_s",
    "layer_ms",
    "rtt_ms",
    "sustained_notes",
    "thermal",
    "last_benchmark_at",
)

_lock = threading.Lock()


def _default_store() -> dict[str, Any]:
    return {"backends": {}}


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _blank_backend(endpoint: str) -> dict[str, Any]:
    row: dict[str, Any] = {"endpoint": endpoint}
    for key in BACKEND_FIELDS:
        row[key] = None
    return row


def load_profiles(path: Path | None = None) -> dict[str, Any]:
    """Load the profile store. Missing file → empty backends map."""
    target = Path(path) if path is not None else PROFILES_PATH
    with _lock:
        if not target.is_file():
            return _default_store()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return _default_store()
        if not isinstance(raw, dict):
            return _default_store()
        backends = raw.get("backends")
        if not isinstance(backends, dict):
            backends = {}
        cleaned: dict[str, Any] = {}
        for endpoint, row in backends.items():
            if not isinstance(endpoint, str) or not isinstance(row, dict):
                continue
            entry = _blank_backend(endpoint)
            for key in BACKEND_FIELDS:
                if key in row:
                    entry[key] = row[key]  # preserve explicit nulls; do not invent
            # Allow passthrough of unknown keys without inventing measurements.
            for key, value in row.items():
                if key not in entry:
                    entry[key] = value
            cleaned[endpoint] = entry
        return {"backends": cleaned}


def save_profiles(data: dict[str, Any], path: Path | None = None) -> None:
    """Persist the profile store (creates data/ as needed)."""
    target = Path(path) if path is not None else PROFILES_PATH
    if not isinstance(data, dict):
        raise TypeError("profiles data must be a dict")
    backends = data.get("backends", {})
    if not isinstance(backends, dict):
        raise TypeError("profiles['backends'] must be a dict")
    payload = {"backends": backends}
    with _lock:
        _ensure_data_dir()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(target)


def upsert_backend(endpoint: str, fields: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    """Insert or update one backend profile. Only provided fields are written.

    Unknown measurements must be omitted or set to None by the caller —
    this function never fills in fake tok/s, layer_ms, or rtt values.
    """
    if not endpoint or not isinstance(endpoint, str):
        raise ValueError("endpoint must be a non-empty string")
    if not isinstance(fields, dict):
        raise TypeError("fields must be a dict")

    store = load_profiles(path)
    backends: dict[str, Any] = store.setdefault("backends", {})
    entry = backends.get(endpoint)
    if not isinstance(entry, dict):
        entry = _blank_backend(endpoint)
    else:
        # Ensure known keys exist without inventing numeric measurements.
        base = _blank_backend(endpoint)
        base.update(entry)
        entry = base

    for key, value in fields.items():
        if key == "endpoint":
            continue
        entry[key] = value
    entry["endpoint"] = endpoint
    backends[endpoint] = entry
    save_profiles(store, path)
    return dict(entry)


def get_layer_ms_map(path: Path | None = None) -> dict[str, float]:
    """endpoint → measured layer_ms for backends that have a real number.

    Only returns endpoints with a real measured value. Missing ``layer_ms``
    means "unknown" — callers must not invent a substitute.
    """
    store = load_profiles(path)
    out: dict[str, float] = {}
    for endpoint, row in store.get("backends", {}).items():
        if not isinstance(row, dict):
            continue
        ms = row.get("layer_ms")
        if isinstance(ms, (int, float)) and not isinstance(ms, bool):
            out[endpoint] = float(ms)
    return out


def get_layer_ms_by_device(path: Path | None = None) -> dict[str, float]:
    """Return measured layer cost keyed by ``endpoint|backend_id``.

    Legacy endpoint-only records remain available through ``get_layer_ms_map``.
    """
    store = load_profiles(path)
    out: dict[str, float] = {}
    for endpoint, row in store.get("backends", {}).items():
        if not isinstance(row, dict):
            continue
        backend_id = str(row.get("backend_id") or row.get("device_id") or "").strip()
        value = row.get("layer_ms")
        if backend_id and isinstance(value, (int, float)) and not isinstance(value, bool):
            out[f"{endpoint}|{backend_id}"] = float(value)
    return out


def get_rtt_map(path: Path | None = None) -> dict[str, float]:
    """endpoint → measured rtt_ms for backends that have a real number."""
    store = load_profiles(path)
    out: dict[str, float] = {}
    for endpoint, row in store.get("backends", {}).items():
        if not isinstance(row, dict):
            continue
        rtt = row.get("rtt_ms")
        if isinstance(rtt, (int, float)) and not isinstance(rtt, bool):
            out[endpoint] = float(rtt)
    return out


def get_rtt_by_device(path: Path | None = None) -> dict[str, float]:
    """Return measured RTT keyed by ``endpoint|backend_id``."""
    store = load_profiles(path)
    out: dict[str, float] = {}
    for endpoint, row in store.get("backends", {}).items():
        if not isinstance(row, dict):
            continue
        backend_id = str(row.get("backend_id") or row.get("device_id") or "").strip()
        value = row.get("rtt_ms")
        if backend_id and isinstance(value, (int, float)) and not isinstance(value, bool):
            out[f"{endpoint}|{backend_id}"] = float(value)
    return out


def invalidate_measured(
    endpoint: str | None = None,
    *,
    path: Path | None = None,
    reason: str | None = None,
) -> int:
    """Clear measured perf fields so they must be re-benchmarked.

    Use after model, context, runtime, network, or hardware changes.
    Does **not** invent replacement ``layer_ms`` / tok/s — fields become None.

    If ``endpoint`` is None, all backends are invalidated. Returns the number
    of backend rows touched. ``reason`` is stored under ``invalidate_reason``
    when provided (audit only; not a measurement).
    """
    store = load_profiles(path)
    backends: dict[str, Any] = store.get("backends") or {}
    if not isinstance(backends, dict) or not backends:
        return 0

    targets: list[str]
    if endpoint is None:
        targets = list(backends.keys())
    else:
        if not endpoint or not isinstance(endpoint, str):
            raise ValueError("endpoint must be a non-empty string when provided")
        if endpoint not in backends:
            return 0
        targets = [endpoint]

    touched = 0
    for ep in targets:
        row = backends.get(ep)
        if not isinstance(row, dict):
            continue
        for key in MEASURED_PERF_FIELDS:
            row[key] = None
        if reason:
            row["invalidate_reason"] = reason
        backends[ep] = row
        touched += 1

    if touched:
        save_profiles(store, path)
    return touched


def invalidate_all_measured(
    *,
    path: Path | None = None,
    reason: str | None = None,
) -> int:
    """Invalidate measured perf fields on every backend profile."""
    return invalidate_measured(None, path=path, reason=reason)
