#!/usr/bin/env python3
"""Persistent runtime controls for per-device mobile worker placement.

Store default: ``/var/lib/compute-kombinat/mobile_policy.json`` (override with
``COMPUTE_KOMBINAT_MOBILE_POLICY_PATH`` or ``MOBILE_POLICY_PATH``).

Defaults are dynamic per-device admission (no global mobile exclusion):
* ``allow_mobile_placement``: true (operator kill-switch / dashboard control)
* ``mobile_min_reserve_mib``: 0
* ``mobile_max_layer_share``: 0.15 cap per phone until sustained qualification
* ``mobile_max_layer_share_qualified``: 1.0 after sustained qualification
* ``mobile_canary_size``: "small"
* ``mobile_canary_model``: "" (evidence preflight uses stored qualification)
* ``mobile_canary_context``: 512
* ``automatic_fallback``: true
* ``mobile_overhead_margin_mib``: 0
* ``mobile_sustained_min_hours``: 24
* ``mobile_telemetry_ttl_s``: 45
* ``mobile_runtime_pressure_mib``: 256

Environment keys override stored settings (documented in the env template).
Writes are atomic and fail-safe.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

DEFAULT_POLICY_PATH = "/var/lib/compute-kombinat/mobile_policy.json"
ENV_PATH_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_POLICY_PATH",
    "MOBILE_POLICY_PATH",
)
SCHEMA_VERSION = 1

ENV_KEYS_BY_SETTING: dict[str, tuple[str, ...]] = {
    "allow_mobile_placement": (
        "COMPUTE_KOMBINAT_MOBILE_ALLOW_PLACEMENT",
        "MOBILE_ALLOW_PLACEMENT",
    ),
    "mobile_min_reserve_mib": (
        "COMPUTE_KOMBINAT_MOBILE_MIN_RESERVE_MIB",
        "MOBILE_MIN_RESERVE_MIB",
    ),
    "mobile_max_layer_share": (
        "COMPUTE_KOMBINAT_MOBILE_MAX_LAYER_SHARE",
        "MOBILE_MAX_LAYER_SHARE",
    ),
    "mobile_max_layer_share_qualified": (
        "COMPUTE_KOMBINAT_MOBILE_MAX_LAYER_SHARE_QUALIFIED",
        "MOBILE_MAX_LAYER_SHARE_QUALIFIED",
    ),
    "mobile_canary_size": (
        "COMPUTE_KOMBINAT_MOBILE_CANARY_SIZE",
        "MOBILE_CANARY_SIZE",
    ),
    "mobile_canary_unit": (
        "COMPUTE_KOMBINAT_MOBILE_CANARY_UNIT",
        "MOBILE_CANARY_UNIT",
    ),
    "mobile_canary_model": (
        "COMPUTE_KOMBINAT_MOBILE_CANARY_MODEL",
        "MOBILE_CANARY_MODEL",
    ),
    "mobile_canary_context": (
        "COMPUTE_KOMBINAT_MOBILE_CANARY_CONTEXT",
        "MOBILE_CANARY_CONTEXT",
    ),
    "automatic_fallback": (
        "COMPUTE_KOMBINAT_MOBILE_AUTOMATIC_FALLBACK",
        "MOBILE_AUTOMATIC_FALLBACK",
    ),
    "mobile_overhead_margin_mib": (
        "COMPUTE_KOMBINAT_MOBILE_OVERHEAD_MARGIN_MIB",
        "MOBILE_OVERHEAD_MARGIN_MIB",
    ),
    "mobile_sustained_min_hours": (
        "COMPUTE_KOMBINAT_MOBILE_SUSTAINED_MIN_HOURS",
        "MOBILE_SUSTAINED_MIN_HOURS",
    ),
    "mobile_telemetry_ttl_s": (
        "COMPUTE_KOMBINAT_MOBILE_TELEMETRY_TTL_S",
        "MOBILE_TELEMETRY_TTL_S",
    ),
    "mobile_runtime_pressure_mib": (
        "COMPUTE_KOMBINAT_MOBILE_MEMORY_PRESSURE_MIB",
        "COMPUTE_KOMBINAT_MOBILE_RUNTIME_PRESSURE_MIB",
        "MOBILE_MEMORY_PRESSURE_MIB",
    ),
}

DEFAULTS: dict[str, Any] = {
    "allow_mobile_placement": True,
    "mobile_min_reserve_mib": 0.0,
    "mobile_max_layer_share": 0.15,
    "mobile_max_layer_share_qualified": 1.0,
    "mobile_canary_size": 1,
    "mobile_canary_unit": "layers",
    "mobile_canary_model": "",
    "mobile_canary_context": 512,
    "automatic_fallback": True,
    "mobile_overhead_margin_mib": 0.0,
    "mobile_sustained_min_hours": 24.0,
    "mobile_telemetry_ttl_s": 45.0,
    "mobile_runtime_pressure_mib": 256.0,
}

BOOL_SETTINGS = frozenset({"allow_mobile_placement", "automatic_fallback"})
NONNEG_FLOAT_SETTINGS = frozenset(
    {
        "mobile_min_reserve_mib",
        "mobile_overhead_margin_mib",
        "mobile_sustained_min_hours",
        "mobile_telemetry_ttl_s",
        "mobile_runtime_pressure_mib",
    }
)
SHARE_SETTINGS = frozenset(
    {"mobile_max_layer_share", "mobile_max_layer_share_qualified"}
)
INT_SETTINGS = frozenset({"mobile_canary_context"})
STRING_SETTINGS = frozenset(
    {"mobile_canary_size", "mobile_canary_unit", "mobile_canary_model"}
)
# Optional operator override for the per-phone minimum layer share.  Leaving
# it unset keeps the built-in 15% (1-2 phones) / 10% (3+ phones) defaults.
OPTIONAL_SETTINGS = frozenset({"mobile_min_layer_share"})
KNOWN_SETTINGS = frozenset(DEFAULTS) | OPTIONAL_SETTINGS

_TRUTHY = frozenset({"1", "true", "yes", "y", "on", "enable", "enabled", "allow", "allowed"})
_FALSEY = frozenset({"0", "false", "no", "n", "off", "disable", "disabled", "deny", "denied"})

_lock = threading.RLock()


def policy_store_path(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None and str(path).strip():
        return Path(path).expanduser()
    for key in ENV_PATH_KEYS:
        raw = str(os.environ.get(key, "") or "").strip()
        if raw:
            return Path(raw).expanduser()
    return Path(DEFAULT_POLICY_PATH)


def empty_store() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": None,
        "settings": {},
    }


def load_store(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    resolved = policy_store_path(path)
    document = empty_store()
    try:
        with _lock:
            raw = resolved.read_text(encoding="utf-8")
        parsed = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        return document
    if not isinstance(parsed, Mapping):
        return document
    raw_settings = parsed.get("settings")
    if raw_settings is None:
        raw_settings = parsed.get("policy")
    settings: dict[str, Any] = {}
    if isinstance(raw_settings, Mapping):
        for key, value in raw_settings.items():
            if key in KNOWN_SETTINGS:
                try:
                    settings[key] = _coerce_stored(key, value)
                except ValueError:
                    continue
    document["updated_at"] = parsed.get("updated_at") if isinstance(parsed.get("updated_at"), (int, float, str)) else None
    document["settings"] = settings
    return document


def _coerce_stored(key: str, value: Any) -> Any:
    if key in BOOL_SETTINGS:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in _TRUTHY:
                return True
            if lowered in _FALSEY:
                return False
        if isinstance(value, (int, float)):
            return bool(value)
        raise ValueError(f"{key} must be boolean")
    if key in SHARE_SETTINGS or key in OPTIONAL_SETTINGS:
        return _parse_share(value, key)
    if key in INT_SETTINGS:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"{key} must be a positive integer")
        number = float(value)
        if not math.isfinite(number) or number <= 0 or float(int(number)) != number:
            raise ValueError(f"{key} must be a positive integer")
        return int(number)
    if key in NONNEG_FLOAT_SETTINGS:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"{key} must be a finite non-negative number")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{key} must be a finite non-negative number")
        if key in {"mobile_telemetry_ttl_s", "mobile_sustained_min_hours"} and number <= 0:
            raise ValueError(f"{key} must be positive")
        return number
    if key in STRING_SETTINGS:
        if key == "mobile_canary_size" and isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"{key} must be a finite non-negative number or string")
            return int(number) if number.is_integer() else number
        if key == "mobile_canary_unit":
            if not isinstance(value, str):
                raise ValueError("mobile_canary_unit must be 'layers' or 'tokens'")
            unit = value.strip().lower()
            if unit not in {"layers", "tokens"}:
                raise ValueError("mobile_canary_unit must be 'layers' or 'tokens'")
            return unit
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
        return value.strip()
    raise ValueError(f"unknown mobile policy setting: {key}")


def _parse_share(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a fraction or percentage")
    if isinstance(value, str):
        text = value.strip()
        is_percent = text.endswith("%")
        if is_percent:
            text = text[:-1].strip()
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"{label} must be a fraction or percentage") from exc
        if is_percent:
            number /= 100.0
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError(f"{label} must be a fraction or percentage")
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    if number < 0 or number > 1:
        raise ValueError(f"{label} must be between 0 and 1 (or 0% and 100%)")
    return round(number, 8)


def _parse_env(key: str, raw: str) -> Any:
    try:
        return _coerce_stored(key, raw)
    except ValueError:
        return None


def policy_settings(
    environ: Mapping[str, Any] | None = None,
    *,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Return effective settings with env > store > defaults precedence."""
    stored = load_store(path).get("settings") or {}
    source = os.environ if environ is None else environ
    effective = dict(DEFAULTS)
    sources: dict[str, str] = {key: "default" for key in DEFAULTS}
    for key, value in stored.items():
        if key in KNOWN_SETTINGS:
            effective[key] = value
            sources[key] = "persistent_store"
    for key, env_keys in ENV_KEYS_BY_SETTING.items():
        for env_key in env_keys:
            raw = str(source.get(env_key, "") or "").strip()
            if not raw:
                continue
            parsed = _parse_env(key, raw)
            if parsed is not None:
                effective[key] = parsed
                sources[key] = env_key
            else:
                sources[key] = f"{sources.get(key, 'default')}:invalid_{env_key}_ignored"
            break
    return {
        **effective,
        "sources": sources,
        "policy_path": str(policy_store_path(path)),
    }


def get_policy(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    return policy_settings(path=path)


SHARE_PERCENT_ALIASES = (
    "mobile_max_share_pct",
    "max_mobile_share_pct",
    "mobile_max_share_percent",
    "max_mobile_share_percent",
    "mobile_max_layer_share_pct",
)
CANARY_UNIT_ALIASES = ("canary_unit", "canary_size_unit", "canary_mode")
CANARY_SIZE_ALIASES = ("canary_size", "canary_layers", "canary_tokens", "mobile_canary_size")


def _parse_percentage(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a percentage between 0 and 100")
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("%"):
            text = text[:-1].strip()
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f"{label} must be a percentage between 0 and 100") from exc
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        raise ValueError(f"{label} must be a percentage between 0 and 100")
    if not math.isfinite(number) or number < 0 or number > 100:
        raise ValueError(f"{label} must be between 0 and 100")
    return number


def normalize_update_settings(updates: Mapping[str, Any]) -> dict[str, Any]:
    """Translate Dashboard control payload aliases to canonical policy settings.

    Canonical settings remain ``mobile_max_layer_share`` (fraction),
    ``mobile_canary_size`` and ``mobile_canary_unit``. The Dashboard sends
    ``mobile_max_share_pct`` and ``canary_unit``/``canary_size`` plus typed
    ``canary_layers``/``canary_tokens``; those aliases are accepted without
    weakening validation.
    """
    if not isinstance(updates, Mapping):
        raise ValueError("policy update payload must be an object")
    if isinstance(updates.get("settings"), Mapping):
        updates = updates["settings"]
    raw = dict(updates)
    allowed = set(KNOWN_SETTINGS) | set(SHARE_PERCENT_ALIASES) | set(CANARY_UNIT_ALIASES) | {"canary_size", "canary_layers", "canary_tokens"}
    unknown = sorted(set(raw).difference(allowed))
    if unknown:
        raise ValueError(f"unknown mobile policy setting: {unknown[0]}")
    normalized: dict[str, Any] = {
        key: value for key, value in raw.items() if key in KNOWN_SETTINGS
    }
    # Percentage alias -> canonical fraction. Canonical value wins if both sent.
    for alias in SHARE_PERCENT_ALIASES:
        if alias not in raw:
            continue
        pct = _parse_percentage(raw[alias], alias)
        normalized.setdefault("mobile_max_layer_share", round(pct / 100.0, 8))
    # Unit and typed size aliases.
    unit_value: str | None = None
    for alias in CANARY_UNIT_ALIASES:
        if alias in raw:
            if not isinstance(raw[alias], str) or raw[alias].strip().lower() not in {"layers", "tokens"}:
                raise ValueError(f"{alias} must be 'layers' or 'tokens'")
            unit_value = raw[alias].strip().lower()
            break
    typed_present = [key for key in ("canary_layers", "canary_tokens") if key in raw]
    if unit_value is None and typed_present:
        if len(typed_present) == 1:
            unit_value = "layers" if typed_present[0] == "canary_layers" else "tokens"
        elif raw.get("canary_layers") != raw.get("canary_tokens"):
            raise ValueError("canary_layers and canary_tokens disagree; specify canary_unit")
        else:
            unit_value = "layers"
    if unit_value is not None:
        normalized.setdefault("mobile_canary_unit", unit_value)
    size_alias_present = False
    if "canary_size" in raw:
        size_alias_present = True
    if "canary_layers" in raw:
        if unit_value == "tokens":
            raise ValueError("canary_layers cannot be combined with canary_unit=tokens")
        size_alias_present = True
        normalized.setdefault("mobile_canary_size", raw["canary_layers"])
    if "canary_tokens" in raw:
        if unit_value == "layers":
            raise ValueError("canary_tokens cannot be combined with canary_unit=layers")
        size_alias_present = True
        normalized.setdefault("mobile_canary_size", raw["canary_tokens"])
    if size_alias_present and "mobile_canary_size" not in normalized:
        normalized["mobile_canary_size"] = raw.get("canary_size")
    # If typed size was supplied alongside canary_size, verify they agree.
    if "canary_size" in raw and "mobile_canary_size" in normalized:
        try:
            if float(raw["canary_size"]) != float(normalized["mobile_canary_size"]):
                raise ValueError("canary_size disagrees with typed canary size")
        except (TypeError, ValueError):
            if raw["canary_size"] != normalized["mobile_canary_size"]:
                raise ValueError("canary_size disagrees with typed canary size")
    return normalized


def update_policy_settings(
    updates: Mapping[str, Any],
    *,
    path: str | os.PathLike[str] | None = None,
    now: float | None = None,
) -> tuple[dict[str, Any], bool]:
    updates = normalize_update_settings(updates)
    validated: dict[str, Any] = {}
    for key, value in updates.items():
        validated[key] = _coerce_stored(key, value)
    with _lock:
        store = load_store(path)
        merged = dict(store.get("settings") or {})
        merged.update(validated)
        document = {
            "schema_version": SCHEMA_VERSION,
            "updated_at": time.time() if now is None else float(now),
            "settings": merged,
        }
        resolved = policy_store_path(path)
        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
            descriptor, temp_name = tempfile.mkstemp(
                prefix=f".{resolved.name}.", suffix=".tmp", dir=str(resolved.parent)
            )
            temp_path = Path(temp_name)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    try:
                        os.fsync(handle.fileno())
                    except OSError:
                        pass
                os.replace(str(temp_path), str(resolved))
            except Exception:
                try:
                    temp_path.unlink()
                except OSError:
                    pass
                raise
            ok = True
        except (OSError, ValueError, TypeError):
            ok = False
    return policy_settings(path=path), ok


def reset_policy_store(path: str | os.PathLike[str] | None = None) -> bool:
    try:
        target = policy_store_path(path)
        if target.exists():
            target.unlink()
        return True
    except OSError:
        return False


def policy_fingerprint(
    environ: Mapping[str, Any] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> str:
    settings = policy_settings(environ, path=path)
    payload = {key: settings.get(key) for key in sorted(KNOWN_SETTINGS)}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def policy_metadata(
    environ: Mapping[str, Any] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    settings = policy_settings(environ, path=path)
    return {
        "settings": {key: settings.get(key) for key in sorted(KNOWN_SETTINGS)},
        "sources": dict(settings.get("sources") or {}),
        "policy_path": settings.get("policy_path"),
        "fingerprint": policy_fingerprint(environ, path),
        "env_keys_by_setting": {
            key: list(value) for key, value in ENV_KEYS_BY_SETTING.items()
        },
    }


def settings_api_payload(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    settings = policy_settings(path=path)
    data = {key: settings.get(key) for key in sorted(KNOWN_SETTINGS)}
    max_share = data.get("mobile_max_layer_share")
    try:
        max_share_pct = round(float(max_share) * 100.0, 6)
    except (TypeError, ValueError):
        max_share_pct = None
    canary_unit = data.get("mobile_canary_unit") or "layers"
    canary_size = data.get("mobile_canary_size")
    canary_size_numeric = (
        canary_size
        if isinstance(canary_size, (int, float)) and not isinstance(canary_size, bool)
        else None
    )
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "path": str(policy_store_path(path)),
        "settings": data,
        "policy": data,
        "sources": dict(settings.get("sources") or {}),
        "defaults": dict(DEFAULTS),
        "overhead_margin_mib": settings.get("mobile_overhead_margin_mib"),
        "mobile_min_reserve_mib": settings.get("mobile_min_reserve_mib"),
        "mobile_max_share_pct": max_share_pct,
        "mobile_max_layer_share": settings.get("mobile_max_layer_share"),
        "mobile_max_layer_share_qualified": settings.get(
            "mobile_max_layer_share_qualified"
        ),
        "mobile_canary_size": canary_size,
        "canary_size": canary_size_numeric,
        "canary_unit": canary_unit,
        "canary_layers": canary_size_numeric if canary_unit == "layers" else None,
        "canary_tokens": canary_size_numeric if canary_unit == "tokens" else None,
        "mobile_canary_unit": canary_unit,
        "mobile_canary_model": settings.get("mobile_canary_model"),
        "mobile_canary_context": settings.get("mobile_canary_context"),
        "automatic_fallback": settings.get("automatic_fallback"),
        "allow_mobile_placement": settings.get("allow_mobile_placement"),
        "fingerprint": policy_fingerprint(path=path),
        "env_keys_by_setting": {
            key: list(value) for key, value in ENV_KEYS_BY_SETTING.items()
        },
    }


__all__ = [
    "DEFAULTS",
    "DEFAULT_POLICY_PATH",
    "ENV_KEYS_BY_SETTING",
    "ENV_PATH_KEYS",
    "KNOWN_SETTINGS",
    "SCHEMA_VERSION",
    "empty_store",
    "get_policy",
    "load_store",
    "policy_fingerprint",
    "policy_metadata",
    "policy_settings",
    "policy_store_path",
    "reset_policy_store",
    "settings_api_payload",
    "update_policy_settings",
]
