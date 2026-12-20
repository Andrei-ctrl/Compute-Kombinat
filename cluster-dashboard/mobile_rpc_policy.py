#!/usr/bin/env python3
"""Per-device mobile/phone RPC placement policy and memory budget helpers.

Mobile placement is dynamic per device by default: there is no blanket global
exclusion.  Every qualified, protocol-compatible phone is admitted
independently from its own telemetry contract and measured overhead profile.
Stale/unavailable telemetry yields zero scheduling capacity for that phone
only, with an explicit exclusion code/reason.

Controls (read at call time so tests and long-running services can change them
safely):

* ``COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED`` / ``MOBILE_RPC_ENABLED`` — optional
  operator kill-switch; truthy/falsey when set.  Unset means dynamic
  per-device admission (default enabled).
* ``COMPUTE_KOMBINAT_MOBILE_ALLOW_PLACEMENT`` / ``MOBILE_ALLOW_PLACEMENT`` —
  persistent policy alias (see ``mobile_policy.py``).
* ``COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB`` /
  ``MOBILE_WORKER_OVERHEAD_MIB`` — explicit global override of per-device
  measured profiles; unset uses ``mobile_worker_profiles`` (default 4403 MiB
  Galaxy S23 conservative profile).
* ``COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE`` /
  ``MOBILE_MIN_LAYER_SHARE`` — mandatory minimum share per qualified phone.
* ``COMPUTE_KOMBINAT_MOBILE_MIN_RESERVE_MIB``,
  ``COMPUTE_KOMBINAT_MOBILE_MAX_LAYER_SHARE`` (+ ``_QUALIFIED``),
  ``COMPUTE_KOMBINAT_MOBILE_OVERHEAD_MARGIN_MIB`` — see ``mobile_policy.py``.

Per-device weight budget formula:

    usable = allocatable_memory - peak_worker_overhead - overhead_margin
             - kv_share - compute_buffer - rpc_overhead - safety_margin
             - min_reserve

where ``allocatable_memory`` prefers an explicit ``alloc``/``allocatable``
mDNS/registry/telemetry value (fresh => measured) and falls back to raw
available RAM only as an ``estimated`` basis.  Stale or unavailable telemetry
has zero scheduling capacity.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

import mobile_policy
import mobile_telemetry
import mobile_worker_profiles

ENABLED_ENV_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED",
    "MOBILE_RPC_ENABLED",
)
OVERHEAD_ENV_KEYS = mobile_worker_profiles.OVERHEAD_ENV_KEYS
MIN_SHARE_ENV_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
    "MOBILE_MIN_LAYER_SHARE",
)

DEFAULT_MOBILE_MIN_LAYER_SHARE_SINGLE_OR_PAIR = 0.15
DEFAULT_MOBILE_MIN_LAYER_SHARE_MULTI = 0.10
MAX_MOBILE_MIN_LAYER_SHARE = 0.5
DEFAULT_MIN_SHARE_SOURCE_SINGLE_OR_PAIR = "default_policy_1_2_phones_15pct"
DEFAULT_MIN_SHARE_SOURCE_MULTI = "default_policy_3plus_phones_10pct"
DEFAULT_MIN_SHARE_SOURCE = (
    "default_policy_15pct_1_2_phones_10pct_3plus"
)

# Galaxy S23 PrivateLM cluster worker measurement (493 MB model -> ~4.8 GB
# kill; 1.27 GB model -> ~5.6 GB kill): fixed ~4.3 GiB overhead beyond model
# weights, ~12x the previously assumed ~0.35 GiB.
DEFAULT_MOBILE_WORKER_OVERHEAD_MIB = 4403.0
DEFAULT_OVERHEAD_SOURCE = mobile_worker_profiles.DEFAULT_OVERHEAD_SOURCE
MOBILE_WORKER_OVERHEAD_EVIDENCE = (
    "Galaxy S23 PrivateLM cluster worker lmkd-killed mid-transfer during "
    "Qwen3.5-35B load: measured ~4.3 GiB fixed memory overhead on top of "
    "model weights (493 MB model -> ~4.8 GB kill; 1.27 GB model -> "
    "~5.6 GB kill), ~12x the previously assumed ~0.35 GiB."
)

# Explicit operator/global kill-switch (not the default behavior).
MOBILE_RPC_DISABLED_CODE = "mobile_placement_disabled_by_policy"
MOBILE_RPC_DISABLED_REASON = (
    "Mobile placement disabled by operator policy (per-device admission is "
    "enabled by default when this kill-switch is unset)"
)
MOBILE_PLACEMENT_DISABLED_CODE = MOBILE_RPC_DISABLED_CODE
MOBILE_PLACEMENT_DISABLED_REASON = MOBILE_RPC_DISABLED_REASON

# Per-device admission exclusion codes.
MOBILE_STALE_TELEMETRY_CODE = "stale_telemetry"
MOBILE_TELEMETRY_UNAVAILABLE_CODE = "unavailable_telemetry"
MOBILE_INSUFFICIENT_MEMORY_CODE = "insufficient_allocatable_memory"
MOBILE_DRAINED_CODE = "mobile_worker_drained"
MOBILE_QUARANTINED_CODE = "mobile_worker_quarantined"

MOBILE_KINDS = frozenset({"phone", "unified", "android", "ios", "iphone", "ipad", "ipados"})
_UNIFIED_KINDS = frozenset({"phone", "unified"})
_TRUTHY = frozenset({"1", "true", "yes", "y", "on", "enable", "enabled", "allow", "allowed"})


def _env_get(environ: Mapping[str, Any] | None, key: str) -> str:
    source = os.environ if environ is None else environ
    value = source.get(key, "")
    if value is None:
        return ""
    return str(value).strip()


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    return bool(value)


def mobile_rpc_enabled(environ: Mapping[str, Any] | None = None) -> bool:
    """True unless an explicit kill-switch or persistent policy disables it.

    Default is dynamic per-device admission, not global exclusion.
    """
    for key in ENABLED_ENV_KEYS:
        raw = _env_get(environ, key)
        if raw:
            return _truthy(raw)
    settings = mobile_policy.policy_settings(environ)
    return bool(settings.get("allow_mobile_placement", True))


def mobile_placement_allowed(environ: Mapping[str, Any] | None = None) -> bool:
    return mobile_rpc_enabled(environ)


def mobile_placement_disabled_reason(environ: Mapping[str, Any] | None = None) -> tuple[str, str]:
    """Return (code, reason) for the operator/global kill-switch."""
    for key in ENABLED_ENV_KEYS:
        raw = _env_get(environ, key)
        if raw and not _truthy(raw):
            return MOBILE_RPC_DISABLED_CODE, MOBILE_RPC_DISABLED_REASON
    if not mobile_rpc_enabled(environ):
        return MOBILE_RPC_DISABLED_CODE, MOBILE_RPC_DISABLED_REASON
    return "", ""


def _parse_overhead(raw: str) -> float | None:
    if not raw:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def mobile_worker_overhead_mib(
    environ: Mapping[str, Any] | None = None,
) -> float:
    """Global/default fixed per-phone worker overhead in MiB (default 4403)."""
    override = mobile_worker_profiles._env_overhead(environ)
    if override is not None:
        return float(override[0])
    return DEFAULT_MOBILE_WORKER_OVERHEAD_MIB


def mobile_worker_overhead_source(environ: Mapping[str, Any] | None = None) -> str:
    """Configuration/evidence source label for the global overhead value."""
    source = os.environ if environ is None else environ
    for key in OVERHEAD_ENV_KEYS:
        raw = str(source.get(key, "") or "").strip()
        if raw:
            if _parse_overhead(raw) is not None:
                return key
            return f"{DEFAULT_OVERHEAD_SOURCE}:invalid_{key}_ignored"
    return DEFAULT_OVERHEAD_SOURCE


def mobile_worker_overhead_row(
    row: Mapping[str, Any] | None,
    *,
    environ: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Resolve per-device overhead profile (env override > measured > default)."""
    settings = mobile_policy.policy_settings(environ)
    margin = float(settings.get("mobile_overhead_margin_mib") or 0.0)
    return mobile_worker_profiles.effective_worker_overhead(
        row,
        environ=environ,
        overhead_margin_mib=margin,
        now=now,
    )


def mobile_min_reserve_mib(environ: Mapping[str, Any] | None = None) -> float:
    settings = mobile_policy.policy_settings(environ)
    return max(0.0, float(settings.get("mobile_min_reserve_mib") or 0.0))


def mobile_overhead_margin_mib(environ: Mapping[str, Any] | None = None) -> float:
    settings = mobile_policy.policy_settings(environ)
    return max(0.0, float(settings.get("mobile_overhead_margin_mib") or 0.0))


def mobile_max_layer_share(
    environ: Mapping[str, Any] | None = None,
    *,
    sustained: bool = False,
) -> float:
    settings = mobile_policy.policy_settings(environ)
    key = "mobile_max_layer_share_qualified" if sustained else "mobile_max_layer_share"
    value = float(settings.get(key) or 0.0)
    return max(0.0, min(1.0, value))


def mobile_max_layer_share_layers(
    n_layers: int,
    environ: Mapping[str, Any] | None = None,
    *,
    sustained: bool = False,
) -> int:
    layers = max(0, int(n_layers))
    if layers <= 0:
        return 0
    share = mobile_max_layer_share(environ, sustained=sustained)
    if share <= 0:
        return 0
    return int(math.floor(layers * share + 1e-9))


def _timestamp_epoch(value: Any) -> float | None:
    from datetime import datetime, timezone

    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            return None
        if number > 10_000_000_000:
            number /= 1000.0
        return number
    text = str(value).strip()
    if not text:
        return None
    try:
        return _timestamp_epoch(float(text))
    except (TypeError, ValueError):
        pass
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def mobile_worker_qualification_record(row: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        return {}
    qualification = row.get("qualification")
    if isinstance(qualification, Mapping):
        return dict(qualification)
    record = row.get("qualification_record")
    if isinstance(record, Mapping):
        return dict(record)
    return {}


def mobile_worker_is_sustained(
    row: Mapping[str, Any] | None,
    *,
    now: float | None = None,
    environ: Mapping[str, Any] | None = None,
) -> bool:
    """True when a qualified phone has sustained qualification evidence.

    Explicit ``sustained_qualification`` / ``qualified_sustained`` flags on the
    row or qualification metadata win.  Otherwise a passing qualification
    older than ``mobile_sustained_min_hours`` (default 24h) expands the cap.
    """
    qualification = mobile_worker_qualification_record(row)
    settings = mobile_policy.policy_settings(environ)
    min_hours = float(settings.get("mobile_sustained_min_hours") or 24.0)
    containers: list[Mapping[str, Any]] = [qualification]
    if isinstance(row, Mapping):
        containers.append(row)
        for nested_key in ("qualification_record", "mdns", "registry"):
            nested = row.get(nested_key)
            if isinstance(nested, Mapping):
                containers.append(nested)
    for container in containers:
        for key in ("sustained_qualification", "qualified_sustained", "sustained"):
            if key in container and container.get(key) is not None:
                return _truthy(container.get(key))
    # No explicit flag: age-based sustained qualification requires passed gates
    # (when gates exist) and a fresh-enough historical qualification timestamp.
    for container in containers:
        gates = container.get("gates")
        if gates is not None:
            try:
                import mobile_qualification

                if not mobile_qualification.gates_all_passed(gates):
                    continue
            except Exception:  # noqa: BLE001
                pass
        for key in ("sustained_since", "qualified_at", "last_run_at"):
            epoch = _timestamp_epoch(container.get(key))
            if epoch is None:
                continue
            current = now if now is not None else __import__("time").time()
            if current - epoch >= max(0.0, min_hours) * 3600.0:
                return True
            break
    return False


def _parse_min_layer_share(raw: str) -> tuple[float | None, bool]:
    """Parse a share fraction/percent; return (value, was_clamped)."""
    text = str(raw or "").strip()
    if not text:
        return None, False
    is_percent = text.endswith("%")
    if is_percent:
        text = text[:-1].strip()
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None, False
    if not math.isfinite(value):
        return None, False
    if is_percent:
        value /= 100.0
    clamped = min(MAX_MOBILE_MIN_LAYER_SHARE, max(0.0, value))
    return clamped, abs(clamped - value) > 1e-12


def _configured_min_layer_share(
    environ: Mapping[str, Any] | None = None,
) -> tuple[float | None, str]:
    """Return (configured_share_or_None, source_label).

    Environment keys take precedence; an unset environment can use the
    persistent dashboard policy setting ``mobile_min_layer_share``. Without
    either override the built-in 15%/10% defaults apply.
    """
    for key in MIN_SHARE_ENV_KEYS:
        raw = _env_get(environ, key)
        if raw:
            parsed, clamped = _parse_min_layer_share(raw)
            if parsed is None:
                return None, f"invalid_{key}_ignored"
            if clamped:
                return parsed, f"{key}:clamped_to_{parsed:.4g}"
            return parsed, key
    settings = mobile_policy.policy_settings(environ)
    stored = settings.get("mobile_min_layer_share")
    if stored is not None:
        parsed, clamped = _parse_min_layer_share(str(stored))
        if parsed is not None:
            if clamped:
                return parsed, f"mobile_policy:mobile_min_layer_share:clamped_to_{parsed:.4g}"
            return parsed, "mobile_policy:mobile_min_layer_share"
    return None, ""


def configured_mobile_min_layer_share(
    environ: Mapping[str, Any] | None = None,
) -> float | None:
    value, _source = _configured_min_layer_share(environ)
    return value


def mobile_min_layer_share(
    qualified_phones: int,
    environ: Mapping[str, Any] | None = None,
) -> float:
    """Mandatory minimum layer share (fraction) per qualified phone."""
    configured, _source = _configured_min_layer_share(environ)
    if configured is not None:
        return configured
    count = max(0, int(qualified_phones))
    if count <= 0:
        return 0.0
    if count <= 2:
        return DEFAULT_MOBILE_MIN_LAYER_SHARE_SINGLE_OR_PAIR
    return DEFAULT_MOBILE_MIN_LAYER_SHARE_MULTI


def mobile_min_layer_share_source(
    qualified_phones: int,
    environ: Mapping[str, Any] | None = None,
) -> str:
    configured, source = _configured_min_layer_share(environ)
    if configured is not None:
        return source
    count = max(0, int(qualified_phones))
    suffix = f":{source}" if source else ""
    if count <= 0:
        return f"no_qualified_phones{suffix}"
    if count <= 2:
        return f"{DEFAULT_MIN_SHARE_SOURCE_SINGLE_OR_PAIR}{suffix}"
    return f"{DEFAULT_MIN_SHARE_SOURCE_MULTI}{suffix}"


def mobile_min_layer_share_layers(
    qualified_phones: int,
    n_layers: int,
    environ: Mapping[str, Any] | None = None,
) -> int:
    """Whole mandatory minimum layers per phone (rounded UP)."""
    count = max(0, int(qualified_phones))
    layers = max(0, int(n_layers))
    if count <= 0 or layers <= 0:
        return 0
    share = mobile_min_layer_share(count, environ)
    if share <= 0:
        return 0
    return int(math.ceil(layers * share - 1e-9))


def mobile_min_layer_share_percent(
    qualified_phones: int,
    environ: Mapping[str, Any] | None = None,
) -> int | float:
    percent = mobile_min_layer_share(qualified_phones, environ) * 100.0
    rounded = round(percent, 6)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


def policy_metadata(environ: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Serializable mobile policy metadata for plans/previews/accounting."""
    configured_share, configured_source = _configured_min_layer_share(environ)
    enabled = bool(mobile_rpc_enabled(environ))
    settings = mobile_policy.policy_settings(environ)
    disabled_code, disabled_reason = (
        mobile_placement_disabled_reason(environ)
        if not enabled
        else ("", "")
    )
    return {
        "enabled": enabled,
        "mobile_rpc_enabled": enabled,
        "dynamic_per_device_admission": True,
        "global_kill_switch": not enabled,
        "worker_overhead_mib": mobile_worker_overhead_mib(environ),
        "mobile_worker_overhead_mib": mobile_worker_overhead_mib(environ),
        "overhead_source": mobile_worker_overhead_source(environ),
        "mobile_worker_overhead_source": mobile_worker_overhead_source(environ),
        "overhead_evidence": MOBILE_WORKER_OVERHEAD_EVIDENCE,
        "disabled_code": disabled_code,
        "disabled_reason": disabled_reason,
        "enabled_env_keys": list(ENABLED_ENV_KEYS),
        "overhead_env_keys": list(OVERHEAD_ENV_KEYS),
        "mobile_min_layer_share": (
            configured_share
            if configured_share is not None
            else DEFAULT_MOBILE_MIN_LAYER_SHARE_SINGLE_OR_PAIR
        ),
        "mobile_min_layer_share_source": (
            configured_source if configured_share is not None else DEFAULT_MIN_SHARE_SOURCE
        ),
        "mobile_min_layer_share_configured": configured_share,
        "mobile_min_layer_share_default_single_or_pair": DEFAULT_MOBILE_MIN_LAYER_SHARE_SINGLE_OR_PAIR,
        "mobile_min_layer_share_default_multi": DEFAULT_MOBILE_MIN_LAYER_SHARE_MULTI,
        "mobile_min_layer_share_min": 0.0,
        "mobile_min_layer_share_max": MAX_MOBILE_MIN_LAYER_SHARE,
        "mobile_min_layer_share_env_keys": list(MIN_SHARE_ENV_KEYS),
        # Persistent runtime controls (dashboard /api/mobile/policy).
        "allow_mobile_placement": bool(settings.get("allow_mobile_placement", True)),
        "mobile_min_reserve_mib": float(settings.get("mobile_min_reserve_mib") or 0.0),
        "mobile_max_layer_share": float(settings.get("mobile_max_layer_share") or 0.0),
        "mobile_max_layer_share_qualified": float(
            settings.get("mobile_max_layer_share_qualified") or 0.0
        ),
        "mobile_overhead_margin_mib": float(
            settings.get("mobile_overhead_margin_mib") or 0.0
        ),
        "mobile_canary_size": settings.get("mobile_canary_size"),
        "mobile_canary_unit": settings.get("mobile_canary_unit") or "layers",
        "canary_unit": settings.get("mobile_canary_unit") or "layers",
        "canary_size": settings.get("mobile_canary_size"),
        "mobile_max_share_pct": round(float(settings.get("mobile_max_layer_share") or 0.0) * 100.0, 6),
        "mobile_canary_model": settings.get("mobile_canary_model"),
        "mobile_canary_context": settings.get("mobile_canary_context"),
        "automatic_fallback": bool(settings.get("automatic_fallback", True)),
        "mobile_sustained_min_hours": float(
            settings.get("mobile_sustained_min_hours") or 24.0
        ),
        "mobile_telemetry_ttl_s": float(settings.get("mobile_telemetry_ttl_s") or 45.0),
        "mobile_runtime_pressure_mib": float(
            settings.get("mobile_runtime_pressure_mib") or 256.0
        ),
        "policy_settings": {
            key: settings.get(key) for key in mobile_policy.KNOWN_SETTINGS
        },
        "policy_sources": dict(settings.get("sources") or {}),
        "policy_path": settings.get("policy_path"),
        "policy_fingerprint": mobile_policy.policy_fingerprint(environ),
        "mobile_worker_profiles_path": str(
            mobile_worker_profiles.profiles_store_path()
        ),
        "mobile_worker_profiles_env_keys": list(mobile_worker_profiles.ENV_PATH_KEYS),
    }


def _as_nonneg_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _endpoint_host(endpoint: Any) -> str:
    text = str(endpoint or "").strip()
    if not text:
        return ""
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        return text.strip("[]").lower()
    return host.strip("[]").lower()


def is_mobile_row(
    row: Mapping[str, Any] | None,
    *,
    phone_hosts: set[str] | None = None,
) -> bool:
    """True when a device/observation row represents a mobile worker."""
    if not isinstance(row, Mapping):
        return False
    for key in ("mobile", "phone", "is_phone"):
        if row.get(key) is not None and _truthy(row.get(key)):
            return True
    kind = str(row.get("kind") or row.get("device_kind") or row.get("backend_kind") or "").strip().lower()
    if kind in MOBILE_KINDS:
        return True
    platform = str(
        row.get("platform") or row.get("os") or row.get("os_name") or ""
    ).strip().lower()
    if platform in {"android", "ios", "iphone", "ipad", "ipados"} or "android" in platform or "ios" in platform:
        return True
    endpoint = str(row.get("endpoint") or row.get("address") or "")
    host = _endpoint_host(endpoint)
    phones = {str(item).strip().strip("[]").lower() for item in (phone_hosts or set()) if str(item).strip()}
    if host and host in phones:
        return True
    return False


def explicit_allocatable_mib(row: Mapping[str, Any] | None) -> float | None:
    """Return explicit non-negative allocatable_mib from row or nested telemetry."""
    if not isinstance(row, Mapping):
        return None
    containers: list[Mapping[str, Any]] = [row]
    seen: set[int] = set()
    nested_keys = (
        "mdns",
        "registry",
        "metrics",
        "txt",
        "memory",
        "resources",
        "qualification",
        "device_memory",
        "record",
        "worker",
    )
    index = 0
    while index < len(containers) and index < 64:
        container = containers[index]
        index += 1
        if id(container) in seen:
            continue
        seen.add(id(container))
        for key in (
            "allocatable_mib",
            "allocatable_memory_mib",
            "allocatable_memory",
            "alloc_mib",
            "alloc",
        ):
            if key in container:
                value = _as_nonneg_number(container.get(key))
                if value is not None:
                    return value
        for key in nested_keys:
            nested = container.get(key)
            if isinstance(nested, Mapping):
                containers.append(nested)
    return None


def mobile_memory_basis_mib(
    row: Mapping[str, Any] | None,
    *,
    fallback_free_mib: float | None = None,
) -> tuple[float, str]:
    """Return (basis_mib, source) preferring allocatable_mib over free_mib."""
    allocatable = explicit_allocatable_mib(row)
    if allocatable is not None:
        return allocatable, "allocatable_mib"
    free = _as_nonneg_number(row.get("free_mib")) if isinstance(row, Mapping) else None
    if free is None:
        free = _as_nonneg_number(fallback_free_mib)
    if free is None:
        return 0.0, "free_mib"
    return free, "free_mib"


def mobile_overhead_for_kind(
    kind: str,
    *,
    enabled: bool | None = None,
    environ: Mapping[str, Any] | None = None,
) -> float:
    """Default overhead for one mobile backend (0 for non-mobile/killed)."""
    if str(kind or "").strip().lower() not in _UNIFIED_KINDS:
        return 0.0
    active = mobile_rpc_enabled(environ) if enabled is None else bool(enabled)
    if not active:
        return 0.0
    return float(mobile_worker_overhead_mib(environ))


def compute_usable_weight_budget_mib(
    *,
    memory_basis_mib: float,
    safety_reserve_mib: float,
    kv_reserve_mib: float,
    compute_buffers_mib: float,
    rpc_overhead_mib: float,
    mobile_worker_overhead_mib: float = 0.0,
    overhead_margin_mib: float = 0.0,
    min_reserve_mib: float = 0.0,
) -> float:
    """Single reconciled budget formula shared by planner/accounting/admission."""
    basis = float(memory_basis_mib)
    if basis <= 0:
        return 0.0
    reserve = (
        float(safety_reserve_mib)
        + float(kv_reserve_mib)
        + float(compute_buffers_mib)
        + float(rpc_overhead_mib)
        + max(0.0, float(mobile_worker_overhead_mib))
        + max(0.0, float(overhead_margin_mib))
        + max(0.0, float(min_reserve_mib))
    )
    return max(0.0, basis - reserve)


def mobile_admission_budget(
    row: Mapping[str, Any] | None,
    *,
    environ: Mapping[str, Any] | None = None,
    kv_mib: float = 0.0,
    compute_buffers_mib: float = 0.0,
    rpc_overhead_mib: float = 0.0,
    safety_margin_mib: float = 0.0,
    min_reserve_mib: float | None = None,
    overhead_margin_mib: float | None = None,
    now: float | None = None,
    ttl_s: float | None = None,
) -> dict[str, Any]:
    """Per-device mobile memory admission with explicit contract/exclusions.

    Returns contract fields plus ``usable_mib`` (0 when excluded),
    ``excluded_code``/``excluded_reason`` and a full reserve breakdown.
    """
    settings = mobile_policy.policy_settings(environ)
    effective_ttl = (
        float(ttl_s)
        if ttl_s is not None
        else float(settings.get("mobile_telemetry_ttl_s") or 45.0)
    )
    contract = mobile_telemetry.memory_contract(row, now=now, ttl_s=effective_ttl)
    quality = str(contract.get("telemetry_quality") or mobile_telemetry.QUALITY_UNAVAILABLE)
    allocatable = contract.get("allocatable_memory")
    allocatable_value = float(allocatable) if isinstance(allocatable, (int, float)) else 0.0
    margin_setting = (
        float(overhead_margin_mib)
        if overhead_margin_mib is not None
        else float(settings.get("mobile_overhead_margin_mib") or 0.0)
    )
    overhead = mobile_worker_profiles.effective_worker_overhead(
        row,
        environ=environ,
        overhead_margin_mib=margin_setting,
        now=now,
    )
    # An explicit PrivateLM ``alloc`` advertisement (or the iOS worker's
    # usable-``ram`` contract) is already post-reserve model capacity.
    # Applying the historical worker overhead again would double-subtract the
    # same memory and incorrectly exclude current phones.
    alloc_includes_overhead = bool(
        contract.get("allocatable_includes_worker_overhead")
        or contract.get("allocatable_basis_source")
        in mobile_telemetry.POST_OVERHEAD_ALLOCATABLE_SOURCES
    )
    reported_peak_overhead = float(overhead.get("peak_overhead_mib") or 0.0)
    reported_effective_overhead = float(overhead.get("worker_overhead_mib") or 0.0)
    applied_peak_overhead = 0.0 if alloc_includes_overhead else reported_peak_overhead
    applied_effective_overhead = 0.0 if alloc_includes_overhead else reported_effective_overhead
    reserves = {
        "peak_worker_overhead_mib": applied_peak_overhead,
        "mobile_worker_overhead_mib": applied_effective_overhead,
        "reported_peak_worker_overhead_mib": reported_peak_overhead,
        "reported_mobile_worker_overhead_mib": reported_effective_overhead,
        "allocatable_includes_worker_overhead": alloc_includes_overhead,
        "overhead_margin_mib": float(overhead.get("overhead_margin_mib") or 0.0),
        "safety_reserve_mib": float(safety_margin_mib or 0.0),
        "kv_reserve_mib": float(kv_mib or 0.0),
        "compute_buffers_mib": float(compute_buffers_mib or 0.0),
        "rpc_overhead_mib": float(rpc_overhead_mib or 0.0),
        "mobile_min_reserve_mib": (
            max(0.0, float(min_reserve_mib))
            if min_reserve_mib is not None
            else max(0.0, float(settings.get("mobile_min_reserve_mib") or 0.0))
        ),
    }
    # mobile_worker_overhead_mib is the effective total (peak + margin);
    # peak/margin are exposed as breakdown fields, never double-subtracted.
    reserves["reserves_total_mib"] = (
        reserves["mobile_worker_overhead_mib"]
        + reserves["safety_reserve_mib"]
        + reserves["kv_reserve_mib"]
        + reserves["compute_buffers_mib"]
        + reserves["rpc_overhead_mib"]
        + reserves["mobile_min_reserve_mib"]
    )
    excluded_code = ""
    excluded_reason = ""
    usable = 0.0
    base_usable = 0.0
    deficit = 0.0
    if not mobile_rpc_enabled(environ):
        excluded_code, excluded_reason = mobile_placement_disabled_reason(environ)
        deficit = reserves["reserves_total_mib"]
    elif quality == mobile_telemetry.QUALITY_STALE:
        excluded_code = MOBILE_STALE_TELEMETRY_CODE
        excluded_reason = (
            "stale telemetry: "
            f"{contract.get('telemetry_quality_reason') or 'mobile telemetry is stale'} "
            "(zero scheduling capacity)"
        )
        deficit = reserves["reserves_total_mib"]
    elif quality == mobile_telemetry.QUALITY_UNAVAILABLE or allocatable is None:
        excluded_code = MOBILE_TELEMETRY_UNAVAILABLE_CODE
        excluded_reason = (
            "unavailable telemetry: "
            f"{contract.get('telemetry_quality_reason') or 'allocatable mobile memory is missing'} "
            "(zero scheduling capacity)"
        )
        deficit = reserves["reserves_total_mib"]
    elif allocatable_value <= 0 or quality not in {
        mobile_telemetry.QUALITY_MEASURED,
        mobile_telemetry.QUALITY_ESTIMATED,
    }:
        excluded_code = MOBILE_TELEMETRY_UNAVAILABLE_CODE
        excluded_reason = "unavailable telemetry: allocatable mobile memory is zero"
    else:
        base_usable = max(
            0.0,
            allocatable_value
            - reserves["peak_worker_overhead_mib"]
            - reserves["overhead_margin_mib"]
            - reserves["safety_reserve_mib"]
            - reserves["compute_buffers_mib"]
            - reserves["rpc_overhead_mib"]
            - reserves["mobile_min_reserve_mib"],
        )
        usable = max(0.0, base_usable - reserves["kv_reserve_mib"])
        if usable <= 1e-6 or base_usable <= 1e-6:
            usable = 0.0
            deficit = max(0.0, reserves["reserves_total_mib"] - allocatable_value)
            excluded_code = MOBILE_INSUFFICIENT_MEMORY_CODE
            excluded_reason = (
                "insufficient allocatable memory: "
                f"allocatable {allocatable_value:.1f} MiB, reserves "
                f"{reserves['reserves_total_mib']:.1f} MiB "
                f"(applied mobile worker overhead {reserves['mobile_worker_overhead_mib']:.0f} MiB, "
                f"margin {reserves['overhead_margin_mib']:.0f} MiB, "
                f"safety {reserves['safety_reserve_mib']:.0f} MiB, "
                f"kv {reserves['kv_reserve_mib']:.0f} MiB, "
                f"compute {reserves['compute_buffers_mib']:.0f} MiB, "
                f"rpc {reserves['rpc_overhead_mib']:.0f} MiB, "
                f"min reserve {reserves['mobile_min_reserve_mib']:.0f} MiB), "
                f"deficit {deficit:.1f} MiB"
            )
    return {
        # Full memory contract fields at top-level and under "contract".
        **{
            key: contract.get(key)
            for key in (
                "physical_memory",
                "system_available_memory",
                "worker_rss",
                "worker_native_allocations",
                "worker_backend_cache",
                "allocatable_memory",
                "observed_at",
                "telemetry_quality",
                "telemetry_quality_reason",
                "allocatable_basis",
                "allocatable_basis_source",
                "age_s",
                "stale",
                "scheduling_capacity_mib",
            )
        },
        "contract": contract,
        "memory_basis_mib": allocatable_value if allocatable is not None else None,
        "memory_basis_source": contract.get("allocatable_basis_source") or contract.get("memory_basis_source") or "",
        "allocatable_memory_basis": contract.get("allocatable_basis"),
        "usable_mib": usable,
        "base_usable_mib": base_usable,
        "deficit_mib": deficit,
        "excluded_code": excluded_code,
        "excluded_reason": excluded_reason,
        "reserves": reserves,
        "peak_worker_overhead_mib": reserves["peak_worker_overhead_mib"],
        "mobile_worker_overhead_mib": reserves["mobile_worker_overhead_mib"],
        "reported_peak_worker_overhead_mib": reserves["reported_peak_worker_overhead_mib"],
        "reported_mobile_worker_overhead_mib": reserves["reported_mobile_worker_overhead_mib"],
        "allocatable_includes_worker_overhead": reserves["allocatable_includes_worker_overhead"],
        "overhead_margin_mib": reserves["overhead_margin_mib"],
        "mobile_worker_overhead_source": overhead.get("overhead_source") or "",
        "overhead_source": overhead.get("overhead_source") or "",
        "overhead_source_detail": overhead.get("overhead_source_detail") or "",
        "profile_measured": bool(overhead.get("profile_measured")),
        "profile_device_id": overhead.get("profile_device_id"),
        "profile_confidence": overhead.get("profile_confidence"),
        "profile_sample_count": overhead.get("profile_sample_count"),
        "profile_updated_at": overhead.get("profile_updated_at"),
        "overhead_profile": overhead,
        "sustained_qualified": mobile_worker_is_sustained(row, now=now, environ=environ),
        "policy_settings": {
            key: settings.get(key) for key in mobile_policy.KNOWN_SETTINGS
        },
        "zero_capacity": quality in {
            mobile_telemetry.QUALITY_STALE,
            mobile_telemetry.QUALITY_UNAVAILABLE,
        },
    }


__all__ = [
    "DEFAULT_MOBILE_MIN_LAYER_SHARE_MULTI",
    "DEFAULT_MOBILE_MIN_LAYER_SHARE_SINGLE_OR_PAIR",
    "DEFAULT_MOBILE_WORKER_OVERHEAD_MIB",
    "DEFAULT_OVERHEAD_SOURCE",
    "ENABLED_ENV_KEYS",
    "MAX_MOBILE_MIN_LAYER_SHARE",
    "MIN_SHARE_ENV_KEYS",
    "MOBILE_INSUFFICIENT_MEMORY_CODE",
    "MOBILE_KINDS",
    "MOBILE_PLACEMENT_DISABLED_CODE",
    "MOBILE_PLACEMENT_DISABLED_REASON",
    "MOBILE_RPC_DISABLED_CODE",
    "MOBILE_RPC_DISABLED_REASON",
    "MOBILE_STALE_TELEMETRY_CODE",
    "MOBILE_TELEMETRY_UNAVAILABLE_CODE",
    "MOBILE_WORKER_OVERHEAD_EVIDENCE",
    "OVERHEAD_ENV_KEYS",
    "compute_usable_weight_budget_mib",
    "configured_mobile_min_layer_share",
    "explicit_allocatable_mib",
    "is_mobile_row",
    "mobile_admission_budget",
    "mobile_max_layer_share",
    "mobile_max_layer_share_layers",
    "mobile_min_layer_share",
    "mobile_min_layer_share_layers",
    "mobile_min_layer_share_percent",
    "mobile_min_layer_share_source",
    "mobile_min_reserve_mib",
    "mobile_memory_basis_mib",
    "mobile_overhead_for_kind",
    "mobile_overhead_margin_mib",
    "mobile_placement_allowed",
    "mobile_placement_disabled_reason",
    "mobile_rpc_enabled",
    "mobile_worker_is_sustained",
    "mobile_worker_overhead_mib",
    "mobile_worker_overhead_row",
    "mobile_worker_overhead_source",
    "policy_metadata",
]
