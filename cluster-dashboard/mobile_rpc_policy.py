#!/usr/bin/env python3
"""Fail-safe mobile/phone RPC placement policy and memory accounting helpers.

The Galaxy S23 PrivateLM cluster worker was measured with a fixed ~4.3 GiB
memory overhead on top of model weights (493 MiB model -> ~4.8 GB kill;
1.27 GB model -> ~5.6 GB kill).  Mobile RPC placement is therefore paused by
default until the phone-side worker overhead fix is verified.

Opt-in configuration (read at call time so tests and long-running services can
gate changes safely):

* ``COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED`` / ``MOBILE_RPC_ENABLED``
  truthy enables phone RPC placement/capacity; default false.
* ``COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB`` /
  ``MOBILE_WORKER_OVERHEAD_MIB`` overrides the measured per-phone worker
  overhead in MiB; default 4403 (measured ~4.3 GiB, ~12x the previously
  assumed ~0.35 GiB).
* ``COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE`` /
  ``MOBILE_MIN_LAYER_SHARE`` configures the mandatory minimum layer share
  per qualified phone.  Values are fractions in ``[0, 0.5]`` (or percentages
  such as ``15%``); finite out-of-range values are clamped, non-finite or
  unparseable values are ignored in favour of the safe default policy
  (15% for 1-2 qualified phones, 10% for 3+).  Whole layers are rounded UP.

When enabled, mobile weight budget is:

    weights <= memory_basis - mobile_worker_overhead_mib
               - safety_reserve - kv_reserve - compute_buffer - rpc_overhead

where ``memory_basis`` prefers an explicit ``allocatable_mib`` field on the
mobile row (or its mDNS/registry metadata) and falls back to ``free_mib`` only
when no allocatable value is present.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

ENABLED_ENV_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED",
    "MOBILE_RPC_ENABLED",
)
OVERHEAD_ENV_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB",
    "MOBILE_WORKER_OVERHEAD_MIB",
)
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
DEFAULT_OVERHEAD_SOURCE = "default_measured_galaxy_s23_worker_overhead"
MOBILE_WORKER_OVERHEAD_EVIDENCE = (
    "Galaxy S23 PrivateLM cluster worker lmkd-killed mid-transfer during "
    "Qwen3.5-35B load: measured ~4.3 GiB fixed memory overhead on top of "
    "model weights (493 MB model -> ~4.8 GB kill; 1.27 GB model -> "
    "~5.6 GB kill), ~12x the previously assumed ~0.35 GiB."
)

MOBILE_RPC_DISABLED_CODE = "mobile_rpc_disabled_worker_overhead"
MOBILE_RPC_DISABLED_REASON = (
    "Mobile RPC placement paused until phone worker memory-overhead fix is "
    "verified (measured ~4.3 GiB overhead)"
)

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
    """True only when an explicit opt-in env gate enables mobile RPC."""
    for key in ENABLED_ENV_KEYS:
        raw = _env_get(environ, key)
        if raw:
            return _truthy(raw)
    return False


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
    """Measured fixed per-phone worker overhead in MiB (default 4403)."""
    for key in OVERHEAD_ENV_KEYS:
        raw = _env_get(environ, key)
        if raw:
            parsed = _parse_overhead(raw)
            if parsed is not None:
                return parsed
            return DEFAULT_MOBILE_WORKER_OVERHEAD_MIB
    return DEFAULT_MOBILE_WORKER_OVERHEAD_MIB


def mobile_worker_overhead_source(environ: Mapping[str, Any] | None = None) -> str:
    """Configuration/evidence source label for the active overhead value."""
    for key in OVERHEAD_ENV_KEYS:
        raw = _env_get(environ, key)
        if raw:
            if _parse_overhead(raw) is not None:
                return key
            return f"{DEFAULT_OVERHEAD_SOURCE}:invalid_{key}_ignored"
    return DEFAULT_OVERHEAD_SOURCE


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
    """Return (configured_share_or_None, source_label)."""
    for key in MIN_SHARE_ENV_KEYS:
        raw = _env_get(environ, key)
        if raw:
            parsed, clamped = _parse_min_layer_share(raw)
            if parsed is None:
                return None, f"invalid_{key}_ignored"
            if clamped:
                return parsed, f"{key}:clamped_to_{parsed:.4g}"
            return parsed, key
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
    return {
        "enabled": bool(mobile_rpc_enabled(environ)),
        "mobile_rpc_enabled": bool(mobile_rpc_enabled(environ)),
        "worker_overhead_mib": mobile_worker_overhead_mib(environ),
        "mobile_worker_overhead_mib": mobile_worker_overhead_mib(environ),
        "overhead_source": mobile_worker_overhead_source(environ),
        "mobile_worker_overhead_source": mobile_worker_overhead_source(environ),
        "overhead_evidence": MOBILE_WORKER_OVERHEAD_EVIDENCE,
        "disabled_code": MOBILE_RPC_DISABLED_CODE,
        "disabled_reason": MOBILE_RPC_DISABLED_REASON,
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
        if "allocatable_mib" in container:
            value = _as_nonneg_number(container.get("allocatable_mib"))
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
    """Overhead to subtract for one mobile backend (0 for non-mobile/disabled)."""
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
    )
    return max(0.0, basis - reserve)
