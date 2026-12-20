"""Presentation models for the redesigned dashboard backend.

The dashboard state endpoint historically returned one large diagnostic blob
(``/api/state``).  The redesigned Operations view needs three clearly separated
presentation layers while existing clients/tests keep the raw state fields:

* ``operations.summary`` - compact card data only (no raw diagnostics).
* ``operations.details`` - structured detail-drawer data keyed by worker id.
* ``operations.diagnostics`` - raw telemetry/evidence/timestamps/error codes.

This module is intentionally pure and stdlib-only so it can be unit tested and
reused without triggering any coordinator network/process probes.  It also
contains the lightweight serializers used by the deployment-history APIs.
"""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

MIB = 1024.0 * 1024.0
HISTORY_SUMMARY_TEXT_LIMIT = 180
MAX_WORKER_EVENTS = 20
MAX_ALERTS = 30

_VERIFIED_PLACEMENT_VERIFICATIONS = frozenset(
    {
        "runtime_verified",
        "runtime_memory_observed",
        "runtime_device_observed",
        "runtime_actual",
        "verified",
        "placement_verified",
    }
)

_TERMINAL_GENERIC_STAGES = frozenset(
    {
        "FAILED",
        "FAILURE",
        "ERROR",
        "CANCELLED",
        "CANCELED",
        "READY",
        "COMPLETED",
        "COMPLETE",
        "SUCCESS",
        "SUCCEEDED",
        "QUEUED",
    }
)

_EXCLUSION_LABELS: dict[str, str] = {
    "mobile_placement_disabled": "Mobile placement disabled",
    "memory_limited": "Memory limited",
    "min_reserve": "Minimum reserve",
    "stale_telemetry": "Stale telemetry",
    "unavailable_telemetry": "Telemetry unavailable",
    "not_qualified": "Not qualified",
    "protocol_mismatch": "Protocol mismatch",
    "handshake_failed": "Handshake failed",
    "max_share": "Max share",
    "offline": "Offline",
    "not_selected": "Not selected",
    "drained": "Drained",
    "quarantined": "Quarantined",
    "unavailable": "Unavailable",
    "excluded": "Excluded",
}

_EXCLUSION_REASONS: dict[str, str] = {
    "mobile_placement_disabled": "Mobile RPC placement is disabled",
    "memory_limited": "Insufficient verified memory for placement",
    "min_reserve": "Minimum memory reserve is not met",
    "stale_telemetry": "Device telemetry is stale",
    "unavailable_telemetry": "Device memory telemetry is unavailable",
    "not_qualified": "Device is not qualified for placement",
    "protocol_mismatch": "RPC protocol mismatch",
    "handshake_failed": "RPC handshake failed",
    "max_share": "Requested layer share exceeds the max share limit",
    "offline": "Device is offline",
    "not_selected": "Not selected in the active placement",
    "drained": "Worker is temporarily unavailable (drained)",
    "quarantined": "Worker is quarantined pending recovery",
    "unavailable": "Device is unavailable",
    "excluded": "Device is excluded from placement",
}

_EXCLUSION_CODE_CATEGORIES: dict[str, str] = {
    "mobile_rpc_disabled_worker_overhead": "mobile_placement_disabled",
    "mobile_placement_disabled_by_policy": "mobile_placement_disabled",
    "mobile_rpc_disabled_by_policy": "mobile_placement_disabled",
    "mobile_rpc_disabled": "mobile_placement_disabled",
    "mobile_placement_disabled": "mobile_placement_disabled",
    "mobile_disabled": "mobile_placement_disabled",
    "disabled_by_policy": "mobile_placement_disabled",
    "mobile_policy_disabled": "mobile_placement_disabled",
    "insufficient_allocatable_memory": "memory_limited",
    "mobile_insufficient_memory": "memory_limited",
    "insufficient_memory": "memory_limited",
    "memory_limited": "memory_limited",
    "insufficient_mobile_memory": "memory_limited",
    "allocatable_memory_insufficient": "memory_limited",
    "min_reserve": "min_reserve",
    "min_reserve_infeasible": "min_reserve",
    "mobile_min_reserve": "min_reserve",
    "minimum_reserve": "min_reserve",
    "min_reserve_exceeded": "min_reserve",
    "reserve_infeasible": "min_reserve",
    "stale_telemetry": "stale_telemetry",
    "telemetry_stale": "stale_telemetry",
    "memory_stale": "stale_telemetry",
    "mobile_telemetry_stale": "stale_telemetry",
    "unavailable_telemetry": "unavailable_telemetry",
    "telemetry_unavailable": "unavailable_telemetry",
    "memory_not_verified": "unavailable_telemetry",
    "allocatable_memory_unavailable": "unavailable_telemetry",
    "missing_telemetry": "unavailable_telemetry",
    "mobile_telemetry_unavailable": "unavailable_telemetry",
    "not_qualified": "not_qualified",
    "unqualified": "not_qualified",
    "phone_awaiting_qualification": "not_qualified",
    "qualification_required": "not_qualified",
    "qualification_gates_incomplete": "not_qualified",
    "rpc_unqualified": "not_qualified",
    "rpc_qualification_required": "not_qualified",
    "qualification_failed": "not_qualified",
    "canary_failed": "not_qualified",
    "experimental_canary_failed": "not_qualified",
    "rpc_protocol_mismatch": "protocol_mismatch",
    "protocol_mismatch": "protocol_mismatch",
    "protocol_incompatible": "protocol_mismatch",
    "rpc_incompatible": "protocol_mismatch",
    "incompatible_protocol": "protocol_mismatch",
    "handshake_failed": "handshake_failed",
    "rpc_handshake_failed": "handshake_failed",
    "max_share": "max_share",
    "mobile_max_share": "max_share",
    "mobile_max_layer_share": "max_share",
    "max_layer_share": "max_share",
    "layer_share_limit": "max_share",
    "share_limit": "max_share",
    "mobile_share_exceeded": "max_share",
    "worker_offline": "offline",
    "offline": "offline",
    "device_offline": "offline",
    "not_reachable": "offline",
    "unreachable": "offline",
    "worker_disconnected": "offline",
    "not_selected": "not_selected",
    "unselected": "not_selected",
    "standby": "not_selected",
    "mobile_worker_drained": "drained",
    "drained": "drained",
    "mobile_worker_quarantined": "quarantined",
    "quarantined": "quarantined",
}

_EXCLUSION_PRIORITY: dict[str, int] = {
    "protocol_mismatch": 10,
    "handshake_failed": 11,
    "min_reserve": 12,
    "memory_limited": 13,
    "stale_telemetry": 14,
    "unavailable_telemetry": 15,
    "max_share": 16,
    "offline": 17,
    "not_qualified": 20,
    "drained": 22,
    "quarantined": 23,
    "unavailable": 24,
    "mobile_placement_disabled": 25,
    "not_selected": 40,
    "excluded": 50,
}

_GENERIC_ACCELERATOR_NAMES = frozenset(
    {
        "gpu",
        "graphics",
        "accelerator",
        "device",
        "unknown",
        "none",
        "n/a",
        "not reported",
        "gpu (vulkan)",
        "gpu (metal)",
        "phone gpu",
        "apple gpu",
        "apple gpu (metal)",
        "generic gpu",
    }
)

_GPU_KINDS = frozenset({"gpu", "server-gpu", "extra-gpu", "cuda", "vulkan", "metal", "rocm"})
_CPU_KINDS = frozenset({"cpu", "pc-cpu", "server-cpu", "extra-cpu", "system"})
_UNIFIED_KINDS = frozenset({"phone", "unified"})

_MULTILINE_KEY_FIELDS = frozenset(
    {
        "error",
        "message",
        "hint",
        "detail",
        "reason",
        "exclusion_reason",
        "excluded_reason",
    }
)


# ---------------------------------------------------------------------------
# Small defensive helpers
# ---------------------------------------------------------------------------
def json_safe(value: Any) -> Any:
    """Recursively convert ``value`` into JSON-serializable finite data."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _text(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _clean_text(value: Any, *, limit: int | None = None) -> str | None:
    text = _text(value)
    if text is None:
        return None
    text = " ".join(text.split())
    if limit is not None and len(text) > limit:
        if limit <= 3:
            return text[:limit]
        text = text[: limit - 3].rstrip() + "..."
    return text


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _integer(value: Any) -> int | None:
    number = _number(value)
    if number is None:
        return None
    if number != int(number):
        return None
    return int(number)


def _mib_value(value: float | None) -> float | int | None:
    if value is None or not math.isfinite(float(value)):
        return None
    rounded = round(float(value), 1)
    if rounded == int(rounded):
        return int(rounded)
    return rounded


def _bytes_to_mib(value: Any) -> float | None:
    number = _number(value)
    if number is None:
        return None
    return number / MIB


def _round_or_none(value: float | None, digits: int = 1) -> float | int | None:
    return _mib_value(value) if digits == 1 else (
        round(value, digits) if value is not None and math.isfinite(value) else None
    )


def _normalize_endpoint(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return text.lower()


def _endpoint_host(value: Any) -> str:
    text = str(value or "").strip().strip("[]")
    if not text:
        return ""
    if text.startswith("["):
        end = text.find("]")
        if end > 0:
            return text[1:end].strip().lower()
    if text.count(":") == 1:
        host, _port = text.rsplit(":", 1)
        return host.strip().strip("[]").lower()
    return text.lower()


def _format_timestamp(value: Any) -> str | None:
    """Return a readable timestamp for detail events without inventing one."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        if number > 1e12:
            number /= 1000.0
        try:
            return (
                datetime.fromtimestamp(number, tz=timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z")
            )
        except (OverflowError, OSError, ValueError):
            return None
    text = str(value).strip()
    return text or None


def _flag_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on", "enabled", "ready", "ok"}
    return False


def _timestamp_epoch(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        if number > 1e12:
            number /= 1000.0
        return number
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    if not math.isfinite(number):
        return None
    if number > 1e12:
        number /= 1000.0
    return number


def _age_seconds(value: Any, *, now_epoch: float | None = None) -> float | None:
    epoch = _timestamp_epoch(value)
    if epoch is None:
        return None
    reference = time.time() if now_epoch is None else now_epoch
    age = reference - epoch
    if not math.isfinite(age):
        return None
    return round(max(0.0, age), 1)


def _first_field_from_sources(sources: list[Mapping[str, Any]], *keys: str) -> Any:
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for key in keys:
            value = source.get(key)
            if value is not None and value != "":
                return value
    return None


def _first_text_from_sources(sources: list[Mapping[str, Any]], *keys: str) -> str | None:
    value = _first_field_from_sources(sources, *keys)
    return _text(value)


def _normalize_exclusion_code(value: Any) -> str:
    if isinstance(value, Mapping):
        value = value.get("code") or value.get("exclusion_code")
    text = _text(value)
    if not text:
        return ""
    return re.sub(r"[\s\-]+", "_", text.strip().lower())


def _classify_exclusion(
    code_value: Any,
    reason_value: Any,
    *,
    mobile: bool = False,
    mobile_disabled: bool = False,
) -> dict[str, str | None]:
    code = _normalize_exclusion_code(code_value)
    reason = _text(reason_value)
    reason_lower = (reason or "").lower()
    category: str | None = None

    if code and code not in {
        "none",
        "ok",
        "ready",
        "available",
        "selected",
        "admitted",
        "eligible",
    }:
        category = _EXCLUSION_CODE_CATEGORIES.get(code)
        if category is None:
            for needle, mapped in (
                ("min_reserve", "min_reserve"),
                ("reserve_infeasible", "min_reserve"),
                ("mobile_rpc_disabled", "mobile_placement_disabled"),
                ("mobile_placement_disabled", "mobile_placement_disabled"),
                ("disabled_by_policy", "mobile_placement_disabled"),
                ("insufficient_allocatable", "memory_limited"),
                ("insufficient_memory", "memory_limited"),
                ("insufficient_mobile_memory", "memory_limited"),
                ("memory_limited", "memory_limited"),
                ("stale_telemetry", "stale_telemetry"),
                ("telemetry_stale", "stale_telemetry"),
                ("unavailable_telemetry", "unavailable_telemetry"),
                ("telemetry_unavailable", "unavailable_telemetry"),
                ("memory_not_verified", "unavailable_telemetry"),
                ("protocol_mismatch", "protocol_mismatch"),
                ("protocol_incompatible", "protocol_mismatch"),
                ("incompatible_protocol", "protocol_mismatch"),
                ("rpc_incompatible", "protocol_mismatch"),
                ("handshake_failed", "handshake_failed"),
                ("max_share", "max_share"),
                ("max_layer_share", "max_share"),
                ("share_limit", "max_share"),
                ("share_exceeded", "max_share"),
                ("offline", "offline"),
                ("not_reachable", "offline"),
                ("unreachable", "offline"),
                ("disconnected", "offline"),
                ("awaiting_qualification", "not_qualified"),
                ("qualification_required", "not_qualified"),
                ("qualification_gates", "not_qualified"),
                ("qualification_failed", "not_qualified"),
                ("unqualified", "not_qualified"),
                ("not_qualified", "not_qualified"),
                ("canary_failed", "not_qualified"),
                ("not_selected", "not_selected"),
                ("unselected", "not_selected"),
                ("standby", "not_selected"),
                ("quarantined", "quarantined"),
                ("drained", "drained"),
            ):
                if needle in code:
                    category = mapped
                    break

    if category is None and reason_lower:
        if (
            "mobile rpc placement" in reason_lower
            or "mobile placement" in reason_lower
            or "mobile_rpc_disabled" in reason_lower
            or "mobile_placement_disabled" in reason_lower
        ) and any(
            token in reason_lower for token in ("disabled", "paused", "kill", "off", "blocked")
        ):
            category = "mobile_placement_disabled"
        elif (
            "stale telemetry" in reason_lower
            or "telemetry is stale" in reason_lower
            or "stale_telemetry" in reason_lower
            or "telemetry_stale" in reason_lower
            or ("stale" in reason_lower and "telemetry" in reason_lower)
        ):
            category = "stale_telemetry"
        elif (
            "unavailable telemetry" in reason_lower
            or "telemetry unavailable" in reason_lower
            or "telemetry is unavailable" in reason_lower
            or "unavailable_telemetry" in reason_lower
            or "telemetry_unavailable" in reason_lower
            or "memory not verified" in reason_lower
            or "memory is not verified" in reason_lower
            or "memory_not_verified" in reason_lower
            or "allocatable mobile memory" in reason_lower
            and ("missing" in reason_lower or "zero" in reason_lower or "unavailable" in reason_lower)
            or "missing telemetry" in reason_lower
        ):
            category = "unavailable_telemetry"
        elif (
            "min reserve" in reason_lower
            or "minimum reserve" in reason_lower
            or "min_reserve" in reason_lower
            or "minimum_reserve" in reason_lower
        ) and any(
            token in reason_lower
            for token in (
                "infeasible",
                "exceed",
                "below",
                "not met",
                "cannot",
                "shortfall",
                "insufficient",
                "not enough",
            )
        ):
            category = "min_reserve"
        elif (
            "insufficient allocatable memory" in reason_lower
            or "insufficient verified memory" in reason_lower
            or "insufficient memory" in reason_lower
            or "insufficient_allocatable_memory" in reason_lower
            or "memory limited" in reason_lower
            or "memory_limited" in reason_lower
            or ("memory" in reason_lower and "deficit" in reason_lower)
        ):
            category = "memory_limited"
        elif any(
            token in reason_lower
            for token in (
                "max share",
                "maximum share",
                "max layer share",
                "maximum layer share",
                "share limit",
                "layer share limit",
                "max_share",
                "share_limit",
            )
        ):
            category = "max_share"
        elif ("handshake" in reason_lower and "fail" in reason_lower) or "handshake_failed" in reason_lower:
            category = "handshake_failed"
        elif (
            ("protocol" in reason_lower and any(token in reason_lower for token in ("mismatch", "incompat", "differ")))
            or "protocol_mismatch" in reason_lower
            or "rpc_protocol_mismatch" in reason_lower
            or bool(re.search(r"\brpc\b.*\b(?:detected|required)\b", reason_lower))
        ):
            category = "protocol_mismatch"
        elif (
            "offline" in reason_lower
            or "not reachable" in reason_lower
            or "unreachable" in reason_lower
            or "worker_offline" in reason_lower
        ):
            category = "offline"
        elif (
            "not qualified" in reason_lower
            or "not_qualified" in reason_lower
            or "unqualified" in reason_lower
            or "awaiting qualification" in reason_lower
            or "qualification required" in reason_lower
            or "qualification failed" in reason_lower
            or "canary failed" in reason_lower
        ):
            category = "not_qualified"
        elif "not selected" in reason_lower or "unselected" in reason_lower or "standby" in reason_lower:
            category = "not_selected"
        elif "quarantined" in reason_lower:
            category = "quarantined"
        elif "drained" in reason_lower:
            category = "drained"

    if category is None and mobile and mobile_disabled:
        category = "mobile_placement_disabled"
    if category is None:
        return {"category": None, "label": None, "reason": None, "code": code or None}
    return {
        "category": category,
        "label": _EXCLUSION_LABELS.get(category, category.replace("_", " ").title()),
        "reason": _EXCLUSION_REASONS.get(category, category.replace("_", " ")),
        "code": code or category,
    }


def _mobile_runtime_budget_values(state: Mapping[str, Any]) -> dict[str, Any]:
    """Return observed mobile overhead/min-reserve policy values, if reported."""
    overhead: float | None = None
    min_reserve: float | None = None
    for container_name in ("placement_preview", "schedule_plan", "memory_accounting"):
        container = _mapping(state.get(container_name))
        if not container:
            continue
        sources: list[Mapping[str, Any]] = [
            _mapping(container.get("mobile_rpc_policy")),
            _mapping(container.get("mobile_policy")),
            _mapping(container.get("effective_policy")),
            container,
        ]
        for source in sources:
            if not isinstance(source, Mapping) or not source:
                continue
            if overhead is None:
                for key in ("mobile_worker_overhead_mib", "worker_overhead_mib"):
                    value = _number(source.get(key))
                    if value is not None and value > 0:
                        overhead = float(value)
                        break
            if min_reserve is None:
                for key in ("mobile_min_reserve_mib", "min_reserve_mib"):
                    value = _number(source.get(key))
                    if value is not None and value >= 0:
                        min_reserve = float(value)
                        break
            settings = _mapping(source.get("settings"))
            if settings:
                if overhead is None:
                    for key in ("mobile_worker_overhead_mib", "worker_overhead_mib"):
                        value = _number(settings.get(key))
                        if value is not None and value > 0:
                            overhead = float(value)
                            break
                if min_reserve is None:
                    value = _number(settings.get("mobile_min_reserve_mib"))
                    if value is not None and value >= 0:
                        min_reserve = float(value)
    if overhead is None or min_reserve is None:
        top = _mapping(state.get("mobile_policy"))
        settings = _mapping(top.get("settings"))
        if overhead is None:
            for key in ("mobile_worker_overhead_mib", "worker_overhead_mib"):
                value = _number(top.get(key) or settings.get(key))
                if value is not None and value > 0:
                    overhead = float(value)
                    break
        if min_reserve is None:
            value = _number(settings.get("mobile_min_reserve_mib"))
            if value is not None and value >= 0:
                min_reserve = float(value)
    return {
        "worker_overhead_mib": overhead,
        "mobile_min_reserve_mib": min_reserve,
    }


def _mobile_policy_disabled(state: Mapping[str, Any]) -> dict[str, Any]:
    metas: list[Mapping[str, Any]] = []

    def add_meta(value: Any) -> None:
        if isinstance(value, Mapping) and value:
            metas.append(value)

    for key in ("mobile_policy", "mobile_rpc_policy", "effective_policy"):
        add_meta(state.get(key))
    preview = _mapping(state.get("placement_preview"))
    plan = _mapping(state.get("schedule_plan"))
    accounting = _mapping(state.get("memory_accounting"))
    for container in (preview, plan, accounting):
        for key in ("mobile_rpc_policy", "mobile_policy", "effective_policy"):
            add_meta(container.get(key))
        add_meta(_mapping(container.get("capacity")).get("mobile_rpc_policy"))
        add_meta(_mapping(container.get("plan")).get("mobile_rpc_policy"))

    disabled = False
    code: str | None = None
    reason: str | None = None
    for meta in metas:
        nested_settings = meta.get("settings")
        mappings: list[Mapping[str, Any]] = [meta]
        if isinstance(nested_settings, Mapping):
            mappings.append(nested_settings)
        for mapping in mappings:
            for key in (
                "enabled",
                "mobile_rpc_enabled",
                "mobile_placement_enabled",
                "allow_mobile_placement",
            ):
                if isinstance(mapping.get(key), bool) and mapping.get(key) is False:
                    disabled = True
            if mapping.get("global_kill_switch") is True:
                disabled = True
            if not code:
                code = _text(mapping.get("disabled_code")) or _text(mapping.get("disabled_reason_code")) or (
                    _text(mapping.get("code")) if mapping is not meta else None
                )
            if not reason:
                reason = (
                    _text(mapping.get("disabled_reason"))
                    or _text(mapping.get("reason"))
                    or _text(mapping.get("message"))
                )
    if state.get("mobile_policy") is False:
        disabled = True
    for container in (state, preview, plan, accounting):
        for key in ("mobile_rpc_enabled", "mobile_placement_enabled", "allow_mobile_placement"):
            if isinstance(container.get(key), bool) and container.get(key) is False:
                disabled = True
        if container.get("global_kill_switch") is True:
            disabled = True
        if not code and isinstance(container, Mapping):
            code = _text(container.get("disabled_code")) or code
        if not reason and isinstance(container, Mapping):
            reason = _text(container.get("disabled_reason")) or reason
    return {"disabled": disabled, "code": code, "reason": reason}


# ---------------------------------------------------------------------------
# Canonical accelerator normalization
# ---------------------------------------------------------------------------
def canonical_accelerator_name(raw: Any) -> str | None:
    """Return one canonical short accelerator name, or None when unknown.

    Handles common NVIDIA/AMD/Intel/Apple vendor/product-line prefixes,
    trademark punctuation, duplicate whitespace and lowercase/uppercase
    firmware strings.  Raw names are preserved separately in details and
    diagnostics; this helper is only for compact presentation.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if not isinstance(raw, str):
        raw = str(raw)
    text = unicodedata.normalize("NFKC", raw)
    text = re.sub(r"\((?:tm|r|c)\)|\[(?:tm|r|c)\]", " ", text, flags=re.IGNORECASE)
    text = text.replace("®", " ").replace("™", " ").replace("©", " ")
    text = re.sub(r"\s+", " ", text).strip(" \t\r\n,;")
    if not text:
        return None

    original = text
    original_lower = text.lower()
    if original_lower in _GENERIC_ACCELERATOR_NAMES:
        return None

    cleaned = text
    apple_input = bool(re.match(r"^apple\b", cleaned, re.IGNORECASE))
    for _ in range(12):
        before = cleaned
        match = re.match(
            r"^(?:corporation|corp\.?|incorporated|inc\.?|ltd\.?)\b[\s,:-]*",
            cleaned,
            re.IGNORECASE,
        )
        if match:
            cleaned = cleaned[match.end() :].strip()
        match = re.match(r"^(?:advanced micro devices|amd)\b[\s,:-]*", cleaned, re.IGNORECASE)
        if match:
            cleaned = cleaned[match.end() :].strip()
        match = re.match(r"^(?:nvidia|geforce)\b[\s,:-]*", cleaned, re.IGNORECASE)
        if match:
            cleaned = cleaned[match.end() :].strip()
        match = re.match(r"^(?:quadro|tesla)\b[\s,:-]*", cleaned, re.IGNORECASE)
        if match and cleaned[match.end() :].strip():
            cleaned = cleaned[match.end() :].strip()
        match = re.match(r"^radeon\b[\s,:-]*", cleaned, re.IGNORECASE)
        if match:
            rest = cleaned[match.end() :].strip()
            if rest and rest.lower() not in {"graphics", "integrated graphics"}:
                cleaned = rest
            elif rest:
                # Keep "Radeon Graphics" as the meaningful short label.
                cleaned = "Radeon " + rest
                break
            else:
                cleaned = ""
        match = re.match(r"^intel\b[\s,:-]*", cleaned, re.IGNORECASE)
        if match and cleaned[match.end() :].strip():
            cleaned = cleaned[match.end() :].strip()
        if re.match(r"^apple\b", cleaned, re.IGNORECASE):
            rest = cleaned.split(None, 1)[1].strip() if " " in cleaned else ""
            if rest and rest.lower() not in {"gpu", "graphics", "silicon"}:
                cleaned = rest
            elif rest:
                return None
            else:
                return None
        if cleaned == before:
            break

    cleaned = cleaned.strip(" \t,;-/")
    cleaned = re.sub(r"(?:\s+series)\s*$", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        return None
    if apple_input:
        cleaned = re.sub(r"\s+(?:GPU|Graphics)\s*$", "", cleaned, flags=re.IGNORECASE).strip()
        if not cleaned:
            return None
    if cleaned.lower() in _GENERIC_ACCELERATOR_NAMES:
        return None

    # Normalize common product/model capitalization.  Unknown tokens preserve
    # mixed case; all-lower/all-upper firmware strings get title casing.
    all_lower = original == original.lower() or original_lower.startswith(("nvidia", "amd", "intel", "apple"))
    all_upper = original == original.upper()
    known_case = {
        "gtx": "GTX",
        "rtx": "RTX",
        "rx": "RX",
        "xt": "XT",
        "xtx": "XTX",
        "ti": "Ti",
        "gt": "GT",
        "uhd": "UHD",
        "hd": "HD",
        "qhd": "QHD",
        "sd": "SD",
        "iris": "Iris",
        "xe": "Xe",
        "arc": "Arc",
        "vega": "Vega",
        "radeon": "Radeon",
        "quadro": "Quadro",
        "pro": "Pro",
        "max": "Max",
        "ultra": "Ultra",
        "plus": "Plus",
        "super": "Super",
        "dual": "Dual",
        "core": "Core",
    }

    def _case_piece(piece: str, input_lower: bool, input_upper: bool) -> str:
        if not piece:
            return piece
        low = piece.lower()
        if low in known_case:
            return known_case[low]
        match = re.match(r"^(gtx|rtx|rx)(\d.*)$", piece, re.IGNORECASE)
        if match:
            prefix = known_case[match.group(1).lower()]
            return prefix + match.group(2)
        match = re.match(r"^(\d+)([a-z]+)$", piece, re.IGNORECASE)
        if match:
            digits, suffix = match.groups()
            suffix_low = suffix.lower()
            if suffix_low in {"m", "ti", "xt", "xtx", "super"}:
                mapped = known_case.get(suffix_low, suffix_low.upper())
                return digits + mapped
            return digits + (suffix_low.capitalize() if input_lower or input_upper else suffix)
        if re.match(r"^m\d+[a-z]*$", piece, re.IGNORECASE):
            return "M" + piece[1:].lower()
        if input_lower or input_upper:
            return piece.capitalize()
        return piece

    tokens: list[str] = []
    for token in cleaned.split():
        if "-" in token:
            pieces = token.split("-")
            tokens.append("-".join(_case_piece(piece, all_lower, all_upper) for piece in pieces))
        else:
            tokens.append(_case_piece(token, all_lower, all_upper))
        # Ensure vendor acronyms like 960M come out consistently when adjacent.
        last = tokens[-1]
        if re.match(r"^\d+[a-z]$", last, re.IGNORECASE) and last[-1].lower() == "m":
            tokens[-1] = last[:-1] + "M"
    result = re.sub(r"\s+", " ", " ".join(tokens)).strip()
    if not result or result.lower() in _GENERIC_ACCELERATOR_NAMES:
        return None
    return result


def _raw_accelerator_names(row: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    for key in (
        "accelerator",
        "accelerator_name",
        "gpu_name",
        "device_name",
        "name",
        "model",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip() and value.strip() not in names:
            names.append(value.strip())
    return names


# ---------------------------------------------------------------------------
# Kind/identity helpers
# ---------------------------------------------------------------------------
def normalize_backend_kind(kind: Any) -> str:
    raw = str(kind or "").strip().lower().replace("_", "-")
    if raw in _CPU_KINDS or "cpu" in raw:
        return "cpu"
    if raw in _GPU_KINDS or "gpu" in raw:
        return "gpu"
    if raw in _UNIFIED_KINDS or raw in {"android", "ios", "mobile"}:
        return "unified"
    return raw or "unknown"


def _row_identity_keys(row: Mapping[str, Any]) -> set[str]:
    if not isinstance(row, Mapping):
        return set()
    persistent: set[str] = set()
    for key in ("device_key", "persistent_device_key", "backend_id"):
        value = str(row.get(key) or "").strip()
        if value:
            persistent.add(f"persistent:{value}")
    if persistent:
        return persistent
    endpoint = _normalize_endpoint(row.get("endpoint"))
    keys: set[str] = set()
    if endpoint:
        for key in (
            "probe_id",
            "id",
            "runtime_device_id",
            "local_device_id",
            "device_id",
        ):
            value = str(row.get(key) or "").strip()
            if value:
                keys.add(f"id:{endpoint}|{value}")
        kind = normalize_backend_kind(row.get("kind") or row.get("device_kind") or row.get("backend_kind"))
        total_mib = _number(row.get("total_mib"))
        if total_mib is None:
            total_bytes = _number(row.get("total"))
            if total_bytes is not None:
                total_mib = total_bytes / MIB
        shape = f"shape:{endpoint}|{kind}"
        keys.add(shape)
        if total_mib is not None:
            keys.add(shape + f"|{int(total_mib)}")
    return keys


def _persistent_keys(row: Mapping[str, Any]) -> set[str]:
    keys: set[str] = set()
    for key in ("device_key", "persistent_device_key", "backend_id"):
        value = str(row.get(key) or "").strip()
        if value:
            keys.add(f"persistent:{value}")
    return keys


def _rows_identity_match(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    left_persistent = _persistent_keys(left)
    right_persistent = _persistent_keys(right)
    if left_persistent and right_persistent:
        return bool(left_persistent & right_persistent)
    # Placement index is a stable slot identity within one launch.
    left_index = left.get("placement_index")
    right_index = right.get("placement_index")
    if (
        isinstance(left_index, int)
        and not isinstance(left_index, bool)
        and isinstance(right_index, int)
        and not isinstance(right_index, bool)
        and left_index == right_index
    ):
        return True
    return bool(_row_identity_keys(left) & _row_identity_keys(right))


def _is_zero_placeholder_row(row: Mapping[str, Any]) -> bool:
    """True for default 0-layer placeholders on unselected/excluded devices."""
    if not isinstance(row, Mapping):
        return False
    planned = _integer(row.get("planned_layers"))
    layers = _integer(row.get("layers"))
    if planned is None and layers is None:
        return False
    if planned not in (None, 0) or layers not in (None, 0):
        return False
    if row.get("selected") is True:
        return False
    if _flag_true(row.get("active_placement")) or _flag_true(row.get("serving")):
        return False
    selection_state = str(row.get("selection_state") or "").strip().lower()
    if selection_state in {"selected", "active", "serving"}:
        return False
    # Zero explicit plans for an unselected/excluded row are placeholders, not
    # a real 0-layer allocation.
    return True


def _row_layers(row: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Read (planned, actual) layer counts from a row without inventing zeros.

    Planned and runtime-confirmed actual evidence stay strictly separate.
    Default zero placeholders on unselected/excluded rows are suppressed.
    """
    actual_part = bool(row.get("_actual_part") or row.get("_from_actual_part"))
    planned = _integer(row.get("planned_layers"))
    if planned is None and not actual_part:
        planned = _integer(row.get("layers"))
    if planned == 0 and _is_zero_placeholder_row(row):
        planned = None
    actual = _integer(row.get("actual_layers"))
    if actual is None and actual_part:
        actual = _integer(row.get("layers"))
    if actual == 0:
        if actual_part:
            pass
        elif row.get("actual_layers") is not None and not _is_zero_placeholder_row(row):
            pass
        else:
            actual = None
    if actual is None and not actual_part:
        # Only explicit runtime evidence may populate actual layers; a planned
        # layer count is never copied into actual.
        actual = None
    return planned, actual


def _machine_planned_total(machine: Mapping[str, Any]) -> int | None:
    """Aggregate planned-only layers for a machine; ignores actual/placeholders."""
    parts = [part for part in _list(machine.get("layer_parts")) if isinstance(part, Mapping)]
    if parts:
        total = 0
        found = False
        for part in parts:
            value = _integer(part.get("planned_layers"))
            if value is None:
                value = _integer(part.get("layers"))
            if value is None:
                continue
            if value == 0 and _is_zero_placeholder_row(part):
                continue
            total += value
            found = True
        return total if found else None
    planned = _integer(machine.get("planned_layers"))
    if planned is not None and planned > 0:
        return planned
    device_values: list[int] = []
    for device in _device_inventory_rows(machine):
        value = _integer(device.get("planned_layers"))
        if value is None:
            value = _integer(device.get("layers"))
        if value is None:
            continue
        if value == 0 and _is_zero_placeholder_row(device):
            continue
        if value > 0 or device.get("selected") is True:
            device_values.append(value)
    if device_values:
        return sum(device_values)
    return None


def _machine_endpoint_values(machine: Mapping[str, Any]) -> list[str]:
    values: list[str] = []
    for key in (
        "endpoint",
        "rpc_endpoint",
        "lan_endpoint",
        "tailscale_endpoint",
        "worker_endpoint",
    ):
        value = _text(machine.get(key))
        if value and value not in values:
            values.append(value)
    for key in ("endpoints", "rpc_endpoints", "rpc", "addresses"):
        raw = machine.get(key)
        candidates: list[Any] = []
        if isinstance(raw, Mapping):
            for item in raw.values():
                if isinstance(item, (list, tuple)):
                    candidates.extend(item)
                else:
                    candidates.append(item)
        elif isinstance(raw, (list, tuple)):
            candidates.extend(raw)
        elif isinstance(raw, str):
            candidates.append(raw)
        for item in candidates:
            if isinstance(item, Mapping):
                value = _text(item.get("endpoint")) or _text(item.get("address")) or _text(item.get("url"))
            else:
                value = _text(item)
            if value and value not in values:
                values.append(value)
    return values


def _alias_variants(value: Any) -> set[str]:
    text = _text(value)
    if not text:
        return set()
    lower = text.lower()
    variants = {lower}
    slug = re.sub(r"[^a-z0-9._-]+", "-", lower).strip("-")
    if slug:
        variants.add(slug)
    return variants


def _machine_aliases(machine: Mapping[str, Any]) -> set[str]:
    aliases: set[str] = set()
    for key in ("name", "display_name", "worker_id", "device_id", "id", "hostname"):
        aliases.update(_alias_variants(machine.get(key)))
    for key in ("aliases", "alias"):
        raw = machine.get(key)
        values = raw if isinstance(raw, (list, tuple)) else [raw]
        for value in values:
            aliases.update(_alias_variants(value))
    return aliases


def _row_total_free_mib(row: Mapping[str, Any]) -> tuple[float | None, float | None]:
    total = _number(row.get("total_mib"))
    free = _number(row.get("free_mib"))
    if total is None:
        total = _bytes_to_mib(row.get("total"))
    if free is None:
        free = _bytes_to_mib(row.get("free"))
    return total, free


# ---------------------------------------------------------------------------
# Worker context collection
# ---------------------------------------------------------------------------
def _machine_name(machine: Mapping[str, Any]) -> str:
    for key in ("name", "display_name", "hostname", "worker_id", "device_id", "id"):
        value = _text(machine.get(key))
        if value:
            return value
    return "Unknown worker"


def _worker_id_for_machine(machine: Mapping[str, Any], index: int = 0) -> str:
    for key in ("id", "worker_id", "device_id", "name", "hostname"):
        raw = _text(machine.get(key))
        if not raw:
            continue
        slug = re.sub(r"[^a-z0-9._-]+", "-", raw.lower()).strip("-")
        if slug:
            return slug
    return f"worker-{index + 1}"


def _machine_hosts(machine: Mapping[str, Any]) -> set[str]:
    hosts: set[str] = set()
    for key in (
        "ip",
        "host",
        "lan_ip",
        "tailscale_ip",
        "address",
        "ip_address",
        "hostname",
    ):
        value = _text(machine.get(key))
        if value:
            hosts.add(value.strip("[]").lower())
            host = _endpoint_host(value)
            if host:
                hosts.add(host)
    for value in _machine_endpoint_values(machine):
        host = _endpoint_host(value)
        if host:
            hosts.add(host)
    return hosts


def _row_hosts(row: Mapping[str, Any]) -> set[str]:
    hosts: set[str] = set()
    for key in ("ip", "host", "lan_ip", "tailscale_ip", "address", "hostname"):
        value = _text(row.get(key))
        if value:
            hosts.add(value.strip("[]").lower())
            host = _endpoint_host(value)
            if host:
                hosts.add(host)
    for key in ("endpoint", "rpc_endpoint", "lan_endpoint", "tailscale_endpoint"):
        value = _text(row.get(key))
        if value:
            host = _endpoint_host(value)
            if host:
                hosts.add(host)
    for key in ("endpoints", "rpc_endpoints"):
        for item in _list(row.get(key)):
            value = _text(item.get("endpoint") if isinstance(item, Mapping) else item)
            if value:
                host = _endpoint_host(value)
                if host:
                    hosts.add(host)
    return hosts


def _row_worker_aliases(row: Mapping[str, Any]) -> set[str]:
    aliases: set[str] = set()
    for key in ("name", "display_name", "worker_id", "device_id", "id", "hostname"):
        aliases.update(_alias_variants(row.get(key)))
    for key in ("aliases", "alias"):
        raw = row.get(key)
        values = raw if isinstance(raw, (list, tuple)) else [raw]
        for value in values:
            aliases.update(_alias_variants(value))
    return aliases


def _device_inventory_rows(machine: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in ("devices", "hardware_devices", "backends"):
        for item in _list(machine.get(key)):
            if isinstance(item, Mapping):
                rows.append(dict(item))
    device_state = _mapping(machine.get("device_state"))
    for item in _list(device_state.get("devices")):
        if isinstance(item, Mapping):
            rows.append(dict(item))
    # Deduplicate raw inventory copies by identity/kind/total where practical.
    unique: list[dict[str, Any]] = []
    for row in rows:
        if any(_rows_identity_match(row, existing) and normalize_backend_kind(row.get("kind")) == normalize_backend_kind(existing.get("kind")) for existing in unique):
            # Keep the richer row (more non-null keys).
            idx = next(
                i for i, existing in enumerate(unique)
                if _rows_identity_match(row, existing)
                and normalize_backend_kind(row.get("kind")) == normalize_backend_kind(existing.get("kind"))
            )
            if sum(1 for v in row.values() if v is not None) > sum(1 for v in unique[idx].values() if v is not None):
                unique[idx] = row
            continue
        unique.append(row)
    return unique


def _machine_worker_identity_values(machine: Mapping[str, Any]) -> set[str]:
    values: set[str] = set()
    for key in (
        "worker_id",
        "device_id",
        "id",
        "device_key",
        "persistent_device_key",
        "backend_id",
    ):
        value = _text(machine.get(key))
        if value:
            values.add(value.lower())
    return values


def _machine_device_identities(machine: Mapping[str, Any]) -> set[str]:
    keys: set[str] = set()
    for row in _device_inventory_rows(machine):
        keys.update(_row_identity_keys(row))
    for key in ("layer_parts", "layer_actual_parts"):
        for part in _list(machine.get(key)):
            if isinstance(part, Mapping):
                keys.update(_row_identity_keys(part))
    return keys


class _Context:
    __slots__ = (
        "id",
        "machine",
        "workers",
        "rpc_rows",
        "ladder_rows",
        "mdns_rows",
        "endpoints",
        "hosts",
        "aliases",
        "identity_values",
        "device_identities",
        "work_rows",
    )

    def __init__(self, worker_id: str, machine: Mapping[str, Any]) -> None:
        self.id = worker_id
        self.machine = dict(machine)
        self.workers: list[dict[str, Any]] = []
        self.rpc_rows: list[dict[str, Any]] = []
        self.ladder_rows: list[dict[str, Any]] = []
        self.mdns_rows: list[dict[str, Any]] = []
        self.endpoints: set[str] = set()
        self.hosts = _machine_hosts(machine)
        self.aliases = _machine_aliases(machine)
        self.identity_values = _machine_worker_identity_values(machine)
        self.device_identities = _machine_device_identities(machine)
        self.device_identities.update(_row_identity_keys(machine))
        self.work_rows: list[dict[str, Any]] = []
        for value in _machine_endpoint_values(machine):
            self.endpoints.add(value)
            host = _endpoint_host(value)
            if host:
                self.hosts.add(host)
        for row in _device_inventory_rows(machine):
            endpoint = _text(row.get("endpoint"))
            if endpoint:
                self.endpoints.add(endpoint)
                host = _endpoint_host(endpoint)
                if host:
                    self.hosts.add(host)
        for key in ("layer_parts", "layer_actual_parts"):
            for part in _list(machine.get(key)):
                if isinstance(part, Mapping):
                    endpoint = _text(part.get("endpoint"))
                    if endpoint:
                        self.endpoints.add(endpoint)
                        host = _endpoint_host(endpoint)
                        if host:
                            self.hosts.add(host)

    def add_endpoint(self, endpoint: Any) -> None:
        value = _text(endpoint)
        if not value:
            return
        self.endpoints.add(value)
        host = _endpoint_host(value)
        if host:
            self.hosts.add(host)

    def matches_row(self, row: Mapping[str, Any], *, allow_host: bool = True) -> bool:
        endpoint = _text(row.get("endpoint"))
        if endpoint and _normalize_endpoint(endpoint) in {
            _normalize_endpoint(value) for value in self.endpoints
        }:
            return True
        if endpoint:
            endpoint_host_name = _endpoint_host(endpoint)
            if (
                endpoint_host_name
                and endpoint_host_name not in {"127.0.0.1", "localhost", "::1"}
                and endpoint_host_name in self.aliases
            ):
                return True
        if allow_host:
            row_hosts = _row_hosts(row)
            if self.hosts and row_hosts and self.hosts & row_hosts:
                return True
        aliases = _row_worker_aliases(row)
        if self.aliases and aliases and self.aliases & aliases:
            return True
        row_identity = _machine_worker_identity_values(row)
        if self.identity_values and row_identity and self.identity_values & row_identity:
            return True
        persistent = _persistent_keys(row)
        if persistent and self.device_identities and persistent & self.device_identities:
            return True
        return False


def _machine_gpu_match(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    left_name = canonical_accelerator_name(
        left.get("name") or left.get("accelerator") or left.get("model")
    )
    right_name = canonical_accelerator_name(
        right.get("name") or right.get("accelerator") or right.get("model")
    )
    if left_name != right_name:
        return False
    for key in ("total", "total_mib", "free", "free_mib"):
        lv = _number(left.get(key))
        rv = _number(right.get(key))
        if lv is not None and rv is not None and abs(lv - rv) > 1:
            return False
    return True


def _merge_machine_lists(existing: Mapping[str, Any], incoming: Mapping[str, Any], key: str) -> list[Any]:
    combined: list[Any] = [dict(item) if isinstance(item, Mapping) else item for item in _list(existing.get(key))]
    for item in _list(incoming.get(key)):
        if not isinstance(item, Mapping):
            if item not in combined:
                combined.append(item)
            continue
        matched_index: int | None = None
        for index, current in enumerate(combined):
            if not isinstance(current, Mapping):
                continue
            if key == "gpus":
                if _machine_gpu_match(current, item):
                    matched_index = index
                    break
            elif _rows_identity_match(current, item) and normalize_backend_kind(
                current.get("kind")
            ) == normalize_backend_kind(item.get("kind")):
                matched_index = index
                break
        if matched_index is None:
            combined.append(dict(item))
            continue
        current = dict(combined[matched_index])
        for field, value in item.items():
            if value is None:
                continue
            if current.get(field) in (None, False, "", [], {}) or value is True:
                current[field] = value
        if sum(1 for value in item.values() if value is not None) > sum(
            1 for value in combined[matched_index].values() if value is not None
        ):
            current = {**current, **{k: v for k, v in item.items() if v is not None}}
        combined[matched_index] = current
    return combined


def _merge_machine_data(existing: Mapping[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(existing)
    list_keys = (
        "gpus",
        "devices",
        "hardware_devices",
        "backends",
        "layer_parts",
        "layer_actual_parts",
    )
    for key, value in incoming.items():
        if key in list_keys:
            continue
        if value is None:
            continue
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            combined = dict(current)
            for sub_key, sub_value in value.items():
                if combined.get(sub_key) in (None, False, "", [], {}) or sub_value is True:
                    combined[sub_key] = sub_value
                elif isinstance(sub_value, Mapping) and isinstance(combined.get(sub_key), Mapping):
                    nested = dict(combined[sub_key])
                    for nested_key, nested_value in sub_value.items():
                        if nested.get(nested_key) in (None, False, "", [], {}):
                            nested[nested_key] = nested_value
                    combined[sub_key] = nested
            merged[key] = combined
        elif current in (None, False, "", [], {}) or value is True:
            merged[key] = value
    for key in list_keys:
        if _list(incoming.get(key)):
            merged[key] = _merge_machine_lists(merged, incoming, key)
    return merged


_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _build_contexts(state: Mapping[str, Any]) -> list[_Context]:
    raw_machines = [dict(row) for row in _list(state.get("machines")) if isinstance(row, Mapping)]
    contexts: list[_Context] = []
    by_id: dict[str, _Context] = {}
    for index, machine in enumerate(raw_machines):
        worker_id = _worker_id_for_machine(machine, index)
        candidate = _Context(worker_id, machine)
        candidate_endpoint_hosts = {
            _endpoint_host(ep) for ep in candidate.endpoints
        } - _LOCAL_HOSTS
        existing = by_id.get(worker_id)
        if existing is None:
            for context in contexts:
                context_endpoint_hosts = {
                    _endpoint_host(ep) for ep in context.endpoints
                } - _LOCAL_HOSTS
                alias_overlap = bool(
                    (context.aliases & candidate.aliases)
                    or (context.aliases & candidate_endpoint_hosts)
                    or (candidate.aliases & context_endpoint_hosts)
                )
                endpoint_overlap = bool(
                    {_normalize_endpoint(ep) for ep in context.endpoints}
                    & {_normalize_endpoint(ep) for ep in candidate.endpoints}
                )
                host_overlap = bool(
                    (context.hosts & candidate.hosts) - _LOCAL_HOSTS
                )
                device_overlap = bool(
                    context.device_identities & candidate.device_identities
                )
                identity_overlap = bool(
                    context.identity_values & candidate.identity_values
                )
                if (
                    alias_overlap
                    or endpoint_overlap
                    or host_overlap
                    or device_overlap
                    or identity_overlap
                ):
                    existing = context
                    break
        if existing is not None:
            existing.machine = _merge_machine_data(existing.machine, machine)
            existing.hosts |= candidate.hosts
            existing.aliases |= candidate.aliases
            existing.identity_values |= candidate.identity_values
            existing.device_identities |= candidate.device_identities
            existing.endpoints |= candidate.endpoints
            by_id.setdefault(worker_id, existing)
            continue
        contexts.append(candidate)
        by_id[worker_id] = candidate

    # If a caller supplies only worker rows, synthesize minimal contexts so
    # the presentation layer still degrades to a useful summary.
    if not contexts:
        for index, row in enumerate(_list(state.get("workers_status"))):
            if not isinstance(row, Mapping):
                continue
            name = _text(row.get("name")) or f"worker-{index + 1}"
            synthetic = {
                "name": name,
                "os": row.get("platform") or row.get("os"),
                "endpoint": row.get("endpoint"),
                "online": row.get("state") not in {"OFFLINE", "FAILED"},
                "worker": "up" if row.get("state") in {"READY", "COMPUTING", "LOADING", "PROBE_BLOCKED"} else row.get("worker"),
                "mobile": bool(row.get("mobile")),
            }
            worker_id = _worker_id_for_machine(synthetic, index)
            if worker_id in by_id:
                continue
            context = _Context(worker_id, synthetic)
            contexts.append(context)
            by_id[worker_id] = context

    # If a caller supplies only RPC rows, group them by endpoint into physical
    # contexts so logical slots are still presented without inventing devices.
    if not contexts:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in _list(state.get("rpc")):
            if not isinstance(row, Mapping):
                continue
            endpoint = _text(row.get("endpoint")) or _text(row.get("host")) or "rpc"
            key = _normalize_endpoint(endpoint) or "rpc"
            grouped.setdefault(key, []).append(dict(row))
        for index, (endpoint_key, rows) in enumerate(grouped.items()):
            first = rows[0]
            host = _endpoint_host(first.get("endpoint")) or endpoint_key
            synthetic = {
                "name": _text(first.get("name")) or host or endpoint_key,
                "os": first.get("os"),
                "endpoint": first.get("endpoint") or endpoint_key,
                "online": first.get("online", True),
                "worker": "up" if any(row.get("selected") or row.get("active_placement") for row in rows) else first.get("worker"),
                "mobile": any(_flag_true(row.get("mobile") or row.get("phone")) for row in rows),
                "devices": rows,
            }
            worker_id = _worker_id_for_machine(synthetic, index)
            if worker_id in by_id:
                continue
            context = _Context(worker_id, synthetic)
            contexts.append(context)
            by_id[worker_id] = context

    worker_rows = [dict(row) for row in _list(state.get("workers_status")) if isinstance(row, Mapping)]
    rpc_rows = [dict(row) for row in _list(state.get("rpc")) if isinstance(row, Mapping)]
    ladder_rows = [dict(row) for row in _list(state.get("worker_ladder")) if isinstance(row, Mapping)]
    mdns_rows = [dict(row) for row in _list(state.get("mdns_services")) if isinstance(row, Mapping)]

    assigned_by_attr: dict[str, set[int]] = {
        "workers": set(),
        "ladder_rows": set(),
        "rpc_rows": set(),
        "mdns_rows": set(),
    }

    def assign_rows(rows: list[dict[str, Any]], target_attr: str, *, allow_host: bool = True) -> None:
        assigned = assigned_by_attr[target_attr]
        for context in contexts:
            bucket = getattr(context, target_attr)
            for index, row in enumerate(rows):
                if index in assigned:
                    continue
                if context.matches_row(row, allow_host=allow_host):
                    bucket.append(row)
                    assigned.add(index)
                    context.add_endpoint(row.get("endpoint"))
                    for key in ("rpc_endpoint", "lan_endpoint", "tailscale_endpoint"):
                        if row.get(key):
                            context.add_endpoint(row.get(key))
                    context.hosts.update(_row_hosts(row))
                    context.device_identities.update(_row_identity_keys(row))

    # Run two passes so endpoints discovered from worker/ladder rows also help
    # match rpc rows and vice versa.
    for _ in range(2):
        assign_rows(worker_rows, "workers")
        assign_rows(ladder_rows, "ladder_rows")
        assign_rows(rpc_rows, "rpc_rows")
        assign_rows(mdns_rows, "mdns_rows", allow_host=True)
    for context in contexts:
        context.work_rows = context.workers + context.rpc_rows + context.ladder_rows
    return contexts


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------
def _worker_row_gates(context: _Context) -> Any:
    machine = context.machine
    for candidate in (
        machine.get("qualification_gates"),
        machine.get("gates"),
        machine.get("gate_results"),
        _mapping(machine.get("qualification")).get("gates"),
        _mapping(machine.get("qualification")).get("qualification_gates"),
        _mapping(machine.get("lifecycle")).get("gates"),
        _mapping(machine.get("lifecycle")).get("stages"),
    ):
        if candidate is not None:
            return candidate
    for row in context.work_rows:
        qualification = _mapping(row.get("qualification"))
        for candidate in (
            row.get("qualification_gates"),
            row.get("gates"),
            qualification.get("gates"),
            qualification.get("qualification_gates"),
            _mapping(row.get("lifecycle")).get("gates"),
        ):
            if candidate is not None:
                return candidate
    return None


def _worker_lifecycle(context: _Context) -> dict[str, Any]:
    machine = context.machine
    lifecycle = _mapping(machine.get("lifecycle"))
    if lifecycle:
        return lifecycle
    for row in context.work_rows:
        candidate = _mapping(row.get("lifecycle"))
        if candidate:
            return candidate
    return {}


def _first_field(context: _Context, *keys: str) -> Any:
    for source in (context.machine, *context.work_rows):
        for key in keys:
            value = source.get(key)
            if value is not None:
                return value
    return None


def _first_mapping_field(context: _Context, *keys: str) -> dict[str, Any]:
    for source in (context.machine, *context.work_rows):
        for key in keys:
            value = source.get(key)
            if isinstance(value, Mapping) and value:
                return dict(value)
    return {}


def _protocol_info(context: _Context) -> dict[str, Any]:
    machine = context.machine
    machine_protocol = _mapping(machine.get("protocol"))
    lifecycle = _worker_lifecycle(context)
    lifecycle_protocol = _mapping(lifecycle.get("protocol"))
    device_state_protocol = _mapping(_mapping(machine.get("device_state")).get("protocol"))
    worker_protocols: list[dict[str, Any]] = []
    for row in context.work_rows:
        protocol = _mapping(row.get("protocol"))
        if protocol:
            worker_protocols.append(dict(protocol))
    raw_protocol = dict(machine_protocol)
    if not raw_protocol:
        raw_protocol = dict(lifecycle_protocol)

    def _pick(*keys: str) -> Any:
        sources: list[Mapping[str, Any]] = [
            machine,
            raw_protocol,
            lifecycle_protocol,
            device_state_protocol,
            lifecycle,
            *context.work_rows,
            *worker_protocols,
        ]
        for source in sources:
            if not isinstance(source, Mapping):
                continue
            for key in keys:
                value = source.get(key)
                if value is not None and value != "":
                    return value
        return None

    detected = _pick("rpc_protocol", "detected", "worker_protocol", "detected_protocol", "protocol_version")
    required = _pick("expected_protocol", "required", "required_protocol", "expected_rpc_protocol")
    status = _pick("protocol_status", "status")
    reason = _pick("protocol_reason", "protocol_error", "protocol_mismatch_reason", "reason")
    source = _pick("protocol_source", "source")
    fresh = _pick("protocol_fresh", "fresh")
    stale = _pick("protocol_stale", "stale")
    observed_at = _pick("protocol_observed_at", "observed_at")
    compatible = _pick("rpc_compatible", "compatible")
    mismatch = _pick("protocol_mismatch", "rpc_protocol_mismatch", "mismatch")
    return {
        "detected": detected,
        "required": required,
        "status": status,
        "reason": reason,
        "source": source,
        "fresh": fresh,
        "stale": stale,
        "observed_at": observed_at,
        "compatible": compatible,
        "mismatch": mismatch,
        "raw": json_safe(raw_protocol),
    }


def _qualification_info(context: _Context) -> dict[str, Any]:
    machine = context.machine
    device_state = _mapping(machine.get("device_state"))
    lifecycle = _worker_lifecycle(context)
    qualification = _mapping(machine.get("qualification"))
    if not qualification:
        for row in context.work_rows:
            qualification = _mapping(row.get("qualification"))
            if qualification:
                break
    gates = _worker_row_gates(context)
    qualified = _first_field(context, "qualified", "rpc_qualified", "inference_qualified")
    if qualified is None:
        qualified = _mapping(qualification).get("qualified")
    if qualified is None:
        qual_state = str(
            _mapping(qualification).get("state")
            or _mapping(qualification).get("status")
            or ""
        ).strip().lower()
        if qual_state in {"unqualified", "not_qualified", "qualification_required", "failed"}:
            qualified = False
        elif qual_state in {"qualified", "ok", "passed", "ready"}:
            qualified = True
    exclusion_code = _first_field(
        context,
        "exclusion_code",
        "excluded_code",
    )
    if exclusion_code is None:
        exclusion_code = (
            device_state.get("exclusion_code")
            or lifecycle.get("exclusion_code")
            or _mapping(qualification).get("exclusion_code")
        )
    exclusion_reason = _first_field(context, "exclusion_reason", "excluded_reason")
    if exclusion_reason is None:
        exclusion_reason = (
            device_state.get("exclusion_reason")
            or lifecycle.get("exclusion_reason")
            or lifecycle.get("reason")
            or _mapping(qualification).get("exclusion_reason")
            or _mapping(qualification).get("reason")
        )
    excluded = _first_field(context, "excluded")
    if excluded is None:
        excluded = device_state.get("excluded")
    if excluded is None:
        excluded = lifecycle.get("excluded")
    lifecycle_stage = _first_field(context, "lifecycle_stage", "qualification_stage")
    if lifecycle_stage is None:
        lifecycle_stage = device_state.get("lifecycle_stage") or lifecycle.get("lifecycle_stage")
    participation = _first_field(context, "participation")
    if participation is None:
        participation = device_state.get("participation") or lifecycle.get("participation")
    failure = _first_mapping_field(context, "probe_failure")
    if not failure:
        failure = _mapping(lifecycle.get("failure"))
    return {
        "qualified": qualified if isinstance(qualified, bool) else None,
        "excluded": excluded if isinstance(excluded, bool) else None,
        "participation": participation,
        "lifecycle_stage": lifecycle_stage,
        "exclusion_code": exclusion_code,
        "exclusion_reason": exclusion_reason,
        "gates": json_safe(gates),
        "qualification": json_safe(qualification),
        "lifecycle": json_safe(lifecycle),
        "lifecycle_stages": json_safe(_list(machine.get("lifecycle_stages")) or _list(lifecycle.get("stages"))),
        "probe_failure": json_safe(failure) if failure else None,
    }


def _telemetry_info(context: _Context) -> dict[str, Any]:
    machine = context.machine
    freshness = _mapping(machine.get("freshness"))
    if not freshness:
        for row in context.work_rows:
            if isinstance(row.get("freshness"), Mapping):
                freshness = dict(row["freshness"])
                break
    memory_source = _first_field(context, "memory_source", "memory_provenance")
    resource_provenance = _first_field(context, "resource_provenance", "provenance")
    resource_observed_at = _first_field(context, "resource_observed_at", "observed_at")
    memory_observed_at = freshness.get("memory_observed_at") if freshness else None
    if memory_observed_at is None:
        memory_observed_at = _first_field(context, "memory_observed_at")
    telemetry_observed_at = freshness.get("telemetry_observed_at") if freshness else None
    if telemetry_observed_at is None:
        telemetry_observed_at = _first_field(context, "telemetry_observed_at", "last_seen")
    allocatable = _first_field(context, "allocatable_mib")
    allocatable_source = _first_field(context, "allocatable_mib_source")
    allocatable_includes_overhead = bool(
        _first_field(context, "allocatable_includes_worker_overhead")
        or allocatable_source == "mdns_txt_alloc"
    )
    if allocatable is None:
        device_values: list[float] = []
        for row in _device_inventory_rows(machine):
            value = _number(row.get("allocatable_mib"))
            if value is not None:
                device_values.append(value)
        if device_values:
            allocatable = sum(device_values)
            allocatable_source = "device_rows"
    # Explicit stale flags only; never infer from wall-clock age here.
    stale_candidates: list[bool] = []
    age_sources: list[Mapping[str, Any]] = [freshness]
    for source in (machine, *context.work_rows, *context.mdns_rows):
        age_sources.append(source)
        for nested_key in ("memory_contract", "device_state", "telemetry"):
            nested = source.get(nested_key)
            if isinstance(nested, Mapping):
                age_sources.append(nested)
        for key in ("stale", "memory_stale", "telemetry_stale", "metrics_stale"):
            value = source.get(key)
            if isinstance(value, bool):
                stale_candidates.append(value)
        for nested_key in ("memory_contract",):
            nested = source.get(nested_key)
            if isinstance(nested, Mapping) and isinstance(nested.get("stale"), bool):
                stale_candidates.append(bool(nested.get("stale")))
        mdns = source.get("mdns")
        if isinstance(mdns, Mapping) and isinstance(mdns.get("stale"), bool):
            stale_candidates.append(bool(mdns.get("stale")))
    stale = True if any(stale_candidates) else (False if stale_candidates else None)
    telemetry_age_s = _number(_first_field_from_sources(age_sources, "telemetry_age_s", "age_s", "age_seconds"))
    if telemetry_age_s is None:
        telemetry_age_s = _age_seconds(
            telemetry_observed_at
            or resource_observed_at
            or machine.get("observed_at")
        )
    memory_age_s = _number(_first_field_from_sources(age_sources, "memory_age_s", "telemetry_age_s", "age_s", "age_seconds"))
    if memory_age_s is None:
        memory_age_s = _age_seconds(memory_observed_at or resource_observed_at)
    if telemetry_age_s is not None:
        telemetry_age_s = max(0.0, telemetry_age_s)
    if memory_age_s is not None:
        memory_age_s = max(0.0, memory_age_s)
    age_s = telemetry_age_s if telemetry_age_s is not None else memory_age_s
    telemetry_quality = _first_field(context, "telemetry_quality", "memory_quality")
    if telemetry_quality is None:
        telemetry_quality = _mapping(machine.get("memory_contract")).get("telemetry_quality")
    return {
        "freshness": json_safe(freshness),
        "memory_source": memory_source,
        "resource_provenance": resource_provenance,
        "resource_observed_at": resource_observed_at,
        "memory_observed_at": memory_observed_at,
        "telemetry_observed_at": telemetry_observed_at,
        "stale": stale,
        "age_s": telemetry_age_s if telemetry_age_s is None else _mib_value(telemetry_age_s),
        "telemetry_age_s": telemetry_age_s if telemetry_age_s is None else _mib_value(telemetry_age_s),
        "memory_age_s": memory_age_s if memory_age_s is None else _mib_value(memory_age_s),
        "telemetry_quality": telemetry_quality,
        "allocatable_mib": allocatable,
        "allocatable_mib_source": allocatable_source,
        "allocatable_includes_worker_overhead": allocatable_includes_overhead,
        "ram_total_bytes": machine.get("ram_total"),
        "ram_free_bytes": machine.get("ram_free"),
        "ram_total_mib": _bytes_to_mib(machine.get("ram_total")),
        "ram_free_mib": _bytes_to_mib(machine.get("ram_free")),
        "cores": machine.get("cores"),
        "disk_total": machine.get("disk_total"),
        "disk_free": machine.get("disk_free"),
    }


def _worker_events(context: _Context) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(timestamp_value: Any, event: str, detail: Any = None, source: str = "worker") -> None:
        timestamp = _format_timestamp(timestamp_value)
        detail_text = _clean_text(detail, limit=300)
        if not event:
            return
        if timestamp is None and detail_text is None:
            return
        key = (timestamp or "", event, detail_text or "")
        if key in seen:
            return
        seen.add(key)
        item = {"timestamp": timestamp, "event": event, "detail": detail_text, "source": source}
        events.append(item)

    machine = context.machine
    for row in context.workers + context.ladder_rows:
        state_text = _text(row.get("state")) or _text(row.get("lifecycle_stage"))
        detail = (
            row.get("detail")
            or row.get("error")
            or row.get("reason")
            or row.get("exclusion_reason")
        )
        timestamp = (
            row.get("updated_at")
            or row.get("last_ok_at")
            or row.get("last_ok")
            or row.get("observed_at")
            or row.get("protocol_observed_at")
        )
        if state_text:
            add(timestamp, f"Worker state: {state_text}", detail, "worker")
        failure = row.get("probe_failure")
        if isinstance(failure, Mapping):
            add(
                failure.get("observed_at") or failure.get("at") or failure.get("updated_at"),
                "Probe failure",
                failure.get("reason") or failure.get("detail") or failure.get("message"),
                "rpc_probe",
            )
        if row.get("last_ok_at") or row.get("last_ok"):
            add(
                row.get("last_ok_at") or row.get("last_ok"),
                "Last successful probe",
                None,
                "worker",
            )
    lifecycle_stage = _text(machine.get("lifecycle_stage")) or _text(
        _mapping(machine.get("lifecycle")).get("lifecycle_stage")
    )
    if lifecycle_stage:
        add(
            _first_field(context, "updated_at", "resource_observed_at", "observed_at"),
            f"Lifecycle: {lifecycle_stage}",
            _first_field(context, "detail", "worker_diagnostic"),
            "machine",
        )
    diagnostic = machine.get("worker_diagnostic")
    if isinstance(diagnostic, Mapping):
        add(
            diagnostic.get("observed_at") or diagnostic.get("updated_at"),
            "Worker diagnostic",
            diagnostic.get("detail") or diagnostic.get("reason") or diagnostic.get("message"),
            "diagnostic",
        )
    # Sort newest first when timestamps are real ISO strings; undated events last.
    events.sort(key=lambda item: (item.get("timestamp") is None, str(item.get("timestamp") or "")), reverse=False)
    dated = [item for item in events if item.get("timestamp")]
    undated = [item for item in events if not item.get("timestamp")]
    dated.sort(key=lambda item: str(item.get("timestamp")), reverse=True)
    return (dated + undated)[:MAX_WORKER_EVENTS]


def _accelerator_candidates(context: _Context) -> list[dict[str, Any]]:
    """Canonical accelerator candidates for one physical worker."""
    machine = context.machine
    candidates: list[dict[str, Any]] = []

    def add_candidate(raw_name: Any, total_mib: float | None, free_mib: float | None, source: str) -> None:
        canonical = canonical_accelerator_name(raw_name)
        if canonical is None:
            return
        key = canonical.lower()
        existing = next((item for item in candidates if item["canonical"].lower() == key), None)
        if existing is None:
            used = None
            if total_mib is not None and free_mib is not None:
                used = max(0.0, total_mib - free_mib)
            existing = {
                "canonical": canonical,
                "raw_names": [],
                "total_mib": total_mib,
                "free_mib": free_mib,
                "used_mib": used,
                "source": source,
            }
            candidates.append(existing)
        else:
            if existing.get("total_mib") is None and total_mib is not None:
                existing["total_mib"] = total_mib
            if existing.get("free_mib") is None and free_mib is not None:
                existing["free_mib"] = free_mib
            if existing.get("total_mib") is not None and existing.get("free_mib") is not None:
                existing["used_mib"] = max(0.0, existing["total_mib"] - existing["free_mib"])
        raw_text = _text(raw_name)
        if raw_text and raw_text not in existing["raw_names"]:
            existing["raw_names"].append(raw_text)

    for gpu in _list(machine.get("gpus")):
        if not isinstance(gpu, Mapping):
            continue
        total_mib = _bytes_to_mib(gpu.get("total"))
        free_mib = _bytes_to_mib(gpu.get("free"))
        if total_mib is None:
            total_mib = _number(gpu.get("total_mib"))
        if free_mib is None:
            free_mib = _number(gpu.get("free_mib"))
        add_candidate(gpu.get("name") or gpu.get("accelerator") or gpu.get("model"), total_mib, free_mib, "machine_gpu")
    for row in _device_inventory_rows(machine) + context.rpc_rows:
        if normalize_backend_kind(row.get("kind")) != "gpu":
            continue
        names = _raw_accelerator_names(row)
        if not names:
            continue
        total_mib, free_mib = _row_total_free_mib(row)
        for name in names:
            add_candidate(name, total_mib, free_mib, "device_row")
    for part in _list(machine.get("layer_parts")) + _list(machine.get("layer_actual_parts")):
        if not isinstance(part, Mapping):
            continue
        if normalize_backend_kind(part.get("kind")) != "gpu":
            continue
        names = _raw_accelerator_names(part)
        total_mib, free_mib = _row_total_free_mib(part)
        for name in names:
            add_candidate(name, total_mib, free_mib, "layer_part")
    # Prefer measured candidates, preserving original order for ties.
    candidates.sort(key=lambda item: (item.get("total_mib") is None, item.get("source") != "machine_gpu"))
    return candidates


def _primary_accelerator(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    primary = candidates[0]
    return {
        "name": primary["canonical"],
        "used_mib": _mib_value(primary.get("used_mib")),
        "total_mib": _mib_value(primary.get("total_mib")),
    }


def _assigned_layers(machine: Mapping[str, Any]) -> int | None:
    actual_parts = [p for p in _list(machine.get("layer_actual_parts")) if isinstance(p, Mapping)]
    actual = _integer(machine.get("actual_layers"))
    if actual is not None and (actual_parts or actual > 0):
        return actual
    if actual_parts:
        values = [_integer(p.get("actual_layers", p.get("layers"))) for p in actual_parts]
        known = [value for value in values if value is not None]
        if known and len(known) == len(actual_parts):
            return sum(known)
    planned_total = _machine_planned_total(machine)
    if planned_total is not None:
        return planned_total
    # Fall back to explicit selected/planned device evidence; ignore the
    # default zero placeholders emitted for unselected inventory rows.
    device_values: list[int] = []
    for device in _device_inventory_rows(machine):
        if not isinstance(device, Mapping):
            continue
        actual_value = _integer(device.get("actual_layers"))
        if actual_value is not None and actual_value > 0:
            device_values.append(actual_value)
            continue
        planned_value = _integer(device.get("planned_layers"))
        layers_value = _integer(device.get("layers"))
        candidate = planned_value if planned_value is not None else layers_value
        if candidate is None:
            continue
        if candidate == 0 and _is_zero_placeholder_row(device):
            continue
        if candidate > 0 or device.get("selected") is True:
            device_values.append(candidate)
    if device_values:
        return sum(device_values)
    return None


def _build_backends(context: _Context, accelerator_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    machine = context.machine
    backends: list[dict[str, Any]] = []

    def find_backend(row: Mapping[str, Any], kind: str) -> dict[str, Any] | None:
        for backend in backends:
            if backend["kind"] != kind:
                continue
            if any(_rows_identity_match(row, existing) for existing in backend["_identity_rows"]):
                return backend
        return None

    def new_backend(kind: str) -> dict[str, Any]:
        return {
            "kind": kind,
            "raw_kinds": [],
            "canonical_name": None,
            "raw_names": [],
            "_identity_rows": [],
            "sources": [],
            "planned_layers": None,
            "actual_layers": None,
            "selected": None,
            "excluded": None,
            "standby": None,
            "not_selected": None,
            "active_placement": None,
            "serving": None,
            "selection_state": None,
            "participation": None,
            "endpoint": None,
            "id": None,
            "device_key": None,
            "backend_id": None,
            "runtime_device_id": None,
            "probe_id": None,
            "local_device_id": None,
            "placement_index": None,
            "layer_range": None,
            "split": None,
            "share": None,
            "status": None,
            "state": None,
            "exclusion_code": None,
            "exclusion_reason": None,
            "total_mib": None,
            "free_mib": None,
            "provenance": None,
            "observation_source": None,
        }

    def merge_row(row: Mapping[str, Any], source: str) -> dict[str, Any] | None:
        normalized = normalize_backend_kind(
            row.get("kind")
            or row.get("device_kind")
            or row.get("backend_kind")
            or row.get("pool_kind")
        )
        if normalized == "unknown":
            return None
        row_copy = dict(row)
        if source == "part":
            row_copy["_from_part"] = True
        elif source == "actual_part":
            row_copy["_from_actual_part"] = True
        backend = find_backend(row_copy, normalized)
        if backend is None:
            backend = new_backend(normalized)
            backends.append(backend)
        backend["_identity_rows"].append(row_copy)
        if source not in backend["sources"]:
            backend["sources"].append(source)
        raw_kind = _text(row.get("kind"))
        if raw_kind and raw_kind not in backend["raw_kinds"]:
            backend["raw_kinds"].append(raw_kind)
        for field in (
            "endpoint",
            "id",
            "device_key",
            "backend_id",
            "placement_index",
            "runtime_device_id",
            "probe_id",
            "local_device_id",
            "layer_range",
            "split",
            "share",
            "status",
            "state",
            "participation",
        ):
            if backend.get(field) is None and row_copy.get(field) is not None:
                backend[field] = row_copy.get(field)
        if backend.get("device_key") is None and row_copy.get("persistent_device_key"):
            backend["device_key"] = row_copy.get("persistent_device_key")
        if backend.get("split") is None and row_copy.get("tensor_split") is not None:
            backend["split"] = row_copy.get("tensor_split")
        for field in ("provenance", "observation_source"):
            if backend.get(field) is None and row_copy.get(field) is not None:
                backend[field] = row_copy.get(field)
        for field in ("exclusion_code", "exclusion_reason"):
            if backend.get(field) is None and row_copy.get(field) not in (None, ""):
                backend[field] = row_copy.get(field)
        total_mib, free_mib = _row_total_free_mib(row_copy)
        if total_mib is not None and backend.get("total_mib") is None:
            backend["total_mib"] = total_mib
        if free_mib is not None and backend.get("free_mib") is None:
            backend["free_mib"] = free_mib
        planned, actual = _row_layers(row_copy)
        if planned is not None:
            current = backend.get("planned_layers")
            if current is None or source == "part":
                backend["planned_layers"] = planned
        if actual is not None:
            backend["actual_layers"] = actual
        for flag in ("selected", "excluded", "standby", "not_selected", "active_placement", "serving"):
            if isinstance(row_copy.get(flag), bool):
                backend[flag] = row_copy.get(flag)
        if row_copy.get("selection_state") is not None:
            backend["selection_state"] = row_copy.get("selection_state")
        if normalized == "gpu":
            for name in _raw_accelerator_names(row_copy):
                if name not in backend["raw_names"]:
                    backend["raw_names"].append(name)
                canonical = canonical_accelerator_name(name)
                if canonical and backend.get("canonical_name") is None:
                    backend["canonical_name"] = canonical
        return backend

    # Planned layer parts define selected runtime backends.
    for part in _list(machine.get("layer_parts")):
        if isinstance(part, Mapping):
            merge_row(part, "part")
    # Actual observed allocations refine/add backend evidence.
    for part in _list(machine.get("layer_actual_parts")):
        if isinstance(part, Mapping):
            merge_row(part, "actual_part")
    # Complete inventory rows (machine devices + matched RPC rows).
    for row in _device_inventory_rows(machine):
        merge_row(row, "device")
    for row in context.rpc_rows:
        merge_row(row, "rpc")

    # Attach canonical accelerator names to GPU backends from machine GPU list.
    gpu_candidates = [item for item in accelerator_candidates if item.get("canonical")]
    if gpu_candidates:
        used_names: set[str] = set()
        for backend in backends:
            if backend["kind"] != "gpu":
                continue
            if backend.get("canonical_name"):
                used_names.add(backend["canonical_name"].lower())
                continue
            match = None
            if backend.get("total_mib") is not None:
                match = next(
                    (
                        item
                        for item in gpu_candidates
                        if item.get("total_mib") is not None
                        and abs(float(item["total_mib"]) - float(backend["total_mib"])) <= 64
                        and item["canonical"].lower() not in used_names
                    ),
                    None,
                )
            if match is None:
                match = next(
                    (item for item in gpu_candidates if item["canonical"].lower() not in used_names),
                    gpu_candidates[0],
                )
            backend["canonical_name"] = match["canonical"]
            if match["canonical"] not in backend["raw_names"]:
                backend["raw_names"].append(match["canonical"])
            used_names.add(match["canonical"].lower())
            if backend.get("total_mib") is None:
                backend["total_mib"] = match.get("total_mib")
            if backend.get("free_mib") is None:
                backend["free_mib"] = match.get("free_mib")
    # If no GPU inventory row existed, still expose measured GPU descriptors.
    if not any(backend["kind"] == "gpu" for backend in backends):
        seen_canonical: set[str] = set()
        for gpu in _list(machine.get("gpus")):
            if not isinstance(gpu, Mapping):
                continue
            raw_name = gpu.get("name") or gpu.get("accelerator") or gpu.get("model")
            canonical = canonical_accelerator_name(raw_name)
            if canonical is None or canonical.lower() in seen_canonical:
                continue
            seen_canonical.add(canonical.lower())
            total_mib = _bytes_to_mib(gpu.get("total"))
            free_mib = _bytes_to_mib(gpu.get("free"))
            if total_mib is None:
                total_mib = _number(gpu.get("total_mib"))
            if free_mib is None:
                free_mib = _number(gpu.get("free_mib"))
            gpu_backend = new_backend("gpu")
            gpu_backend.update(
                {
                    "raw_kinds": ["gpu"],
                    "canonical_name": canonical,
                    "raw_names": [str(raw_name)] if raw_name else [],
                    "sources": ["machine_gpus"],
                    "total_mib": total_mib,
                    "free_mib": free_mib,
                    "provenance": "machine_gpus",
                }
            )
            backends.append(gpu_backend)

    # Single-backend workers can inherit planned-only machine evidence; runtime
    # actual evidence is kept separate and never copied from planned.
    if len(backends) == 1:
        backend = backends[0]
        if backend.get("planned_layers") is None:
            planned_total = _machine_planned_total(machine)
            if planned_total is not None:
                backend["planned_layers"] = planned_total
        if backend.get("actual_layers") is None:
            machine_actual = _integer(machine.get("actual_layers"))
            if (
                machine_actual is not None
                and machine_actual > 0
                and not _is_zero_placeholder_row(machine)
            ):
                backend["actual_layers"] = machine_actual

    resolved: list[dict[str, Any]] = []
    for backend in backends:
        actual = backend.get("actual_layers")
        planned = backend.get("planned_layers")
        if actual is not None:
            layers = actual
        elif planned is not None:
            layers = planned
        else:
            layers = None
        total_mib = backend.get("total_mib")
        free_mib = backend.get("free_mib")
        used_mib = None
        if total_mib is not None and free_mib is not None:
            used_mib = max(0.0, float(total_mib) - float(free_mib))
        if backend["kind"] == "cpu":
            accelerator = "CPU"
        elif backend["kind"] == "gpu":
            accelerator = backend.get("canonical_name")
        else:
            accelerator = backend.get("canonical_name")
        selected = backend.get("selected")
        excluded = backend.get("excluded")
        not_selected = backend.get("not_selected")
        selection_state = _text(backend.get("selection_state"))
        raw_status = _text(backend.get("status"))
        raw_state = _text(backend.get("state"))
        if raw_status is None:
            if excluded is True:
                raw_status = "excluded"
            elif (
                selected is True
                or backend.get("active_placement") is True
                or backend.get("serving") is True
            ):
                raw_status = "selected"
            elif not_selected is True:
                raw_status = "not_selected"
            elif selection_state:
                raw_status = selection_state
        status = raw_status or selection_state or raw_state
        state = raw_state or status
        runtime_device_id = (
            _text(backend.get("runtime_device_id"))
            or _text(backend.get("probe_id"))
            or _text(backend.get("local_device_id"))
            or _text(backend.get("id"))
        )
        resolved.append(
            {
                "kind": backend["kind"],
                "accelerator": accelerator,
                "layers": layers,
                "planned_layers": planned,
                "actual_layers": actual,
                "raw_accelerator_names": list(backend["raw_names"]),
                "raw_kinds": list(backend["raw_kinds"]),
                "selected": selected,
                "excluded": excluded,
                "standby": backend.get("standby"),
                "not_selected": not_selected,
                "active_placement": backend.get("active_placement"),
                "serving": backend.get("serving"),
                "selection_state": backend.get("selection_state"),
                "status": status,
                "state": state,
                "participation": backend.get("participation"),
                "endpoint": backend.get("endpoint"),
                "id": backend.get("id"),
                "device_key": backend.get("device_key"),
                "backend_id": backend.get("backend_id"),
                "runtime_device_id": runtime_device_id,
                "probe_id": backend.get("probe_id"),
                "local_device_id": backend.get("local_device_id"),
                "placement_index": backend.get("placement_index"),
                "layer_range": backend.get("layer_range"),
                "split": backend.get("split"),
                "share": backend.get("share"),
                "sources": list(backend.get("sources") or []),
                "exclusion_code": backend.get("exclusion_code"),
                "exclusion_reason": backend.get("exclusion_reason"),
                "total_mib": _mib_value(total_mib),
                "free_mib": _mib_value(free_mib),
                "used_mib": _mib_value(used_mib),
                "provenance": backend.get("provenance"),
                "observation_source": backend.get("observation_source"),
            }
        )
    return resolved


def _build_rpc_slots(backends: list[dict[str, Any]]) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    for backend in backends:
        selected = backend.get("selected")
        excluded = backend.get("excluded")
        not_selected = backend.get("not_selected")
        selected_bool = bool(selected) if isinstance(selected, bool) else False
        excluded_bool = bool(excluded) if isinstance(excluded, bool) else bool(not_selected)
        if backend.get("active_placement") is True or backend.get("serving") is True:
            selected_bool = True
        status = backend.get("status") or backend.get("state")
        state = backend.get("state") or status
        slot_id = (
            backend.get("id")
            or backend.get("backend_id")
            or backend.get("device_key")
            or backend.get("runtime_device_id")
        )
        raw_kinds = backend.get("raw_kinds") or []
        slots.append(
            {
                "id": slot_id,
                "runtime_device_id": backend.get("runtime_device_id") or slot_id,
                "device_key": backend.get("device_key"),
                "backend_id": backend.get("backend_id"),
                "endpoint": backend.get("endpoint"),
                "kind": backend.get("kind"),
                "raw_kind": raw_kinds[0] if raw_kinds else backend.get("kind"),
                "accelerator": backend.get("accelerator"),
                "planned_layers": backend.get("planned_layers"),
                "actual_layers": backend.get("actual_layers"),
                "layers": backend.get("layers"),
                "layer_range": backend.get("layer_range"),
                "split": backend.get("split"),
                "share": backend.get("share"),
                "selected": selected_bool,
                "excluded": excluded_bool,
                "status": status,
                "state": state,
                "selection_state": backend.get("selection_state"),
                "placement_index": backend.get("placement_index"),
                "total_mib": backend.get("total_mib"),
                "free_mib": backend.get("free_mib"),
                "used_mib": backend.get("used_mib"),
                "sources": list(backend.get("sources") or []),
            }
        )
    return slots


def _build_allocation(
    context: _Context,
    backends: list[dict[str, Any]],
    exclusion_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    machine = context.machine
    planned_backends: list[dict[str, Any]] = []
    actual_backends: list[dict[str, Any]] = []
    planned_values: list[int] = []
    actual_values: list[int] = []
    for backend in backends:
        planned_value = backend.get("planned_layers")
        if planned_value is not None:
            planned_values.append(int(planned_value))
            planned_backends.append(
                {
                    "kind": backend.get("kind"),
                    "accelerator": backend.get("accelerator"),
                    "layers": int(planned_value),
                }
            )
        actual_value = backend.get("actual_layers")
        if actual_value is not None:
            actual_values.append(int(actual_value))
            actual_backends.append(
                {
                    "kind": backend.get("kind"),
                    "accelerator": backend.get("accelerator"),
                    "layers": int(actual_value),
                }
            )

    planned_layers: int | None = sum(planned_values) if planned_values else None
    if planned_layers is None:
        planned_total = _machine_planned_total(machine)
        if planned_total is not None:
            planned_layers = planned_total

    actual_verified = bool(actual_values)
    actual_layers: int | None = sum(actual_values) if actual_values else None
    if not actual_values:
        machine_actual = _integer(machine.get("actual_layers"))
        if (
            machine_actual is not None
            and machine_actual > 0
            and not _is_zero_placeholder_row(machine)
        ):
            actual_layers = machine_actual
            actual_verified = True

    if planned_layers is None:
        planned_label = "No planned layers"
    else:
        planned_label = f"{planned_layers} layer{'s' if planned_layers != 1 else ''} planned"
    if actual_verified and actual_layers is not None:
        actual_label = f"{actual_layers} layer{'s' if actual_layers != 1 else ''} verified"
    else:
        actual_label = "Runtime allocation not verified"
    return {
        "planned_layers": planned_layers,
        "actual_layers": actual_layers,
        "planned_backends": planned_backends,
        "actual_backends": actual_backends,
        "planned_label": planned_label,
        "actual_label": actual_label,
        "planned_verified": False,
        "actual_verified": actual_verified,
    }


def _device_rows_detailed(context: _Context) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: list[Mapping[str, Any]] = []
    for source, row in (
        [("machine_device", item) for item in _device_inventory_rows(context.machine)]
        + [("rpc", item) for item in context.rpc_rows]
        + [("layer_part", item) for item in _list(context.machine.get("layer_parts")) if isinstance(item, Mapping)]
        + [("layer_actual_part", item) for item in _list(context.machine.get("layer_actual_parts")) if isinstance(item, Mapping)]
    ):
        if not isinstance(row, Mapping):
            continue
        if any(_rows_identity_match(row, existing) for existing in seen):
            continue
        seen.append(row)
        data = json_safe(dict(row))
        if isinstance(data, dict):
            data["_source"] = source
        rows.append(data)
    return rows


def _row_exclusion_code_reason(row: Mapping[str, Any]) -> tuple[str, str | None]:
    if not isinstance(row, Mapping):
        return "", None
    sources: list[Mapping[str, Any]] = [row]
    for key in ("device_state", "lifecycle", "qualification", "qualification_result", "result"):
        nested = row.get(key)
        if isinstance(nested, Mapping):
            sources.append(nested)
    code_raw = ""
    for source in sources:
        for key in ("exclusion_code", "excluded_code", "code", "failure_code", "disabled_code", "exclusion"):
            value = source.get(key)
            if isinstance(value, Mapping):
                nested_value = value.get("code") or value.get("exclusion_code") or value.get("category")
                if nested_value and not code_raw:
                    code_raw = str(nested_value).strip()
                continue
            if not isinstance(value, str) or not value.strip():
                continue
            candidate = value.strip()
            if key == "exclusion":
                normalized = _normalize_exclusion_code(candidate)
                if (
                    normalized in _EXCLUSION_CODE_CATEGORIES
                    or "_" in candidate
                    or " " not in candidate
                ):
                    code_raw = code_raw or candidate
            else:
                code_raw = code_raw or candidate
    reason_raw: str | None = None
    for key in (
        "exclusion_reason",
        "excluded_reason",
        "reason",
        "message",
        "detail",
        "failure_reason",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            reason_raw = value.strip()
            break
    if reason_raw is None:
        for source in sources[1:]:
            for key in ("exclusion_reason", "excluded_reason", "reason", "message", "detail"):
                value = source.get(key)
                if isinstance(value, str) and value.strip():
                    reason_raw = value.strip()
                    break
            if reason_raw:
                break
    return code_raw, reason_raw


def _row_has_exclusion_signal(row: Mapping[str, Any]) -> bool:
    if not isinstance(row, Mapping):
        return False
    for key in ("excluded", "unavailable", "is_excluded", "disabled"):
        if row.get(key) is True:
            return True
    if row.get("not_selected") is True and row.get("excluded") is True:
        return True
    code_raw, reason_raw = _row_exclusion_code_reason(row)
    code = _normalize_exclusion_code(code_raw)
    if code and code not in {"none", "ok", "ready", "available", "selected", "admitted", "eligible"}:
        return True
    participation = str(row.get("participation") or "").strip().lower()
    if participation == "excluded":
        return True
    state = str(row.get("state") or "").strip().upper()
    if state in {"HANDSHAKE_FAILED", "FAILED", "DEGRADED"}:
        return True
    if reason_raw and (
        row.get("qualified") is False
        or row.get("candidate") is True
        or row.get("standby") is True
        or row.get("not_selected") is True
    ):
        return True
    return False


def _row_has_direct_exclusion_signal(row: Mapping[str, Any]) -> bool:
    """Whether a direct machine/device/qualification row explicitly excludes.

    Legacy idle machine rows can carry generic qualification prose (for example
    "explicit operator RPC qualification") or nested lifecycle reasons while
    ``excluded`` is false and the device is standby/qualified. Only explicit
    exclusion fields, explicit exclusion codes, explicit failure flags or a
    false qualification flag count as direct placement exclusion evidence.
    External excluded_devices/preview/accounting rows are handled separately.
    """
    if not isinstance(row, Mapping):
        return False
    for key in ("excluded", "unavailable", "is_excluded", "disabled"):
        if row.get(key) is True:
            return True
    if row.get("qualified") is False or row.get("quarantined") is True or row.get("drained") is True:
        return True
    state = str(row.get("state") or "").strip().upper()
    if state in {"HANDSHAKE_FAILED", "FAILED", "DEGRADED", "QUARANTINED", "DRAINED"}:
        return True
    sources: list[Mapping[str, Any]] = [row]
    for key in ("device_state", "lifecycle", "qualification", "qualification_result", "result"):
        nested = row.get(key)
        if isinstance(nested, Mapping):
            sources.append(nested)
    explicit_keys = (
        "exclusion_code",
        "excluded_code",
        "exclusion_reason",
        "excluded_reason",
        "disabled_code",
        "disabled_reason",
    )
    for source in sources:
        for key in explicit_keys:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                normalized = _normalize_exclusion_code(value)
                if normalized not in {"", "none", "ok", "ready", "available", "selected", "admitted", "eligible"}:
                    return True
            elif key in {"exclusion_code", "excluded_code"} and isinstance(value, Mapping):
                code = _normalize_exclusion_code(value)
                if code not in {"", "none", "ok", "ready", "available", "selected", "admitted", "eligible"}:
                    return True
        for key in ("excluded", "unavailable", "is_excluded", "disabled"):
            if source.get(key) is True:
                return True
        if source.get("qualified") is False:
            return True
    return False


def _worker_row_has_exclusion_signal(row: Mapping[str, Any]) -> bool:
    """Only hard worker failures/explicit codes count for legacy worker rows.

    Idle watchdog rows legitimately report "Memory not verified" while a
    worker has no active model; that is not a placement exclusion when the
    physical machine itself is standby and qualified. Explicit placement
    exclusions come from preview/plan/accounting/monitor rows instead.
    """
    if not isinstance(row, Mapping):
        return False
    state = str(row.get("state") or "").strip().upper()
    if state in {"HANDSHAKE_FAILED", "FAILED", "DEGRADED", "QUARANTINED", "DRAINED"}:
        return True
    if row.get("quarantined") is True or row.get("drained") is True:
        return True
    code_raw, reason_raw = _row_exclusion_code_reason(row)
    code = _normalize_exclusion_code(code_raw)
    if code and code not in {
        "none",
        "ok",
        "ready",
        "available",
        "selected",
        "admitted",
        "eligible",
        "memory_not_verified",
    }:
        return True
    if code == "memory_not_verified":
        return False
    if reason_raw and row.get("excluded") is True:
        # Ignore the legacy idle watchdog wording; explicit reason prose alone
        # is not a placement exclusion unless it names a recognized category.
        classified = _classify_exclusion("", reason_raw)
        if classified.get("category") not in {None, "unavailable_telemetry"}:
            return True
    return False


def _context_serving(context: _Context) -> bool:
    machine = context.machine
    if machine.get("serving") is True:
        return True
    if _mapping(machine.get("device_state")).get("serving") is True:
        return True
    for row in context.work_rows:
        if row.get("serving") is True or row.get("active_placement") is True:
            return True
    for key in ("layer_parts", "devices", "layer_actual_parts"):
        for row in _list(machine.get(key)):
            if isinstance(row, Mapping) and (
                row.get("serving") is True or row.get("active_placement") is True
            ):
                return True
    return False


def _context_has_selected_slot(context: _Context) -> bool:
    machine = context.machine
    candidates: list[Mapping[str, Any]] = [machine, *context.work_rows]
    for key in ("layer_parts", "devices", "layer_actual_parts"):
        candidates.extend(row for row in _list(machine.get(key)) if isinstance(row, Mapping))
    for row in candidates:
        if (
            row.get("selected") is True
            or row.get("active_placement") is True
            or row.get("serving") is True
        ):
            return True
    return False


def _exclusion_row_matches(context: _Context, row: Mapping[str, Any]) -> bool:
    if not isinstance(row, Mapping):
        return False
    endpoint = _text(row.get("endpoint"))
    if endpoint:
        normalized = _normalize_endpoint(endpoint)
        if normalized in {_normalize_endpoint(value) for value in context.endpoints}:
            return True
        host = _endpoint_host(endpoint)
        if host and host not in _LOCAL_HOSTS and host in context.hosts:
            return True
    aliases = _row_worker_aliases(row)
    if aliases and context.aliases and aliases & context.aliases:
        return True
    row_hosts = _row_hosts(row) - _LOCAL_HOSTS
    if row_hosts and (context.hosts - _LOCAL_HOSTS) & row_hosts:
        return True
    persistent = _persistent_keys(row)
    if persistent and context.device_identities and persistent & context.device_identities:
        return True
    identity = _machine_worker_identity_values(row)
    if identity and context.identity_values and identity & context.identity_values:
        return True
    return False


def _collect_exclusion_rows(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add_row(row: Any, source: str, *, force: bool = False) -> None:
        if not isinstance(row, Mapping):
            return
        if not force and not _row_has_exclusion_signal(row):
            return
        item = dict(row)
        item["_source"] = source
        rows.append(item)

    for row in _list(state.get("excluded_devices")):
        add_row(row, "excluded_devices", force=True)
    preview = _mapping(state.get("placement_preview"))
    preview_plan = _mapping(preview.get("plan"))
    plan = _mapping(state.get("schedule_plan"))
    accounting = _mapping(state.get("memory_accounting"))
    for source_name, container in (
        ("placement_preview_excluded", preview),
        ("placement_preview_plan_excluded", preview_plan),
        ("schedule_plan_excluded", plan),
        ("memory_accounting_excluded", accounting),
    ):
        for row in _list(container.get("excluded")):
            add_row(row, source_name, force=True)
    for source_name, container in (
        ("placement_preview", preview),
        ("placement_preview_plan", preview_plan),
        ("schedule_plan", plan),
        ("memory_accounting", accounting),
    ):
        for key in ("devices", "predicted_devices", "endpoints", "mobile_candidates"):
            for row in _list(container.get(key)):
                add_row(row, source_name)
    monitor = _mapping(state.get("mobile_runtime_monitor"))
    if monitor:
        seen_monitor_endpoints: set[str] = set()
        for row in _list(monitor.get("devices")):
            if isinstance(row, Mapping):
                endpoint = _text(row.get("endpoint"))
                if endpoint:
                    seen_monitor_endpoints.add(_normalize_endpoint(endpoint))
                add_row(row, "mobile_runtime_monitor", force=bool(row.get("excluded") or row.get("unavailable")))
        for key in ("active_exclusions", "endpoints"):
            mapping = _mapping(monitor.get(key))
            for endpoint, info in mapping.items():
                if not isinstance(info, Mapping):
                    continue
                if key == "endpoints" and not (
                    info.get("excluded") or info.get("unavailable") or info.get("exclusion_code")
                ):
                    continue
                item = {"endpoint": endpoint, **dict(info)}
                seen_monitor_endpoints.add(_normalize_endpoint(str(endpoint)))
                add_row(item, f"mobile_runtime_monitor_{key}", force=True)
        for endpoint in _list(monitor.get("excluded_endpoints")):
            text = _text(endpoint)
            if text and _normalize_endpoint(text) not in seen_monitor_endpoints:
                add_row({"endpoint": text, "excluded": True}, "mobile_runtime_monitor", force=True)
    device_state = _mapping(state.get("device_state"))
    for row in _list(device_state.get("devices")):
        add_row(row, "device_state")
    return rows


def _collect_context_exclusions(
    state: Mapping[str, Any],
    contexts: list[_Context],
) -> dict[str, dict[str, Any]]:
    mobile_policy = _mobile_policy_disabled(state)
    external_rows = _collect_exclusion_rows(state)
    results: dict[str, dict[str, Any]] = {}

    for context in contexts:
        metadata = _machine_metadata(context)
        mobile = bool(metadata["mobile"])
        serving = _context_serving(context)
        has_selected = serving or _context_has_selected_slot(context)
        evidence_rows: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []

        def add_candidate(
            *,
            code_raw: Any,
            reason_raw: Any,
            source: str,
            priority: int,
            force_category: str | None = None,
            evidence_row: Mapping[str, Any] | None = None,
        ) -> None:
            code_text = _text(code_raw) or ""
            reason_text = _text(reason_raw)
            classified = _classify_exclusion(
                code_text,
                reason_text,
                mobile=mobile,
                mobile_disabled=False,
            )
            category = force_category or classified.get("category")
            if category is None:
                if mobile and mobile_policy.get("disabled"):
                    category = "mobile_placement_disabled"
                elif code_text or reason_text:
                    category = "excluded"
                else:
                    return
            if category == "not_selected" and has_selected:
                return
            code_value = code_text or _normalize_exclusion_code(code_text) or category
            if classified.get("category") == category:
                raw_reason = reason_text or classified.get("reason")
            else:
                raw_reason = reason_text or _EXCLUSION_REASONS.get(category)
            candidates.append(
                {
                    "category": category,
                    "label": _EXCLUSION_LABELS.get(category, category.replace("_", " ").title()),
                    "reason": _EXCLUSION_REASONS.get(category, category.replace("_", " ")),
                    "raw_reason": raw_reason,
                    "code": code_value,
                    "source": source,
                    "priority": priority,
                }
            )

        def consume_row(
            row: Mapping[str, Any],
            source: str,
            *,
            direct_machine: bool = False,
        ) -> None:
            if not isinstance(row, Mapping):
                return
            evidence = dict(row)
            evidence["_source"] = source
            evidence_rows.append(evidence)
            code_raw, reason_raw = _row_exclusion_code_reason(row)
            force_category = None
            normalized_code = _normalize_exclusion_code(code_raw)
            if not normalized_code and reason_raw is None:
                if mobile and mobile_policy.get("disabled"):
                    add_candidate(
                        code_raw=mobile_policy.get("code") or "mobile_placement_disabled",
                        reason_raw=mobile_policy.get("reason"),
                        source=source,
                        priority=_EXCLUSION_PRIORITY["mobile_placement_disabled"],
                        force_category="mobile_placement_disabled",
                        evidence_row=row,
                    )
                return
            classified = _classify_exclusion(
                code_raw,
                reason_raw,
                mobile=mobile,
                mobile_disabled=False,
            )
            priority = _EXCLUSION_PRIORITY.get(classified.get("category") or "", 45)
            if direct_machine and normalized_code and not (
                mobile
                and mobile_policy.get("disabled")
                and classified.get("category") == "not_selected"
            ):
                priority = 0
            add_candidate(
                code_raw=code_raw or classified.get("code") or "",
                reason_raw=reason_raw,
                source=source,
                priority=priority,
                force_category=force_category,
                evidence_row=row,
            )

        # External exclusion rows (excluded_devices, preview/plan, accounting,
        # monitor, device_state) matched to this physical machine.
        for row in external_rows:
            if _exclusion_row_matches(context, row):
                consume_row(row, str(row.get("_source") or "exclusion"))

        # Direct machine/worker/device evidence.
        machine = context.machine
        if _row_has_direct_exclusion_signal(machine):
            consume_row(machine, "machine", direct_machine=True)
        for key, source in (
            ("device_state", "machine_device_state"),
            ("lifecycle", "machine_lifecycle"),
            ("qualification", "machine_qualification"),
        ):
            nested = machine.get(key)
            if isinstance(nested, Mapping) and _row_has_direct_exclusion_signal(nested):
                consume_row(nested, source)
        for row in _device_inventory_rows(machine):
            if _row_has_direct_exclusion_signal(row):
                consume_row(row, "machine_device")
        for key, source in (("layer_parts", "layer_part"), ("layer_actual_parts", "layer_actual_part")):
            for row in _list(machine.get(key)):
                if isinstance(row, Mapping) and _row_has_direct_exclusion_signal(row):
                    consume_row(row, source)
        for row in context.work_rows:
            if _worker_row_has_exclusion_signal(row):
                consume_row(row, "worker_row")

        # Current measured mobile budget: a fresh measured/estimated
        # allocatable value below worker overhead is a precise memory-limited
        # (or min-reserve) exclusion, even if an older admission monitor still
        # carries a stale unavailable-telemetry quarantine event. Policy-disabled
        # mode keeps the explicit mobile_placement_disabled category.
        if mobile and not serving and not has_selected and not mobile_policy.get("disabled"):
            budget_telemetry = _telemetry_info(context)
            allocatable_now = _number(budget_telemetry.get("allocatable_mib"))
            quality_now = str(budget_telemetry.get("telemetry_quality") or "").strip().lower()
            if (
                allocatable_now is not None
                and quality_now in {"measured", "estimated"}
                and budget_telemetry.get("stale") is not True
            ):
                budget = _mobile_runtime_budget_values(state)
                overhead = budget.get("worker_overhead_mib")
                min_reserve = budget.get("mobile_min_reserve_mib") or 0.0
                if overhead is not None:
                    applied_overhead = 0.0 if budget_telemetry.get(
                        "allocatable_includes_worker_overhead"
                    ) else float(overhead)
                    remaining = float(allocatable_now) - applied_overhead
                    if remaining <= 0:
                        add_candidate(
                            code_raw="insufficient_allocatable_memory",
                            reason_raw=(
                                f"insufficient allocatable memory: allocatable {float(allocatable_now):g} MiB, "
                                f"worker overhead {applied_overhead:g} MiB, deficit {abs(remaining):g} MiB"
                            ),
                            source="memory_budget",
                            priority=_EXCLUSION_PRIORITY["memory_limited"],
                            force_category="memory_limited",
                        )
                    elif float(min_reserve) > 0 and remaining < float(min_reserve):
                        add_candidate(
                            code_raw="min_reserve",
                            reason_raw=(
                                f"minimum reserve not met: remaining {remaining:g} MiB < "
                                f"min reserve {float(min_reserve):g} MiB "
                                f"(allocatable {float(allocatable_now):g} MiB, "
                                f"worker overhead {applied_overhead:g} MiB)"
                            ),
                            source="memory_budget",
                            priority=_EXCLUSION_PRIORITY["min_reserve"],
                            force_category="min_reserve",
                        )

        # Global mobile placement policy applies to every mobile machine.
        if mobile and mobile_policy.get("disabled"):
            add_candidate(
                code_raw=mobile_policy.get("code") or "mobile_placement_disabled",
                reason_raw=mobile_policy.get("reason"),
                source="mobile_policy",
                priority=_EXCLUSION_PRIORITY["mobile_placement_disabled"],
                force_category="mobile_placement_disabled",
            )

        # Implicit evidence from explicit machine/worker qualification,
        # telemetry staleness and offline state.
        qualification = _qualification_info(context)
        qual_excluded = qualification.get("excluded") is True or qualification.get("qualified") is False
        qual_code = _text(qualification.get("exclusion_code"))
        qual_reason = _text(qualification.get("exclusion_reason"))
        if mobile and qual_excluded and not serving and (qual_code or qual_reason or qualification.get("qualified") is False):
            classified = _classify_exclusion(
                qual_code or "",
                qual_reason,
                mobile=mobile,
                mobile_disabled=False,
            )
            add_candidate(
                code_raw=qual_code or classified.get("code") or "not_qualified",
                reason_raw=qual_reason,
                source="qualification",
                priority=max(35, _EXCLUSION_PRIORITY.get(classified.get("category") or "not_qualified", 35)),
                force_category=classified.get("category") or "not_qualified",
            )
        telemetry = _telemetry_info(context)
        if mobile and telemetry.get("stale") is True and not serving:
            add_candidate(
                code_raw="stale_telemetry",
                reason_raw=None,
                source="telemetry",
                priority=_EXCLUSION_PRIORITY["stale_telemetry"],
                force_category="stale_telemetry",
            )
        telemetry_quality = str(telemetry.get("telemetry_quality") or "").strip().lower()
        if mobile and not serving and telemetry_quality in {"stale"}:
            add_candidate(
                code_raw="stale_telemetry",
                reason_raw=None,
                source="telemetry_quality",
                priority=_EXCLUSION_PRIORITY["stale_telemetry"],
                force_category="stale_telemetry",
            )
        if mobile and not serving and telemetry_quality in {
            "unavailable",
            "missing",
            "unknown",
            "invalid",
            "zero",
        }:
            add_candidate(
                code_raw="unavailable_telemetry",
                reason_raw=None,
                source="telemetry_quality",
                priority=_EXCLUSION_PRIORITY["unavailable_telemetry"],
                force_category="unavailable_telemetry",
            )
        protocol = _protocol_info(context)
        protocol_status = str(protocol.get("status") or "").strip().lower()
        protocol_mismatch = bool(
            protocol.get("mismatch") is True
            or protocol_status in {"mismatch", "incompatible", "failed"}
            or protocol.get("compatible") is False
        )
        if not serving and protocol_mismatch:
            add_candidate(
                code_raw="protocol_mismatch",
                reason_raw=protocol.get("reason"),
                source="protocol",
                priority=_EXCLUSION_PRIORITY["protocol_mismatch"],
                force_category="protocol_mismatch",
            )
        handshake_failed = False
        for row in [*context.workers, *context.ladder_rows]:
            row_state = str(row.get("state") or "").strip().upper()
            if row_state == "HANDSHAKE_FAILED":
                handshake_failed = True
                break
        if not serving and handshake_failed:
            add_candidate(
                code_raw="handshake_failed",
                reason_raw=None,
                source="worker_state",
                priority=_EXCLUSION_PRIORITY["handshake_failed"],
                force_category="handshake_failed",
            )
        if mobile and not serving and not has_selected:
            explicit_unselected = bool(
                machine.get("excluded") is True
                or machine.get("not_selected") is True
                or machine.get("selection_state") in {"not_selected", "excluded", "unselected"}
            )
            if not explicit_unselected:
                for device in _device_inventory_rows(machine):
                    if device.get("excluded") is True or device.get("not_selected") is True:
                        explicit_unselected = True
                        break
            if explicit_unselected:
                add_candidate(
                    code_raw="not_selected",
                    reason_raw=None,
                    source="selection",
                    priority=_EXCLUSION_PRIORITY["not_selected"],
                    force_category="not_selected",
                )
        if mobile and machine.get("online") is False and not serving:
            add_candidate(
                code_raw="offline",
                reason_raw=None,
                source="machine_online",
                priority=_EXCLUSION_PRIORITY["offline"],
                force_category="offline",
            )

        candidates.sort(key=lambda item: (item.get("priority", 45), str(item.get("source") or "")))
        winning = candidates[0] if candidates else None
        results[context.id] = {
            "excluded": winning is not None,
            "category": winning.get("category") if winning else None,
            "label": winning.get("label") if winning else None,
            "reason": winning.get("reason") if winning else None,
            "raw_reason": winning.get("raw_reason") if winning else None,
            "code": winning.get("code") if winning else None,
            "source": winning.get("source") if winning else None,
            "evidence": json_safe(evidence_rows),
            "mobile_policy": mobile_policy,
            "serving": serving,
            "has_selected": has_selected,
        }
    return results


def _machine_metadata(context: _Context) -> dict[str, Any]:
    machine = context.machine
    raw_os = _text(machine.get("os")) or _text(machine.get("platform")) or ""
    os_lower = raw_os.lower()
    device_type_map = {
        "windows": "Windows",
        "win32": "Windows",
        "linux": "Linux",
        "ubuntu": "Linux",
        "darwin": "macOS",
        "macos": "macOS",
        "mac": "macOS",
        "android": "Android",
        "ios": "iOS",
        "ipados": "iPadOS",
    }
    device_type = device_type_map.get(os_lower) or (raw_os[:1].upper() + raw_os[1:] if raw_os else "Device")
    mobile = bool(machine.get("mobile")) or os_lower in {"android", "ios", "ipados"}
    unit_title = _text(machine.get("unit_title"))
    role = "Mobile worker" if mobile else "RPC worker"
    return {
        "os": os_lower or None,
        "device_type": device_type,
        "unit_title": unit_title,
        "mobile": mobile,
        "role": role,
    }


_STATE_LABELS: dict[str, str] = {
    "ready": "Ready",
    "serving": "Serving",
    "loading": "Loading",
    "candidate": "Candidate",
    "excluded": "Excluded",
    "offline": "Offline",
    "discovered": "Discovered",
    "unknown": "Unknown",
}


def _state_label(state: Any) -> str:
    key = str(state or "").strip().lower()
    return _STATE_LABELS.get(key, key.replace("_", " ").title() if key else "Unknown")


def _status_state(
    context: _Context,
    serving: bool,
    exclusion_info: Mapping[str, Any] | None = None,
) -> str:
    machine = context.machine
    qualification = _qualification_info(context)
    metadata = _machine_metadata(context)
    excluded_info = exclusion_info or {}
    excluded = bool(excluded_info.get("excluded"))
    if serving and not (metadata["mobile"] and excluded):
        return "ready"
    if excluded:
        return "excluded"
    machine_online = machine.get("online")
    if isinstance(machine_online, bool) and not machine_online and not serving:
        return "offline"
    if serving:
        return "ready"
    worker = _first_field(context, "worker")
    device_state_name = _text(_mapping(machine.get("device_state")).get("state"))
    if device_state_name:
        normalized = device_state_name.lower()
        if normalized in {"offline", "candidate", "standby", "serving"}:
            if normalized == "candidate":
                return "candidate"
            if normalized == "offline":
                return "offline"
            if normalized in {"standby", "serving"}:
                if qualification.get("excluded") is True or qualification.get("qualified") is False:
                    return "excluded"
                return "ready"
    if qualification.get("excluded") is True or (
        qualification.get("qualified") is False and qualification.get("exclusion_reason")
    ):
        return "excluded"
    for row in context.workers:
        row_state = str(row.get("state") or "").strip().upper()
        if row_state in {"LOADING", "CONNECTING", "RECOVERING"}:
            return "loading"
    if worker == "up":
        if metadata["mobile"] and not serving:
            return "candidate"
        return "ready"
    if worker == "down":
        return "offline"
    lifecycle_stage = str(qualification.get("lifecycle_stage") or "").upper()
    if lifecycle_stage in {"LOADING", "CONNECTING", "RECOVERING"}:
        return "loading"
    if metadata["mobile"]:
        return "candidate" if machine_online is not False else "offline"
    if machine_online is True or machine.get("online") is True:
        return "discovered"
    return "offline"


def _badge_exclusion_reason(reason: Any, code: Any) -> str:
    """Short, presentation-safe exclusion reason (no raw codes/versions)."""
    text = str(reason or "").strip().lower()
    code_text = str(code or "").strip().lower()
    if "mobile" in code_text or "mobile rpc" in text or "phone" in code_text:
        return "Mobile RPC placement is disabled"
    if "protocol" in code_text or "rpc protocol" in text or "protocol" in text:
        return "Incompatible RPC protocol"
    if "offline" in code_text or "offline" in text:
        return "Worker is offline"
    if "reachability" in code_text or "reachability" in text:
        return "Worker reachability not observed"
    if "memory" in code_text or "memory" in text or "capacity" in text:
        return "Insufficient verified memory"
    if "qualification" in code_text or "qualified" in code_text or "qualification" in text:
        return "Worker is not qualified"
    return "Worker is not qualified"


def _transport_badges(
    context: _Context,
    exclusion_info: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    machine = context.machine
    protocol = _protocol_info(context)
    lan_online = machine.get("lan_online")
    if not isinstance(lan_online, bool):
        lan_online = None
    tailscale_online = machine.get("tailscale_online")
    if not isinstance(tailscale_online, bool):
        tailscale_online = None
    worker = _first_field(context, "worker")
    serving = bool(machine.get("serving")) or any(
        bool(row.get("serving") or row.get("active_placement")) for row in context.work_rows
    )

    if lan_online is True:
        lan_badge = {"id": "lan", "label": "LAN online", "state": "online", "active": True, "ok": True}
    else:
        reason = "Not reachable over LAN" if (tailscale_online or worker == "up" or serving) else "No LAN response"
        lan_badge = {
            "id": "lan",
            "label": "LAN offline",
            "state": "offline",
            "active": False,
            "ok": False,
            "reason": reason,
        }
    if tailscale_online is True:
        tailscale_badge = {
            "id": "tailscale",
            "label": "Tailscale online",
            "state": "online",
            "active": True,
            "ok": True,
        }
    else:
        reason = "Not reachable over Tailscale" if (lan_online or worker == "up" or serving) else "No Tailscale response"
        tailscale_badge = {
            "id": "tailscale",
            "label": "Tailscale offline",
            "state": "offline",
            "active": False,
            "ok": False,
            "reason": reason,
        }
    protocol_status = str(protocol.get("status") or "").strip().lower()
    mismatch = bool(
        protocol.get("mismatch") is True
        or protocol_status == "mismatch"
        or protocol.get("compatible") is False
        or protocol_status in {"mismatch", "incompatible", "failed"}
    )
    state = _status_state(context, serving, exclusion_info)
    excluded_info = exclusion_info or {}
    if mismatch:
        rpc_badge = {
            "id": "rpc",
            "label": "RPC incompatible",
            "state": "error",
            "ok": False,
            "reason": "Incompatible RPC protocol",
        }
    elif serving or worker == "up":
        rpc_badge = {"id": "rpc", "label": "RPC ready", "state": "ready", "ok": True}
    elif worker == "down":
        reason = "RPC worker did not answer"
        for row in context.work_rows:
            if row.get("state") == "HANDSHAKE_FAILED":
                reason = "RPC handshake failed"
                break
        rpc_badge = {
            "id": "rpc",
            "label": "RPC unavailable",
            "state": "offline",
            "ok": False,
            "reason": reason,
        }
    elif state == "excluded":
        qualification = _qualification_info(context)
        reason_text = (
            _text(excluded_info.get("reason"))
            or _badge_exclusion_reason(
                qualification.get("exclusion_reason"),
                qualification.get("exclusion_code"),
            )
        )
        rpc_badge = {
            "id": "rpc",
            "label": "RPC not ready",
            "state": "warning",
            "ok": False,
            "reason": reason_text,
        }
    elif _machine_metadata(context)["mobile"] and state == "candidate":
        rpc_badge = {
            "id": "rpc",
            "label": "RPC not ready",
            "state": "pending",
            "ok": False,
            "reason": "Phone awaiting RPC qualification",
        }
    else:
        rpc_badge = {
            "id": "rpc",
            "label": "RPC not ready",
            "state": "offline",
            "ok": False,
            "reason": "No RPC worker evidence",
        }
    return [lan_badge, tailscale_badge, rpc_badge]


def _network_from_badges(badges: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {badge.get("id"): badge for badge in badges if badge.get("id")}
    network: dict[str, Any] = {}
    for key in ("lan", "tailscale", "rpc"):
        badge = by_id.get(key)
        if not badge:
            continue
        entry = dict(badge)
        entry["online"] = badge.get("state") == "online"
        entry["ready"] = badge.get("state") == "ready"
        network[key] = entry
    network["badges"] = [dict(badge) for badge in badges]
    return network


def _worker_basics(
    context: _Context,
    exclusion_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    machine = context.machine
    metadata = _machine_metadata(context)
    accelerators = _accelerator_candidates(context)
    primary = _primary_accelerator(accelerators)
    backends = _build_backends(context, accelerators)
    info = dict(exclusion_info or {})
    serving = bool(machine.get("serving")) or any(
        bool(row.get("serving") or row.get("active_placement")) for row in context.work_rows
    )
    if isinstance(machine.get("device_state"), Mapping):
        device_state = machine["device_state"]
        if device_state.get("serving") is True:
            serving = True
    state = _status_state(context, serving, info)
    allocation = _build_allocation(context, backends, info)
    rpc_slots = _build_rpc_slots(backends)
    if allocation.get("actual_verified") and allocation.get("actual_layers") is not None:
        assigned = allocation["actual_layers"]
    else:
        assigned = allocation.get("planned_layers")
    detail_line = f"{metadata['device_type']} · {metadata['role']}"
    total_mib = _bytes_to_mib(machine.get("ram_total"))
    free_mib = _bytes_to_mib(machine.get("ram_free"))
    used_mib = None
    if total_mib is not None and free_mib is not None:
        used_mib = max(0.0, total_mib - free_mib)
    ram = {
        "used_mib": _mib_value(used_mib),
        "total_mib": _mib_value(total_mib),
    }
    badges = _transport_badges(context, info)
    network = _network_from_badges(badges)
    return {
        "id": context.id,
        "name": _machine_name(machine),
        "os": metadata["os"],
        "device_type": metadata["device_type"],
        "unit_title": metadata["unit_title"],
        "role": metadata["role"],
        "subtitle": detail_line,
        "detail": detail_line,
        "mobile": bool(metadata["mobile"]),
        "state": state,
        "state_label": _state_label(state),
        "serving": serving,
        "excluded": bool(info.get("excluded")),
        "exclusion_category": info.get("category"),
        "exclusion_label": info.get("label"),
        "exclusion_reason": info.get("reason"),
        "assigned_layers": assigned,
        "allocation": allocation,
        "accelerator": primary,
        "ram": ram,
        "badges": badges,
        "network": network,
        "has_details": True,
        "_metadata": metadata,
        "_accelerators": accelerators,
        "_backends": backends,
        "_allocation": allocation,
        "_rpc_slots": rpc_slots,
        "_exclusion": info,
        "_ram_used_mib": used_mib,
        "_ram_total_mib": total_mib,
        "_ram_free_mib": free_mib,
    }


def _compact_worker_card(basics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": basics["id"],
        "name": basics["name"],
        "os": basics.get("os"),
        "device_type": basics["device_type"],
        "unit_title": basics["unit_title"],
        "role": basics["role"],
        "subtitle": basics.get("subtitle"),
        "detail": basics.get("detail"),
        "mobile": bool(basics.get("mobile")),
        "state": basics["state"],
        "state_label": basics.get("state_label") or _state_label(basics["state"]),
        "serving": bool(basics["serving"]),
        "excluded": bool(basics.get("excluded")),
        "exclusion_category": basics.get("exclusion_category"),
        "exclusion_label": basics.get("exclusion_label"),
        "exclusion_reason": basics.get("exclusion_reason"),
        "assigned_layers": basics["assigned_layers"],
        "allocation": json_safe(basics.get("allocation") or {}),
        "accelerator": dict(basics["accelerator"]) if basics.get("accelerator") else None,
        "ram": dict(basics["ram"]),
        "badges": [dict(badge) for badge in basics.get("badges") or []],
        "network": json_safe(basics.get("network") or {}),
        "has_details": True,
    }


def _collect_backend_rows(
    context: _Context,
    metadata: dict[str, Any],
    backends: list[dict[str, Any]],
    exclusion_info: Mapping[str, Any] | None = None,
    allocation: Mapping[str, Any] | None = None,
    rpc_slots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    endpoints = set(context.endpoints)
    for value in _machine_endpoint_values(context.machine):
        if value:
            endpoints.add(value)
    for row in context.workers + context.rpc_rows + context.ladder_rows + context.mdns_rows:
        for key in ("endpoint", "rpc_endpoint", "lan_endpoint", "tailscale_endpoint"):
            value = _text(row.get(key))
            if value:
                endpoints.add(value)
    machine = context.machine
    addresses: dict[str, Any] = {"lan": [], "tailscale": []}
    host = _text(machine.get("ip")) or _text(machine.get("host"))
    if host:
        addresses["host"] = host
    for key, target in (
        ("lan_ip", "lan"),
        ("lan_endpoint", "lan"),
        ("tailscale_ip", "tailscale"),
        ("tailscale_endpoint", "tailscale"),
    ):
        value = _text(machine.get(key))
        if value and value not in addresses[target]:
            addresses[target].append(value)
    if host and host not in addresses["lan"]:
        addresses["lan"].append(host)
    rpc_endpoints: set[str] = set()
    for row in list(context.rpc_rows) + _device_inventory_rows(machine):
        if isinstance(row, Mapping):
            value = _text(row.get("endpoint"))
            if value:
                rpc_endpoints.add(value)
    for key in ("layer_parts", "layer_actual_parts"):
        for part in _list(machine.get(key)):
            if isinstance(part, Mapping):
                value = _text(part.get("endpoint"))
                if value:
                    rpc_endpoints.add(value)
    addresses["rpc"] = sorted(rpc_endpoints or endpoints)
    endpoint_aliases = set(endpoints)
    for key in ("ip", "host", "lan_ip", "tailscale_ip", "address", "ip_address", "hostname"):
        value = _text(machine.get(key))
        if value:
            endpoint_aliases.add(value)
    endpoint_aliases.update(context.hosts)
    protocol_info = _protocol_info(context)
    qualification_info = _qualification_info(context)
    telemetry_info = _telemetry_info(context)
    info = dict(exclusion_info or {})
    serving = bool(machine.get("serving")) or any(
        bool(row.get("serving") or row.get("active_placement")) for row in context.work_rows
    )
    if isinstance(machine.get("device_state"), Mapping) and machine["device_state"].get("serving") is True:
        serving = True
    state = _status_state(context, serving, info)
    accelerators = _accelerator_candidates(context)
    resolved_allocation = (
        dict(allocation) if isinstance(allocation, Mapping) else _build_allocation(context, backends, info)
    )
    resolved_slots = list(rpc_slots) if rpc_slots is not None else _build_rpc_slots(backends)
    exclusion_category = info.get("category")
    exclusion_label = info.get("label")
    exclusion_reason = (
        info.get("raw_reason")
        or info.get("reason")
        or qualification_info.get("exclusion_reason")
    )
    exclusion_code = info.get("code") or qualification_info.get("exclusion_code")
    if exclusion_category is None and (qualification_info.get("excluded") or qualification_info.get("qualified") is False):
        fallback = _classify_exclusion(
            qualification_info.get("exclusion_code"),
            qualification_info.get("exclusion_reason"),
            mobile=metadata["mobile"],
        )
        if fallback.get("category"):
            exclusion_category = fallback.get("category")
            exclusion_label = fallback.get("label")
            if not exclusion_reason:
                exclusion_reason = qualification_info.get("exclusion_reason") or fallback.get("reason")
    assigned_layers: int | None
    if resolved_allocation.get("actual_verified") and resolved_allocation.get("actual_layers") is not None:
        assigned_layers = resolved_allocation.get("actual_layers")
    else:
        assigned_layers = resolved_allocation.get("planned_layers")
    if assigned_layers is None:
        assigned_layers = _assigned_layers(machine)
    detail_line = f"{metadata['device_type']} · {metadata['role']}"
    badges = _transport_badges(context, info)
    hardware = {
        "gpus": json_safe(_list(machine.get("gpus"))),
        "accelerators": [
            {
                "name": item["canonical"],
                "raw_names": list(item["raw_names"]),
                "used_mib": _mib_value(item.get("used_mib")),
                "total_mib": _mib_value(item.get("total_mib")),
                "source": item.get("source"),
            }
            for item in accelerators
        ],
        "devices": _device_rows_detailed(context),
        "raw_devices": json_safe(_list(machine.get("devices"))),
        "rpc_rows": json_safe(context.rpc_rows),
        "ram_total_bytes": machine.get("ram_total"),
        "ram_free_bytes": machine.get("ram_free"),
        "ram_total_mib": _bytes_to_mib(machine.get("ram_total")),
        "ram_free_mib": _bytes_to_mib(machine.get("ram_free")),
        "cores": machine.get("cores"),
        "disk_total": machine.get("disk_total"),
        "disk_free": machine.get("disk_free"),
    }
    detail = {
        "id": context.id,
        "name": _machine_name(machine),
        "os": metadata["os"],
        "device_type": metadata["device_type"],
        "unit_title": metadata["unit_title"],
        "role": metadata["role"],
        "subtitle": detail_line,
        "detail": detail_line,
        "mobile": bool(metadata["mobile"]),
        "state": state,
        "state_label": _state_label(state),
        "serving": serving,
        "excluded": bool(info.get("excluded")),
        "exclusion_category": exclusion_category,
        "exclusion_label": exclusion_label,
        "exclusion_reason": exclusion_reason,
        "exclusion_code": exclusion_code,
        "exclusion_reason_summary": info.get("reason"),
        "assigned_layers": assigned_layers,
        "planned_layers": resolved_allocation.get("planned_layers"),
        "actual_layers": resolved_allocation.get("actual_layers"),
        "planned_backends": json_safe(resolved_allocation.get("planned_backends") or []),
        "actual_backends": json_safe(resolved_allocation.get("actual_backends") or []),
        "allocation": json_safe(resolved_allocation),
        "rpc_slots": json_safe(resolved_slots),
        "endpoints": sorted(endpoints),
        "endpoint_aliases": sorted(endpoint_aliases),
        "rpc_endpoints": sorted(rpc_endpoints or endpoints),
        "addresses": addresses,
        "protocol": protocol_info,
        "qualification": qualification_info,
        "qualification_gates": qualification_info.get("gates"),
        "gates": qualification_info.get("gates"),
        "telemetry": telemetry_info,
        "telemetry_age_s": telemetry_info.get("telemetry_age_s"),
        "age_s": telemetry_info.get("age_s"),
        "telemetry_observed_at": telemetry_info.get("telemetry_observed_at"),
        "memory_observed_at": telemetry_info.get("memory_observed_at"),
        "stale": telemetry_info.get("stale"),
        "hardware": hardware,
        "backend_breakdown": [
            {
                "kind": backend["kind"],
                "accelerator": backend["accelerator"],
                "layers": backend["layers"],
                "planned_layers": backend["planned_layers"],
                "actual_layers": backend["actual_layers"],
                "raw_accelerator_names": list(backend["raw_accelerator_names"]),
                "raw_kinds": list(backend["raw_kinds"]),
                "selected": backend["selected"],
                "excluded": backend["excluded"],
                "standby": backend.get("standby"),
                "not_selected": backend.get("not_selected"),
                "active_placement": backend.get("active_placement"),
                "serving": backend.get("serving"),
                "selection_state": backend["selection_state"],
                "status": backend.get("status"),
                "state": backend.get("state"),
                "participation": backend.get("participation"),
                "endpoint": backend["endpoint"],
                "id": backend["id"],
                "runtime_device_id": backend.get("runtime_device_id"),
                "device_key": backend["device_key"],
                "backend_id": backend["backend_id"],
                "placement_index": backend["placement_index"],
                "layer_range": backend.get("layer_range"),
                "split": backend.get("split"),
                "share": backend.get("share"),
                "sources": list(backend.get("sources") or []),
                "exclusion_code": backend.get("exclusion_code"),
                "exclusion_reason": backend.get("exclusion_reason"),
                "total_mib": backend["total_mib"],
                "free_mib": backend["free_mib"],
                "used_mib": backend["used_mib"],
                "provenance": backend["provenance"],
                "observation_source": backend["observation_source"],
            }
            for backend in backends
        ],
        "backends": [
            {
                "kind": backend["kind"],
                "accelerator": backend["accelerator"],
                "layers": backend["layers"],
                "planned_layers": backend["planned_layers"],
                "actual_layers": backend["actual_layers"],
            }
            for backend in backends
        ],
        "events": _worker_events(context),
        "transport": {
            "lan_online": machine.get("lan_online"),
            "tailscale_online": machine.get("tailscale_online"),
            "online": machine.get("online"),
            "worker": _first_field(context, "worker"),
            "transport": machine.get("transport"),
            "lan_online_source": machine.get("lan_online_source"),
            "badges": badges,
            "network": _network_from_badges(badges),
        },
        "device_state": json_safe(_mapping(machine.get("device_state"))),
        "freshness": telemetry_info.get("freshness"),
        "telemetry_freshness": telemetry_info.get("freshness"),
        "memory_source": telemetry_info.get("memory_source"),
        "allocatable_mib": telemetry_info.get("allocatable_mib"),
        "allocatable_mib_source": telemetry_info.get("allocatable_mib_source"),
        "lan_addresses": list(addresses.get("lan") or []),
        "tailscale_addresses": list(addresses.get("tailscale") or []),
        "rpc_protocol": protocol_info.get("detected"),
        "expected_protocol": protocol_info.get("required"),
        "protocol_status": protocol_info.get("status"),
        "protocol_source": protocol_info.get("source"),
        "protocol_fresh": protocol_info.get("fresh"),
        "raw_gpu_metrics": json_safe(_list(machine.get("gpus"))),
        "raw_devices": json_safe(_list(machine.get("devices"))),
        "raw_rpc_rows": json_safe(context.rpc_rows),
        "has_details": True,
    }
    return detail

def _diagnostic_worker(
    context: _Context,
    metadata: dict[str, Any],
    backends: list[dict[str, Any]],
    exclusion_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    machine = context.machine
    protocol = _protocol_info(context)
    qualification = _qualification_info(context)
    telemetry = _telemetry_info(context)
    info = dict(exclusion_info or {})
    timestamps: dict[str, Any] = {}
    for source_name, source in (
        ("machine", machine),
        *[("worker_status", row) for row in context.workers],
        *[("worker_ladder", row) for row in context.ladder_rows],
        *[("rpc", row) for row in context.rpc_rows],
    ):
        for key in (
            "updated_at",
            "updated",
            "observed_at",
            "resource_observed_at",
            "memory_observed_at",
            "telemetry_observed_at",
            "protocol_observed_at",
            "last_ok",
            "last_ok_at",
            "last_seen",
            "started_at",
            "finished_at",
        ):
            value = source.get(key)
            if value is not None and (source_name, key) not in timestamps:
                timestamps[f"{source_name}.{key}"] = json_safe(value)
        freshness = source.get("freshness")
        if isinstance(freshness, Mapping):
            timestamps[f"{source_name}.freshness"] = json_safe(dict(freshness))
        device_state = source.get("device_state")
        if isinstance(device_state, Mapping):
            for key in ("placement_observed_at", "rpc_observed_at", "telemetry_observed_at", "observed_at"):
                if device_state.get(key) is not None:
                    timestamps[f"{source_name}.device_state.{key}"] = json_safe(device_state.get(key))
    exclusion_codes: list[str] = []
    for source in (machine, *context.work_rows):
        for key in ("exclusion_code", "excluded_code"):
            value = _text(source.get(key))
            if value and value not in exclusion_codes:
                exclusion_codes.append(value)
        lifecycle = source.get("lifecycle")
        if isinstance(lifecycle, Mapping):
            value = _text(lifecycle.get("exclusion_code"))
            if value and value not in exclusion_codes:
                exclusion_codes.append(value)
        if isinstance(source.get("device_state"), Mapping):
            value = _text(source["device_state"].get("exclusion_code"))
            if value and value not in exclusion_codes:
                exclusion_codes.append(value)
        qualification_obj = source.get("qualification")
        if isinstance(qualification_obj, Mapping):
            value = _text(qualification_obj.get("exclusion_code"))
            if value and value not in exclusion_codes:
                exclusion_codes.append(value)
    if info.get("code"):
        code_value = _text(info.get("code"))
        if code_value and code_value not in exclusion_codes:
            exclusion_codes.append(code_value)
    if info.get("category"):
        category_value = _text(info.get("category"))
        if category_value and category_value not in exclusion_codes:
            exclusion_codes.append(category_value)
    errors: list[dict[str, Any]] = []
    for source_name, source in (("machine", machine), *[("worker_status", row) for row in context.workers], *[("worker_ladder", row) for row in context.ladder_rows], *[("rpc", row) for row in context.rpc_rows]):
        for key in ("error", "worker_diagnostic", "probe_failure", "protocol_error", "protocol_reason", "exclusion_reason", "reason"):
            value = source.get(key)
            if value not in (None, "", False, {}, []):
                errors.append({"source": source_name, "field": key, "value": json_safe(value)})
    return {
        "raw": {
            "machine": json_safe(machine),
            "workers_status": json_safe(context.workers),
            "worker_ladder": json_safe(context.ladder_rows),
            "rpc": json_safe(context.rpc_rows),
            "mdns_services": json_safe(context.mdns_rows),
            "device_state": json_safe(_mapping(machine.get("device_state"))),
        },
        "timestamps": timestamps,
        "protocol_evidence": {
            "detected": protocol.get("detected"),
            "required": protocol.get("required"),
            "status": protocol.get("status"),
            "reason": protocol.get("reason"),
            "source": protocol.get("source"),
            "fresh": protocol.get("fresh"),
            "stale": protocol.get("stale"),
            "observed_at": protocol.get("observed_at"),
            "raw_protocol": json_safe(_mapping(machine.get("protocol"))),
            "worker_protocols": json_safe(
                [row.get("protocol") for row in context.work_rows if isinstance(row.get("protocol"), Mapping)]
            ),
            "probe_failures": json_safe(
                [row.get("probe_failure") for row in context.work_rows if row.get("probe_failure")]
            ),
            "rpc_compatible": protocol.get("compatible"),
            "protocol_mismatch": protocol.get("mismatch"),
            "protocol_status": _first_field(context, "protocol_status"),
            "protocol_source": _first_field(context, "protocol_source"),
            "protocol_fresh": _first_field(context, "protocol_fresh"),
            "protocol_observed_at": _first_field(context, "protocol_observed_at"),
            "rpc_protocol": _first_field(context, "rpc_protocol"),
            "expected_protocol": _first_field(context, "expected_protocol"),
            "protocol_error": _first_field(context, "protocol_error"),
            "protocol_reason": _first_field(context, "protocol_reason"),
        },
        "qualification_evidence": {
            "qualified": qualification.get("qualified"),
            "excluded": qualification.get("excluded"),
            "participation": qualification.get("participation"),
            "lifecycle_stage": qualification.get("lifecycle_stage"),
            "exclusion_code": qualification.get("exclusion_code"),
            "exclusion_reason": qualification.get("exclusion_reason"),
            "gates": qualification.get("gates"),
            "qualification": qualification.get("qualification"),
            "lifecycle": qualification.get("lifecycle"),
            "lifecycle_stages": qualification.get("lifecycle_stages"),
            "probe_failure": qualification.get("probe_failure"),
            "raw_qualification": json_safe(
                {
                    "machine_qualification": _mapping(machine.get("qualification")),
                    "worker_qualifications": [
                        row.get("qualification")
                        for row in context.work_rows
                        if isinstance(row.get("qualification"), Mapping)
                    ],
                    "machine_gates": machine.get("qualification_gates"),
                    "machine_lifecycle": _mapping(machine.get("lifecycle")),
                }
            ),
        },
        "telemetry": {
            **telemetry,
            "memory_source": _first_field(context, "memory_source", "memory_provenance"),
            "resource_provenance": _first_field(context, "resource_provenance", "provenance"),
            "raw_freshness": json_safe(
                _mapping(machine.get("freshness"))
                or next(
                    (dict(row["freshness"]) for row in context.work_rows if isinstance(row.get("freshness"), Mapping)),
                    {},
                )
            ),
            "raw_memory_fields": json_safe(
                {
                    key: machine.get(key)
                    for key in (
                        "memory_source",
                        "resource_provenance",
                        "resource_observed_at",
                        "observed_at",
                        "memory_observed_at",
                        "telemetry_observed_at",
                        "ram_total",
                        "ram_free",
                        "allocatable_mib",
                        "allocatable_mib_source",
                    )
                    if key in machine
                }
            ),
        },
        "exclusion_codes": exclusion_codes,
        "exclusion": {
            "excluded": bool(info.get("excluded")),
            "category": info.get("category"),
            "label": info.get("label"),
            "code": info.get("code"),
            "reason": info.get("raw_reason") or info.get("reason"),
            "reason_summary": info.get("reason"),
            "source": info.get("source"),
            "mobile_policy": json_safe(info.get("mobile_policy") or {}),
        },
        "exclusion_evidence": json_safe(info.get("evidence") or []),
        "errors": errors,
        "backend_breakdown": json_safe(backends),
        "raw_devices": json_safe(_device_rows_detailed(context)),
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
def _deployment_status_kind(record: Mapping[str, Any]) -> str:
    status = str(record.get("status") or "").strip().lower()
    stage = str(record.get("stage") or "").strip().lower()
    if status in {"failed", "failure", "error"} or stage in {"failed", "failure", "error"}:
        return "failed"
    if status in {"cancelled", "canceled"} or stage in {"cancelled", "canceled"}:
        return "cancelled"
    if status in {"running", "loading", "queued", "pending", "allocating", "transferring", "verifying", "connecting", "validating"} or stage in {
        "running",
        "queued",
        "pending",
        "validating_model",
        "checking_resources",
        "planning_allocation",
        "connecting_workers",
        "allocating_buffers",
        "transferring_weights",
        "initializing_context",
        "verifying_placement",
        "running_canary",
    }:
        return "running"
    if status in {"completed", "complete", "ready", "success", "succeeded"} or stage in {"ready", "completed"}:
        return "ready"
    return status or "unknown"


def _human_exclusion_reason(reason: Any, code: Any = None) -> str | None:
    text = _clean_text(reason, limit=140)
    if text:
        return text
    code_text = str(code or "").strip().lower()
    if not code_text:
        return None
    mapping = {
        "mobile_rpc_disabled_worker_overhead": "Mobile RPC placement is disabled until the worker memory-overhead fix is verified",
        "rpc_protocol_mismatch": "RPC protocol is incompatible",
        "worker_offline": "Worker is offline",
        "offline": "Device is offline",
        "reachability_unknown": "Worker reachability is unknown",
        "not_qualified": "Worker is not qualified",
        "unqualified": "Worker is not qualified",
        "memory_limited": "Insufficient verified memory",
        "not_selected": "Not selected in the active placement",
        "phone_awaiting_qualification": "Phone is awaiting RPC qualification",
    }
    return mapping.get(code_text)


def _build_alerts(state: Mapping[str, Any], contexts: list[_Context]) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add(severity: str, message: Any, *, source: str, worker_id: str | None = None, timestamp: Any = None) -> None:
        sev = severity if severity in {"error", "warning", "info"} else "info"
        text = _clean_text(message, limit=220)
        if not text:
            return
        # Compact summary alerts never carry raw endpoints/version strings or
        # internal policy codes; details/diagnostics retain the full evidence.
        text = re.sub(r"https?://\S+", "[endpoint]", text)
        text = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b", "[endpoint]", text)
        text = re.sub(r"\b\d+\.\d+\.\d+\b", "[version]", text)
        text = text.replace("mobile_rpc_disabled_worker_overhead", "mobile RPC policy")
        key = (sev, text.lower())
        if key in seen:
            return
        seen.add(key)
        # Alerts live in the compact summary: keep them timestamp-free; the
        # full record/timestamp remains available in deployment details and
        # diagnostics.
        item: dict[str, Any] = {"severity": sev, "message": text, "source": source}
        if worker_id:
            item["worker_id"] = worker_id
        alerts.append(item)

    # Deployment history: latest record is the relevant outcome.  Older
    # records remain available in the history API but do not keep alerting.
    history = state.get("deployment_history")
    latest_record: Mapping[str, Any] | None = None
    if isinstance(history, list) and history:
        first = history[0]
        if isinstance(first, Mapping):
            latest_record = first
    if latest_record is not None:
        kind = _deployment_status_kind(latest_record)
        model = _clean_text(latest_record.get("model"), limit=80) or "deployment"
        error_text = _clean_text(
            latest_record.get("error") or latest_record.get("message") or latest_record.get("stage"),
            limit=160,
        )
        if kind == "failed":
            add(
                "error",
                f"Deployment failed for {model}: {error_text or 'unknown error'}",
                source="deployment_history",
                timestamp=latest_record.get("finished_at") or latest_record.get("updated_at"),
            )
        elif kind == "cancelled":
            add(
                "warning",
                f"Deployment cancelled for {model}",
                source="deployment_history",
                timestamp=latest_record.get("finished_at") or latest_record.get("updated_at"),
            )
        elif kind == "running":
            stage = _clean_text(latest_record.get("stage"), limit=80)
            add(
                "info",
                f"Deployment in progress for {model}" + (f" ({stage})" if stage else ""),
                source="deployment_history",
                timestamp=latest_record.get("updated_at") or latest_record.get("started_at"),
            )

    # Live job failure/completion when it is not already represented by the
    # newest history record.
    job = _mapping(state.get("job"))
    job_running = bool(job.get("running"))
    job_request = _text(job.get("request_id"))
    if job and not job_running:
        job_ok = job.get("ok")
        job_stage = str(job.get("stage") or "").strip().upper()
        if job_ok is False or job_stage in {"FAILED", "CANCELLED"}:
            same_as_latest = bool(
                latest_record
                and (
                    (job_request and _text(latest_record.get("request_id")) == job_request)
                    or _deployment_status_kind(latest_record) == (
                        "cancelled" if job_stage == "CANCELLED" else "failed"
                    )
                )
            )
            if not same_as_latest:
                message = _clean_text(
                    job.get("message")
                    or _mapping(job.get("failure")).get("message")
                    or _mapping(job.get("failure")).get("reason")
                    or "Deployment failed",
                    limit=160,
                )
                if job_stage == "CANCELLED":
                    add("warning", f"Deployment cancelled: {message}" if message else "Deployment cancelled", source="job")
                else:
                    add("error", f"Deployment failed: {message}", source="job")

    llama = _mapping(state.get("llama"))
    llama_error = _clean_text(llama.get("error"), limit=160)
    if llama_error and not any(alert["severity"] == "error" and "Deployment failed" in alert["message"] for alert in alerts):
        add("error", f"Model runtime error: {llama_error}", source="llama")

    # Explicit worker exclusion / stale telemetry / mobile policy evidence.
    for context in contexts:
        machine = context.machine
        metadata = _machine_metadata(context)
        name = _machine_name(machine)
        qualification = _qualification_info(context)
        telemetry = _telemetry_info(context)
        if telemetry.get("stale") is True or any(
            bool(row.get("stale") is True or row.get("metrics_stale") is True)
            for row in context.workers + context.ladder_rows
        ):
            add("warning", f"{name}: telemetry is stale", source="worker", worker_id=context.id)
        code = qualification.get("exclusion_code")
        reason = qualification.get("exclusion_reason")
        excluded = qualification.get("excluded") is True
        unqualified = qualification.get("qualified") is False
        if excluded or unqualified:
            human = _human_exclusion_reason(reason, code)
            code_text = str(code or "").strip().lower()
            if human and code_text != "not_selected" and "not selected" not in str(reason or "").lower():
                severity = "warning"
                add(
                    severity,
                    f"{name}: {human}",
                    source="mobile_policy" if "mobile" in code_text or metadata["mobile"] and "qualification" in code_text else "worker",
                    worker_id=context.id,
                )
        # Explicit worker runtime failure evidence.
        for row in context.workers + context.ladder_rows:
            row_state = str(row.get("state") or "").strip().upper()
            if row_state in {"HANDSHAKE_FAILED", "FAILED", "DEGRADED"}:
                detail = _human_exclusion_reason(
                    row.get("reason") or row.get("detail") or row.get("error"),
                    row.get("exclusion_code"),
                )
                if detail or row_state == "HANDSHAKE_FAILED":
                    add(
                        "error" if row_state in {"FAILED", "HANDSHAKE_FAILED"} else "warning",
                        f"{name}: worker {row_state.replace('_', ' ').lower()}" + (f" ({detail})" if detail else ""),
                        source="worker",
                        worker_id=context.id,
                        timestamp=row.get("updated_at") or row.get("observed_at"),
                    )

    # Placement/excluded device rows, including explicit mobile RPC policy.
    preview = _mapping(state.get("placement_preview"))
    plan = _mapping(state.get("schedule_plan"))
    excluded_sources: list[Mapping[str, Any]] = []
    for source_name, rows in (
        ("excluded_devices", _list(state.get("excluded_devices"))),
        ("placement_preview_excluded", _list(preview.get("excluded"))),
        ("placement_preview_plan_excluded", _list(_mapping(preview.get("plan")).get("excluded"))),
        ("schedule_plan_excluded", _list(plan.get("excluded"))),
        ("memory_accounting_excluded", _list(_mapping(state.get("memory_accounting")).get("excluded"))),
    ):
        for row in rows:
            if isinstance(row, Mapping):
                excluded_sources.append({**dict(row), "_source": source_name})
    mobile_policy_meta = _mapping(preview.get("mobile_rpc_policy")) or {
        **(_mapping(preview.get("mobile_policy"))),
        **(_mapping(plan.get("mobile_rpc_policy"))),
    }
    mobile_policy_state = _mobile_policy_disabled(state)
    mobile_disabled = bool(
        mobile_policy_meta.get("enabled") is False
        or mobile_policy_state.get("disabled")
    )
    reported_mobile_policy = False
    for row in excluded_sources:
        code = str(row.get("code") or row.get("exclusion_code") or "").strip().lower()
        reason = _text(row.get("reason") or row.get("exclusion_reason") or row.get("excluded_reason"))
        if code == "not_selected" or "not selected" in str(reason or "").lower():
            continue
        row_endpoint = _text(row.get("endpoint"))
        row_name = _text(row.get("name"))
        matched_worker = None
        for context in contexts:
            if (
                (row_endpoint and row_endpoint.lower() in {endpoint.lower() for endpoint in context.endpoints})
                or (row_name and row_name.lower() in {_machine_name(context.machine).lower(), context.id.lower()})
                or _row_hosts(row) & context.hosts
            ):
                matched_worker = context
                break
        display_name = row_name or (_machine_name(matched_worker.machine) if matched_worker else None) or "Worker"
        is_mobile = bool(
            row.get("mobile")
            or row.get("phone")
            or str(row.get("kind") or "").lower() in {"phone", "unified"}
            or (matched_worker and _machine_metadata(matched_worker)["mobile"])
        )
        if code.startswith("mobile_rpc_disabled") or (is_mobile and ("mobile" in str(reason or "").lower() or mobile_disabled)):
            human = _human_exclusion_reason(reason, code) or "Mobile RPC placement is disabled"
            add(
                "warning",
                f"{display_name}: {human}",
                source="mobile_policy",
                worker_id=matched_worker.id if matched_worker else None,
                timestamp=row.get("observed_at"),
            )
            reported_mobile_policy = True
        elif is_mobile and mobile_disabled and not reported_mobile_policy:
            continue
        else:
            human = _human_exclusion_reason(reason, code)
            if human:
                severity = "error" if code in {"rpc_protocol_mismatch", "worker_offline"} else "warning"
                add(
                    severity,
                    f"{display_name}: {human}",
                    source="placement",
                    worker_id=matched_worker.id if matched_worker else None,
                    timestamp=row.get("observed_at"),
                )
    if mobile_disabled and not reported_mobile_policy:
        any_mobile = any(_machine_metadata(context)["mobile"] for context in contexts)
        if any_mobile:
            reason = _text(
                mobile_policy_meta.get("disabled_reason")
                or mobile_policy_meta.get("reason")
                or mobile_policy_meta.get("message")
                or mobile_policy_state.get("reason")
            )
            add(
                "warning",
                f"Mobile RPC placement is disabled: {_clean_text(reason, limit=160) or 'policy gate is off'}",
                source="mobile_policy",
            )

    # Explicit placement warnings from real preview/plan payloads.
    for warning in _list(preview.get("warnings")) + _list(plan.get("warnings")):
        add("warning", warning, source="placement_warning")

    if state.get("error"):
        add("warning", f"Cluster scan warning: {state.get('error')}", source="cluster")

    severity_order = {"error": 0, "warning": 1, "info": 2}
    alerts.sort(key=lambda item: severity_order.get(item.get("severity"), 3))
    return alerts[:MAX_ALERTS]


# ---------------------------------------------------------------------------
# Public operations builder
# ---------------------------------------------------------------------------
def build_operations(state: Mapping[str, Any] | None) -> dict[str, Any]:
    """Build the backward-compatible ``operations`` presentation object."""
    source_state = dict(state) if isinstance(state, Mapping) else {}
    contexts = _build_contexts(source_state)
    exclusion_infos = _collect_context_exclusions(source_state, contexts)
    basics_list = [
        _worker_basics(context, exclusion_infos.get(context.id)) for context in contexts
    ]

    cards = [_compact_worker_card(basics) for basics in basics_list]
    details_workers: dict[str, dict[str, Any]] = {}
    diagnostics_workers: dict[str, dict[str, Any]] = {}
    allocation_rows: list[dict[str, Any]] = []
    rpc_slot_count = 0
    for context, basics in zip(contexts, basics_list):
        metadata = basics["_metadata"]
        backends = basics["_backends"]
        info = exclusion_infos.get(context.id) or {}
        allocation = basics["_allocation"]
        rpc_slots = basics["_rpc_slots"]
        detail = _collect_backend_rows(
            context,
            metadata,
            backends,
            exclusion_info=info,
            allocation=allocation,
            rpc_slots=rpc_slots,
        )
        details_workers[context.id] = detail
        diagnostics_workers[context.id] = _diagnostic_worker(
            context, metadata, backends, exclusion_info=info
        )
        if not metadata["mobile"]:
            rpc_slot_count += len(rpc_slots)
        else:
            rpc_slot_count += sum(
                1 for slot in rpc_slots if "rpc" in (slot.get("sources") or [])
            )
        backend_payload = [
            {
                "kind": backend["kind"],
                "accelerator": backend["accelerator"],
                "layers": backend["layers"],
            }
            for backend in backends
        ]
        layers_values = [backend["layers"] for backend in backends]
        if backend_payload and all(value is not None for value in layers_values):
            row_layers: int | None = sum(int(value) for value in layers_values)
        elif basics["assigned_layers"] is not None:
            row_layers = basics["assigned_layers"]
        elif backend_payload and len(backend_payload) == 1:
            row_layers = layers_values[0]
        else:
            row_layers = None
        allocation_rows.append(
            {
                "id": context.id,
                "name": basics["name"],
                "device_type": basics["device_type"],
                "unit_title": basics["unit_title"],
                "layers": row_layers,
                "backends": backend_payload,
                "planned_layers": allocation.get("planned_layers"),
                "actual_layers": allocation.get("actual_layers"),
                "planned_backends": json_safe(allocation.get("planned_backends") or []),
                "actual_backends": json_safe(allocation.get("actual_backends") or []),
                "exclusion_category": info.get("category"),
                "excluded": bool(info.get("excluded")),
            }
        )

    physical_machine_count = len(contexts)

    def _machine_online_flag(context: _Context) -> bool | None:
        machine = context.machine
        if isinstance(machine.get("online"), bool):
            return machine["online"]
        device_state = _mapping(machine.get("device_state"))
        if isinstance(device_state.get("online"), bool):
            return device_state["online"]
        return None

    online_flags = [_machine_online_flag(context) for context in contexts]
    if any(flag is not None for flag in online_flags):
        online_count: int | None = sum(1 for flag in online_flags if flag is True)
    else:
        online_count = _integer(source_state.get("online"))

    def _machine_worker_up(context: _Context) -> bool | None:
        machine = context.machine
        worker = machine.get("worker")
        if isinstance(worker, str) and worker.strip():
            return worker.strip().lower() == "up"
        for row in context.workers:
            row_worker = row.get("worker")
            if isinstance(row_worker, str) and row_worker.strip():
                return row_worker.strip().lower() == "up"
            state = str(row.get("state") or "").strip().upper()
            if state in {"READY", "COMPUTING", "LOADING", "PROBE_BLOCKED"}:
                return True
            if state in {"OFFLINE", "FAILED", "DOWN", "HANDSHAKE_FAILED"}:
                return False
        return None

    up_flags = [_machine_worker_up(context) for context in contexts]
    if any(flag is not None for flag in up_flags):
        workers_up_count: int | None = sum(1 for flag in up_flags if flag is True)
    else:
        workers_up_count = _integer(source_state.get("workers_up"))
    total_machines = physical_machine_count
    if not contexts:
        fallback_total = _integer(source_state.get("total_machines"))
        if fallback_total is not None:
            total_machines = fallback_total
        if online_count is None:
            online_count = _integer(source_state.get("online"))
        if workers_up_count is None:
            workers_up_count = _integer(source_state.get("workers_up"))
        if rpc_slot_count == 0:
            deduped_rpc: list[dict[str, Any]] = []
            for row in _list(source_state.get("rpc")):
                if not isinstance(row, Mapping):
                    continue
                candidate = dict(row)
                if any(_rows_identity_match(candidate, existing) for existing in deduped_rpc):
                    continue
                deduped_rpc.append(candidate)
            rpc_slot_count = len(deduped_rpc)

    llama = _mapping(source_state.get("llama"))
    model_info = _mapping(llama.get("model_info"))
    active_model_name = (
        _text(llama.get("model"))
        or _text(model_info.get("name"))
        or _text(model_info.get("id"))
    )
    running = bool(llama.get("running"))
    ready = bool(llama.get("ready")) if "ready" in llama else False
    healthy = bool(llama.get("healthy")) if "healthy" in llama else False
    serving_model = bool(running and (ready or healthy or not ("ready" in llama or "healthy" in llama)))
    if serving_model:
        model_status = "serving"
    elif running:
        model_status = "loading"
    else:
        model_status = "idle"
    active_model = {
        "name": active_model_name,
        "model": active_model_name,
        "status": model_status,
        "serving": serving_model,
        "running": running,
        "ready": ready,
        "healthy": healthy,
    }

    summary = {
        "cluster": {
            "online": int(online_count or 0),
            "workers_up": int(workers_up_count or 0),
            "total_machines": int(total_machines or 0),
            "physical_machine_count": int(physical_machine_count),
            "physical_machines": int(physical_machine_count),
            "rpc_slot_count": int(rpc_slot_count),
            "rpc_slots": int(rpc_slot_count),
        },
        "active_model": active_model,
        "workers": cards,
        "machines": cards,
        "allocations": allocation_rows,
        "alerts": _build_alerts(source_state, contexts),
    }

    raw_keys = (
        "updated",
        "error",
        "scan_message",
        "telemetry_observed_at",
        "memory_observed_at",
        "device_state",
        "rpc",
        "workers_status",
        "worker_ladder",
        "worker_ladder_states",
        "inference_members",
        "excluded_devices",
        "schedule_plan",
        "placement_preview",
        "memory_accounting",
        "host_memory",
        "coordinator_memory",
        "mdns_services",
        "machines",
        "llama",
        "job",
        "ollama",
        "online_worker_endpoints",
        "phone_hosts",
        "mobile_policy",
        "mobile_runtime_monitor",
        "mobile_worker_profiles",
    )
    raw_cluster: dict[str, Any] = {}
    for key in raw_keys:
        if key in source_state:
            raw_cluster[key] = json_safe(source_state.get(key))
    diagnostics_exclusions = {
        context_id: {
            "excluded": info.get("excluded"),
            "category": info.get("category"),
            "label": info.get("label"),
            "code": info.get("code"),
            "reason": info.get("raw_reason") or info.get("reason"),
            "reason_summary": info.get("reason"),
            "source": info.get("source"),
        }
        for context_id, info in exclusion_infos.items()
    }
    diagnostics = {
        "raw": raw_cluster,
        "timestamps": {
            "updated": source_state.get("updated"),
            "telemetry_observed_at": source_state.get("telemetry_observed_at"),
            "memory_observed_at": source_state.get("memory_observed_at"),
            "placement_observed_at": _mapping(_mapping(source_state.get("device_state")).get("freshness")).get(
                "placement_observed_at"
            ),
            "rpc_observed_at": _mapping(_mapping(source_state.get("device_state")).get("freshness")).get(
                "rpc_observed_at"
            ),
        },
        "device_state": json_safe(_mapping(source_state.get("device_state"))),
        "errors": {
            "state_error": source_state.get("error"),
            "llama_error": llama.get("error"),
            "job_failure": json_safe(_mapping(_mapping(source_state.get("job")).get("failure"))),
        },
        "placement_preview": json_safe(_mapping(source_state.get("placement_preview"))),
        "schedule_plan": json_safe(_mapping(source_state.get("schedule_plan"))),
        "excluded_devices": json_safe(_list(source_state.get("excluded_devices"))),
        "memory_accounting": json_safe(_mapping(source_state.get("memory_accounting"))),
        "mobile_policy": json_safe(_mapping(source_state.get("mobile_policy"))),
        "mobile_runtime_monitor": json_safe(_mapping(source_state.get("mobile_runtime_monitor"))),
        "exclusions": diagnostics_exclusions,
        "workers": diagnostics_workers,
    }

    return json_safe(
        {
            "schema_version": 1,
            "summary": summary,
            "details": {"workers": details_workers},
            "diagnostics": diagnostics,
        }
    )


# ---------------------------------------------------------------------------
# Deployment-history presentation serializers
# ---------------------------------------------------------------------------
def _parse_iso_epoch(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _timestamp_epoch(value)
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return _timestamp_epoch(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _history_duration(record: Mapping[str, Any]) -> float | None:
    started = _parse_iso_epoch(record.get("started_at"))
    finished = _parse_iso_epoch(record.get("finished_at"))
    if started is None or finished is None:
        return None
    duration = finished - started
    if not math.isfinite(duration):
        return None
    return round(duration, 3)


def _mapping_or_json(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return {}
        if isinstance(parsed, Mapping):
            return dict(parsed)
    return {}


def _list_or_json(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return []
        if isinstance(parsed, (list, tuple)):
            return list(parsed)
    return []


def _history_attempts(data: Mapping[str, Any], extra: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = extra.get("attempts")
    if raw is None:
        raw = data.get("attempts")
    return [dict(item) for item in _list_or_json(raw) if isinstance(item, Mapping)]


def _history_stall_sources(
    data: Mapping[str, Any],
    extra: Mapping[str, Any],
    attempts_reversed: list[dict[str, Any]],
) -> list[Mapping[str, Any]]:
    sources: list[Mapping[str, Any]] = []

    def add(value: Any) -> None:
        if isinstance(value, Mapping) and value:
            sources.append(value)

    add(extra.get("stall_diagnostics"))
    add(data.get("stall_diagnostics"))
    for container in (extra, data):
        add(_mapping_or_json(container.get("load_diagnostics")).get("stall_diagnostics"))
    for attempt in attempts_reversed:
        add(attempt.get("stall_diagnostics"))
        add(_mapping_or_json(attempt.get("load_diagnostics")).get("stall_diagnostics"))
    return sources


def _history_load_sources(
    data: Mapping[str, Any],
    extra: Mapping[str, Any],
    attempts_reversed: list[dict[str, Any]],
) -> list[Mapping[str, Any]]:
    sources: list[Mapping[str, Any]] = []

    def add(value: Any) -> None:
        if isinstance(value, Mapping) and value:
            sources.append(value)

    add(extra.get("load_diagnostics"))
    add(data.get("load_diagnostics"))
    for attempt in attempts_reversed:
        add(attempt.get("load_diagnostics"))
    return sources


def _history_attempt_phase(attempt: Mapping[str, Any]) -> str | None:
    value = _first_text_from_sources(
        [attempt],
        "failed_phase",
        "last_phase",
        "phase",
        "stage",
        "current_phase",
        "last_stage",
    )
    if value:
        return value
    for key in ("stall_diagnostics", "load_diagnostics"):
        nested = _mapping_or_json(attempt.get(key))
        nested_value = _first_text_from_sources(
            [nested],
            "failed_phase",
            "last_phase",
            "phase",
            "stage",
        )
        if nested_value:
            return nested_value
        last_progress = _mapping_or_json(nested.get("last_progress"))
        progress_value = _first_text_from_sources(
            [last_progress], "phase", "stage", "current_phase", "last_phase"
        )
        if progress_value:
            return progress_value
    return None


def _compact_history_value(
    value: Any,
    *,
    max_depth: int = 4,
    max_items: int = 12,
    max_string: int = HISTORY_SUMMARY_TEXT_LIMIT,
    _depth: int = 0,
) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, str):
        return _clean_text(value, limit=max_string)
    if _depth >= max_depth:
        if isinstance(value, Mapping):
            return _clean_text(
                json.dumps(json_safe(dict(value)), sort_keys=True),
                limit=max_string,
            )
        if isinstance(value, (list, tuple, set)):
            return _clean_text(
                json.dumps(json_safe(list(value)), sort_keys=True),
                limit=max_string,
            )
        return _clean_text(str(value), limit=max_string)
    if isinstance(value, Mapping):
        compact: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= max_items:
                break
            compact[_clean_text(key, limit=80) or str(index)] = _compact_history_value(
                item,
                max_depth=max_depth,
                max_items=max_items,
                max_string=max_string,
                _depth=_depth + 1,
            )
        return compact
    if isinstance(value, (list, tuple, set)):
        items: list[Any] = []
        for index, item in enumerate(value):
            if index >= max_items:
                break
            items.append(
                _compact_history_value(
                    item,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_string=max_string,
                    _depth=_depth + 1,
                )
            )
        return items
    return _clean_text(str(value), limit=max_string)


def _history_numeric_elapsed(
    source: Mapping[str, Any],
    keys: tuple[str, ...] = ("elapsed_s", "duration_s"),
) -> float | None:
    for key in keys:
        value = _number(source.get(key))
        if value is not None and math.isfinite(value):
            return round(max(0.0, value), 3)
    return None


def _history_failure_fields(
    data: Mapping[str, Any],
    *,
    compact: bool,
) -> dict[str, Any]:
    extra = _mapping_or_json(data.get("extra"))
    attempts = _history_attempts(data, extra)
    attempts_reversed = list(reversed(attempts))
    stall_sources = _history_stall_sources(data, extra, attempts_reversed)
    load_sources = _history_load_sources(data, extra, attempts_reversed)
    status_lower = str(data.get("status") or "").strip().lower()
    stage_lower = str(data.get("stage") or "").strip().lower()
    is_success = status_lower in {
        "completed",
        "complete",
        "ready",
        "success",
        "succeeded",
        "ok",
    } or stage_lower in {"ready", "completed", "complete"}
    any_attempt_cancelled = any(
        _flag_true(attempt.get("cancelled")) for attempt in attempts
    )
    is_cancelled = bool(
        status_lower in {"cancelled", "canceled"}
        or stage_lower in {"cancelled", "canceled"}
        or "cancel" in status_lower
        or "cancel" in stage_lower
        or (any_attempt_cancelled and not is_success)
    )
    is_failed = bool(
        status_lower in {"failed", "failure", "error"}
        or stage_lower in {"failed", "failure", "error"}
        or any(token in status_lower for token in ("fail", "error"))
    )

    # failed_phase / current phase
    failed_phase_full = _first_text_from_sources(
        [extra, data, *stall_sources],
        "failed_phase",
        "current_phase",
        "last_phase",
    )
    if not failed_phase_full:
        cancelled_attempts = [
            attempt for attempt in attempts_reversed if _flag_true(attempt.get("cancelled"))
        ]
        phase_attempts = (
            cancelled_attempts + [a for a in attempts_reversed if a not in cancelled_attempts]
            if is_cancelled
            else attempts_reversed
        )
        for attempt in phase_attempts:
            candidate = _history_attempt_phase(attempt)
            if candidate:
                failed_phase_full = candidate
                break
    if not failed_phase_full:
        for source in [*stall_sources, *load_sources]:
            last_progress = _mapping_or_json(source.get("last_progress"))
            candidate = _first_text_from_sources(
                [source], "phase", "stage", "current_phase", "last_phase"
            ) or _first_text_from_sources(
                [last_progress], "phase", "stage", "current_phase", "last_phase"
            )
            if candidate:
                failed_phase_full = candidate
                break
    if not failed_phase_full:
        for source in [extra, data, *attempts_reversed]:
            last_progress = _mapping_or_json(source.get("last_progress"))
            candidate = _first_text_from_sources(
                [last_progress], "phase", "stage", "current_phase", "last_phase"
            )
            if candidate:
                failed_phase_full = candidate
                break
    if not failed_phase_full:
        stage_value = _text(data.get("stage"))
        if stage_value and (
            is_cancelled or stage_value.upper() not in _TERMINAL_GENERIC_STAGES
        ):
            failed_phase_full = stage_value

    # elapsed_s / duration
    elapsed_full: float | None = None
    for source in (data, extra, *stall_sources):
        elapsed_full = _history_numeric_elapsed(source, ("elapsed_s",))
        if elapsed_full is not None:
            break
    if elapsed_full is None:
        elapsed_full = _history_duration(data)
    if elapsed_full is None and attempts:
        attempt_durations = [
            _history_numeric_elapsed(attempt, ("duration_s", "elapsed_s"))
            for attempt in attempts
        ]
        known = [value for value in attempt_durations if value is not None]
        if known and len(known) == len(attempts):
            elapsed_full = round(sum(known), 3)
        elif attempts_reversed:
            for value in (
                _history_numeric_elapsed(attempt, ("duration_s", "elapsed_s"))
                for attempt in attempts_reversed
            ):
                if value is not None:
                    elapsed_full = value
                    break

    # last_progress
    last_progress_full: Any = None
    found_progress = False
    for source in stall_sources:
        if source.get("last_progress") is not None:
            last_progress_full = source.get("last_progress")
            found_progress = True
            break
    if not found_progress:
        for source in [extra, data, *attempts_reversed, *load_sources]:
            if source.get("last_progress") is not None:
                last_progress_full = source.get("last_progress")
                found_progress = True
                break

    # failed_endpoint: structured evidence only, never parsed from prose.
    failed_endpoint_full = _first_text_from_sources(
        [extra, data, *stall_sources],
        "failed_endpoint",
    )
    if not failed_endpoint_full:
        for attempt in attempts_reversed:
            candidate = _first_text_from_sources([attempt], "failed_endpoint")
            if candidate:
                failed_endpoint_full = candidate
                break
    if not failed_endpoint_full:
        for source in load_sources:
            candidate = _first_text_from_sources([source], "failed_endpoint")
            if candidate:
                failed_endpoint_full = candidate
                break
    attempt_failure_evidence = any(
        _flag_true(attempt.get("cancelled"))
        or attempt.get("failure_category") is not None
        or attempt.get("error") not in (None, "")
        for attempt in attempts_reversed
    )
    if not failed_endpoint_full and (is_cancelled or is_failed or attempt_failure_evidence):
        for attempt in attempts_reversed:
            candidate = _first_text_from_sources([attempt], "excluded_endpoint")
            if candidate:
                failed_endpoint_full = candidate
                break

    # failure_category: explicit metadata or operator cancellation only.
    failure_category_full = _first_text_from_sources(
        [extra, data, *stall_sources, *attempts_reversed, *load_sources],
        "failure_category",
    )
    if not failure_category_full:
        for container in (extra, data, *stall_sources, *attempts_reversed, *load_sources):
            failure_info = container.get("failure")
            if isinstance(failure_info, Mapping):
                candidate = _text(
                    failure_info.get("category") or failure_info.get("failure_category")
                )
                if candidate:
                    failure_category_full = candidate
                    break
    if not failure_category_full:
        failure_category_full = _first_text_from_sources(
            [*stall_sources, *attempts_reversed, *load_sources],
            "failure_code",
        )
    if not failure_category_full and is_cancelled:
        failure_category_full = "cancelled"

    # retry_result / attempt retry evidence
    retry_full: Any = None
    found_retry = False
    for source in [extra, data, *stall_sources, *attempts_reversed, *load_sources]:
        for key in ("retry_result", "retry_evidence"):
            if key in source:
                candidate = source.get(key)
                if candidate not in (None, "", [], {}):
                    retry_full = candidate
                    found_retry = True
                    break
        if found_retry:
            break
    if not found_retry:
        for source in [*attempts_reversed, extra, data, *stall_sources, *load_sources]:
            if "retry" not in source:
                continue
            candidate = source.get("retry")
            if isinstance(candidate, Mapping):
                if candidate:
                    retry_full = candidate
                    found_retry = True
                    break
            elif isinstance(candidate, str):
                if candidate.strip():
                    retry_full = candidate.strip()
                    found_retry = True
                    break
            elif isinstance(candidate, bool):
                if candidate:
                    retry_full = True
                    found_retry = True
                    break
            elif isinstance(candidate, (int, float)) and candidate > 0:
                retry_full = candidate
                found_retry = True
                break

    # final_placement
    final_placement_full: Any = None
    found_placement = False
    for source in [extra, data, *stall_sources, *attempts_reversed, *load_sources]:
        if source.get("final_placement") is not None:
            final_placement_full = source.get("final_placement")
            found_placement = True
            break
    if not found_placement:
        for source in [extra, data, *stall_sources, *attempts_reversed]:
            for retry_key in ("retry_result", "retry"):
                retry_info = _mapping_or_json(source.get(retry_key))
                if retry_info.get("final_placement") is not None:
                    final_placement_full = retry_info.get("final_placement")
                    found_placement = True
                    break
            if found_placement:
                break

    # Full diagnostics records for detail expansion.
    primary_stall: Any = None
    for source in [extra, data, *attempts_reversed, *load_sources]:
        candidate_stall = source.get("stall_diagnostics")
        if isinstance(candidate_stall, Mapping):
            primary_stall = candidate_stall
            break
    if primary_stall is None:
        for source in [extra, data, *attempts_reversed, *load_sources]:
            nested = _mapping_or_json(source.get("load_diagnostics")).get("stall_diagnostics")
            if isinstance(nested, Mapping):
                primary_stall = nested
                break
    if primary_stall is None and stall_sources:
        primary_stall = stall_sources[0]
    load_diagnostics: Any = None
    for source in [extra, data, *load_sources]:
        if isinstance(source.get("load_diagnostics"), Mapping):
            load_diagnostics = source.get("load_diagnostics")
            break
    if load_diagnostics is None and load_sources:
        load_diagnostics = load_sources[0]

    # A normal completed load has no failed phase/progress even though its
    # attempt records carried live stage names. Preserve failure fields for
    # successful recovery retries that explicitly recorded retry evidence.
    if is_success and not is_failed and not is_cancelled:
        if not any(
            value not in (None, "", [], {})
            for value in (retry_full, failed_endpoint_full, failure_category_full)
        ):
            failed_phase_full = None
            last_progress_full = None

    if compact:
        failed_phase: Any = _clean_text(failed_phase_full, limit=120)
        failed_endpoint: Any = _clean_text(failed_endpoint_full, limit=HISTORY_SUMMARY_TEXT_LIMIT)
        failure_category: Any = _clean_text(failure_category_full, limit=80)
        last_progress = _compact_history_value(last_progress_full)
        retry_result = _compact_history_value(retry_full)
        final_placement = _compact_history_value(final_placement_full)
    else:
        failed_phase = _clean_text(failed_phase_full)
        failed_endpoint = _clean_text(failed_endpoint_full)
        failure_category = _clean_text(failure_category_full)
        last_progress = json_safe(last_progress_full)
        retry_result = json_safe(retry_full)
        final_placement = json_safe(final_placement_full)

    return {
        "failed_phase": failed_phase,
        "elapsed_s": elapsed_full,
        "last_progress": last_progress,
        "failed_endpoint": failed_endpoint,
        "failure_category": failure_category,
        "retry_result": retry_result,
        "final_placement": final_placement,
        "stall_diagnostics": json_safe(primary_stall) if not compact else None,
        "load_diagnostics": json_safe(load_diagnostics),
    }


def history_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a lightweight deployment-history list row without logs/extra."""
    data = dict(record) if isinstance(record, Mapping) else {}
    rid = _text(data.get("id")) or _text(data.get("request_id")) or ""
    message_summary = _clean_text(data.get("message"), limit=HISTORY_SUMMARY_TEXT_LIMIT)
    error_summary = _clean_text(data.get("error"), limit=HISTORY_SUMMARY_TEXT_LIMIT)
    failure_fields = _history_failure_fields(data, compact=True)
    return {
        "id": rid,
        "request_id": rid,
        "model": data.get("model"),
        "mode": data.get("mode"),
        "ctx": data.get("ctx"),
        "status": data.get("status"),
        "stage": data.get("stage"),
        "started_at": data.get("started_at"),
        "finished_at": data.get("finished_at"),
        "duration": _history_duration(data),
        "elapsed_s": failure_fields["elapsed_s"],
        "failed_phase": failure_fields["failed_phase"],
        "last_progress": failure_fields["last_progress"],
        "failed_endpoint": failure_fields["failed_endpoint"],
        "failure_category": failure_fields["failure_category"],
        "retry_result": failure_fields["retry_result"],
        "final_placement": failure_fields["final_placement"],
        "message_summary": message_summary,
        "error_summary": error_summary,
        "has_details": True,
    }


def _history_logs(record: Mapping[str, Any]) -> list[str]:
    extra = _mapping(record.get("extra"))
    lines: list[str] = []
    for container in (record, extra):
        for key in ("logs", "log_tail", "allocation_log"):
            value = container.get(key)
            if isinstance(value, list):
                for item in value:
                    text = str(item)
                    if text not in lines:
                        lines.append(text)
            elif isinstance(value, str) and value.strip() and value not in lines:
                lines.append(value)
    return lines


def history_detail(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return complete stored deployment detail (messages, logs, evidence)."""
    data = json_safe(dict(record)) if isinstance(record, Mapping) else {}
    rid = _text(data.get("id")) or _text(data.get("request_id")) or ""
    data["id"] = rid
    data["request_id"] = data.get("request_id") or rid
    data["has_details"] = True
    data["duration"] = _history_duration(record)
    failure_fields = _history_failure_fields(record if isinstance(record, Mapping) else {}, compact=False)
    for key in (
        "failed_phase",
        "elapsed_s",
        "last_progress",
        "failed_endpoint",
        "failure_category",
        "retry_result",
        "final_placement",
        "stall_diagnostics",
        "load_diagnostics",
    ):
        data[key] = failure_fields.get(key)
    data["logs"] = _history_logs(record)
    data["evidence"] = (
        json_safe(_mapping_or_json(record.get("extra"))) if isinstance(record, Mapping) else {}
    )
    return data


def history_export_payload(
    records: list[Mapping[str, Any]],
    *,
    filters: Mapping[str, Any] | None = None,
    exported_at: str | None = None,
) -> dict[str, Any]:
    now = exported_at or (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )
    items = [history_detail(record) for record in records if isinstance(record, Mapping)]
    return {
        "ok": True,
        "schema_version": 1,
        "exported_at": now,
        "filters": json_safe(dict(filters or {})),
        "count": len(items),
        "total": len(items),
        "items": items,
    }


__all__ = [
    "build_operations",
    "canonical_accelerator_name",
    "history_detail",
    "history_export_payload",
    "history_summary",
    "json_safe",
    "normalize_backend_kind",
]
