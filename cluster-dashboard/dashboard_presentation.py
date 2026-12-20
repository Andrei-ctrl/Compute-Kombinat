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
import unicodedata
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

MIB = 1024.0 * 1024.0
HISTORY_SUMMARY_TEXT_LIMIT = 180
MAX_WORKER_EVENTS = 20
MAX_ALERTS = 30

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


def _row_layers(row: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Read (planned, actual) layer counts from a row without inventing zeros."""
    actual_part = bool(row.get("_actual_part") or row.get("_from_actual_part"))
    planned = _integer(row.get("planned_layers"))
    if planned is None and not actual_part:
        planned = _integer(row.get("layers"))
    actual = _integer(row.get("actual_layers"))
    if actual is None and actual_part:
        actual = _integer(row.get("layers"))
    if planned is None and actual is not None and not actual_part:
        planned = actual
    if planned == 0:
        explicit = bool(
            row.get("selected")
            or row.get("active_placement")
            or row.get("excluded")
            or row.get("not_selected")
            or row.get("selection_state")
            or row.get("_from_part")
            or row.get("_from_actual_part")
        )
        if not explicit:
            planned = None
    if actual == 0:
        explicit = bool(row.get("_from_actual_part") or row.get("actual_layers") is not None)
        if not explicit:
            actual = None
    return planned, actual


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
    for key in (
        "endpoint",
        "rpc_endpoint",
        "lan_endpoint",
        "tailscale_endpoint",
        "worker_endpoint",
    ):
        value = _text(machine.get(key))
        if value:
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
    return hosts


def _row_worker_aliases(row: Mapping[str, Any]) -> set[str]:
    aliases: set[str] = set()
    for key in ("name", "worker_id", "device_id", "id", "hostname"):
        value = _text(row.get(key))
        if value:
            aliases.add(value.lower())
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
        self.aliases = {
            value.lower()
            for value in (
                _text(machine.get("name")),
                _text(machine.get("worker_id")),
                _text(machine.get("device_id")),
                _text(machine.get("id")),
                _text(machine.get("hostname")),
            )
            if value
        }
        self.identity_values = _machine_worker_identity_values(machine)
        self.device_identities = _machine_device_identities(machine)
        self.work_rows: list[dict[str, Any]] = []
        for key in ("endpoint", "rpc_endpoint", "lan_endpoint", "tailscale_endpoint", "worker_endpoint"):
            value = _text(machine.get(key))
            if value:
                self.endpoints.add(value)
        for row in _device_inventory_rows(machine):
            endpoint = _text(row.get("endpoint"))
            if endpoint:
                self.endpoints.add(endpoint)
        for key in ("layer_parts", "layer_actual_parts"):
            for part in _list(machine.get(key)):
                if isinstance(part, Mapping):
                    endpoint = _text(part.get("endpoint"))
                    if endpoint:
                        self.endpoints.add(endpoint)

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
        if allow_host:
            row_hosts = _row_hosts(row)
            if self.hosts and row_hosts and self.hosts & row_hosts:
                # Loopback host matches require an endpoint/host match already
                # covered above for local endpoints; otherwise allow.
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


def _build_contexts(state: Mapping[str, Any]) -> list[_Context]:
    raw_machines = [dict(row) for row in _list(state.get("machines")) if isinstance(row, Mapping)]
    contexts: list[_Context] = []
    by_id: dict[str, _Context] = {}
    for index, machine in enumerate(raw_machines):
        worker_id = _worker_id_for_machine(machine, index)
        candidate_aliases = {
            value.lower()
            for value in (
                _text(machine.get("name")),
                _text(machine.get("worker_id")),
                _text(machine.get("device_id")),
                _text(machine.get("id")),
                _text(machine.get("hostname")),
            )
            if value
        }
        candidate_hosts = _machine_hosts(machine)
        candidate_endpoints = {
            _normalize_endpoint(value)
            for value in (
                _text(machine.get("endpoint")),
                _text(machine.get("rpc_endpoint")),
                _text(machine.get("lan_endpoint")),
                _text(machine.get("tailscale_endpoint")),
                _text(machine.get("worker_endpoint")),
            )
            if value
        }
        candidate_identities = _machine_device_identities(machine)
        existing = by_id.get(worker_id)
        if existing is None:
            for context in contexts:
                alias_overlap = bool(context.aliases & candidate_aliases)
                endpoint_overlap = bool(
                    {_normalize_endpoint(ep) for ep in context.endpoints} & candidate_endpoints
                )
                local_hosts = {"127.0.0.1", "localhost", "::1"}
                host_overlap = bool(
                    (context.hosts & candidate_hosts) - local_hosts
                )
                device_overlap = bool(
                    context.device_identities & candidate_identities
                )
                if alias_overlap or endpoint_overlap or host_overlap or device_overlap:
                    existing = context
                    break
        if existing is not None:
            merged = dict(existing.machine)
            for key, value in machine.items():
                if value is None:
                    continue
                if merged.get(key) in (None, False, "", [], {}) or value is True:
                    merged[key] = value
            existing.machine = merged
            new_context = _Context(existing.id, machine)
            existing.hosts |= new_context.hosts
            existing.aliases |= new_context.aliases
            existing.identity_values |= new_context.identity_values
            existing.device_identities |= new_context.device_identities
            existing.endpoints |= new_context.endpoints
            continue
        context = _Context(worker_id, machine)
        contexts.append(context)
        by_id[worker_id] = context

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
    exclusion_code = _first_field(
        context,
        "exclusion_code",
        "excluded_code",
    )
    if exclusion_code is None:
        exclusion_code = device_state.get("exclusion_code") or lifecycle.get("exclusion_code")
    exclusion_reason = _first_field(context, "exclusion_reason", "excluded_reason")
    if exclusion_reason is None:
        exclusion_reason = (
            device_state.get("exclusion_reason")
            or lifecycle.get("exclusion_reason")
            or lifecycle.get("reason")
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
    for source in (machine, *context.work_rows, *context.mdns_rows):
        for key in ("stale", "memory_stale", "telemetry_stale", "metrics_stale", "protocol_stale"):
            value = source.get(key)
            if isinstance(value, bool):
                stale_candidates.append(value)
        mdns = source.get("mdns")
        if isinstance(mdns, Mapping) and isinstance(mdns.get("stale"), bool):
            stale_candidates.append(bool(mdns.get("stale")))
    stale = True if any(stale_candidates) else (False if stale_candidates else None)
    return {
        "freshness": json_safe(freshness),
        "memory_source": memory_source,
        "resource_provenance": resource_provenance,
        "resource_observed_at": resource_observed_at,
        "memory_observed_at": memory_observed_at,
        "telemetry_observed_at": telemetry_observed_at,
        "stale": stale,
        "allocatable_mib": allocatable,
        "allocatable_mib_source": allocatable_source,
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
    parts = [p for p in _list(machine.get("layer_parts")) if isinstance(p, Mapping)]
    if parts:
        values = [_integer(p.get("planned_layers", p.get("layers"))) for p in parts]
        known = [value for value in values if value is not None]
        if known and len(known) == len(parts):
            return sum(known)
    planned = _integer(machine.get("planned_layers"))
    if planned is not None and planned > 0:
        return planned
    if parts and planned == 0:
        return 0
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
        explicit = candidate > 0 or bool(
            device.get("selected")
            or device.get("active_placement")
            or device.get("excluded")
            or device.get("not_selected")
            or device.get("selection_state")
        )
        if explicit:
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
            backend = {
                "kind": normalized,
                "raw_kinds": [],
                "canonical_name": None,
                "raw_names": [],
                "_identity_rows": [],
                "planned_layers": None,
                "actual_layers": None,
                "selected": None,
                "excluded": None,
                "selection_state": None,
                "endpoint": None,
                "id": None,
                "device_key": None,
                "backend_id": None,
                "placement_index": None,
                "total_mib": None,
                "free_mib": None,
                "provenance": None,
                "observation_source": None,
            }
            backends.append(backend)
        backend["_identity_rows"].append(row_copy)
        raw_kind = _text(row.get("kind"))
        if raw_kind and raw_kind not in backend["raw_kinds"]:
            backend["raw_kinds"].append(raw_kind)
        for field in ("endpoint", "id", "device_key", "backend_id", "placement_index"):
            if backend.get(field) is None and row_copy.get(field) is not None:
                backend[field] = row_copy.get(field)
        if backend.get("device_key") is None and row_copy.get("persistent_device_key"):
            backend["device_key"] = row_copy.get("persistent_device_key")
        for field in ("provenance", "observation_source"):
            if backend.get(field) is None and row_copy.get(field) is not None:
                backend[field] = row_copy.get(field)
        total_mib, free_mib = _row_total_free_mib(row_copy)
        if total_mib is not None and backend.get("total_mib") is None:
            backend["total_mib"] = total_mib
        if free_mib is not None and backend.get("free_mib") is None:
            backend["free_mib"] = free_mib
        planned, actual = _row_layers(row_copy)
        if planned is not None:
            current = backend.get("planned_layers")
            if current is None or (source in {"part", "actual_part"} and planned >= 0):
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
            backends.append(
                {
                    "kind": "gpu",
                    "raw_kinds": ["gpu"],
                    "canonical_name": canonical,
                    "raw_names": [str(raw_name)] if raw_name else [],
                    "_identity_rows": [],
                    "planned_layers": None,
                    "actual_layers": None,
                    "selected": None,
                    "excluded": None,
                    "selection_state": None,
                    "endpoint": None,
                    "id": None,
                    "device_key": None,
                    "backend_id": None,
                    "placement_index": None,
                    "total_mib": total_mib,
                    "free_mib": free_mib,
                    "provenance": "machine_gpus",
                    "observation_source": None,
                }
            )

    # Single-backend workers can inherit the machine's aggregate layer count;
    # multi-backend workers must retain per-backend evidence.
    if len(backends) == 1:
        backend = backends[0]
        if backend.get("actual_layers") is None and backend.get("planned_layers") is None:
            total = _assigned_layers(machine)
            if total is not None:
                backend["planned_layers"] = total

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
        resolved.append(
            {
                "kind": backend["kind"],
                "accelerator": accelerator,
                "layers": layers,
                "planned_layers": planned,
                "actual_layers": actual,
                "raw_accelerator_names": list(backend["raw_names"]),
                "raw_kinds": list(backend["raw_kinds"]),
                "selected": backend.get("selected"),
                "excluded": backend.get("excluded"),
                "selection_state": backend.get("selection_state"),
                "endpoint": backend.get("endpoint"),
                "id": backend.get("id"),
                "device_key": backend.get("device_key"),
                "backend_id": backend.get("backend_id"),
                "placement_index": backend.get("placement_index"),
                "total_mib": _mib_value(total_mib),
                "free_mib": _mib_value(free_mib),
                "used_mib": _mib_value(used_mib),
                "provenance": backend.get("provenance"),
                "observation_source": backend.get("observation_source"),
            }
        )
    return resolved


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


def _status_state(context: _Context, serving: bool) -> str:
    machine = context.machine
    qualification = _qualification_info(context)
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
        metadata = _machine_metadata(context)
        if metadata["mobile"] and not serving:
            return "candidate"
        return "ready"
    if worker == "down":
        return "offline"
    lifecycle_stage = str(qualification.get("lifecycle_stage") or "").upper()
    if lifecycle_stage in {"LOADING", "CONNECTING", "RECOVERING"}:
        return "loading"
    if _machine_metadata(context)["mobile"]:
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


def _transport_badges(context: _Context) -> list[dict[str, Any]]:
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
    state = _status_state(context, serving)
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
        rpc_badge = {
            "id": "rpc",
            "label": "RPC not ready",
            "state": "warning",
            "ok": False,
            "reason": _badge_exclusion_reason(
                qualification.get("exclusion_reason"),
                qualification.get("exclusion_code"),
            ),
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


def _worker_basics(context: _Context) -> dict[str, Any]:
    machine = context.machine
    metadata = _machine_metadata(context)
    accelerators = _accelerator_candidates(context)
    primary = _primary_accelerator(accelerators)
    backends = _build_backends(context, accelerators)
    serving = bool(machine.get("serving")) or any(
        bool(row.get("serving") or row.get("active_placement")) for row in context.work_rows
    )
    if isinstance(machine.get("device_state"), Mapping):
        device_state = machine["device_state"]
        if device_state.get("serving") is True:
            serving = True
    state = _status_state(context, serving)
    assigned = _assigned_layers(machine)
    total_mib = _bytes_to_mib(machine.get("ram_total"))
    free_mib = _bytes_to_mib(machine.get("ram_free"))
    used_mib = None
    if total_mib is not None and free_mib is not None:
        used_mib = max(0.0, total_mib - free_mib)
    ram = {
        "used_mib": _mib_value(used_mib),
        "total_mib": _mib_value(total_mib),
    }
    return {
        "id": context.id,
        "name": _machine_name(machine),
        "device_type": metadata["device_type"],
        "unit_title": metadata["unit_title"],
        "role": metadata["role"],
        "state": state,
        "serving": serving,
        "assigned_layers": assigned,
        "accelerator": primary,
        "ram": ram,
        "badges": _transport_badges(context),
        "has_details": True,
        "_metadata": metadata,
        "_accelerators": accelerators,
        "_backends": backends,
        "_ram_used_mib": used_mib,
        "_ram_total_mib": total_mib,
        "_ram_free_mib": free_mib,
    }


def _compact_worker_card(basics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": basics["id"],
        "name": basics["name"],
        "device_type": basics["device_type"],
        "unit_title": basics["unit_title"],
        "role": basics["role"],
        "state": basics["state"],
        "serving": bool(basics["serving"]),
        "assigned_layers": basics["assigned_layers"],
        "accelerator": dict(basics["accelerator"]) if basics.get("accelerator") else None,
        "ram": dict(basics["ram"]),
        "badges": [dict(badge) for badge in basics.get("badges") or []],
        "has_details": True,
    }


def _collect_backend_rows(context: _Context, metadata: dict[str, Any], backends: list[dict[str, Any]]) -> dict[str, Any]:
    endpoints = set(context.endpoints)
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
    protocol_info = _protocol_info(context)
    qualification_info = _qualification_info(context)
    telemetry_info = _telemetry_info(context)
    serving = bool(machine.get("serving")) or any(
        bool(row.get("serving") or row.get("active_placement")) for row in context.work_rows
    )
    if isinstance(machine.get("device_state"), Mapping) and machine["device_state"].get("serving") is True:
        serving = True
    state = _status_state(context, serving)
    accelerators = _accelerator_candidates(context)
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
        "state": state,
        "serving": serving,
        "assigned_layers": _assigned_layers(machine),
        "endpoints": sorted(endpoints),
        "addresses": addresses,
        "protocol": protocol_info,
        "qualification": qualification_info,
        "telemetry": telemetry_info,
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
                "selection_state": backend["selection_state"],
                "endpoint": backend["endpoint"],
                "id": backend["id"],
                "device_key": backend["device_key"],
                "backend_id": backend["backend_id"],
                "placement_index": backend["placement_index"],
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
            "badges": _transport_badges(context),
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
        "qualification_gates": qualification_info.get("gates"),
        "exclusion_reason": qualification_info.get("exclusion_reason"),
        "exclusion_code": qualification_info.get("exclusion_code"),
        "raw_gpu_metrics": json_safe(_list(machine.get("gpus"))),
        "raw_devices": json_safe(_list(machine.get("devices"))),
        "raw_rpc_rows": json_safe(context.rpc_rows),
        "has_details": True,
    }
    return detail

def _diagnostic_worker(context: _Context, metadata: dict[str, Any], backends: list[dict[str, Any]]) -> dict[str, Any]:
    machine = context.machine
    protocol = _protocol_info(context)
    qualification = _qualification_info(context)
    telemetry = _telemetry_info(context)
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
    mobile_disabled = mobile_policy_meta.get("enabled") is False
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
    basics_list = [_worker_basics(context) for context in contexts]

    cards = [_compact_worker_card(basics) for basics in basics_list]
    details_workers: dict[str, dict[str, Any]] = {}
    diagnostics_workers: dict[str, dict[str, Any]] = {}
    allocation_rows: list[dict[str, Any]] = []
    for context, basics in zip(contexts, basics_list):
        metadata = basics["_metadata"]
        backends = basics["_backends"]
        detail = _collect_backend_rows(context, metadata, backends)
        details_workers[context.id] = detail
        diagnostics_workers[context.id] = _diagnostic_worker(context, metadata, backends)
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
            }
        )

    machines = [context.machine for context in contexts]
    online_count = _integer(source_state.get("online"))
    if online_count is None:
        online_count = sum(1 for machine in machines if machine.get("online") is True)
    workers_up_count = _integer(source_state.get("workers_up"))
    if workers_up_count is None:
        workers_up_count = sum(1 for machine in machines if machine.get("worker") == "up")
    total_machines = _integer(source_state.get("total_machines"))
    if total_machines is None:
        total_machines = len(machines)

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
        },
        "active_model": active_model,
        "workers": cards,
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
    )
    raw_cluster: dict[str, Any] = {}
    for key in raw_keys:
        if key in source_state:
            raw_cluster[key] = json_safe(source_state.get(key))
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
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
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


def history_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a lightweight deployment-history list row without logs/extra."""
    data = dict(record) if isinstance(record, Mapping) else {}
    rid = _text(data.get("id")) or _text(data.get("request_id")) or ""
    message_summary = _clean_text(data.get("message"), limit=HISTORY_SUMMARY_TEXT_LIMIT)
    error_summary = _clean_text(data.get("error"), limit=HISTORY_SUMMARY_TEXT_LIMIT)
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
    data["logs"] = _history_logs(record)
    data["evidence"] = json_safe(_mapping(record.get("extra"))) if isinstance(record, Mapping) else {}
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
