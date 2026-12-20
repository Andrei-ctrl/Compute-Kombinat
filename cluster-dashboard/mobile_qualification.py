"""Persistent operator qualification records for mobile RPC workers.

The file is deliberately small and pure at its storage boundary: loading a
missing/corrupt/unreadable store returns an empty schema, and writes are
atomic (same-directory temporary file + ``os.replace``).  Applying a record to
``worker_states`` is kept in a separate helper that imports the ladder module
lazily so this module remains import-safe for tests and tooling.

Default store path: ``/var/lib/compute-kombinat/mobile_qualification.json``.
Tests/operators may override it with
``COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH`` (or the shorter
``MOBILE_QUALIFICATION_PATH``).
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

DEFAULT_QUALIFICATION_PATH = "/var/lib/compute-kombinat/mobile_qualification.json"
DEFAULT_PATH = DEFAULT_QUALIFICATION_PATH
DEFAULT_STORE_PATH = DEFAULT_QUALIFICATION_PATH
ENV_PATH_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH",
    "MOBILE_QUALIFICATION_PATH",
)
SCHEMA_VERSION = 1

GATE_DIRECT_LIST_DEVICES = "direct_list_devices"
GATE_RPC_PROTOCOL = "rpc_protocol"
GATE_MEMORY_ADMISSION = "memory_admission"
GATE_SMALL_MODEL_CANARY = "small_model_canary"
GATE_LATENCY_BANDWIDTH = "latency_bandwidth"
REQUIRED_GATE_IDS = (
    GATE_DIRECT_LIST_DEVICES,
    GATE_RPC_PROTOCOL,
    GATE_MEMORY_ADMISSION,
    GATE_SMALL_MODEL_CANARY,
    GATE_LATENCY_BANDWIDTH,
)

_store_lock = threading.RLock()


def normalize_gates(gates: Any) -> list[dict[str, Any]]:
    """Return gate records as a list in canonical order."""
    if gates is None:
        return []
    rows: list[dict[str, Any]] = []
    if isinstance(gates, Mapping):
        iterable = []
        for key in REQUIRED_GATE_IDS:
            if key in gates:
                iterable.append((key, gates.get(key)))
        for key, value in gates.items():
            if key not in REQUIRED_GATE_IDS:
                iterable.append((key, value))
        for key, value in iterable:
            if isinstance(value, Mapping):
                row = dict(value)
                row.setdefault("id", str(key))
                rows.append(row)
    elif isinstance(gates, list):
        for value in gates:
            if isinstance(value, Mapping):
                rows.append(dict(value))
    by_id = {str(row.get("id") or ""): row for row in rows if row.get("id")}
    ordered = [by_id.pop(key) for key in REQUIRED_GATE_IDS if key in by_id]
    ordered.extend(by_id.values())
    return ordered


def gate_breakdown(gates: Any) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("id")): dict(row)
        for row in normalize_gates(gates)
        if row.get("id")
    }


def gate_passed(row: Mapping[str, Any] | None) -> bool:
    if not isinstance(row, Mapping):
        return False
    if row.get("passed") is not True:
        return False
    status = str(row.get("status") or "").strip().lower()
    if status and status not in {"passed", "pass", "ok", "compatible", "succeeded"}:
        return False
    if row.get("evidence") is None:
        return False
    return True


def gates_all_passed(gates: Any) -> bool:
    rows = normalize_gates(gates)
    if not rows:
        return False
    by_id = {str(row.get("id") or ""): row for row in rows}
    for gate_id in REQUIRED_GATE_IDS:
        if not gate_passed(by_id.get(gate_id)):
            return False
    return True


def normalize_endpoint(endpoint: object) -> str:
    """Normalize an ``host:port`` endpoint consistently with the dashboard."""
    text = str(endpoint or "").strip()
    if not text:
        return ""
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        return text.lower()
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    try:
        port_number = int(port)
    except ValueError:
        return text.lower()
    if port_number <= 0 or port_number > 65535:
        return f"{host}:{port}"
    return f"{host}:{port_number}"


def qualification_store_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the store path, honoring runtime environment overrides."""
    if path is not None and str(path).strip():
        return Path(path).expanduser()
    for key in ENV_PATH_KEYS:
        raw = str(os.environ.get(key, "") or "").strip()
        if raw:
            return Path(raw).expanduser()
    return Path(DEFAULT_QUALIFICATION_PATH)


def empty_store() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": None,
        "endpoints": {},
    }


def _records_from_document(document: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(document, Mapping):
        return {}
    raw_records = document.get("endpoints")
    if raw_records is None:
        raw_records = document.get("records")
    if raw_records is None:
        raw_records = document.get("qualifications")
    records: dict[str, dict[str, Any]] = {}
    if isinstance(raw_records, Mapping):
        iterable = raw_records.items()
    elif isinstance(raw_records, list):
        iterable = (
            (str(item.get("endpoint") or ""), item)
            for item in raw_records
            if isinstance(item, Mapping)
        )
    else:
        iterable = ()
    for raw_key, raw_value in iterable:
        if not isinstance(raw_value, Mapping):
            continue
        record = dict(raw_value)
        endpoint_text = str(record.get("endpoint") or raw_key or "").strip()
        endpoint = normalize_endpoint(endpoint_text)
        if not endpoint:
            continue
        record["endpoint"] = endpoint
        records[endpoint] = record
    return records


def load_store(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Read and validate the store without raising on I/O/JSON/schema errors."""
    resolved = qualification_store_path(path)
    document = empty_store()
    try:
        with _store_lock:
            raw = resolved.read_text(encoding="utf-8")
        parsed = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        return document
    if not isinstance(parsed, Mapping):
        return document
    records = _records_from_document(parsed)
    schema_value = parsed.get("schema_version", parsed.get("version", SCHEMA_VERSION))
    try:
        schema_version = int(schema_value)
    except (TypeError, ValueError):
        schema_version = SCHEMA_VERSION
    document["schema_version"] = schema_version
    updated = parsed.get("updated_at")
    document["updated_at"] = updated if isinstance(updated, (int, float, str)) else None
    document["endpoints"] = records
    return document


def load_qualifications(
    path: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return ``{normalized_endpoint: record}`` from the persistent store."""
    return dict(load_store(path).get("endpoints") or {})


# Common readable aliases used by tests/tools.
def read_store(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    return load_store(path)


def read_qualifications(
    path: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, Any]]:
    return load_qualifications(path)


def atomic_write_json(
    path: str | os.PathLike[str] | None,
    document: Mapping[str, Any],
) -> Path:
    """Atomically write ``document`` to ``path`` using same-dir temp + replace."""
    resolved = qualification_store_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, indent=2, sort_keys=True, default=str) + "\n"
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{resolved.name}.",
        suffix=".tmp",
        dir=str(resolved.parent),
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
    return resolved


def _write_document(
    records: Mapping[str, Mapping[str, Any]],
    *,
    path: str | os.PathLike[str] | None = None,
    updated_at: Any = None,
) -> tuple[dict[str, Any], bool]:
    normalized: dict[str, dict[str, Any]] = {}
    for raw_key, raw_value in (records or {}).items():
        if not isinstance(raw_value, Mapping):
            continue
        record = dict(raw_value)
        endpoint_text = str(record.get("endpoint") or raw_key or "").strip()
        endpoint = normalize_endpoint(endpoint_text)
        if not endpoint:
            continue
        record["endpoint"] = endpoint
        normalized[endpoint] = record
    document = {
        "schema_version": SCHEMA_VERSION,
        "updated_at": time.time() if updated_at is None else updated_at,
        "endpoints": normalized,
    }
    try:
        with _store_lock:
            atomic_write_json(path, document)
        return document, True
    except (OSError, ValueError, TypeError):
        return document, False


def save_store(
    document: Mapping[str, Any] | None,
    path: str | os.PathLike[str] | None = None,
) -> bool:
    """Guardedly persist a store document. Returns False on write errors."""
    source = document if isinstance(document, Mapping) else {}
    records = _records_from_document(source)
    _doc, ok = _write_document(
        records,
        path=path,
        updated_at=source.get("updated_at"),
    )
    return ok


def save_qualifications(
    records: Mapping[str, Mapping[str, Any]],
    path: str | os.PathLike[str] | None = None,
) -> bool:
    """Guardedly persist endpoint records. Returns False on write errors."""
    _doc, ok = _write_document(records, path=path)
    return ok


def get_qualification(
    endpoint: object,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    key = normalize_endpoint(endpoint)
    if not key:
        return None
    record = load_qualifications(path).get(key)
    return dict(record) if isinstance(record, Mapping) else None


def upsert_qualification(
    endpoint: object,
    record: Mapping[str, Any],
    path: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Merge and persist one endpoint record.

    Returns ``(stored_record, persisted)``.  The in-memory result is returned
    even if the atomic write is rejected by the filesystem so callers can
    surface a warning without crashing the dashboard.
    """
    key = normalize_endpoint(endpoint)
    if not key:
        raise ValueError("endpoint required")
    stored = dict(record or {})
    stored["endpoint"] = key
    with _store_lock:
        records = load_qualifications(path)
        records[key] = stored
        _doc, ok = _write_document(records, path=path)
    return stored, ok


def persist_qualification(
    endpoint: object,
    record: Mapping[str, Any],
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Persist and return the stored record (best-effort, never raises I/O)."""
    stored, _ok = upsert_qualification(endpoint, record, path=path)
    return stored


def remove_qualification(
    endpoint: object,
    path: str | os.PathLike[str] | None = None,
) -> bool:
    key = normalize_endpoint(endpoint)
    if not key:
        return False
    with _store_lock:
        records = load_qualifications(path)
        if key not in records:
            return True
        records.pop(key, None)
        _doc, ok = _write_document(records, path=path)
        return ok


def record_is_qualified(record: Mapping[str, Any] | None) -> bool:
    """True only for an explicit, non-mismatched qualification record."""
    if not isinstance(record, Mapping):
        return False
    if record.get("qualified") is False:
        return False
    if bool(record.get("revoked")):
        return False
    gates = record.get("gates")
    if gates is not None and not gates_all_passed(gates):
        return False
    protocol = record.get("protocol") if isinstance(record.get("protocol"), Mapping) else {}
    if protocol.get("compatible") is False or protocol.get("mismatch") is True:
        return False
    if str(protocol.get("status") or "").strip().lower() in {"mismatch", "incompatible", "failed"}:
        return False
    if str(record.get("protocol_status") or "").strip().lower() in {"mismatch", "incompatible", "failed"}:
        return False
    if record.get("rpc_compatible") is False:
        return False
    return True


def _record_protocol(record: Mapping[str, Any]) -> dict[str, Any]:
    protocol = record.get("protocol")
    if isinstance(protocol, Mapping):
        return dict(protocol)
    detected = record.get("detected_protocol") or record.get("rpc_protocol")
    required = record.get("required_protocol") or record.get("expected_protocol")
    compatible = record.get("rpc_compatible")
    status = record.get("protocol_status") or ("compatible" if compatible is True else "unknown")
    return {
        "detected": detected,
        "required": required,
        "worker_protocol": detected,
        "expected_protocol": required,
        "compatible": compatible,
        "mismatch": False,
        "status": status,
        "detail": "",
        "reason": "",
        "code": "",
    }


def qualification_metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    """Build the explicit operator qualification dict stored in worker_states."""
    qualified_at = record.get("qualified_at")
    evidence = record.get("evidence") if isinstance(record.get("evidence"), Mapping) else {}
    source = (
        str(evidence.get("source") or record.get("source") or "operator").strip()
        or "operator"
    )
    protocol = _record_protocol(record)
    gate_rows = normalize_gates(record.get("gates"))
    metadata: dict[str, Any] = {
        "state": "InferenceQualified",
        "qualified": True,
        "last_run_at": qualified_at,
        "reason": "explicit operator RPC qualification",
        "source": source,
        "explicit": True,
        "qualified_at": qualified_at,
        "protocol": protocol,
        "detected_protocol": protocol.get("detected")
        if protocol.get("detected") is not None
        else record.get("detected_protocol"),
        "required_protocol": protocol.get("required")
        if protocol.get("required") is not None
        else record.get("required_protocol"),
        "evidence": dict(evidence),
    }
    if gate_rows:
        metadata["gates"] = gate_rows
        metadata["gate_breakdown"] = gate_breakdown(gate_rows)
        metadata["gates_passed"] = gates_all_passed(gate_rows)
    if record.get("gate_breakdown") is not None and "gate_breakdown" not in metadata:
        metadata["gate_breakdown"] = dict(record.get("gate_breakdown") or {})
    if isinstance(record.get("network"), Mapping):
        metadata["network"] = dict(record["network"])
    if isinstance(record.get("device_memory"), Mapping):
        metadata["device_memory"] = dict(record["device_memory"])
    for key in (
        "sustained_qualification",
        "qualified_sustained",
        "sustained_since",
    ):
        if record.get(key) is not None:
            metadata[key] = record.get(key)
    return metadata


def resources_from_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Extract measured worker resource fields from a persisted record."""
    memory = record.get("device_memory")
    if not isinstance(memory, Mapping):
        memory = {}
    total = memory.get("total_mib")
    free = memory.get("free_mib")
    if (total is None or free is None) and isinstance(memory.get("devices"), list):
        totals = [
            item.get("total_mib")
            for item in memory["devices"]
            if isinstance(item, Mapping) and isinstance(item.get("total_mib"), (int, float))
        ]
        frees = [
            item.get("free_mib")
            for item in memory["devices"]
            if isinstance(item, Mapping) and isinstance(item.get("free_mib"), (int, float))
        ]
        if total is None and totals:
            total = sum(totals)
        if free is None and frees:
            free = sum(frees)
    resources: dict[str, Any] = {}
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        resources["memory_total_mib"] = total
    if isinstance(free, (int, float)) and not isinstance(free, bool):
        resources["memory_available_mib"] = free
    allocatable = memory.get("allocatable_mib")
    if allocatable is None:
        allocatable = record.get("allocatable_mib")
    if isinstance(allocatable, (int, float)) and not isinstance(allocatable, bool):
        resources["allocatable_mib"] = allocatable
    contract = memory.get("memory_contract")
    if isinstance(contract, Mapping):
        for key in (
            "physical_memory",
            "system_available_memory",
            "worker_rss",
            "worker_native_allocations",
            "worker_backend_cache",
            "allocatable_memory",
            "observed_at",
            "telemetry_quality",
            "allocatable_basis",
            "allocatable_basis_source",
            "allocatable_includes_worker_overhead",
        ):
            if contract.get(key) is not None:
                resources[key] = contract.get(key)
    vram_total = memory.get("vram_total_mib")
    vram_free = memory.get("vram_available_mib")
    if isinstance(vram_total, (int, float)) and not isinstance(vram_total, bool):
        resources["vram_total_mib"] = vram_total
    if isinstance(vram_free, (int, float)) and not isinstance(vram_free, bool):
        resources["vram_available_mib"] = vram_free
    if resources:
        resources["sampled_at"] = record.get("qualified_at")
    return resources


def apply_record_to_worker_states(
    record: Mapping[str, Any],
    *,
    worker_states_module: Any = None,
    requalify: bool = False,
) -> dict[str, Any] | None:
    """Replay one persisted qualification through the explicit ladder helpers.

    Walks IndividuallyVerified -> JointlyVerified -> InferenceQualified using
    only the existing explicit progression functions.  Quarantined workers are
    left untouched unless ``requalify=True`` is explicitly requested.
    """
    if not isinstance(record, Mapping) or not record_is_qualified(record):
        return None
    endpoint = normalize_endpoint(record.get("endpoint"))
    if not endpoint:
        return None
    if worker_states_module is None:
        import worker_states as worker_states_module  # type: ignore[no-redef]
    ws = worker_states_module
    name = str(record.get("name") or "").strip() or None
    existing = ws.get_worker(endpoint)
    if existing is not None and str(existing.get("state") or "") == ws.QUARANTINED:
        if not requalify:
            return existing
        ws.requalify(
            endpoint,
            name=name,
            to_state=ws.DISCOVERED,
            detail="explicit operator requalification",
        )
    ws.note_discovered(endpoint, name=name)
    capabilities: dict[str, Any] = {"rpc": True, "target": True}
    evidence = record.get("evidence") if isinstance(record.get("evidence"), Mapping) else {}
    backends = evidence.get("backends") if isinstance(evidence, Mapping) else None
    if isinstance(backends, list):
        cleaned_backends = [str(item) for item in backends if str(item)]
        if cleaned_backends:
            capabilities["backends"] = cleaned_backends
    protocol = _record_protocol(record)
    ws.update_device_metadata(
        endpoint,
        platform=str(record.get("platform") or "").strip() or None,
        mobile=True,
        capabilities=capabilities,
        resources=resources_from_record(record),
        qualification=qualification_metadata(record),
    )
    detail = "explicit operator RPC qualification probe succeeded"
    required = protocol.get("required") or record.get("required_protocol")
    detected = protocol.get("detected") or record.get("detected_protocol")
    if detected and required:
        detail = (
            f"explicit operator qualification · RPC {detected} compatible with RPC {required}"
        )
    ws.note_individually_verified(endpoint, name=name, detail=detail)
    ws.note_jointly_verified(
        endpoint,
        name=name,
        detail="operator solo RPC probe verified endpoint",
    )
    ws.mark_inference_qualified(endpoint, name=name, detail=detail)
    return ws.get_worker(endpoint)


def apply_persisted_qualifications(
    path: str | os.PathLike[str] | None = None,
    *,
    worker_states_module: Any = None,
    requalify: bool = False,
) -> list[dict[str, Any]]:
    """Apply all persisted qualified endpoint records to the worker ladder."""
    records = load_qualifications(path)
    applied: list[dict[str, Any]] = []
    for _key, record in sorted(records.items()):
        try:
            row = apply_record_to_worker_states(
                record,
                worker_states_module=worker_states_module,
                requalify=requalify,
            )
        except (ValueError, RuntimeError):
            continue
        if row is not None:
            applied.append(row)
    return applied


def get_pending_gate_evidence(
    endpoint: object,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    """Return previously recorded raw canary/latency evidence for an endpoint."""
    key = normalize_endpoint(endpoint)
    if not key:
        return None
    record = load_qualifications(path).get(key)
    if not isinstance(record, Mapping):
        return None
    evidence = record.get("pending_gate_evidence")
    if isinstance(evidence, Mapping):
        return dict(evidence)
    return None


def record_gate_evidence(
    endpoint: object,
    evidence: Mapping[str, Any],
    path: str | os.PathLike[str] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Persist operator-supplied raw canary/latency evidence without passing gates.

    The stored record is marked ``qualified: false`` / ``pending_gate_evidence``
    so it can never qualify a worker by itself.  Values are stored verbatim;
    callers/qualification validation decide whether they are sufficient.
    """
    key = normalize_endpoint(endpoint)
    if not key:
        raise ValueError("endpoint required")
    if not isinstance(evidence, Mapping) or not evidence:
        raise ValueError("evidence must be a non-empty object")
    with _store_lock:
        records = load_qualifications(path)
        existing = dict(records.get(key) or {})
        pending = (
            dict(existing.get("pending_gate_evidence") or {})
            if isinstance(existing.get("pending_gate_evidence"), Mapping)
            else {}
        )
        for subkey, value in evidence.items():
            if isinstance(value, Mapping) and isinstance(pending.get(subkey), Mapping):
                merged = dict(pending[subkey])
                merged.update(dict(value))
                pending[str(subkey)] = merged
            else:
                pending[str(subkey)] = value
        record = {
            **existing,
            "endpoint": key,
            "qualified": False,
            "revoked": True,
            "pending_gate_evidence": pending,
            "gate_evidence_updated_at": time.time(),
        }
        records[key] = record
        _doc, ok = _write_document(records, path=path)
    return record, ok


def clear_pending_gate_evidence(
    endpoint: object,
    path: str | os.PathLike[str] | None = None,
) -> bool:
    key = normalize_endpoint(endpoint)
    if not key:
        return False
    with _store_lock:
        records = load_qualification(path)
        record = records.get(key)
        if not isinstance(record, Mapping):
            return True
        if "pending_gate_evidence" not in record:
            return True
        updated = dict(record)
        updated.pop("pending_gate_evidence", None)
        updated.pop("gate_evidence_updated_at", None)
        records[key] = updated
        _doc, ok = _write_document(records, path=path)
        return ok


class QualificationStore:
    """Optional object wrapper around the module-level store helpers."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return qualification_store_path(self._path)

    def load_store(self) -> dict[str, Any]:
        return load_store(self._path)

    def load(self) -> dict[str, dict[str, Any]]:
        return load_qualifications(self._path)

    def save(self, records: Mapping[str, Mapping[str, Any]]) -> bool:
        return save_qualifications(records, self._path)

    def get(self, endpoint: object) -> dict[str, Any] | None:
        return get_qualification(endpoint, self._path)

    def upsert(
        self, endpoint: object, record: Mapping[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        return upsert_qualification(endpoint, record, self._path)

    def remove(self, endpoint: object) -> bool:
        return remove_qualification(endpoint, self._path)

    def apply_persisted(
        self,
        *,
        worker_states_module: Any = None,
        requalify: bool = False,
    ) -> list[dict[str, Any]]:
        return apply_persisted_qualifications(
            self._path,
            worker_states_module=worker_states_module,
            requalify=requalify,
        )


load_records = load_qualifications
save_records = save_qualifications


__all__ = [
    "DEFAULT_PATH",
    "GATE_DIRECT_LIST_DEVICES",
    "GATE_LATENCY_BANDWIDTH",
    "GATE_MEMORY_ADMISSION",
    "GATE_RPC_PROTOCOL",
    "GATE_SMALL_MODEL_CANARY",
    "REQUIRED_GATE_IDS",
    "gate_breakdown",
    "gate_passed",
    "gates_all_passed",
    "normalize_gates",
    "DEFAULT_QUALIFICATION_PATH",
    "DEFAULT_STORE_PATH",
    "ENV_PATH_KEYS",
    "SCHEMA_VERSION",
    "QualificationStore",
    "apply_persisted_qualifications",
    "apply_record_to_worker_states",
    "atomic_write_json",
    "empty_store",
    "clear_pending_gate_evidence",
    "get_pending_gate_evidence",
    "record_gate_evidence",
    "get_qualification",
    "load_qualifications",
    "load_records",
    "load_store",
    "normalize_endpoint",
    "persist_qualification",
    "qualification_metadata",
    "qualification_store_path",
    "read_qualifications",
    "read_store",
    "record_is_qualified",
    "remove_qualification",
    "resources_from_record",
    "save_qualifications",
    "save_records",
    "save_store",
    "upsert_qualification",
]
