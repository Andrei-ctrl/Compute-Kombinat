#!/usr/bin/env python3
"""Transport-independent worker registration and telemetry registry.

The registry is intentionally separate from inference membership. Registration
and heartbeats describe availability only. Promotion to an inference member
continues to require the existing worker_states qualification ladder.
"""

from __future__ import annotations

import json
import math
import os
import hashlib
import hmac
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from device_inventory import TelemetrySample, validate_telemetry_sample
import mobile_telemetry


SCHEMA_VERSION = 1
DEFAULT_HEARTBEAT_TTL_S = 30.0
DEFAULT_TOKEN_TTL_S = 30.0 * 24.0 * 60.0 * 60.0
MAX_FUTURE_SKEW_S = 30.0
DEFAULT_REGISTRY_PATH = "/var/lib/compute-kombinat/worker_registry.json"
ENV_PATH_KEYS = (
    "COMPUTE_KOMBINAT_WORKER_REGISTRY_PATH",
    "WORKER_REGISTRY_PATH",
)
ENV_TOKEN_TTL_KEYS = (
    "COMPUTE_KOMBINAT_WORKER_TOKEN_TTL_S",
    "WORKER_TOKEN_TTL_S",
)


def registry_store_path(
    path: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, Any] | None = None,
) -> Path:
    """Resolve the default service registry store path with env override."""
    if path is not None and str(path).strip():
        return Path(path).expanduser()
    source = os.environ if environ is None else environ
    for key in ENV_PATH_KEYS:
        raw = str(source.get(key, "") or "").strip()
        if raw:
            return Path(raw).expanduser()
    return Path(DEFAULT_REGISTRY_PATH)


def _default_token_ttl_s(environ: Mapping[str, Any] | None = None) -> float:
    source = os.environ if environ is None else environ
    for key in ENV_TOKEN_TTL_KEYS:
        raw = str(source.get(key, "") or "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            break
        if math.isfinite(value) and value > 0:
            return value
        break
    return DEFAULT_TOKEN_TTL_S


def _text(value: Any) -> str:
    return str(value or "").strip()


def _optional_nonneg_number(value: Any, label: str) -> float | None:
    """Validate an optional measured numeric field without coercing strings."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return number


def _normalize_protocol(value: Any) -> str | None:
    if value is None:
        return None
    try:
        from membership_policy import normalize_rpc_protocol

        return normalize_rpc_protocol(value)
    except Exception:  # noqa: BLE001 - protocol validation must not break registration
        return None


def _extract_protocol_from_payload(payload: Mapping[str, Any]) -> tuple[str | None, str | None]:
    raw: str | None = None
    for container in (
        payload,
        payload.get("capabilities") if isinstance(payload.get("capabilities"), Mapping) else {},
    ):
        if not isinstance(container, Mapping):
            continue
        for key in (
            "rpc_protocol",
            "worker_protocol_version",
            "worker_protocol",
            "proto",
        ):
            value = container.get(key)
            if value is not None and _text(value):
                raw = _text(value)
                break
        if raw is not None:
            break
    if raw is None:
        return None, None
    return _normalize_protocol(raw), raw


def _endpoint(value: Any) -> str | None:
    text = _text(value)
    if not text or ":" not in text:
        return None
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit() or not 1 <= int(port) <= 65535:
        return None
    return text


def _now() -> float:
    return time.time()


def _finite_timestamp(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _client_observed_at(
    value: Any,
    *,
    received_at: float,
    label: str = "observed_at",
) -> float:
    """Normalize a client timestamp without trusting clearly invalid/future data.

    Missing timestamps default to server receipt time.  Old timestamps are kept
    (existing tests and delayed uploads use them) but non-numeric, non-finite,
    negative or more-than-skew future timestamps fail closed with ValueError.
    """
    if value is None:
        return received_at
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    observed = float(value)
    if not math.isfinite(observed):
        raise ValueError(f"{label} must be finite")
    if observed < 0:
        raise ValueError(f"{label} must be non-negative")
    if observed > received_at + MAX_FUTURE_SKEW_S:
        raise ValueError(f"{label} is future-dated")
    return observed


class WorkerRegistry:
    """Thread-safe registry with optional atomic JSON persistence."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        heartbeat_ttl_s: float = DEFAULT_HEARTBEAT_TTL_S,
        metrics_ttl_s: float | None = None,
        token_ttl_s: float | None = None,
    ) -> None:
        if isinstance(heartbeat_ttl_s, bool) or not isinstance(heartbeat_ttl_s, (int, float)):
            raise ValueError("heartbeat_ttl_s must be positive")
        if heartbeat_ttl_s <= 0 or not math.isfinite(float(heartbeat_ttl_s)):
            raise ValueError("heartbeat_ttl_s must be positive")
        if metrics_ttl_s is not None:
            if isinstance(metrics_ttl_s, bool) or not isinstance(metrics_ttl_s, (int, float)):
                raise ValueError("metrics_ttl_s must be positive")
            if metrics_ttl_s <= 0 or not math.isfinite(float(metrics_ttl_s)):
                raise ValueError("metrics_ttl_s must be positive")
        ttl_value = _default_token_ttl_s() if token_ttl_s is None else token_ttl_s
        if isinstance(ttl_value, bool) or not isinstance(ttl_value, (int, float)):
            raise ValueError("token_ttl_s must be positive")
        if float(ttl_value) <= 0 or not math.isfinite(float(ttl_value)):
            raise ValueError("token_ttl_s must be positive")
        if path is None:
            for env_key in ENV_PATH_KEYS:
                configured = str(os.environ.get(env_key, "") or "").strip()
                if configured:
                    path = configured
                    break
        self.path = Path(path).expanduser() if path else None
        self.heartbeat_ttl_s = float(heartbeat_ttl_s)
        self.metrics_ttl_s = (
            self.heartbeat_ttl_s if metrics_ttl_s is None else float(metrics_ttl_s)
        )
        self.token_ttl_s = float(ttl_value)
        self._lock = threading.RLock()
        self._workers: dict[str, dict[str, Any]] = {}
        if self.path:
            self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return
        rows = payload.get("workers") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return
        with self._lock:
            for row in rows:
                if isinstance(row, dict) and _text(row.get("device_id")):
                    self._workers[_text(row["device_id"])] = dict(row)

    def _persist(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": SCHEMA_VERSION, "workers": list(self._workers.values())}
        fd, temp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=str(self.path.parent), text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    @staticmethod
    def _canonical_timestamp_sample(
        device_id: str,
        *,
        metric: str,
        value: Any,
        observed_at: float,
        received_at: float,
        ttl_s: float,
    ) -> TelemetrySample:
        return TelemetrySample(
            sample_id=f"{device_id}:{metric}:{received_at}",
            device_id=device_id,
            metric=metric,
            value=value,
            unit="state",
            method="worker_reported",
            source="worker_registry",
            observed_at=observed_at,
            received_at=received_at,
            expires_at=max(observed_at, received_at) + float(ttl_s),
            quality="measured",
        )

    def _validate_heartbeat_timestamp(
        self,
        device_id: str,
        observed_at: float,
        received_at: float,
    ) -> float:
        try:
            sample = self._canonical_timestamp_sample(
                device_id,
                metric="heartbeat",
                value=1.0,
                observed_at=observed_at,
                received_at=received_at,
                ttl_s=self.heartbeat_ttl_s,
            )
            validate_telemetry_sample(
                sample,
                now=received_at,
                max_future_skew_s=MAX_FUTURE_SKEW_S,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid heartbeat observed_at: {exc}") from exc
        return observed_at

    def _validate_metrics_mapping(
        self,
        device_id: str,
        values: Mapping[str, Any],
        *,
        observed_at: float,
        received_at: float,
    ) -> dict[str, Any]:
        validated: dict[str, Any] = {}
        expires_at = max(observed_at, received_at) + self.metrics_ttl_s
        for raw_key, raw_value in values.items():
            metric = _text(raw_key)
            if not metric:
                raise ValueError("metric name is required")
            try:
                sample = TelemetrySample(
                    sample_id=f"{device_id}:{metric}:{received_at}",
                    device_id=device_id,
                    metric=metric,
                    value=raw_value,
                    unit="unknown",
                    method="worker_reported",
                    source="worker_registry",
                    observed_at=observed_at,
                    received_at=received_at,
                    expires_at=expires_at,
                    quality="measured",
                )
                validate_telemetry_sample(
                    sample,
                    now=received_at,
                    max_future_skew_s=MAX_FUTURE_SKEW_S,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid metric {metric!r}: {exc}") from exc
            # Keep the original JSON scalar/value while storing the validated set.
            validated[metric] = raw_value
        return validated

    def _metrics_are_stale(self, row: Mapping[str, Any], current: float) -> bool:
        """Return True unless stored telemetry is present and fresh at server time."""
        metrics = row.get("metrics")
        if not isinstance(metrics, Mapping) or not metrics:
            return True
        observed = _finite_timestamp(row.get("metrics_observed_at"))
        if observed is None or observed < 0:
            return True
        received_raw = row.get("metrics_received_at")
        if received_raw is None:
            # Legacy rows persisted before server receive timestamps existed.
            received = observed
        else:
            received = _finite_timestamp(received_raw)
            if received is None or received < 0:
                return True
        if observed > current + MAX_FUTURE_SKEW_S:
            return True
        ttl = self.metrics_ttl_s
        if current - observed > ttl:
            return True
        if current - received > ttl:
            return True
        return False

    def register(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise ValueError("registration payload must be an object")
        device_id = _text(payload.get("device_id") or payload.get("id"))
        if not device_id:
            raise ValueError("device_id is required")
        platform = _text(payload.get("platform")) or "unknown"
        endpoints = payload.get("endpoints") if isinstance(payload.get("endpoints"), Mapping) else {}
        lan = _endpoint(endpoints.get("lan") or payload.get("lan_endpoint"))
        tailscale = _endpoint(endpoints.get("tailscale") or payload.get("tailscale_endpoint"))
        rpc = _endpoint(
            payload.get("rpc_endpoint")
            or payload.get("rpc")
            or endpoints.get("rpc")
        )
        if not any((lan, tailscale, rpc)):
            raise ValueError("at least one valid endpoint is required")
        now = _now()
        received_at = now
        supplied_token = _text(payload.get("registration_token"))
        supplied_observed = payload.get("observed_at")
        observed_at = _client_observed_at(supplied_observed, received_at=received_at)
        # Validate numeric registration fields and preserve only honest values.
        memory_fields: dict[str, float] = {}
        for raw_key, aliases in (
            ("allocatable_mib", ("allocatable_mib", "allocatable_memory_mib", "alloc")),
            ("memory_total_mib", ("memory_total_mib", "memory_total_mb", "total_ram_mb")),
            ("memory_available_mib", ("memory_available_mib", "memory_available_mb", "available_ram_mb")),
            ("reserve_mib", ("reserve_mib", "memory_reserve_mib", "reserve_ram_mib", "reserve")),
            ("worker_rss_mib", ("worker_rss_mib", "rss_mib", "worker_rss", "rss")),
            (
                "worker_native_allocations_mib",
                ("worker_native_allocations_mib", "native_allocations_mib", "native_alloc_mib", "native_mib", "native"),
            ),
            (
                "worker_backend_cache_mib",
                ("worker_backend_cache_mib", "backend_cache_mib", "cache_mib", "backend_cache", "cache"),
            ),
        ):
            for key in aliases:
                if key in payload:
                    value = _optional_nonneg_number(payload.get(key), key)
                    if value is not None:
                        memory_fields[raw_key] = value
                    break
        metrics_input = payload.get("metrics") if isinstance(payload.get("metrics"), Mapping) else {}
        rpc_protocol, reported_protocol = _extract_protocol_from_payload(payload)
        runtime_version = _text(payload.get("runtime_version"))
        if not runtime_version and isinstance(payload.get("capabilities"), Mapping):
            runtime_version = _text(payload.get("capabilities", {}).get("runtime_version"))
        expected_protocol_raw = _text(payload.get("expected_rpc_protocol"))
        expected_protocol = _normalize_protocol(expected_protocol_raw) if expected_protocol_raw else None
        transport_declared = payload.get("transport")
        if isinstance(transport_declared, Mapping):
            transport_value: Any = dict(transport_declared)
            transport_mode = _text(transport_declared.get("mode") or transport_declared.get("transport"))
        else:
            transport_mode = _text(transport_declared or payload.get("transport_mode"))
            transport_value = transport_mode or None
        endpoint_transports = {
            "lan": _text(payload.get("lan_transport")) or ("lan" if lan else None),
            "tailscale": _text(payload.get("tailscale_transport")) or ("tailscale" if tailscale else None),
            "rpc": _text(payload.get("rpc_transport"))
            or (
                "lan"
                if rpc and lan and rpc == lan
                else "tailscale"
                if rpc and tailscale and rpc == tailscale
                else None
            ),
        }
        if not transport_mode:
            if transport_value is None:
                if endpoint_transports.get("rpc") == "lan" or (
                    lan and not tailscale and not rpc
                ):
                    transport_mode = "lan"
                elif tailscale and not lan and not rpc:
                    transport_mode = "tailscale"
            if transport_mode and transport_value is None:
                transport_value = transport_mode
        with self._lock:
            previous = self._workers.get(device_id, {})
            previous_hash = _text(previous.get("token_hash"))
            rotate = False
            if previous_hash:
                if supplied_token and not self._token_matches(previous_hash, supplied_token):
                    raise PermissionError("registration token is invalid")
                previous_expired = self._token_is_expired(previous, now)
                if supplied_token and not previous_expired:
                    pass
                elif previous_expired and (not supplied_token or self._token_matches(previous_hash, supplied_token)):
                    rotate = True
                else:
                    raise PermissionError("registration token is invalid")
            issued_token = supplied_token if supplied_token and not rotate else secrets.token_urlsafe(24)
            previous_metrics = previous.get("metrics") if isinstance(previous.get("metrics"), Mapping) else {}
            metrics = dict(previous_metrics)
            metrics_observed_at = previous.get("metrics_observed_at")
            metrics_received_at = previous.get("metrics_received_at")
            if memory_fields or metrics_input:
                merge_values = dict(metrics_input)
                for key, value in memory_fields.items():
                    # Registration carries measured values; keep canonical numeric metrics.
                    merge_values[key] = value
                validated_metrics = self._validate_metrics_mapping(
                    device_id,
                    merge_values,
                    observed_at=observed_at,
                    received_at=received_at,
                )
                metrics = {**metrics, **validated_metrics}
                metrics_observed_at = observed_at
                metrics_received_at = received_at
            token_issued_at = previous.get("token_issued_at") if (previous_hash and not rotate) else now
            token_expires_at = previous.get("token_expires_at") if (previous_hash and not rotate) else now + self.token_ttl_s
            if token_issued_at is None:
                token_issued_at = now
            if token_expires_at is None:
                token_expires_at = now + self.token_ttl_s
            row = {
                **previous,
                "device_id": device_id,
                "platform": platform,
                "name": _text(payload.get("name")) or previous.get("name") or device_id,
                "kind": _text(payload.get("kind")) or previous.get("kind") or ("phone" if platform.lower() in {"android", "ios"} else None),
                "mobile": bool(payload.get("mobile")) if payload.get("mobile") is not None else previous.get("mobile"),
                "endpoints": {
                    "lan": lan or previous.get("endpoints", {}).get("lan"),
                    "tailscale": tailscale or previous.get("endpoints", {}).get("tailscale"),
                    "rpc": rpc or previous.get("endpoints", {}).get("rpc"),
                },
                "endpoint_transports": endpoint_transports,
                "transport": transport_value,
                "transport_mode": transport_mode or None,
                "capabilities": dict(payload.get("capabilities") or previous.get("capabilities") or {}),
                "rpc_protocol": rpc_protocol if rpc_protocol is not None else previous.get("rpc_protocol"),
                "reported_rpc_protocol": reported_protocol
                if reported_protocol is not None
                else previous.get("reported_rpc_protocol"),
                "expected_rpc_protocol": expected_protocol
                if expected_protocol is not None
                else previous.get("expected_rpc_protocol"),
                "runtime_version": runtime_version or previous.get("runtime_version"),
                "metrics": metrics,
                "metrics_observed_at": metrics_observed_at,
                "metrics_received_at": metrics_received_at,
                "metrics_stale": self._metrics_are_stale({**previous, "metrics": metrics, "metrics_observed_at": metrics_observed_at, "metrics_received_at": metrics_received_at}, now),
                "registered_at": previous.get("registered_at") or now,
                "registered_observed_at": observed_at,
                "observed_at": observed_at,
                "last_heartbeat_at": now,
                "agent_state": "registered",
                "stale": False,
                "fresh": True,
                "token_hash": self._hash_token(issued_token),
                "token_issued_at": token_issued_at,
                "token_expires_at": token_expires_at,
                "token_rotated_at": now if rotate else previous.get("token_rotated_at"),
                "token_rotation_count": int(previous.get("token_rotation_count") or 0) + (1 if rotate else 0),
            }
            for key in (
                "allocatable_mib",
                "memory_total_mib",
                "memory_available_mib",
                "reserve_mib",
                "worker_rss_mib",
                "worker_native_allocations_mib",
                "worker_backend_cache_mib",
            ):
                if key in memory_fields:
                    row[key] = memory_fields[key]
                elif previous.get(key) is not None:
                    row[key] = previous.get(key)
            self._workers[device_id] = row
            self._persist()
            response = dict(row)
            response["registration_token"] = issued_token
            response.pop("token_hash", None)
            return response

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @classmethod
    def _token_matches(cls, token_hash: str, token: str) -> bool:
        if not token:
            return False
        return hmac.compare_digest(token_hash, cls._hash_token(token))

    @staticmethod
    def _token_is_expired(row: Mapping[str, Any], now: float) -> bool:
        raw = row.get("token_expires_at")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return True
        expires = float(raw)
        if not math.isfinite(expires):
            return True
        return now >= expires

    def _merge_client_metadata(
        self,
        row: dict[str, Any],
        payload: Mapping[str, Any] | None,
        *,
        observed_at: float,
        received_at: float,
    ) -> None:
        if not isinstance(payload, Mapping):
            return
        if payload.get("name"):
            row["name"] = _text(payload.get("name"))
        if payload.get("platform"):
            row["platform"] = _text(payload.get("platform"))
        endpoints = payload.get("endpoints") if isinstance(payload.get("endpoints"), Mapping) else {}
        current_endpoints = row.get("endpoints") if isinstance(row.get("endpoints"), Mapping) else {}
        lan = _endpoint(endpoints.get("lan") or payload.get("lan_endpoint"))
        tailscale = _endpoint(endpoints.get("tailscale") or payload.get("tailscale_endpoint"))
        rpc = _endpoint(payload.get("rpc_endpoint") or endpoints.get("rpc"))
        if any((lan, tailscale, rpc)):
            row["endpoints"] = {
                "lan": lan or current_endpoints.get("lan"),
                "tailscale": tailscale or current_endpoints.get("tailscale"),
                "rpc": rpc or current_endpoints.get("rpc"),
            }
            updated_endpoints = row["endpoints"]
            current_transports = (
                dict(row.get("endpoint_transports") or {})
                if isinstance(row.get("endpoint_transports"), Mapping)
                else {}
            )
            if lan:
                current_transports["lan"] = _text(payload.get("lan_transport")) or "lan"
            if tailscale:
                current_transports["tailscale"] = _text(payload.get("tailscale_transport")) or "tailscale"
            if rpc:
                current_transports["rpc"] = _text(payload.get("rpc_transport")) or (
                    "lan" if rpc == updated_endpoints.get("lan")
                    else "tailscale" if rpc == updated_endpoints.get("tailscale")
                    else current_transports.get("rpc")
                )
            row["endpoint_transports"] = current_transports
        transport_raw = payload.get("transport")
        if isinstance(transport_raw, Mapping):
            row["transport"] = dict(transport_raw)
            row["transport_mode"] = _text(transport_raw.get("mode") or transport_raw.get("transport")) or row.get("transport_mode")
        elif _text(transport_raw) or _text(payload.get("transport_mode")):
            mode = _text(transport_raw) or _text(payload.get("transport_mode"))
            row["transport"] = mode
            row["transport_mode"] = mode
        rpc_protocol, reported_protocol = _extract_protocol_from_payload(payload)
        if rpc_protocol is not None:
            row["rpc_protocol"] = rpc_protocol
        if reported_protocol is not None:
            row["reported_rpc_protocol"] = reported_protocol
        expected_raw = _text(payload.get("expected_rpc_protocol"))
        if expected_raw:
            normalized_expected = _normalize_protocol(expected_raw)
            if normalized_expected is not None:
                row["expected_rpc_protocol"] = normalized_expected
        runtime_version = _text(payload.get("runtime_version"))
        if runtime_version:
            row["runtime_version"] = runtime_version
        memory_updates: dict[str, Any] = {}
        for canonical, aliases in (
            ("allocatable_mib", ("allocatable_mib", "allocatable_memory_mib", "alloc")),
            ("memory_total_mib", ("memory_total_mib", "memory_total_mb", "total_ram_mb")),
            ("memory_available_mib", ("memory_available_mib", "memory_available_mb", "available_ram_mb")),
            ("reserve_mib", ("reserve_mib", "memory_reserve_mib", "reserve_ram_mib", "reserve")),
            ("worker_rss_mib", ("worker_rss_mib", "rss_mib", "worker_rss", "rss")),
            (
                "worker_native_allocations_mib",
                ("worker_native_allocations_mib", "native_allocations_mib", "native_alloc_mib", "native_mib", "native"),
            ),
            (
                "worker_backend_cache_mib",
                ("worker_backend_cache_mib", "backend_cache_mib", "cache_mib", "backend_cache", "cache"),
            ),
        ):
            for key in aliases:
                if key in payload and payload.get(key) is not None:
                    value = _optional_nonneg_number(payload.get(key), key)
                    if value is None:
                        raise ValueError(f"{key} must be a finite non-negative number")
                    row[canonical] = value
                    memory_updates[canonical] = value
                    break
        if memory_updates:
            validated = self._validate_metrics_mapping(
                _text(row.get("device_id")),
                memory_updates,
                observed_at=observed_at,
                received_at=received_at,
            )
            metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
            row["metrics"] = {**dict(metrics), **validated}
            row["metrics_observed_at"] = observed_at
            row["metrics_received_at"] = received_at

    def _authorize_row(self, row: Mapping[str, Any] | None, token: str, now: float) -> None:
        if row is None:
            raise KeyError("worker not found")
        if not self._token_matches(_text(row.get("token_hash")), token):
            raise PermissionError("registration token is invalid")
        if self._token_is_expired(row, now):
            raise PermissionError("registration token is expired")

    def authenticate(self, device_id: str, token: str) -> bool:
        with self._lock:
            row = self._workers.get(_text(device_id))
            if not row:
                return False
            if not self._token_matches(_text(row.get("token_hash")), token):
                return False
            return not self._token_is_expired(row, _now())

    def rotate_token(self, device_id: str, *, token: str) -> dict[str, Any]:
        key = _text(device_id)
        now = _now()
        with self._lock:
            row = self._workers.get(key)
            if row is None:
                raise KeyError(key)
            if not self._token_matches(_text(row.get("token_hash")), token):
                raise PermissionError("registration token is invalid")
            if self._token_is_expired(row, now):
                raise PermissionError("registration token is expired")
            new_token = secrets.token_urlsafe(24)
            row["token_hash"] = self._hash_token(new_token)
            row["token_rotated_at"] = now
            row["token_rotation_count"] = int(row.get("token_rotation_count") or 0) + 1
            row["token_issued_at"] = now
            row["token_expires_at"] = now + self.token_ttl_s
            self._persist()
            response = dict(row)
            response["registration_token"] = new_token
            response.pop("token_hash", None)
            return response

    def heartbeat(
        self,
        device_id: str,
        *,
        token: str,
        observed_at: float | None = None,
        state: str = "ready",
        metadata: Mapping[str, Any] | None = None,
        **extra_fields: Any,
    ) -> dict[str, Any]:
        key = _text(device_id)
        received_at = _now()
        combined_metadata: dict[str, Any] = {}
        if isinstance(metadata, Mapping):
            combined_metadata.update(metadata)
        combined_metadata.update(extra_fields)
        with self._lock:
            row = self._workers.get(key)
            self._authorize_row(row, token, received_at)
            assert row is not None
            observed = _client_observed_at(observed_at, received_at=received_at)
            observed = self._validate_heartbeat_timestamp(key, observed, received_at)
            self._merge_client_metadata(
                row,
                combined_metadata,
                observed_at=observed,
                received_at=received_at,
            )
            row["last_heartbeat_at"] = observed
            row["observed_at"] = observed
            row["agent_state"] = _text(state) or "ready"
            row["stale"] = False
            row["fresh"] = True
            # A heartbeat proves availability, never telemetry freshness.
            row["metrics_stale"] = self._metrics_are_stale(row, received_at)
            self._persist()
            response = dict(row)
            response.pop("token_hash", None)
            return response

    def metrics(
        self,
        device_id: str,
        values: Mapping[str, Any],
        *,
        token: str,
        observed_at: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        **extra_fields: Any,
    ) -> dict[str, Any]:
        key = _text(device_id)
        if not isinstance(values, Mapping):
            raise ValueError("metrics must be an object")
        received_at = _now()
        with self._lock:
            row = self._workers.get(key)
            self._authorize_row(row, token, received_at)
            assert row is not None
            observed = _client_observed_at(observed_at, received_at=received_at)
            validated = self._validate_metrics_mapping(
                key,
                values,
                observed_at=observed,
                received_at=received_at,
            )
            row["metrics"] = validated
            row["metrics_observed_at"] = observed
            row["metrics_received_at"] = received_at
            row["observed_at"] = observed
            # Preserve canonical top-level memory fields for consumers.
            for canonical, aliases in (
                ("allocatable_mib", ("allocatable_mib", "allocatable_memory_mib", "alloc")),
                ("memory_total_mib", ("memory_total_mib", "memory_total_mb")),
                ("memory_available_mib", ("memory_available_mib", "memory_available_mb")),
                ("reserve_mib", ("reserve_mib", "memory_reserve_mib", "reserve_ram_mib", "reserve")),
                ("worker_rss_mib", ("worker_rss_mib", "rss_mib", "worker_rss", "rss")),
                (
                    "worker_native_allocations_mib",
                    ("worker_native_allocations_mib", "native_allocations_mib", "native_alloc_mib", "native_mib", "native"),
                ),
                (
                    "worker_backend_cache_mib",
                    ("worker_backend_cache_mib", "backend_cache_mib", "cache_mib", "backend_cache", "cache"),
                ),
            ):
                for alias in aliases:
                    if alias in validated:
                        row[canonical] = validated[alias]
                        break
            combined_metadata: dict[str, Any] = {}
            if isinstance(metadata, Mapping):
                combined_metadata.update(metadata)
            combined_metadata.update(extra_fields)
            if combined_metadata:
                self._merge_client_metadata(
                    row,
                    combined_metadata,
                    observed_at=observed,
                    received_at=received_at,
                )
            row["metrics_stale"] = self._metrics_are_stale(row, received_at)
            row["fresh"] = True
            self._persist()
            response = dict(row)
            response.pop("token_hash", None)
            return response

    def unregister(self, device_id: str, *, token: str) -> dict[str, Any]:
        key = _text(device_id)
        now = _now()
        with self._lock:
            row = self._workers.get(key)
            if row is None:
                raise KeyError(key)
            if not self._token_matches(_text(row.get("token_hash")), token):
                raise PermissionError("registration token is invalid")
            if self._token_is_expired(row, now):
                raise PermissionError("registration token is expired")
            row["agent_state"] = "offline"
            row["stale"] = True
            row["fresh"] = False
            self._persist()
            response = dict(row)
            response.pop("token_hash", None)
            return response

    def expire_stale(self, *, now: float | None = None) -> list[dict[str, Any]]:
        current = float(now if now is not None else _now())
        expired: list[dict[str, Any]] = []
        changed = False
        with self._lock:
            for row in self._workers.values():
                metrics_stale = self._metrics_are_stale(row, current)
                if row.get("metrics_stale") is not metrics_stale:
                    row["metrics_stale"] = metrics_stale
                    changed = True
                last = _finite_timestamp(row.get("last_heartbeat_at"))
                stale = last is None or current - last > self.heartbeat_ttl_s
                if stale and not row.get("stale"):
                    row["stale"] = True
                    row["agent_state"] = "stale"
                    expired.append(dict(row))
                    changed = True
            if expired:
                self._persist()
        return expired

    def snapshot(self, *, now: float | None = None) -> list[dict[str, Any]]:
        current = float(now if now is not None else _now())
        with self._lock:
            rows = []
            for row in self._workers.values():
                public = dict(row)
                has_credential = bool(_text(row.get("token_hash")))
                token_expired = self._token_is_expired(row, current) if has_credential else True
                public.pop("token_hash", None)
                public.pop("registration_token", None)
                public["authenticated"] = bool(has_credential and not token_expired)
                public["binding"] = "registration_token" if has_credential else None
                public["token_expired"] = token_expired
                public["token_expires_at"] = row.get("token_expires_at")
                public["metrics_stale"] = self._metrics_are_stale(public, current)
                last = _finite_timestamp(row.get("last_heartbeat_at"))
                stale = bool(row.get("stale")) or last is None or current - last > self.heartbeat_ttl_s
                public["fresh"] = bool(
                    not stale
                    and not token_expired
                    and str(row.get("agent_state") or "").lower() not in {"offline", "stale"}
                )
                public["expired"] = bool(stale or token_expired)
                agent_state = str(row.get("agent_state") or "").lower()
                public["status"] = (
                    "offline"
                    if agent_state == "offline"
                    else "expired"
                    if token_expired
                    else "stale"
                    if stale
                    else "fresh"
                )
                public["source"] = "worker_registry"
                public["registration_source"] = "http_register"
                if (
                    public.get("mobile")
                    or str(public.get("kind") or "").strip().lower() in {"phone", "unified"}
                    or str(public.get("platform") or "").strip().lower() in {"android", "ios"}
                ):
                    contract = mobile_telemetry.memory_contract(public, now=current)
                    public["memory_contract"] = dict(contract)
                    for key in (
                        "physical_memory",
                        "system_available_memory",
                        "worker_rss",
                        "worker_native_allocations",
                        "worker_backend_cache",
                        "allocatable_memory",
                        "telemetry_quality",
                        "telemetry_quality_reason",
                        "allocatable_basis",
                        "allocatable_basis_source",
                        "age_s",
                    ):
                        public[key] = contract.get(key)
                    public["observed_at"] = contract.get("observed_at") or public.get("observed_at")
                    public["memory_observed_at"] = contract.get("observed_at")
                    public["telemetry_quality"] = contract.get("telemetry_quality")
                rows.append(public)
            return rows
