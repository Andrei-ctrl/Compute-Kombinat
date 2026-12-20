#!/usr/bin/env python3
"""Transport-independent worker registration and telemetry registry.

The registry is intentionally separate from inference membership. Registration
and heartbeats describe availability only. Promotion to an inference member
continues to require the existing worker_states qualification ladder.
"""

from __future__ import annotations

import json
import os
import hashlib
import hmac
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = 1
DEFAULT_HEARTBEAT_TTL_S = 30.0


def _text(value: Any) -> str:
    return str(value or "").strip()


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


class WorkerRegistry:
    """Thread-safe registry with optional atomic JSON persistence."""

    def __init__(self, path: str | Path | None = None, *, heartbeat_ttl_s: float = DEFAULT_HEARTBEAT_TTL_S) -> None:
        if heartbeat_ttl_s <= 0:
            raise ValueError("heartbeat_ttl_s must be positive")
        self.path = Path(path) if path else None
        self.heartbeat_ttl_s = float(heartbeat_ttl_s)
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

    def register(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        device_id = _text(payload.get("device_id") or payload.get("id"))
        if not device_id:
            raise ValueError("device_id is required")
        platform = _text(payload.get("platform")) or "unknown"
        endpoints = payload.get("endpoints") if isinstance(payload.get("endpoints"), Mapping) else {}
        lan = _endpoint(endpoints.get("lan") or payload.get("lan_endpoint"))
        tailscale = _endpoint(endpoints.get("tailscale") or payload.get("tailscale_endpoint"))
        rpc = _endpoint(payload.get("rpc_endpoint"))
        if not any((lan, tailscale, rpc)):
            raise ValueError("at least one valid endpoint is required")
        now = _now()
        supplied_token = _text(payload.get("registration_token"))
        with self._lock:
            previous = self._workers.get(device_id, {})
            previous_hash = _text(previous.get("token_hash"))
            if previous_hash and not self._token_matches(previous_hash, supplied_token):
                raise PermissionError("registration token is invalid")
            issued_token = supplied_token or secrets.token_urlsafe(24)
            row = {
                **previous,
                "device_id": device_id,
                "platform": platform,
                "name": _text(payload.get("name")) or previous.get("name") or device_id,
                "endpoints": {
                    "lan": lan or previous.get("endpoints", {}).get("lan"),
                    "tailscale": tailscale or previous.get("endpoints", {}).get("tailscale"),
                    "rpc": rpc or previous.get("endpoints", {}).get("rpc"),
                },
                "capabilities": dict(payload.get("capabilities") or previous.get("capabilities") or {}),
                "registered_at": previous.get("registered_at") or now,
                "last_heartbeat_at": now,
                "agent_state": "registered",
                "stale": False,
                "token_hash": self._hash_token(issued_token),
            }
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

    def authenticate(self, device_id: str, token: str) -> bool:
        with self._lock:
            row = self._workers.get(_text(device_id))
            return bool(row and self._token_matches(_text(row.get("token_hash")), token))

    def heartbeat(self, device_id: str, *, token: str, observed_at: float | None = None, state: str = "ready") -> dict[str, Any]:
        key = _text(device_id)
        now = float(observed_at if observed_at is not None else _now())
        with self._lock:
            row = self._workers.get(key)
            if row is None:
                raise KeyError(key)
            if not self._token_matches(_text(row.get("token_hash")), token):
                raise PermissionError("registration token is invalid")
            row["last_heartbeat_at"] = now
            row["agent_state"] = _text(state) or "ready"
            row["stale"] = False
            self._persist()
            response = dict(row)
            response.pop("token_hash", None)
            return response

    def metrics(self, device_id: str, values: Mapping[str, Any], *, token: str, observed_at: float | None = None) -> dict[str, Any]:
        key = _text(device_id)
        if not isinstance(values, Mapping):
            raise ValueError("metrics must be an object")
        with self._lock:
            row = self._workers.get(key)
            if row is None:
                raise KeyError(key)
            if not self._token_matches(_text(row.get("token_hash")), token):
                raise PermissionError("registration token is invalid")
            row["metrics"] = {str(k): v for k, v in values.items()}
            row["metrics_observed_at"] = float(observed_at if observed_at is not None else _now())
            # A metrics sample is also a liveness signal. Mobile workers send
            # samples periodically instead of a separate heartbeat; keep the
            # registry fresh while that authenticated stream is healthy.
            row["last_heartbeat_at"] = row["metrics_observed_at"]
            row["agent_state"] = _text(values.get("worker_state")) or row.get("agent_state") or "ready"
            row["stale"] = False
            self._persist()
            response = dict(row)
            response.pop("token_hash", None)
            return response

    def unregister(self, device_id: str, *, token: str) -> dict[str, Any]:
        key = _text(device_id)
        with self._lock:
            row = self._workers.get(key)
            if row is None:
                raise KeyError(key)
            if not self._token_matches(_text(row.get("token_hash")), token):
                raise PermissionError("registration token is invalid")
            row["agent_state"] = "offline"
            row["stale"] = True
            self._persist()
            response = dict(row)
            response.pop("token_hash", None)
            return response

    def expire_stale(self, *, now: float | None = None) -> list[dict[str, Any]]:
        current = float(now if now is not None else _now())
        expired: list[dict[str, Any]] = []
        with self._lock:
            for row in self._workers.values():
                last = row.get("last_heartbeat_at")
                stale = not isinstance(last, (int, float)) or current - float(last) > self.heartbeat_ttl_s
                if stale and not row.get("stale"):
                    row["stale"] = True
                    row["agent_state"] = "stale"
                    expired.append(dict(row))
            if expired:
                self._persist()
        return expired

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = []
            for row in self._workers.values():
                public = dict(row)
                public.pop("token_hash", None)
                rows.append(public)
            return rows
