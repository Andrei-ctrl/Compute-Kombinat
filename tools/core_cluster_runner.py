#!/usr/bin/env python3
"""Strict, read-only core-cluster verification and fail-closed recovery hooks.

The verifier only GETs the dashboard's ``/api/state`` endpoint. It never
contacts RPC workers or the model server directly.

The JSON config must explicitly provide:

* ``dashboard_url``
* ``coordinator``: ``host``, ``port``, and the expected ``pid``
* ordered ``core_rpc_endpoints``
* ``model``: exact ``name`` and ``path``
* ordered ``device_order`` and exact ``actual_placement`` rows (``id``,
  ``layers``)

Recovery is separate and disabled unless both ``recovery.enabled: true`` and
the ``--enable-recovery --recover`` flags are supplied. A recovery config must
also explicitly provide ``adapter_name``, ``target_host``, ``binary_path``,
``model_path``, ``core_rpc_endpoints``, ``device_mapping``,
``expected_placement``, ``rollback_model_path``, and ``rollback_placement``.
Paths, host/binary selection, device mapping, and placement are operator facts;
this tool does not infer them. No production control adapter is implemented.
The adapter interface exists for isolated mock qualification and future
operator-owned integration; the CLI always fails closed rather than mutating
anything.

The dashboard snapshot must report ``orphan: false`` and the configured PID.
In this repository, ``orphan`` is set when the dashboard adopts a healthy
external server; the runner uses that dashboard-reported ownership signal and
does not infer ownership from a PID alone.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Callable, Mapping, Protocol, Sequence

from http_support import dashboard_ssl_context


SERVING_WORKER_STATES = frozenset({"READY", "COMPUTING"})
MAX_RECOVERY_ATTEMPTS = 1


class PreflightError(ValueError):
    """Configuration or dashboard state cannot establish a safe preflight."""


class RecoveryError(RuntimeError):
    """A guarded recovery attempt failed or could not be verified."""


class ControlAdapter(Protocol):
    """Operator-supplied side effects; never implemented by this runner."""

    def snapshot(self, config: Mapping[str, Any]) -> Any:
        """Capture the pre-recovery state needed for rollback."""

    def recover(
        self, config: Mapping[str, Any], *, max_attempts: int
    ) -> Mapping[str, Any]:
        """Apply one bounded recovery attempt."""

    def restore(self, config: Mapping[str, Any], snapshot: Any) -> Mapping[str, Any]:
        """Restore the captured state after failed recovery verification."""


class UnimplementedControlAdapter:
    """Default adapter: explicitly refuses all control operations."""

    def snapshot(self, config: Mapping[str, Any]) -> Any:
        raise NotImplementedError("no production control adapter is implemented")

    def recover(
        self, config: Mapping[str, Any], *, max_attempts: int
    ) -> Mapping[str, Any]:
        raise NotImplementedError("no production control adapter is implemented")

    def restore(self, config: Mapping[str, Any], snapshot: Any) -> Mapping[str, Any]:
        raise NotImplementedError("no production control adapter is implemented")


def load_control_adapter(spec: str, config: Mapping[str, Any]) -> ControlAdapter:
    """Load an explicitly named operator adapter without shell execution.

    The adapter is intentionally opt-in. ``spec`` must be ``module:factory``
    and the factory receives the validated recovery configuration. This keeps
    process control outside the verifier while making the production hook
    testable and deployable by an operator-owned module.
    """
    if not isinstance(spec, str) or ":" not in spec:
        raise PreflightError("adapter must use module:factory syntax")
    module_name, factory_name = spec.split(":", 1)
    if not module_name or not factory_name or "." not in module_name:
        raise PreflightError("adapter must use a qualified module:factory name")
    try:
        module = importlib.import_module(module_name)
        factory = getattr(module, factory_name)
    except (ImportError, AttributeError) as exc:
        raise PreflightError(f"cannot load recovery adapter {spec}: {exc}") from exc
    if not callable(factory):
        raise PreflightError(f"recovery adapter factory is not callable: {spec}")
    adapter = factory(config)
    for method in ("snapshot", "recover", "restore"):
        if not callable(getattr(adapter, method, None)):
            raise PreflightError(f"recovery adapter lacks callable {method}()")
    return adapter

def _required_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PreflightError(f"{field} must be a non-empty string")
    if value != value.strip():
        raise PreflightError(f"{field} must not have leading or trailing whitespace")
    return value


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise PreflightError(f"{field} must be a positive integer")
    return value


def _ordered_strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise PreflightError(f"{field} must be a non-empty ordered array")
    result = [_required_string(item, f"{field}[{index}]") for index, item in enumerate(value)]
    if len(set(result)) != len(result):
        raise PreflightError(f"{field} must not contain duplicates")
    return result


def _validate_endpoint(endpoint: str, field: str) -> None:
    host, separator, raw_port = endpoint.rpartition(":")
    if not separator or not host or not raw_port.isdigit() or any(ch.isspace() for ch in endpoint):
        raise PreflightError(f"{field} must be an explicit host:port endpoint")
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        raise PreflightError(f"{field} IPv6 hosts must be bracketed")
    port = int(raw_port)
    if port < 1 or port > 65535:
        raise PreflightError(f"{field} port must be between 1 and 65535")


def _placement_rows(value: Any, field: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise PreflightError(f"{field} must be a non-empty ordered array")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(value):
        prefix = f"{field}[{index}]"
        if not isinstance(row, dict):
            raise PreflightError(f"{prefix} must be an object")
        device_id = _required_string(row.get("id"), f"{prefix}.id")
        layers = row.get("layers")
        if isinstance(layers, bool) or not isinstance(layers, int) or layers <= 0:
            raise PreflightError(f"{prefix}.layers must be a positive integer")
        if device_id in seen:
            raise PreflightError(f"{field} must not contain duplicate device ids")
        seen.add(device_id)
        rows.append({"id": device_id, "layers": layers})
    return rows


def validate_config(config: Any) -> dict[str, Any]:
    """Validate explicit expected topology; do not supply inferred defaults."""
    if not isinstance(config, dict):
        raise PreflightError("config must be a JSON object")
    dashboard_url = _required_string(config.get("dashboard_url"), "dashboard_url")
    parsed = urllib.parse.urlsplit(dashboard_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise PreflightError("dashboard_url must be an http(s) base URL without credentials/query")
    if parsed.path not in ("", "/"):
        raise PreflightError("dashboard_url must be a base URL without a path")

    coordinator = config.get("coordinator")
    if not isinstance(coordinator, dict):
        raise PreflightError("coordinator must be an object")
    host = _required_string(coordinator.get("host"), "coordinator.host")
    port = _positive_int(coordinator.get("port"), "coordinator.port")
    if port > 65535:
        raise PreflightError("coordinator.port must be <= 65535")
    _validate_endpoint(f"{host}:{port}", "coordinator.host")
    pid = _positive_int(coordinator.get("pid"), "coordinator.pid")

    endpoints = _ordered_strings(config.get("core_rpc_endpoints"), "core_rpc_endpoints")
    for index, endpoint in enumerate(endpoints):
        _validate_endpoint(endpoint, f"core_rpc_endpoints[{index}]")
    model = config.get("model")
    if not isinstance(model, dict):
        raise PreflightError("model must be an object")
    model_name = _required_string(model.get("name"), "model.name")
    model_path = _required_string(model.get("path"), "model.path")
    devices = _ordered_strings(config.get("device_order"), "device_order")
    placement = _placement_rows(config.get("actual_placement"), "actual_placement")
    if [row["id"] for row in placement] != devices:
        raise PreflightError("actual_placement ids must exactly match device_order")

    return {
        "dashboard_url": dashboard_url.rstrip("/"),
        "coordinator": {"host": host, "port": port, "pid": pid},
        "core_rpc_endpoints": endpoints,
        "model": {"name": model_name, "path": model_path},
        "device_order": devices,
        "actual_placement": placement,
    }


def _normalize_model_path(value: str) -> str:
    return value.replace("\\", "/").rstrip("/").casefold()


def _rpc_list(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _device_ids(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    ids: list[str] = []
    for item in value:
        if isinstance(item, dict):
            device_id = item.get("id")
        else:
            device_id = item
        if not isinstance(device_id, str) or not device_id.strip():
            return []
        ids.append(device_id.strip())
    return ids


def _actual_placement(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, dict) or not isinstance(value.get("devices"), list):
        return []
    rows: list[dict[str, Any]] = []
    for item in value["devices"]:
        if not isinstance(item, dict):
            return []
        device_id = item.get("id")
        layers = item.get("layers")
        if (
            not isinstance(device_id, str)
            or not device_id.strip()
            or isinstance(layers, bool)
            or not isinstance(layers, int)
            or layers <= 0
        ):
            return []
        rows.append({"id": device_id.strip(), "layers": layers})
    return rows


def validate_snapshot(state: Any, config: Any) -> dict[str, Any]:
    """Return a strict verdict for one dashboard state snapshot."""
    expected = validate_config(config)
    reasons: list[str] = []
    if not isinstance(state, dict):
        return {"ok": False, "reasons": ["dashboard state must be an object"]}

    llama = state.get("llama")
    if not isinstance(llama, dict):
        return {"ok": False, "reasons": ["dashboard state has no coordinator status"]}

    coordinator = expected["coordinator"]
    pid = llama.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        reasons.append("dashboard does not report a positive coordinator PID")
    elif pid != coordinator["pid"]:
        reasons.append(
            f"coordinator PID mismatch: expected {coordinator['pid']}, got {pid}"
        )
    if llama.get("orphan") is not False:
        reasons.append("coordinator ownership is not verified as dashboard-managed")
    owner = "dashboard-managed" if llama.get("orphan") is False else None
    if llama.get("host") != coordinator["host"]:
        reasons.append(
            f"coordinator host mismatch: expected {coordinator['host']!r}, "
            f"got {llama.get('host')!r}"
        )
    status_port = llama.get("port")
    if (
        isinstance(status_port, bool)
        or not isinstance(status_port, int)
        or status_port != coordinator["port"]
    ):
        reasons.append(
            f"coordinator port mismatch: expected {coordinator['port']}, "
            f"got {llama.get('port')!r}"
        )
    for field in ("running", "ready", "healthy"):
        if llama.get(field) is not True:
            reasons.append(f"coordinator is not {field}")

    expected_endpoints = expected["core_rpc_endpoints"]
    actual_endpoints = _rpc_list(llama.get("rpc"))
    if actual_endpoints != expected_endpoints:
        reasons.append(
            f"active RPC endpoint order mismatch: expected {expected_endpoints!r}, "
            f"got {actual_endpoints!r}"
        )

    workers = state.get("workers_status")
    if not isinstance(workers, list):
        reasons.append("dashboard does not expose worker readiness")
        workers = []
    by_endpoint: dict[str, dict[str, Any]] = {}
    duplicate_workers: set[str] = set()
    for row in workers:
        if isinstance(row, dict) and isinstance(row.get("endpoint"), str):
            endpoint = row["endpoint"].strip()
            if endpoint in by_endpoint:
                duplicate_workers.add(endpoint)
            by_endpoint[endpoint] = row
    for endpoint in expected_endpoints:
        if endpoint in duplicate_workers:
            reasons.append(f"dashboard has duplicate worker status for {endpoint}")
            continue
        worker = by_endpoint.get(endpoint)
        if worker is None:
            reasons.append(f"dashboard has no worker status for {endpoint}")
        elif str(worker.get("state") or "").upper() not in SERVING_WORKER_STATES:
            reasons.append(
                f"worker {endpoint} is not ready: {worker.get('state') or 'unknown'}"
            )

    model = expected["model"]
    model_info = llama.get("model_info")
    if not isinstance(model_info, dict):
        reasons.append("dashboard does not expose loaded model identity")
    else:
        actual_path = model_info.get("path")
        if not isinstance(actual_path, str) or _normalize_model_path(actual_path) != _normalize_model_path(model["path"]):
            reasons.append(
                f"loaded model path mismatch: expected {model['path']!r}, got {actual_path!r}"
            )
    if llama.get("model") != model["name"]:
        reasons.append(
            f"loaded model name mismatch: expected {model['name']!r}, "
            f"got {llama.get('model')!r}"
        )

    placement = llama.get("placement")
    predicted_devices = []
    if isinstance(placement, dict):
        predicted_devices = placement.get("predicted_devices") or placement.get("devices") or []
    expected_devices = expected["device_order"]
    if _device_ids(predicted_devices) != expected_devices:
        reasons.append(
            f"predicted device order mismatch: expected {expected_devices!r}, "
            f"got {_device_ids(predicted_devices)!r}"
        )
    actual = llama.get("actual") or llama.get("actual_allocation")
    actual_rows = _actual_placement(actual)
    if actual_rows != expected["actual_placement"]:
        reasons.append(
            "actual layer placement mismatch or unavailable: "
            f"expected {expected['actual_placement']!r}, got {actual_rows!r}"
        )
    if llama.get("placement_match") is not True:
        reasons.append("dashboard does not confirm actual placement matches prediction")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "coordinator": {
            "host": llama.get("host"),
            "port": llama.get("port"),
            "pid": pid,
            "owner": owner,
            "orphan": llama.get("orphan"),
        },
        "rpc_endpoints": actual_endpoints,
        "model": model_info,
        "actual_placement": actual_rows,
    }


def fetch_dashboard_state(dashboard_url: str, *, timeout: float = 5.0) -> dict[str, Any]:
    """GET one dashboard state document; this function has no mutation routes."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise PreflightError("timeout must be a finite positive number")
    if not math.isfinite(float(timeout)) or timeout <= 0:
        raise PreflightError("timeout must be a finite positive number")
    parsed = urllib.parse.urlsplit(dashboard_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise PreflightError("dashboard_url must be an http(s) URL")
    url = f"{dashboard_url.rstrip('/')}/api/state"
    request = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        context = dashboard_ssl_context(url)
        kwargs = {"context": context} if context is not None else {}
        with urllib.request.urlopen(request, timeout=float(timeout), **kwargs) as response:
            if response.status != 200:
                raise PreflightError(f"dashboard state returned HTTP {response.status}")
            state = json.loads(response.read().decode("utf-8"))
    except PreflightError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PreflightError(f"dashboard state unavailable at {url}: {exc}") from exc
    if not isinstance(state, dict):
        raise PreflightError("dashboard /api/state response must be a JSON object")
    return state


def validate_recovery_config(
    recovery: Any, core_rpc_endpoints: Sequence[str]
) -> dict[str, Any]:
    """Require explicit operator recovery and rollback facts; infer nothing."""
    if not isinstance(recovery, dict) or recovery.get("enabled") is not True:
        raise RecoveryError("recovery.enabled must be explicitly true")
    required_strings = (
        "adapter_name",
        "target_host",
        "binary_path",
        "model_path",
        "rollback_model_path",
    )
    result: dict[str, Any] = {"enabled": True}
    for field in required_strings:
        result[field] = _required_string(recovery.get(field), f"recovery.{field}")
    for field in ("binary_path", "model_path", "rollback_model_path"):
        raw_path = result[field]
        if not (
            PureWindowsPath(raw_path).is_absolute()
            or PurePosixPath(raw_path).is_absolute()
        ):
            raise RecoveryError(f"recovery.{field} must be an absolute operator-supplied path")
    endpoints = _ordered_strings(
        recovery.get("core_rpc_endpoints"), "recovery.core_rpc_endpoints"
    )
    for index, endpoint in enumerate(endpoints):
        _validate_endpoint(endpoint, f"recovery.core_rpc_endpoints[{index}]")
    if list(core_rpc_endpoints) != endpoints:
        raise RecoveryError("recovery.core_rpc_endpoints must exactly match the verified core")
    mapping = recovery.get("device_mapping")
    if not isinstance(mapping, list) or not mapping:
        raise RecoveryError("recovery.device_mapping must be an explicit non-empty array")
    clean_mapping: list[dict[str, str]] = []
    for index, item in enumerate(mapping):
        if not isinstance(item, dict):
            raise RecoveryError(f"recovery.device_mapping[{index}] must be an object")
        clean_mapping.append({
            "device_id": _required_string(
                item.get("device_id"), f"recovery.device_mapping[{index}].device_id"
            ),
            "endpoint": _required_string(
                item.get("endpoint"), f"recovery.device_mapping[{index}].endpoint"
            ),
            "backend_device": _required_string(
                item.get("backend_device"), f"recovery.device_mapping[{index}].backend_device"
            ),
        })
    if len({row["device_id"] for row in clean_mapping}) != len(clean_mapping):
        raise RecoveryError("recovery.device_mapping must not repeat device_id values")
    if any(row["endpoint"] not in endpoints for row in clean_mapping):
        raise RecoveryError("every recovery device_mapping endpoint must be a core endpoint")
    result["core_rpc_endpoints"] = endpoints
    result["device_mapping"] = clean_mapping
    result["expected_placement"] = _placement_rows(
        recovery.get("expected_placement"), "recovery.expected_placement"
    )
    result["rollback_placement"] = _placement_rows(
        recovery.get("rollback_placement"), "recovery.rollback_placement"
    )
    mapping_ids = [row["device_id"] for row in clean_mapping]
    expected_ids = [row["id"] for row in result["expected_placement"]]
    rollback_ids = [row["id"] for row in result["rollback_placement"]]
    if mapping_ids != expected_ids:
        raise RecoveryError(
            "recovery.device_mapping ids must exactly match expected_placement order"
        )
    if set(mapping_ids) != set(rollback_ids):
        raise RecoveryError(
            "recovery.device_mapping must explicitly cover rollback_placement devices"
        )
    return result


def run_bounded_recovery(
    config: Mapping[str, Any],
    preflight: Mapping[str, Any],
    adapter: ControlAdapter | None,
    verify: Callable[[], Mapping[str, Any]] | None,
    *,
    enable_recovery: bool,
    recover: bool,
) -> dict[str, Any]:
    """Run at most one adapter action; restore once if verification fails."""
    if not (enable_recovery and recover):
        return {"ok": False, "state": "disabled", "reason": "explicit recovery flags are required"}
    if preflight.get("ok") is not True:
        return {"ok": False, "state": "rejected", "reason": "strict preflight did not pass"}
    try:
        recovery_config = validate_recovery_config(
            config.get("recovery"), config["core_rpc_endpoints"]
        )
    except (KeyError, PreflightError, RecoveryError) as exc:
        return {"ok": False, "state": "rejected", "reason": str(exc)}
    if adapter is None:
        return {
            "ok": False,
            "state": "unimplemented",
            "reason": "no operator control adapter is installed; no action was taken",
        }
    if verify is None:
        return {"ok": False, "state": "rejected", "reason": "a read-only post-recovery verifier is required"}

    try:
        snapshot = adapter.snapshot(recovery_config)
    except Exception as exc:
        return {"ok": False, "state": "snapshot_failed", "reason": str(exc)}

    try:
        action = adapter.recover(recovery_config, max_attempts=MAX_RECOVERY_ATTEMPTS)
        if not isinstance(action, Mapping) or action.get("ok") is not True:
            raise RecoveryError("adapter did not confirm recovery success")
        verdict = verify()
        if not isinstance(verdict, Mapping) or verdict.get("ok") is not True:
            raise RecoveryError("strict post-recovery preflight failed")
        return {"ok": True, "state": "verified", "attempts": 1, "verification": dict(verdict)}
    except Exception as exc:
        recovery_error = str(exc)
        try:
            restored = adapter.restore(recovery_config, snapshot)
            if not isinstance(restored, Mapping) or restored.get("ok") is not True:
                raise RecoveryError("adapter did not confirm rollback")
        except Exception as rollback_exc:
            return {
                "ok": False,
                "state": "rollback_failed",
                "attempts": 1,
                "reason": recovery_error,
                "rollback_error": str(rollback_exc),
            }
        return {
            "ok": False,
            "state": "rolled_back",
            "attempts": 1,
            "reason": recovery_error,
            "rollback": dict(restored),
        }


def _load_config(path: str) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PreflightError(f"cannot load config: {exc}") from exc
    return validate_config(raw)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only verification of the explicit core cluster. Recovery is "
            "unimplemented and remains fail-closed even with opt-in flags."
        )
    )
    parser.add_argument("--config", required=True, help="operator-supplied JSON identity/config")
    parser.add_argument("--timeout", type=float, default=5.0, help="dashboard GET timeout in seconds")
    parser.add_argument("--enable-recovery", action="store_true", help="explicitly authorize recovery scaffolding")
    parser.add_argument("--recover", action="store_true", help="request one bounded recovery attempt")
    parser.add_argument(
        "--adapter",
        help="explicit operator adapter as qualified module:factory; required for recovery action",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.recover and not args.enable_recovery:
        parser.error("--recover requires --enable-recovery")
    try:
        config = _load_config(args.config)
        state = fetch_dashboard_state(config["dashboard_url"], timeout=args.timeout)
        verdict = validate_snapshot(state, config)
    except (OSError, PreflightError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 2
    result: dict[str, Any] = {"ok": verdict["ok"], "preflight": verdict}
    if args.recover:
        adapter = None
        if args.adapter:
            try:
                recovery_config = validate_recovery_config(
                    config.get("recovery"), config["core_rpc_endpoints"]
                )
                adapter = load_control_adapter(args.adapter, recovery_config)
            except (PreflightError, RecoveryError) as exc:
                result["recovery"] = {"ok": False, "state": "rejected", "reason": str(exc)}
                print(json.dumps(result, indent=2, sort_keys=True, default=str))
                return 2
        recovery_result = run_bounded_recovery(
            config,
            verdict,
            adapter=adapter,
            verify=None,
            enable_recovery=args.enable_recovery,
            recover=args.recover,
        )
        result["recovery"] = recovery_result
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if verdict["ok"] and not args.recover else 2


if __name__ == "__main__":
    raise SystemExit(main())
