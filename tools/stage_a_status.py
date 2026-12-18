"""Read and validate coordinator state published by the running dashboard."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from stage_a_common import EXPECTED_DEVICE, EXPECTED_RPC, normalize_device_csv, normalize_rpc_list
from http_support import dashboard_ssl_context


DEFAULT_DASHBOARD_URL = os.environ.get(
    "DASHBOARD_URL", "http://127.0.0.1:8787"
).rstrip("/")
_SERVING_WORKER_STATES = {"READY", "COMPUTING"}


class DashboardStatusError(RuntimeError):
    """Dashboard state is unavailable or cannot establish coordinator health."""


def fetch_dashboard_state(
    dashboard_url: str = DEFAULT_DASHBOARD_URL,
    *,
    timeout: float = 5,
) -> dict[str, Any]:
    """Fetch one state snapshot from the dashboard process, not this process."""
    url = f"{dashboard_url.rstrip('/')}/api/state"
    try:
        context = dashboard_ssl_context(url)
        kwargs = {"context": context} if context is not None else {}
        with urllib.request.urlopen(url, timeout=timeout, **kwargs) as response:
            if response.status != 200:
                raise DashboardStatusError(
                    f"dashboard API status unavailable: GET {url} returned HTTP "
                    f"{response.status}"
                )
            state = json.loads(response.read().decode("utf-8", errors="replace"))
    except DashboardStatusError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        raise DashboardStatusError(
            f"dashboard API status unavailable at {url}: {exc}; "
            "coordinator state is unknown, not evidence of a server crash"
        ) from exc
    if not isinstance(state, dict):
        raise DashboardStatusError(
            "dashboard API status unavailable: /api/state returned a non-object response"
        )
    return state


def validate_dashboard_status(
    state: dict[str, Any],
    *,
    expected_rpc: str = EXPECTED_RPC,
    expected_device: str = EXPECTED_DEVICE,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate the dashboard's coordinator, worker, and exposed placement state."""
    reasons: list[str] = []
    llama = state.get("llama")
    if not isinstance(llama, dict):
        return False, ["dashboard API response is missing llama coordinator status"], {
            "coordinator": None,
            "workers": state.get("workers_status"),
            "placement_check": "unavailable",
        }

    pid = llama.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        reasons.append(
            "dashboard does not expose a real coordinator PID "
            "(external/orphan coordinator cannot be verified)"
        )
    if not llama.get("running"):
        reasons.append("dashboard reports coordinator not running")
    if not llama.get("ready") or not llama.get("healthy"):
        reasons.append("dashboard reports coordinator not ready/healthy")

    expected_endpoints = normalize_rpc_list(expected_rpc)
    actual_endpoints = normalize_rpc_list(llama.get("rpc"))
    if actual_endpoints != expected_endpoints:
        reasons.append(
            f"active RPC endpoint mismatch: expected {expected_endpoints!r}, "
            f"dashboard reports {actual_endpoints!r}"
        )

    worker_rows = state.get("workers_status")
    if not isinstance(worker_rows, list):
        reasons.append("dashboard does not expose RPC worker status")
        worker_rows = []
    worker_by_endpoint = {
        str(row.get("endpoint") or "").strip(): row
        for row in worker_rows
        if isinstance(row, dict) and row.get("endpoint")
    }
    for endpoint in expected_endpoints:
        worker = worker_by_endpoint.get(endpoint)
        if worker is None:
            reasons.append(f"dashboard has no worker status for RPC endpoint {endpoint}")
            continue
        worker_state = str(worker.get("state") or "").upper()
        if worker_state not in _SERVING_WORKER_STATES:
            reasons.append(
                f"RPC worker {endpoint} is not active: dashboard state {worker_state or 'unknown'}"
            )

    expected_devices = normalize_device_csv(expected_device)
    placement = llama.get("placement")
    if isinstance(placement, dict):
        devices = placement.get("predicted_devices") or placement.get("devices") or []
        device_ids = [
            str(item.get("id") or "").strip() if isinstance(item, dict) else str(item).strip()
            for item in devices
        ]
        device_ids = [device for device in device_ids if device]
        if device_ids != expected_devices:
            reasons.append(
                f"dashboard placement device order mismatch: expected {expected_devices!r}, "
                f"got {device_ids!r}"
            )
    else:
        reasons.append("dashboard does not expose predicted device placement")

    actual_allocation = llama.get("actual_allocation") or llama.get("actual")
    actual_devices = (
        actual_allocation.get("devices")
        if isinstance(actual_allocation, dict)
        else None
    )
    actual_device_ids = [
        str(item.get("id") or "").strip() if isinstance(item, dict) else ""
        for item in (actual_devices if isinstance(actual_devices, list) else [])
    ]
    if actual_device_ids != expected_devices:
        reasons.append(
            f"dashboard actual allocation device order mismatch: expected "
            f"{expected_devices!r}, got {actual_device_ids!r}"
        )

    placement_match = llama.get("placement_match")
    if placement_match is False:
        reasons.append("dashboard reports actual layer placement does not match the plan")
        placement_check = "mismatch"
    elif placement_match is True:
        placement_check = "match"
    else:
        reasons.append("dashboard cannot verify actual layer placement")
        placement_check = "unverified"

    placement_verification = llama.get("placement_verification")
    if placement_verification != "runtime_verified":
        reasons.append("dashboard placement evidence is not runtime verified")

    detail = {
        "coordinator": {
            "pid": pid,
            "running": llama.get("running"),
            "ready": llama.get("ready"),
            "healthy": llama.get("healthy"),
            "model": llama.get("model"),
            "rpc": actual_endpoints,
        },
        "workers": worker_rows,
        "placement_check": placement_check,
        "placement_verification": placement_verification,
        "placement": placement,
        "actual_allocation": actual_allocation,
    }
    return not reasons, reasons, detail
