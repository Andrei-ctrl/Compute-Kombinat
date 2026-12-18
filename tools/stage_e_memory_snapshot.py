#!/usr/bin/env python3
"""Export a validated Stage E memory-pool snapshot from the local dashboard."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import ipaddress
import json
import math
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Sequence

from http_support import dashboard_ssl_context


DEFAULT_DASHBOARD_URL = "http://127.0.0.1:8787"
DEFAULT_MAX_AGE_SECONDS = 120.0
POOL_FIELDS = (
    "name",
    "kind",
    "total_mib",
    "free_mib",
    "host",
    "device_id",
    "shared_group",
)
_MOBILE_KINDS = {"phone", "unified"}
_POOL_KIND_MAP = {
    "cpu_ram": "cpu_ram",
    "vram": "vram",
    "unified": "unified",
    "phone": "unified",
    "gpu": "vram",
}


class SnapshotError(RuntimeError):
    """Dashboard state cannot produce a trustworthy memory snapshot."""


def _dashboard_url(raw: str) -> str:
    parsed = urllib.parse.urlsplit(raw)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise SnapshotError("dashboard URL must be a plain local HTTP origin")
    hostname = (parsed.hostname or "").rstrip(".").lower()
    try:
        loopback = hostname == "localhost" or ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise SnapshotError("dashboard URL must use a loopback host; remote hosts are refused")
    try:
        port = parsed.port
    except ValueError as exc:
        raise SnapshotError(f"invalid dashboard URL port: {exc}") from exc
    if port is not None and not 1 <= port <= 65535:
        raise SnapshotError("dashboard URL port must be between 1 and 65535")
    return f"{parsed.scheme}://{parsed.netloc}"


def fetch_dashboard_state(dashboard_url: str, *, timeout: float = 5.0) -> dict[str, Any]:
    """Read only the local dashboard's state endpoint; never contact pool hosts."""
    origin = _dashboard_url(dashboard_url)
    url = f"{origin}/api/state"
    try:
        context = dashboard_ssl_context(url)
        kwargs = {"context": context} if context is not None else {}
        with urllib.request.urlopen(url, timeout=timeout, **kwargs) as response:
            if response.status != 200:
                raise SnapshotError(f"dashboard GET /api/state returned HTTP {response.status}")
            state = json.loads(response.read().decode("utf-8"))
    except SnapshotError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"cannot read local dashboard state at {url}: {exc}") from exc
    if not isinstance(state, dict):
        raise SnapshotError("dashboard /api/state response must be a JSON object")
    return state


def _parse_observed_at(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise SnapshotError("dashboard state is missing memory_observed_at")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise SnapshotError("dashboard memory_observed_at is not a valid ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SnapshotError("dashboard memory_observed_at must include a timezone")
    return parsed.astimezone(timezone.utc)


def _age_seconds(observed_at: datetime, now: datetime, max_age_seconds: float) -> float:
    age = (now.astimezone(timezone.utc) - observed_at).total_seconds()
    if age < 0:
        raise SnapshotError("dashboard memory observation timestamp is in the future")
    if age > max_age_seconds:
        raise SnapshotError(
            f"dashboard memory data are stale ({age:.1f}s old; limit {max_age_seconds:g}s)"
        )
    return age


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SnapshotError(f"{label} must be a measured number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise SnapshotError(f"{label} must be finite and non-negative")
    return result


def _endpoint_host(endpoint: Any) -> str:
    if not isinstance(endpoint, str) or not endpoint.strip():
        raise SnapshotError("pool endpoint identity is missing")
    host, separator, raw_port = endpoint.strip().rpartition(":")
    if not separator or not host or not raw_port.isdigit():
        raise SnapshotError(f"invalid pool endpoint identity: {endpoint!r}")
    port = int(raw_port)
    if not 1 <= port <= 65535:
        raise SnapshotError(f"invalid pool endpoint port: {endpoint!r}")
    return host.strip("[]")


def _preflight_kind(kind: str) -> str:
    normalized = _POOL_KIND_MAP.get(kind)
    if normalized:
        return normalized
    if kind.endswith("-gpu"):
        return "vram"
    if kind.endswith("-cpu"):
        return "cpu_ram"
    raise SnapshotError(f"dashboard pool kind {kind!r} has no Stage E pool mapping")


def _validate_pool_rows(state: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accounting = state.get("memory_accounting")
    rows = accounting.get("endpoints") if isinstance(accounting, dict) else None
    rpc_rows = state.get("rpc")
    if not isinstance(rows, list) or not rows:
        raise SnapshotError("dashboard state is missing memory_accounting.endpoints")
    if not isinstance(rpc_rows, list) or not rpc_rows:
        raise SnapshotError("dashboard state is missing measured RPC device rows")
    if any(not isinstance(row, dict) for row in rows):
        raise SnapshotError("memory_accounting.endpoints contains a non-object row")
    if any(not isinstance(row, dict) for row in rpc_rows):
        raise SnapshotError("dashboard rpc contains a non-object row")
    return rows, rpc_rows


def _matching_rpc_row(
    pool: dict[str, Any], rpc_rows: list[dict[str, Any]], used: set[int]
) -> tuple[int, dict[str, Any]]:
    endpoint = pool.get("endpoint")
    total = pool.get("physical_total_mib")
    free = pool.get("reported_free_mib")
    matches = [
        (index, row)
        for index, row in enumerate(rpc_rows)
        if index not in used
        and row.get("endpoint") == endpoint
        and row.get("total_mib") == total
        and row.get("free_mib") == free
    ]
    if len(matches) != 1:
        raise SnapshotError(
            f"pool {endpoint!r} cannot be matched uniquely to its measured RPC source row"
        )
    return matches[0]


def build_snapshot(
    state: dict[str, Any],
    *,
    selected_endpoints: Sequence[str] = (),
    allow_estimated: bool = False,
    max_age_seconds: float = DEFAULT_MAX_AGE_SECONDS,
    now: datetime | None = None,
    source_url: str = DEFAULT_DASHBOARD_URL,
) -> dict[str, Any]:
    """Validate dashboard memory state and emit stage_e_preflight's pools schema."""
    if not math.isfinite(max_age_seconds) or max_age_seconds <= 0:
        raise SnapshotError("max age must be a finite number greater than zero")
    origin = _dashboard_url(source_url)
    observed = _parse_observed_at(state.get("memory_observed_at"))
    collected = now or datetime.now(timezone.utc)
    if collected.tzinfo is None or collected.utcoffset() is None:
        raise SnapshotError("collection clock must be timezone-aware")
    age = _age_seconds(observed, collected, max_age_seconds)
    rows, rpc_rows = _validate_pool_rows(state)

    selected = [str(endpoint).strip() for endpoint in selected_endpoints]
    if len(selected) != len(set(selected)) or any(not endpoint for endpoint in selected):
        raise SnapshotError("selected endpoints must be non-empty and unique")
    row_endpoints = {str(row.get("endpoint") or "") for row in rows}
    if selected:
        missing = sorted(set(selected) - row_endpoints)
        if missing:
            raise SnapshotError(f"selected endpoint(s) are missing from dashboard state: {missing}")
        candidates = [row for row in rows if row.get("endpoint") in set(selected)]
    else:
        candidates = rows

    if not candidates:
        raise SnapshotError("no memory pools were selected")

    pools: list[dict[str, Any]] = []
    used_rpc: set[int] = set()
    for row in candidates:
        endpoint = row.get("endpoint")
        host = _endpoint_host(endpoint)
        kind = row.get("kind")
        if not isinstance(kind, str) or not kind.strip():
            raise SnapshotError(f"pool {endpoint!r} is missing its kind")
        kind = kind.strip()
        unexpected = kind in _MOBILE_KINDS or kind.startswith("extra-")
        explicitly_selected = endpoint in selected
        if unexpected and not explicitly_selected:
            raise SnapshotError(
                f"pool {endpoint!r} ({kind}) is mobile or unexpected; "
                "select it explicitly with --select-endpoint"
            )
        if row.get("deployable") is not True:
            reason = row.get("excluded_reason") or "not marked deployable"
            raise SnapshotError(f"pool {endpoint!r} is not deployable: {reason}")

        rpc_index, rpc = _matching_rpc_row(row, rpc_rows, used_rpc)
        used_rpc.add(rpc_index)
        memory_source = rpc.get("memory_source")
        if not isinstance(memory_source, str) or not memory_source.strip():
            raise SnapshotError(f"pool {endpoint!r} is missing its memory source")
        memory_source = memory_source.strip()
        if memory_source not in {"rpc_free", "estimated_available"}:
            raise SnapshotError(
                f"pool {endpoint!r} has an unsupported memory source: {memory_source}"
            )
        if memory_source != "rpc_free" and not allow_estimated:
            raise SnapshotError(
                f"pool {endpoint!r} uses estimated memory ({memory_source}); "
                "measured free memory is required"
            )
        if rpc.get("free_mib_raw") is not None and not allow_estimated:
            raise SnapshotError(
                f"pool {endpoint!r} includes estimated free memory; "
                "measured free memory is required"
            )

        total = _number(row.get("physical_total_mib"), f"pool {endpoint!r} total_mib")
        free = _number(row.get("reported_free_mib"), f"pool {endpoint!r} free_mib")
        if total <= 0 or free > total:
            raise SnapshotError(f"pool {endpoint!r} has missing or inconsistent memory values")
        device_id = rpc.get("id")
        if not isinstance(device_id, str) or not device_id.strip():
            raise SnapshotError(f"pool {endpoint!r} is missing its device ID")
        shared_group = row.get("shared_group")
        if not isinstance(shared_group, str):
            raise SnapshotError(f"pool {endpoint!r} is missing its shared-memory grouping")
        pool_name = rpc.get("name") or f"{host}-{device_id}"
        if not isinstance(pool_name, str) or not pool_name.strip():
            raise SnapshotError(f"pool {endpoint!r} has an invalid name")

        pools.append({
            "name": pool_name.strip(),
            "kind": _preflight_kind(kind),
            "source_kind": kind,
            "total_mib": total,
            "free_mib": free,
            "host": host,
            "device_id": device_id.strip(),
            "shared_group": shared_group,
            "endpoint": endpoint,
            "source": f"dashboard.rpc.{memory_source}",
            "observed_at": observed.isoformat(),
            "freshness": {
                "status": "fresh",
                "age_seconds": round(age, 3),
                "max_age_seconds": max_age_seconds,
            },
            "explicitly_selected": explicitly_selected,
        })

    return {
        "schema": "stage_e_pools_v1",
        "source": {
            "type": "local_dashboard_api",
            "url": f"{origin}/api/state",
        },
        "observed_at": observed.isoformat(),
        "collected_at": collected.astimezone(timezone.utc).isoformat(),
        "freshness": {
            "status": "fresh",
            "age_seconds": round(age, 3),
            "max_age_seconds": max_age_seconds,
        },
        "pools": pools,
    }


def _positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export measured Stage E memory pools from the local dashboard. "
            "Reads only loopback /api/state; does not probe pool hosts, mutate "
            "configuration, load a model, or start inference."
        )
    )
    parser.add_argument("--output", required=True, help="path for the pools JSON export")
    parser.add_argument(
        "--dashboard-url",
        default=DEFAULT_DASHBOARD_URL,
        help=f"local dashboard origin only (default: {DEFAULT_DASHBOARD_URL})",
    )
    parser.add_argument(
        "--max-age-seconds",
        type=_positive_float,
        default=DEFAULT_MAX_AGE_SECONDS,
        help=f"maximum memory observation age (default: {DEFAULT_MAX_AGE_SECONDS:g})",
    )
    parser.add_argument(
        "--select-endpoint",
        action="append",
        default=[],
        help="explicitly include pools from this endpoint; may be repeated",
    )
    parser.add_argument(
        "--allow-estimated",
        action="store_true",
        help="explicitly allow estimated free-memory values",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        origin = _dashboard_url(args.dashboard_url)
        state = fetch_dashboard_state(origin)
        snapshot = build_snapshot(
            state,
            selected_endpoints=args.select_endpoint,
            allow_estimated=args.allow_estimated,
            max_age_seconds=args.max_age_seconds,
            source_url=origin,
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(snapshot, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, SnapshotError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps({
        "ok": True,
        "output": str(output),
        "pool_count": len(snapshot["pools"]),
        "observed_at": snapshot["observed_at"],
        "freshness": snapshot["freshness"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
