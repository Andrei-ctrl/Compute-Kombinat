#!/usr/bin/env python3
"""Read-only diagnostics for the dashboard coordinator and its expected RPC workers."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from http_support import dashboard_ssl_context


DEFAULT_DASHBOARD_URL = os.environ.get(
    "DASHBOARD_URL", "http://127.0.0.1:8787"
).rstrip("/")
DEFAULT_RPC_ENDPOINTS = os.environ.get(
    "CLUSTER_RPC_ENDPOINTS", "127.0.0.1:50052,100.119.147.60:50053"
)
DEFAULT_TIMEOUT_S = 2.0
MAX_TIMEOUT_S = 30.0
_GOOD_HANDSHAKE_STATES = {"READY", "COMPUTING"}
_GOOD_MEMBERSHIP_STATES = {
    "INDIVIDUALLYVERIFIED",
    "JOINTLYVERIFIED",
    "INFERENCEQUALIFIED",
    "ACTIVEWORKER",
}
_SENSITIVE_ARGUMENT = re.compile(
    r"(?i)(--?(?:api[-_]?key|token|password|passwd|secret|authorization|auth|cookie)"
    r"\s*(?:=|\s+))([^\s,;]+)"
)
_SENSITIVE_QUERY = re.compile(
    r"(?i)([?&](?:api[-_]?key|token|password|passwd|secret|authorization|auth|cookie)=)"
    r"[^&\s]+"
)
_URL_USERINFO = re.compile(r"(?i)(https?://)[^/@\s]+@")


class DiagnosticError(RuntimeError):
    """A dashboard response could not be read as a state object."""


def redact_text(value: Any) -> str:
    """Remove common credential forms before displaying externally sourced text."""
    text = str(value)
    text = _URL_USERINFO.sub(r"\1[REDACTED]@", text)
    text = _SENSITIVE_ARGUMENT.sub(r"\1[REDACTED]", text)
    return _SENSITIVE_QUERY.sub(r"\1[REDACTED]", text)


def safe_dashboard_url(url: str) -> str:
    """Return a report-safe URL with user information, query, and fragment removed."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = host
        if parts.port is not None:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except ValueError:
        return "[invalid dashboard URL]"


def parse_endpoints(value: str | list[str]) -> list[str]:
    """Normalize comma-separated endpoints without silently accepting credentials."""
    raw_items = value if isinstance(value, list) else value.split(",")
    endpoints: list[str] = []
    for raw in raw_items:
        endpoint = str(raw).strip()
        if not endpoint:
            continue
        if any(ch in endpoint for ch in "@/?#") or any(ch.isspace() for ch in endpoint):
            raise ValueError("RPC endpoints must be host:port values without credentials or paths")
        parse_host_port(endpoint)
        endpoints.append(endpoint)
    if not endpoints:
        raise ValueError("at least one expected RPC endpoint is required")
    if len(set(endpoints)) != len(endpoints):
        raise ValueError("expected RPC endpoints must be unique")
    return endpoints


def parse_host_port(endpoint: str) -> tuple[str, int]:
    """Parse hostname:port or [IPv6]:port."""
    if any(ch in endpoint for ch in "@/?#") or any(ch.isspace() for ch in endpoint):
        raise ValueError("invalid endpoint format")
    if endpoint.startswith("["):
        closing = endpoint.find("]")
        if closing < 0 or endpoint[closing + 1 : closing + 2] != ":":
            raise ValueError("invalid endpoint format")
        host, port_text = endpoint[1:closing], endpoint[closing + 2 :]
    else:
        host, separator, port_text = endpoint.rpartition(":")
        if not separator or ":" in host:
            raise ValueError("invalid endpoint format")
    if not host or not port_text.isdigit():
        raise ValueError("invalid endpoint format")
    port = int(port_text)
    if not 1 <= port <= 65535:
        raise ValueError("invalid endpoint port")
    return host, port


def redact_endpoint(endpoint: Any) -> str:
    """Hide a worker host while retaining the port useful for diagnostics."""
    text = str(endpoint)
    try:
        _host, port = parse_host_port(text)
    except ValueError:
        return redact_text(text)
    return f"[REDACTED]:{port}"


def redact_report_hosts(report: dict[str, Any]) -> dict[str, Any]:
    """Return a copy safe for sharing outside the private cluster."""
    result = copy.deepcopy(report)
    original_endpoints = {
        str(endpoint)
        for endpoint in report.get("rpc_endpoints", [])
        if isinstance(endpoint, dict) and endpoint.get("endpoint")
    }

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: (
                    redact_endpoint(item)
                    if key == "endpoint"
                    else [redact_endpoint(x) for x in item]
                    if key in {"active_rpc_endpoints", "expected_rpc_endpoints"} and isinstance(item, list)
                    else scrub(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [scrub(item) for item in value]
        if isinstance(value, str):
            text = value
            for endpoint in original_endpoints:
                text = text.replace(endpoint, redact_endpoint(endpoint))
            return text
        return value

    return scrub(result)


def probe_tcp(endpoint: str, timeout_s: float) -> dict[str, Any]:
    """Test only the requested endpoint; a TCP connect proves a listener, not RPC health."""
    try:
        host, port = parse_host_port(endpoint)
    except ValueError:
        return {
            "endpoint": redact_text(endpoint),
            "listener": None,
            "evidence": "invalid endpoint",
        }
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return {
                "endpoint": endpoint,
                "listener": True,
                "evidence": "TCP connection succeeded; process identity and RPC handshake not proven",
            }
    except (OSError, TimeoutError) as exc:
        return {
            "endpoint": endpoint,
            "listener": False,
            "evidence": redact_text(type(exc).__name__),
        }


def fetch_dashboard_state(dashboard_url: str, timeout_s: float) -> dict[str, Any]:
    """Read one bounded /api/state snapshot; never issue dashboard mutations."""
    url = f"{dashboard_url.rstrip('/')}/api/state"
    try:
        context = dashboard_ssl_context(url)
        kwargs = {"context": context} if context is not None else {}
        with urllib.request.urlopen(url, timeout=timeout_s, **kwargs) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise DiagnosticError(f"dashboard returned HTTP {status}")
            body = response.read(2 * 1024 * 1024 + 1)
            if len(body) > 2 * 1024 * 1024:
                raise DiagnosticError("dashboard state exceeds the 2 MiB response limit")
            state = json.loads(body.decode("utf-8", errors="replace"))
    except DiagnosticError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        # Do not include an exception's URL or response body in the report.
        raise DiagnosticError(
            f"dashboard state unavailable ({type(exc).__name__})"
        ) from exc
    if not isinstance(state, dict):
        raise DiagnosticError("dashboard /api/state response was not a JSON object")
    return state


def _endpoint_rows(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = state.get("workers_status")
    if not isinstance(rows, list):
        return {}
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("endpoint"):
            found[str(row["endpoint"]).strip()] = row
    return found


def _active_rpc_endpoints(value: Any) -> list[str]:
    if isinstance(value, str):
        values = value.split(",")
    elif isinstance(value, list):
        values = value
    else:
        return []
    endpoints = []
    for value in values:
        endpoint = str(value).strip()
        if not endpoint:
            continue
        try:
            parse_host_port(endpoint)
            endpoints.append(endpoint)
        except ValueError:
            endpoints.append(redact_text(endpoint))
    return endpoints


def _handshake_for(endpoint: str, row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {
            "status": "unknown",
            "evidence": "dashboard has no worker row; TCP reachability alone is not an RPC handshake",
        }
    state = str(row.get("state") or "UNKNOWN").upper()
    membership = re.sub(r"[^A-Za-z]", "", str(row.get("membership") or "")).upper()
    if state in {"HANDSHAKE_FAILED", "OFFLINE", "FAILED"}:
        status = "failed"
        evidence = "dashboard worker state reports an unsuccessful RPC probe"
    elif state in _GOOD_HANDSHAKE_STATES or membership in _GOOD_MEMBERSHIP_STATES:
        status = "succeeded"
        evidence = "dashboard worker state indicates a successful list-devices handshake"
    else:
        status = "unknown"
        evidence = "dashboard worker state does not establish a successful RPC device handshake"
    return {
        "status": status,
        "state": state,
        "membership": redact_text(row.get("membership") or "") or None,
        "detail": redact_text(row.get("detail") or "")[:240] or None,
        "last_ok": redact_text(row.get("last_ok")) if row.get("last_ok") is not None else None,
        "evidence": evidence,
    }


def _device_rows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    result: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, dict):
            device_id = item.get("id")
            layers = item.get("layers")
            result.append(
                {
                    "id": redact_text(device_id) if device_id is not None else None,
                    "layers": layers if isinstance(layers, (int, float)) and not isinstance(layers, bool) else None,
                }
            )
        else:
            result.append({"id": redact_text(item), "layers": None})
    return result


def _placement_report(llama: dict[str, Any] | None) -> dict[str, Any]:
    if llama is None:
        return {
            "status": "unavailable",
            "actual_devices": [],
            "issues": ["dashboard coordinator placement is unavailable"],
        }

    placement = llama.get("placement")
    if not isinstance(placement, dict):
        placement = llama.get("predicted")
    predicted = []
    if isinstance(placement, dict):
        predicted = _device_rows(
            placement.get("predicted_devices") or placement.get("devices")
        )
    actual = llama.get("actual_allocation") or llama.get("actual")
    actual_devices = _device_rows(actual.get("devices")) if isinstance(actual, dict) else []
    predicted_ids = [row["id"] for row in predicted if row["id"]]
    actual_ids = [row["id"] for row in actual_devices if row["id"]]
    issues: list[str] = []
    if not isinstance(actual, dict):
        status = "missing"
        issues.append("dashboard exposes no actual allocation")
    elif not actual_devices:
        status = "missing"
        issues.append("actual allocation has no device rows")
    elif not actual_ids or len(actual_ids) != len(actual_devices):
        status = "incomplete"
        issues.append("actual allocation is missing one or more device IDs")
    elif not predicted_ids:
        status = "unverified"
        issues.append("predicted device placement is unavailable for comparison")
    elif predicted_ids != actual_ids:
        status = "mismatch"
        issues.append("actual device order differs from predicted placement")
    elif llama.get("placement_match") is False:
        status = "mismatch"
        issues.append("dashboard reports actual layer placement does not match")
    elif llama.get("placement_match") is not True:
        status = "unverified"
        issues.append("dashboard has not verified actual layer placement")
    elif any(row["layers"] is None or row["layers"] <= 0 for row in actual_devices):
        status = "incomplete"
        issues.append("actual device rows do not all report a positive layer count")
    else:
        status = "verified"
    return {
        "status": status,
        "placement_match": llama.get("placement_match"),
        "predicted_device_ids": predicted_ids,
        "actual_devices": actual_devices,
        "issues": issues,
    }


def build_report(
    *,
    dashboard_url: str,
    expected_endpoints: list[str],
    tcp_results: list[dict[str, Any]],
    state: dict[str, Any] | None,
    dashboard_error: str | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Summarize process, listener, RPC handshake, and actual placement evidence."""
    llama = state.get("llama") if isinstance(state, dict) else None
    if not isinstance(llama, dict):
        llama = None
    workers = _endpoint_rows(state) if isinstance(state, dict) else {}
    tcp_by_endpoint = {row["endpoint"]: row for row in tcp_results}
    endpoint_reports = []
    for endpoint in expected_endpoints:
        worker = workers.get(endpoint)
        tcp = tcp_by_endpoint.get(endpoint) or {
            "listener": None,
            "evidence": "TCP test not run",
        }
        endpoint_reports.append(
            {
                "endpoint": endpoint,
                "listener": tcp.get("listener"),
                "listener_evidence": redact_text(tcp.get("evidence") or ""),
                "rpc_device_handshake": _handshake_for(endpoint, worker),
            }
        )

    pid = llama.get("pid") if llama is not None else None
    pid_valid = isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
    orphan = llama.get("orphan") is True if llama is not None else None
    if orphan:
        ownership = "orphan"
    elif pid_valid:
        ownership = "dashboard_owned"
    else:
        ownership = "unknown"
    coordinator = {
        "running": llama.get("running") if llama is not None else None,
        "ready": llama.get("ready") if llama is not None else None,
        "healthy": llama.get("healthy") if llama is not None else None,
        "pid": pid if pid_valid else None,
        "pid_status": "present" if pid_valid else "missing",
        "orphan": orphan,
        "ownership": ownership,
        "active_rpc_endpoints": _active_rpc_endpoints(llama.get("rpc")) if llama is not None else [],
    }
    coordinator["rpc_config_match"] = (
        coordinator["active_rpc_endpoints"] == expected_endpoints
        if llama is not None and llama.get("rpc") is not None
        else None
    )
    placement = _placement_report(llama)

    findings: list[str] = []
    if state is None:
        findings.append("Dashboard state is unavailable; coordinator and placement are unknown.")
    if orphan:
        findings.append("Dashboard reports an external/orphan coordinator.")
    if not pid_valid:
        findings.append("Dashboard does not expose a coordinator PID.")
    if coordinator["rpc_config_match"] is False:
        findings.append("Coordinator RPC endpoint list does not match the expected ordered list.")
    if state is not None and not llama:
        findings.append("Dashboard state has no llama coordinator record.")
    for row in endpoint_reports:
        handshake = row["rpc_device_handshake"]["status"]
        if row["listener"] is True and handshake != "succeeded":
            findings.append(
                f"{row['endpoint']}: TCP listener responds, but RPC device handshake is {handshake}."
            )
        elif row["listener"] is False:
            if handshake == "succeeded":
                findings.append(
                    f"{row['endpoint']}: direct TCP probe is unreachable, but RPC device handshake succeeded."
                )
            else:
                findings.append(f"{row['endpoint']}: expected RPC listener is unreachable.")
    if placement["status"] in {"missing", "incomplete"}:
        findings.append("Actual layer placement is missing or incomplete.")
    elif placement["status"] in {"mismatch", "unverified", "unavailable"}:
        findings.append(f"Actual layer placement is {placement['status']}.")
    if llama is not None and (
        llama.get("running") is not True
        or llama.get("ready") is not True
        or llama.get("healthy") is not True
    ):
        findings.append("Coordinator is not reported running, ready, and healthy.")
    if dashboard_error:
        findings.append(redact_text(dashboard_error))
    if not findings:
        findings.append("Coordinator, expected RPC handshakes, and actual placement are verified.")

    unknown = state is None
    all_endpoints_ok = bool(endpoint_reports) and all(
        row["rpc_device_handshake"]["status"] == "succeeded"
        and (row["listener"] is True or row["listener"] is False)
        for row in endpoint_reports
    )
    all_coordinator_ok = (
        coordinator["ownership"] == "dashboard_owned"
        and coordinator["running"] is True
        and coordinator["ready"] is True
        and coordinator["healthy"] is True
    )
    verdict = (
        "unknown"
        if unknown
        else "healthy"
        if all_endpoints_ok and all_coordinator_ok and placement["status"] == "verified"
        else "needs_attention"
    )
    return {
        "schema_version": 1,
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "dashboard": {
            "url": safe_dashboard_url(dashboard_url),
            "state_available": state is not None,
            "error": redact_text(dashboard_error)[:300] if dashboard_error else None,
        },
        "expected_rpc_endpoints": list(expected_endpoints),
        "coordinator": coordinator,
        "rpc_endpoints": endpoint_reports,
        "placement": placement,
        "findings": findings,
        "scope_note": (
            "Read-only checks only. TCP reachability is listener evidence, not proof of process "
            "identity or an RPC device handshake; handshake status is based on the dashboard's "
            "worker probe state. No model or inference request was sent."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact, credential-safe human-readable summary."""
    lines = [
        "# Cluster diagnostic",
        "",
        f"- **Verdict:** {report['verdict']}",
        f"- **Generated:** {redact_text(report['generated_at'])}",
        f"- **Dashboard:** {report['dashboard']['url']} "
        f"({'available' if report['dashboard']['state_available'] else 'unavailable'})",
        "",
        "## Coordinator",
        "",
        f"- Running / ready / healthy: {report['coordinator']['running']} / "
        f"{report['coordinator']['ready']} / {report['coordinator']['healthy']}",
        f"- PID: {report['coordinator']['pid_status']}"
        + (f" ({report['coordinator']['pid']})" if report["coordinator"]["pid"] else ""),
        f"- Ownership: {report['coordinator']['ownership']}",
        f"- Active RPC endpoints: "
        f"{', '.join(report['coordinator']['active_rpc_endpoints']) or 'not exposed'} "
        f"(expected-list match: {report['coordinator']['rpc_config_match']})",
        "",
        "## Expected RPC endpoints",
        "",
        "| Endpoint | TCP listener | Dashboard RPC device handshake |",
        "| --- | --- | --- |",
    ]
    for row in report["rpc_endpoints"]:
        listener = "reachable" if row["listener"] is True else (
            "unreachable" if row["listener"] is False else "unknown"
        )
        handshake = row["rpc_device_handshake"]["status"]
        lines.append(f"| {redact_text(row['endpoint'])} | {listener} | {handshake} |")
    lines.extend(
        [
            "",
            "## Actual placement",
            "",
            f"- **Status:** {report['placement']['status']}",
            f"- **Predicted device IDs:** "
            f"{', '.join(report['placement'].get('predicted_device_ids', [])) or 'unavailable'}",
            f"- **Actual devices:** "
            f"{', '.join(str(row.get('id')) for row in report['placement']['actual_devices']) or 'none'}",
            "",
            "## Findings",
            "",
        ]
    )
    lines.extend(f"- {redact_text(item)}" for item in report["findings"])
    lines.extend(["", f"> {report['scope_note']}", ""])
    return "\n".join(lines)


def write_reports(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Persist JSON and Markdown reports under the requested directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    stem = f"cluster-diagnostic-{stamp}"
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"
    suffix = 1
    while json_path.exists() or markdown_path.exists():
        json_path = output_dir / f"{stem}-{suffix}.json"
        markdown_path = output_dir / f"{stem}-{suffix}.md"
        suffix += 1
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def _positive_timeout(value: str) -> float:
    try:
        timeout = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timeout must be a number") from exc
    if not 0 < timeout <= MAX_TIMEOUT_S:
        raise argparse.ArgumentTypeError(f"timeout must be greater than 0 and at most {MAX_TIMEOUT_S:g}s")
    return timeout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard-url", default=DEFAULT_DASHBOARD_URL)
    parser.add_argument("--rpc", default=DEFAULT_RPC_ENDPOINTS, help="comma-separated expected host:port endpoints")
    parser.add_argument("--timeout", type=_positive_timeout, default=DEFAULT_TIMEOUT_S, help="per-request/connect timeout (max 30s)")
    parser.add_argument("--output-dir", type=Path, default=Path("diagnostics"))
    parser.add_argument(
        "--redact-hosts",
        action="store_true",
        help="replace worker hostnames and IP addresses in exported reports",
    )
    args = parser.parse_args(argv)
    try:
        endpoints = parse_endpoints(args.rpc)
    except ValueError as exc:
        parser.error(str(exc))

    tcp_results = [probe_tcp(endpoint, args.timeout) for endpoint in endpoints]
    state = None
    dashboard_error = None
    try:
        state = fetch_dashboard_state(args.dashboard_url, args.timeout)
    except DiagnosticError as exc:
        dashboard_error = redact_text(exc)
    report = build_report(
        dashboard_url=args.dashboard_url,
        expected_endpoints=endpoints,
        tcp_results=tcp_results,
        state=state,
        dashboard_error=dashboard_error,
    )
    if args.redact_hosts:
        report = redact_report_hosts(report)
    json_path, markdown_path = write_reports(report, args.output_dir)
    print(f"Verdict: {report['verdict']}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {markdown_path}")
    return 0 if report["verdict"] == "healthy" else 1


if __name__ == "__main__":
    sys.exit(main())
