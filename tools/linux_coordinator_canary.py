#!/usr/bin/env python3
"""Load and verify the Linux coordinator through the Dashboard API."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from typing import Any

from http_support import dashboard_ssl_context


def request_json(url: str, payload: dict[str, Any] | None = None, *, token: str = "", timeout: float = 10.0) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode()
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=body, headers=headers, method="POST" if body is not None else "GET")
    try:
        context = dashboard_ssl_context(url)
        kwargs = {"context": context} if context is not None else {}
        with urllib.request.urlopen(request, timeout=timeout, **kwargs) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Dashboard request failed at {url}: {exc}") from exc
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Dashboard returned invalid JSON at {url}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Dashboard returned a non-object at {url}")
    return value


def validate_runtime_state(state: dict[str, Any], *, expected_rpc: str = "", expected_devices: str = "") -> tuple[bool, list[str]]:
    reasons: list[str] = []
    llama = state.get("llama")
    if not isinstance(llama, dict):
        return False, ["dashboard response has no llama coordinator state"]
    if llama.get("running") is not True or llama.get("ready") is not True or llama.get("healthy") is not True:
        reasons.append("coordinator is not running, ready and healthy")
    if llama.get("placement_verification") != "runtime_verified":
        reasons.append("placement_verification is not runtime_verified")
    if llama.get("placement_match") is not True:
        reasons.append("actual placement does not match the selected plan")
    if expected_rpc and str(llama.get("rpc") or "") != expected_rpc:
        reasons.append(f"RPC order mismatch: expected {expected_rpc!r}, got {llama.get('rpc')!r}")
    if expected_devices:
        actual = llama.get("actual_allocation") or llama.get("actual") or {}
        rows = (actual.get("devices") or []) if isinstance(actual, dict) else []
        ids = ",".join(str(row.get("id") or "") for row in rows if isinstance(row, dict))
        if ids != expected_devices:
            reasons.append(f"device order mismatch: expected {expected_devices!r}, got {ids!r}")
    return not reasons, reasons


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qualify a Linux coordinator through the Dashboard API")
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:8787")
    parser.add_argument("--model", default="qwen2.5-14b-instruct-q4_k_m")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--mode", default="fastest")
    parser.add_argument("--token", default="")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--expected-rpc", default="")
    parser.add_argument("--expected-devices", default="")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    base = args.dashboard_url.rstrip("/")
    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dashboard_url": base,
        "model": args.model,
        "context": args.context,
        "mode": args.mode,
        "verdict": "inconclusive",
    }
    try:
        report["load_request"] = request_json(
            f"{base}/api/llama/load",
            {"model": args.model, "ctx": args.context, "schedule_mode": args.mode},
            token=args.token,
        )
        deadline = time.monotonic() + max(1.0, args.timeout)
        last_state: dict[str, Any] = {}
        while time.monotonic() < deadline:
            last_state = request_json(f"{base}/api/state", token=args.token)
            ok, reasons = validate_runtime_state(
                last_state, expected_rpc=args.expected_rpc, expected_devices=args.expected_devices
            )
            if ok:
                report["state"] = last_state
                report["verdict"] = "runtime_verified"
                break
            if last_state.get("llama", {}).get("error"):
                report["state"] = last_state
                report["reasons"] = reasons + [str(last_state["llama"]["error"])]
                break
            time.sleep(2.0)
        else:
            report["state"] = last_state
            _, report["reasons"] = validate_runtime_state(
                last_state, expected_rpc=args.expected_rpc, expected_devices=args.expected_devices
            )
    except Exception as exc:  # noqa: BLE001
        report["reasons"] = [str(exc)]
    output = args.out or Path("audit_current") / f"linux_coordinator_canary_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": report["verdict"], "report": str(output), "reasons": report.get("reasons", [])}, ensure_ascii=False))
    return 0 if report["verdict"] == "runtime_verified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
