#!/usr/bin/env python3
"""Read-only LAN/Tailscale endpoint comparison.

The audit measures TCP connect latency and optional ICMP latency. It never
changes routes, firewall rules, RPC processes, or inference placement.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import socket
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any


def parse_endpoint(value: str) -> tuple[str, int]:
    host, separator, raw_port = value.rpartition(":")
    if not separator or not host or not raw_port.isdigit():
        raise ValueError(f"endpoint must be host:port, got {value!r}")
    port = int(raw_port)
    if not 1 <= port <= 65535:
        raise ValueError(f"port out of range in {value!r}")
    return host, port


def parse_pair(value: str) -> dict[str, Any]:
    name, separator, endpoints = value.partition("=")
    if not separator or not name.strip():
        raise ValueError("pair must be device=lan_host:port,tailscale_host:port")
    parts = endpoints.split(",")
    if len(parts) != 2:
        raise ValueError("pair must contain exactly LAN and Tailscale endpoints")
    parse_endpoint(parts[0])
    parse_endpoint(parts[1])
    return {"device_id": name.strip(), "lan": parts[0].strip(), "tailscale": parts[1].strip()}


def tcp_sample(endpoint: str, *, samples: int, timeout_s: float) -> dict[str, Any]:
    host, port = parse_endpoint(endpoint)
    timings: list[float] = []
    failures = 0
    for _ in range(samples):
        started = time.perf_counter()
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(timeout_s)
        try:
            client.connect((host, port))
            timings.append((time.perf_counter() - started) * 1000.0)
        except OSError:
            failures += 1
        finally:
            client.close()
    ordered = sorted(timings)
    return {
        "endpoint": endpoint,
        "samples": samples,
        "successes": len(timings),
        "failures": failures,
        "success_rate": round(len(timings) / samples, 4) if samples else 0.0,
        "median_ms": round(statistics.median(timings), 3) if timings else None,
        "p95_ms": round(ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)], 3) if ordered else None,
        "min_ms": round(min(timings), 3) if timings else None,
        "max_ms": round(max(timings), 3) if timings else None,
    }


def icmp_sample(endpoint: str, *, count: int, timeout_ms: int) -> dict[str, Any]:
    host, _ = parse_endpoint(endpoint)
    if platform.system().lower() == "windows":
        command = ["ping", "-n", str(count), "-w", str(timeout_ms), host]
    else:
        command = ["ping", "-c", str(count), "-W", str(max(1, timeout_ms // 1000)), host]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=max(5, count * 2))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"host": host, "ok": False, "error": type(exc).__name__, "samples": []}
    values = [float(item) for item in re.findall(r"(?:time[=<])([0-9]+(?:[.,][0-9]+)?)\s*ms", completed.stdout, re.I)]
    values = [float(str(item).replace(",", ".")) for item in values]
    return {
        "host": host,
        "ok": completed.returncode == 0 and bool(values),
        "samples": values,
        "median_ms": round(statistics.median(values), 3) if values else None,
        "p95_ms": round(sorted(values)[max(0, math.ceil(len(values) * 0.95) - 1)], 3) if values else None,
        "packet_loss_unknown": not bool(values),
    }


def audit(pairs: list[dict[str, Any]], *, samples: int, timeout_ms: int, icmp_count: int) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        row = {"device_id": pair["device_id"], "lan": tcp_sample(pair["lan"], samples=samples, timeout_s=timeout_ms / 1000.0), "tailscale": tcp_sample(pair["tailscale"], samples=samples, timeout_s=timeout_ms / 1000.0)}
        if icmp_count > 0:
            row["lan_icmp"] = icmp_sample(pair["lan"], count=icmp_count, timeout_ms=timeout_ms)
            row["tailscale_icmp"] = icmp_sample(pair["tailscale"], count=icmp_count, timeout_ms=timeout_ms)
        rows.append(row)
    return {
        "schema_version": 1,
        "kind": "lan_network_audit",
        "read_only": True,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "samples": samples,
        "timeout_ms": timeout_ms,
        "throughput": {"status": "not_measured", "reason": "TCP handshake probes do not generate a safe payload benchmark"},
        "devices": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="append", required=True, help="device_id=lan_host:port,tailscale_host:port")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--timeout-ms", type=int, default=1000)
    parser.add_argument("--icmp-count", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1 or args.timeout_ms < 1 or args.icmp_count < 0:
        parser.error("samples and timeout must be positive, icmp-count cannot be negative")
    try:
        pairs = [parse_pair(item) for item in args.pair]
    except ValueError as exc:
        parser.error(str(exc))
    result = audit(pairs, samples=args.samples, timeout_ms=args.timeout_ms, icmp_count=args.icmp_count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
