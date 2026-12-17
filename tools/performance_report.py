#!/usr/bin/env python3
"""Build a deterministic, offline performance comparison from saved evidence.

The report intentionally consumes JSON and never probes workers or changes runtime state.
Only fresh, runtime-verified, error-free records with a complete identity are ranked.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).astimezone(timezone.utc)


def _valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def build_report(
    records: list[dict[str, Any]],
    *,
    now: datetime,
    max_age_hours: float = 24.0,
    baseline: str | None = None,
) -> dict[str, Any]:
    now = now.astimezone(timezone.utc)
    cutoff = now - timedelta(hours=max_age_hours)
    rejected: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = {}

    for index, record in enumerate(records):
        label = str(record.get("config") or record.get("matrix_id") or f"record-{index}")
        stamp = _timestamp(record.get("created_at"))
        reasons: list[str] = []
        if stamp is None:
            reasons.append("invalid_created_at")
        elif stamp < cutoff or stamp > now:
            reasons.append("stale_or_future")
        if record.get("placement_verification") != "runtime_verified":
            reasons.append("placement_not_runtime_verified")
        if record.get("errors") not in (None, [], {}, "", "null"):
            reasons.append("measurement_errors")
        if not _valid_number(record.get("decode_tok_s")):
            reasons.append("missing_decode_tok_s")
        if not _valid_number(record.get("e2e_s")):
            reasons.append("missing_e2e_s")
        identity = record.get("identity")
        if not isinstance(identity, dict) or not identity.get("model_hash") or not identity.get("ctx"):
            reasons.append("incomplete_identity")
        if reasons:
            rejected.append({"config": label, "reasons": reasons})
            continue
        item = {
            "config": label,
            "decode_tok_s": float(record["decode_tok_s"]),
            "e2e_s": float(record["e2e_s"]),
            "created_at": stamp.isoformat(),
            "identity": identity,
        }
        accepted.append(item)
        groups.setdefault(label, []).append(item)

    rankings: list[dict[str, Any]] = []
    for label, items in groups.items():
        e2e = statistics.median(item["e2e_s"] for item in items)
        decode = statistics.median(item["decode_tok_s"] for item in items)
        rankings.append({
            "config": label,
            "samples": len(items),
            "median_e2e_s": round(e2e, 6),
            "median_decode_tok_s": round(decode, 6),
        })
    rankings.sort(key=lambda item: (item["median_e2e_s"], item["config"]))
    selected_baseline = baseline or (rankings[0]["config"] if rankings else None)
    baseline_item = next((item for item in rankings if item["config"] == selected_baseline), None)
    if baseline_item:
        for item in rankings:
            item["speedup_vs_baseline"] = round(
                baseline_item["median_e2e_s"] / item["median_e2e_s"], 6
            )
    return {
        "schema_version": 1,
        "generated_at": now.isoformat(),
        "max_age_hours": max_age_hours,
        "baseline": selected_baseline,
        "accepted_records": len(accepted),
        "rejected_records": rejected,
        "rankings": rankings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON list or {records: [...]} evidence file")
    parser.add_argument("--now", required=True, help="UTC ISO timestamp used for deterministic freshness")
    parser.add_argument("--max-age-hours", type=float, default=24.0)
    parser.add_argument("--baseline")
    args = parser.parse_args(argv)
    raw = json.loads(args.input.read_text(encoding="utf-8"))
    records = raw.get("records", []) if isinstance(raw, dict) else raw
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        parser.error("input must be a JSON list of records or an object with records")
    now = _timestamp(args.now)
    if now is None:
        parser.error("--now must be an ISO timestamp")
    json.dump(build_report(records, now=now, max_age_hours=args.max_age_hours, baseline=args.baseline), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
