#!/usr/bin/env python3
"""Evaluate saved responses against the fixed 30-case quality suite.

This tool is deliberately offline. It never contacts a model or cluster.
Input is JSON containing ``responses`` with ``id`` and ``text`` fields.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from quality_suite import QUALITY_CASES, validate_response, suite_payload


def evaluate(payload: dict[str, Any]) -> dict[str, Any]:
    raw = payload.get("responses")
    responses = {
        str(row.get("id")): row.get("text")
        for row in raw
        if isinstance(row, dict) and row.get("id")
    } if isinstance(raw, list) else {}
    rows = []
    for case in QUALITY_CASES:
        ok, reason = validate_response(case, responses.get(case.case_id))
        rows.append({"id": case.case_id, "category": case.category, "ok": ok, "reason": reason})
    passed = sum(1 for row in rows if row["ok"])
    return {
        "schema_version": 1,
        "kind": "quality_evaluation",
        "suite_size": len(QUALITY_CASES),
        "passed": passed,
        "failed": len(rows) - passed,
        "score": round(passed / len(rows), 4),
        "verdict": "PASS" if passed == len(rows) else "FAIL",
        "cases": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="saved response JSON")
    parser.add_argument("--suite", action="store_true", help="print the fixed suite")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.suite:
        result: dict[str, Any] = {"schema_version": 1, "kind": "quality_suite", "cases": suite_payload()}
    elif args.input:
        result = evaluate(json.loads(args.input.read_text(encoding="utf-8")))
    else:
        parser.error("provide --input or --suite")
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0 if result.get("verdict", "PASS") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
