#!/usr/bin/env python3
"""Measure TTFT and prefill behaviour across prompt lengths.

The command is dry-run by default.  ``--live`` is required before contacting
llama-server.  Results are JSON so they can be compared without rerunning the
cluster and include the server-reported prompt timing when available.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from http_support import dashboard_ssl_context


DEFAULT_LENGTHS = (16, 64, 128, 256, 512, 1024)
PROMPT_UNIT = "Compute Kombinat measures prompt prefill latency. "


def prompt_for_tokens(target: int) -> str:
    """Create a deterministic prompt near ``target`` tokenizer tokens."""
    chars = max(32, int(target) * 4)
    text = (PROMPT_UNIT * ((chars // len(PROMPT_UNIT)) + 1))[:chars]
    return text


def parse_lengths(raw: str) -> list[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values or any(value <= 0 for value in values):
        raise ValueError("prompt lengths must contain positive integers")
    return values


def _stream_request(base_url: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    payload = {
        "model": "qwen2.5-14b-instruct-q4_k_m",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    started = time.perf_counter()
    first_visible: float | None = None
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    text_parts: list[str] = []
    try:
        context = dashboard_ssl_context(request.full_url)
        kwargs = {"context": context} if context is not None else {}
        with urllib.request.urlopen(request, timeout=900, **kwargs) as response:
            for raw in response:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("usage"), dict):
                    usage.update(chunk["usage"])
                if isinstance(chunk.get("timings"), dict):
                    timings.update(chunk["timings"])
                choices = chunk.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content") if isinstance(delta, dict) else None
                    if content:
                        text_parts.append(str(content))
                        if first_visible is None:
                            first_visible = (time.perf_counter() - started) * 1000
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"HTTP {exc.code}", "empty_content": True}
    except (OSError, TimeoutError, urllib.error.URLError) as exc:
        return {"ok": False, "error": str(exc), "empty_content": True}
    elapsed = (time.perf_counter() - started) * 1000
    prompt_ms = timings.get("prompt_ms")
    prompt_tps = timings.get("prompt_per_second")
    return {
        "ok": bool(text_parts),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "ttft_ms": round(first_visible, 3) if first_visible is not None else None,
        "elapsed_ms": round(elapsed, 3),
        "prompt_ms": prompt_ms,
        "prompt_tok_s": prompt_tps,
        "empty_content": not bool(text_parts),
    }


def run_profile(
    *, base_url: str, lengths: list[int], repeats: int, max_tokens: int, live: bool
) -> dict[str, Any]:
    plan = {
        "base_url": base_url,
        "prompt_lengths": lengths,
        "repeats": repeats,
        "max_tokens": max_tokens,
        "live": live,
    }
    if not live:
        return {"schema_version": 1, "kind": "ttft_profile", "plan": plan, "rows": []}
    rows: list[dict[str, Any]] = []
    for target in lengths:
        prompt = prompt_for_tokens(target)
        for repeat in range(1, repeats + 1):
            result = _stream_request(base_url, prompt, max_tokens)
            rows.append({"target_prompt_tokens": target, "repeat": repeat, **result})
    return {"schema_version": 1, "kind": "ttft_profile", "plan": plan, "rows": rows}


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in result.get("rows", []):
        if row.get("ok"):
            groups.setdefault(int(row["target_prompt_tokens"]), []).append(row)
    summary = []
    for target, rows in groups.items():
        ttft = [float(row["ttft_ms"]) for row in rows if row.get("ttft_ms") is not None]
        prompt_ms = [float(row["prompt_ms"]) for row in rows if row.get("prompt_ms") is not None]
        summary.append({
            "target_prompt_tokens": target,
            "samples": len(rows),
            "ttft_ms_median": round(statistics.median(ttft), 3) if ttft else None,
            "prompt_ms_median": round(statistics.median(prompt_ms), 3) if prompt_ms else None,
            "actual_prompt_tokens": [row.get("prompt_tokens") for row in rows],
        })
    return {"schema_version": 1, "kind": "ttft_profile_summary", "summary": summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--lengths", default=",".join(map(str, DEFAULT_LENGTHS)))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--live", action="store_true", help="allow live inference")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.repeats <= 0 or args.max_tokens <= 0:
        parser.error("repeats and max-tokens must be positive")
    try:
        lengths = parse_lengths(args.lengths)
    except ValueError as exc:
        parser.error(str(exc))
    result = run_profile(
        base_url=args.base_url,
        lengths=lengths,
        repeats=args.repeats,
        max_tokens=args.max_tokens,
        live=args.live,
    )
    if args.live:
        result["summary"] = summarize(result)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
