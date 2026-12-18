#!/usr/bin/env python3
"""Stage A: PC + cluster-server load / benchmark / intermittent soak (hardened).

Measures TTFT from streaming first visible text (monotonic clock).
Fails empty completions. Requires every short and long run to pass for STABLE.
On --skip-load, verifies full config identity before reuse.
Persists unique JSON + Markdown under D:\\models\\diagnostics\\.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent / "cluster-dashboard"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from distributed import (  # noqa: E402
    load_model,
    log_tail,
    resolve_model_path,
    status_dict,
    llama_base_url,
)
from server import _list_rpc_devices_resilient  # noqa: E402
from envfile import env  # noqa: E402

from stage_a_common import (  # noqa: E402
    DIAG_DIR,
    EXPECTED_BATCH,
    EXPECTED_CTX,
    EXPECTED_DEVICE,
    EXPECTED_NP,
    EXPECTED_RPC,
    EXPECTED_UBATCH,
    MODEL_SPEC,
    MODELS_DIR,
    ConfigIdentity,
    compare_config_identity,
    content_is_empty,
    expected_stage_a_identity,
    extract_delta_text,
    file_sha256,
    iter_sse_chunks,
    merge_stream_timings,
    normalize_device_csv,
    normalize_rpc_list,
    parse_launch_command,
    summarize_runs,
    truncation_flag,
    unique_run_paths,
    utc_stamp,
    write_json,
    write_text,
)

STAGE_A_RPC = EXPECTED_RPC
CTX = EXPECTED_CTX
BATCH = EXPECTED_BATCH
UBATCH = EXPECTED_UBATCH
NP = EXPECTED_NP
DEVICE_CSV = EXPECTED_DEVICE
BASE = llama_base_url()

SHORT_PROMPTS = [
    "What is 2+2? One sentence.",
    "Name three primary colors. One sentence.",
    "Define latency in networking. One sentence.",
    "What does RPC stand for? One sentence.",
    "Give a synonym for distributed. One sentence.",
    "Is Python interpreted? One sentence.",
    "What is a GPU? One sentence.",
    "Explain KV cache briefly. One sentence.",
    "What is batch size? One sentence.",
    "Say hello to Stage A. One sentence.",
]

LONG_PROMPTS = [
    (
        "Write a technical paragraph (~150 words) about heterogeneous CPU+GPU "
        "distributed LLM inference using RPC layer splits across two hosts."
    ),
    (
        "Explain memory placement tradeoffs when offloading transformer layers "
        "to CUDA, Vulkan, and CPU RAM workers. Aim for ~180 words."
    ),
    (
        "Describe how a coordinator llama-server routes activations across "
        "RPC0–RPC3 devices for a 14B Q4_K_M model. Aim for ~200 words."
    ),
]
LONG_LIMITS = [128, 192, 256]


def rpc_targets() -> str:
    return STAGE_A_RPC


def refresh_rpc_filtered(force: bool = False) -> list[dict]:
    return _list_rpc_devices_resilient(STAGE_A_RPC)


def phone_hosts_stage_a() -> set[str]:
    hosts: set[str] = set()
    for key in ("PHONE_HOST", "PHONE_PROBE_HOST"):
        v = env(key, "").strip()
        if v:
            hosts.add(v)
    extra = env("STAGE_A_PHONE_HOSTS", "")
    for part in extra.split(","):
        part = part.strip()
        if part:
            hosts.add(part)
    return hosts


def health() -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=5) as resp:
            body = resp.read().decode(errors="replace")
            return resp.status == 200, body
    except Exception as exc:
        return False, str(exc)


def fetch_props() -> dict | None:
    try:
        with urllib.request.urlopen(f"{BASE}/props", timeout=5) as resp:
            data = json.loads(resp.read().decode(errors="replace"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def resolve_expected_model_path() -> str:
    try:
        path, _meta = resolve_model_path(MODEL_SPEC)
        return str(path)
    except Exception:
        return str(MODELS_DIR / "Qwen2.5-14B-Instruct-Q4_K_M.gguf")


def _device_from_status(st: dict) -> list[str]:
    placement = st.get("placement") or {}
    devices = (
        placement.get("predicted_devices")
        or placement.get("devices")
        or (st.get("predicted") or {}).get("devices")
        or []
    )
    ids: list[str] = []
    for d in devices:
        if isinstance(d, dict):
            did = str(d.get("id") or "").strip()
        else:
            did = str(d).strip()
        if did:
            ids.append(did)
    return ids


def _find_latest_launch_command(diag_session: str | None) -> str | None:
    candidates: list[Path] = []
    if diag_session:
        p = Path(diag_session) / "launch_command.txt"
        if p.is_file():
            candidates.append(p)
    if DIAG_DIR.is_dir():
        for folder in sorted(DIAG_DIR.glob("load-*"), reverse=True):
            p = folder / "launch_command.txt"
            if p.is_file():
                candidates.append(p)
                break
    for p in candidates:
        try:
            return p.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
    return None


def collect_running_identity(st: dict | None = None) -> ConfigIdentity:
    """Best-effort identity of the running server for --skip-load checks."""
    st = st if st is not None else status_dict()
    props = fetch_props() or {}
    launch_raw = _find_latest_launch_command(st.get("diagnostics_session"))
    launch = parse_launch_command(launch_raw)

    model_info = st.get("model_info") if isinstance(st.get("model_info"), dict) else {}
    model_path = (
        model_info.get("path")
        or props.get("model_path")
        or props.get("model")
        or launch.get("model_path")
    )
    default_gen = props.get("default_generation_settings") or {}
    ctx = model_info.get("ctx")
    if ctx is None:
        ctx = default_gen.get("n_ctx") or props.get("n_ctx") or launch.get("ctx")
    try:
        ctx_i = int(ctx) if ctx is not None else None
    except (TypeError, ValueError):
        ctx_i = None

    rpc = normalize_rpc_list(st.get("rpc") or launch.get("rpc") or "")
    # Prefer explicit --device from launch; else placement device order.
    # Do NOT invent DEVICE_CSV — missing device fails identity verify.
    device = normalize_device_csv(launch.get("device")) or _device_from_status(st)

    batch = launch.get("batch")
    ubatch = launch.get("ubatch")
    np_val = launch.get("np")
    if np_val is None and props.get("total_slots") is not None:
        try:
            np_val = int(props["total_slots"])
        except (TypeError, ValueError):
            np_val = None

    sources = []
    if st.get("rpc") or model_info:
        sources.append("status_dict")
    if props:
        sources.append("props")
    if launch_raw:
        sources.append("launch_command")

    return ConfigIdentity(
        rpc=rpc,
        device=list(device),
        ctx=ctx_i,
        batch=int(batch) if batch is not None else None,
        ubatch=int(ubatch) if ubatch is not None else None,
        np=int(np_val) if np_val is not None else None,
        model_path=str(model_path) if model_path else None,
        tensor_split=st.get("tensor_split") or launch.get("tensor_split"),
        source="+".join(sources) or "unknown",
    )


def verify_skip_load_identity(
    st: dict | None = None,
    *,
    expected_device: str | None = None,
) -> tuple[bool, list[str], dict]:
    expected_path = resolve_expected_model_path()
    expected = expected_stage_a_identity(
        model_path=expected_path,
        device=expected_device or EXPECTED_DEVICE,
    )
    actual = collect_running_identity(st)
    ok, reasons = compare_config_identity(expected, actual)
    return ok, reasons, {"expected": expected.as_dict(), "actual": actual.as_dict()}


def chat_completion(
    max_tokens: int,
    prompt: str | None = None,
    *,
    timeout: float = 900,
) -> dict:
    """Streaming chat; TTFT = first visible text via monotonic clock."""
    prompt = prompt or (
        f"Reply with exactly one short sentence. Seed {random.randint(0, 99999)}."
    )
    body = {
        "model": MODEL_SPEC,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    first_event_ms: float | None = None
    content_parts: list[str] = []
    usage: dict = {}
    timings: dict = {}
    finish_reason: str | None = None
    http = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            http = resp.status
            for chunk, first_text_ms in iter_sse_chunks(resp, t0):
                if first_event_ms is None:
                    first_event_ms = (time.perf_counter() - t0) * 1000.0
                if ttft_ms is None and first_text_ms is not None:
                    ttft_ms = first_text_ms
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                chunk_timings = chunk.get("timings")
                if isinstance(chunk_timings, dict):
                    timings = merge_stream_timings(timings, chunk_timings)
                choices = chunk.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    fr = choices[0].get("finish_reason")
                    if fr:
                        finish_reason = fr
                    c_timings = choices[0].get("timings")
                    if isinstance(c_timings, dict):
                        timings = merge_stream_timings(timings, c_timings)
                delta = extract_delta_text(chunk)
                if delta:
                    content_parts.append(delta)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        return {
            "ok": False,
            "http": exc.code,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "error": raw[:500],
            "prompt": prompt,
            "max_tokens": max_tokens,
            "empty_content": True,
            "truncated": False,
            "ttft_ms": None,
            "first_event_ms": None,
            "client_visible_overhead_ms": None,
            "prompt_ms": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "error": str(exc)[:500],
            "prompt": prompt,
            "max_tokens": max_tokens,
            "empty_content": True,
            "truncated": False,
            "ttft_ms": None,
            "first_event_ms": None,
            "client_visible_overhead_ms": None,
            "prompt_ms": None,
            "http": http,
        }

    elapsed = time.perf_counter() - t0
    msg = "".join(content_parts)
    empty = content_is_empty(msg)
    ct = usage.get("completion_tokens")
    if ct is None:
        # Fallback estimate when usage missing from stream.
        ct = len(msg.split()) if msg.strip() else 0
    try:
        ct_i = int(ct) if ct is not None else 0
    except (TypeError, ValueError):
        ct_i = 0
    truncated = truncation_flag(
        finish_reason=finish_reason,
        completion_tokens=ct_i,
        max_tokens=max_tokens,
    )
    prompt_ms = timings.get("prompt_ms")
    decode_tps = timings.get("predicted_per_second")
    prompt_tps = timings.get("prompt_per_second")
    wall_tps = (ct_i / elapsed) if elapsed > 0 and ct_i else None
    ok = (http == 200 or http is None) and not empty
    client_visible_overhead_ms = None
    if ttft_ms is not None and prompt_ms is not None:
        try:
            client_visible_overhead_ms = round(
                max(0.0, float(ttft_ms) - float(prompt_ms)), 3
            )
        except (TypeError, ValueError):
            client_visible_overhead_ms = None
    failure_reason = None
    if empty:
        failure_reason = "empty_content"
        ok = False
    return {
        "ok": ok,
        "http": http,
        "elapsed_s": round(elapsed, 3),
        "completion_tokens": ct_i,
        "prompt_tokens": usage.get("prompt_tokens"),
        "wall_tok_s": round(wall_tps, 3) if wall_tps is not None else None,
        "decode_tok_s": round(float(decode_tps), 3) if decode_tps is not None else None,
        "prompt_tok_s": round(float(prompt_tps), 3) if prompt_tps is not None else None,
        "prompt_ms": prompt_ms,
        "predicted_ms": timings.get("predicted_ms"),
        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "first_event_ms": round(first_event_ms, 3) if first_event_ms is not None else None,
        "client_visible_overhead_ms": client_visible_overhead_ms,
        "finish_reason": finish_reason,
        "truncated": truncated,
        "empty_content": empty,
        "content_len": len(msg),
        "preview": msg[:140].replace("\n", " "),
        "prompt": prompt,
        "max_tokens": max_tokens,
        "failure_reason": failure_reason,
        "timings": timings,
        "usage": usage,
    }


def build_artifact_meta(
    st: dict,
    *,
    flags: dict,
    pid: int | None,
    include_local_log_tail: bool = True,
) -> dict:
    model_path = resolve_expected_model_path()
    binary = st.get("binary")
    return {
        "flags": flags,
        "rpc": STAGE_A_RPC,
        "device": DEVICE_CSV,
        "device_order": normalize_device_csv(DEVICE_CSV),
        "ctx": CTX,
        "batch": BATCH,
        "ubatch": UBATCH,
        "np": NP,
        "model_spec": MODEL_SPEC,
        "model_path": model_path,
        "model_sha256_prefix": file_sha256(model_path, limit=16 * 1024 * 1024),
        "binary": binary,
        "binary_sha256": file_sha256(binary) if binary else None,
        "pid": pid,
        "placement": st.get("placement"),
        "predicted": st.get("predicted"),
        "actual_allocation": st.get("actual_allocation") or st.get("actual"),
        "tensor_split": st.get("tensor_split"),
        "placement_match": st.get("placement_match"),
        "diagnostics_session": st.get("diagnostics_session"),
        "log_tail": st.get("log_tail") or (log_tail(24) if include_local_log_tail else []),
    }


def render_markdown(results: dict) -> str:
    short = results.get("short") or {}
    long = results.get("long") or {}
    soak = results.get("soak") or {}
    ss = short.get("summary") or {}
    ls = long.get("summary") or {}
    sk = soak.get("summary") or {}
    checks = results.get("checks") or {}
    lines = [
        f"# Stage A baseline — {results.get('verdict', 'UNKNOWN')}",
        "",
        f"Run id: `{results.get('run_id')}`",
        f"Started UTC: {results.get('started_utc')} → {results.get('ended_utc')}",
        f"RPC: `{results.get('meta', {}).get('rpc')}`",
        f"Device: `{results.get('meta', {}).get('device')}`",
        f"Flags: ctx {CTX} / b{BATCH} / ub{UBATCH} / np{NP}",
        f"Model: `{results.get('meta', {}).get('model_path')}`",
        f"PID: `{results.get('meta', {}).get('pid')}`",
        "",
        "## Health",
        "",
        f"- Start: **{'OK' if (results.get('health_start') or {}).get('ok') else 'FAIL'}**",
        f"- End: **{'OK' if (results.get('health_end') or {}).get('ok') else 'FAIL'}**",
        "",
        "## Short completions",
        "",
        f"- Success: **{ss.get('n_ok')}/{ss.get('n')}** (all_ok={ss.get('all_ok')})",
        f"- Truncated (flagged, separate): {ss.get('n_truncated')}",
        f"- Empty fails: {ss.get('n_empty')}",
        f"- Wall median / mean: {ss.get('wall_median_s')} / {ss.get('wall_mean_s')} s",
        f"- Decode tok/s median: {ss.get('decode_tok_s_median')}",
        f"- TTFT ms median (stream first visible): {ss.get('ttft_ms_median')}",
        f"- First SSE event median: {ss.get('first_event_ms_median')}",
        f"- Client-visible overhead median: {ss.get('client_visible_overhead_ms_median')}",
        "",
    ]
    for i, r in enumerate(short.get("runs") or [], 1):
        lines.append(
            f"- {i}: ok={r.get('ok')} truncated={r.get('truncated')} "
            f"ttft_ms={r.get('ttft_ms')} first_event_ms={r.get('first_event_ms')} "
            f"prompt_ms={r.get('prompt_ms')} visible_overhead_ms={r.get('client_visible_overhead_ms')} "
            f"decode={r.get('decode_tok_s')} preview={r.get('preview')!r}"
        )
    lines += [
        "",
        "## Long completions",
        "",
        f"- Success: **{ls.get('n_ok')}/{ls.get('n')}** (all_ok={ls.get('all_ok')})",
        f"- Truncated (flagged, separate): {ls.get('n_truncated')}",
        f"- Wall median / mean: {ls.get('wall_median_s')} / {ls.get('wall_mean_s')} s",
        f"- Decode tok/s median: {ls.get('decode_tok_s_median')}",
        f"- TTFT ms median: {ls.get('ttft_ms_median')}",
        f"- First SSE event median: {ls.get('first_event_ms_median')}",
        f"- Client-visible overhead median: {ls.get('client_visible_overhead_ms_median')}",
        "",
    ]
    for i, r in enumerate(long.get("runs") or [], 1):
        lines.append(
            f"- {i}: max={r.get('max_tokens')} ok={r.get('ok')} truncated={r.get('truncated')} "
            f"ttft_ms={r.get('ttft_ms')} prompt_ms={r.get('prompt_ms')} "
            f"decode={r.get('decode_tok_s')} preview={r.get('preview')!r}"
        )
    if results.get("phases", {}).get("soak") == "skipped":
        lines += ["", "## Soak", "", "Skipped (`--skip-soak`). Phase marked incomplete.", ""]
    else:
        lines += [
            "",
            f"## Soak ({results.get('soak_minutes')}m intermittent)",
            "",
            f"- Iterations: {soak.get('iterations')}",
            f"- Errors: {soak.get('errors')}",
            f"- Crash: {soak.get('crash')}",
            f"- PID changed: {soak.get('pid_changed')}",
            f"- Decode tok/s median: {sk.get('decode_tok_s_median')}",
            "",
        ]
    lines += [
        "## Checks",
        "",
        "| Check | Result |",
        "|-------|--------|",
    ]
    for name, val in checks.items():
        lines.append(f"| {name} | {'PASS' if val else 'FAIL'} |")
    lines += [
        "",
        f"## Verdict: **{results.get('verdict')}**",
        "",
    ]
    if results.get("failure_reasons"):
        lines.append("Failure reasons:")
        for fr in results["failure_reasons"]:
            lines.append(f"- {fr}")
        lines.append("")
    skip = results.get("skip_load_identity")
    if skip:
        lines.append("## Skip-load identity")
        lines.append("")
        lines.append(f"```json\n{json.dumps(skip, indent=2)}\n```")
        lines.append("")
    return "\n".join(lines) + "\n"


def persist(results: dict, json_path: Path, md_path: Path) -> None:
    write_json(json_path, results)
    write_text(md_path, render_markdown(results))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage A workload: load, short/long correctness, intermittent soak."
    )
    p.add_argument(
        "--skip-load",
        action="store_true",
        help="Reuse healthy server only if config identity matches Stage A topology.",
    )
    p.add_argument(
        "--skip-short",
        action="store_true",
        help="Skip short completions (marks short phase incomplete; cannot PASS).",
    )
    p.add_argument(
        "--skip-soak",
        action="store_true",
        help="Skip intermittent soak (marks soak incomplete; cannot PASS stability).",
    )
    p.add_argument(
        "--soak-minutes",
        type=int,
        default=10,
        help="Intermittent soak duration in minutes (default 10; light Stage A).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DIAG_DIR,
        help=f"Diagnostics output directory (default {DIAG_DIR})",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    json_path, md_path, run_id = unique_run_paths("stage_a", args.out_dir)
    started = utc_stamp()
    results: dict[str, Any] = {
        "run_id": run_id,
        "started_utc": started,
        "soak_minutes": args.soak_minutes,
        "phases": {
            "load": "pending",
            "short": "pending",
            "long": "pending",
            "soak": "pending",
        },
        "failure_reasons": [],
        "cli": {
            "skip_load": args.skip_load,
            "skip_short": args.skip_short,
            "skip_soak": args.skip_soak,
            "soak_minutes": args.soak_minutes,
        },
    }
    st: dict = {}
    pid0: int | None = None

    def fail(reason: str, code: int = 1) -> int:
        results["failure_reasons"].append(reason)
        results["ended_utc"] = utc_stamp()
        results["verdict"] = "FAIL"
        results["pass"] = False
        try:
            st_now = status_dict()
            results.setdefault("meta", build_artifact_meta(
                st_now,
                flags=results.get("cli") or {},
                pid=st_now.get("pid"),
            ))
        except Exception:
            pass
        results["checks"] = results.get("checks") or {}
        persist(results, json_path, md_path)
        print(f"FAILED: {reason}")
        print(f"Wrote {json_path}")
        print(f"Wrote {md_path}")
        return code

    try:
        ok_pre, body_pre = health()
        results["health_pre_load"] = {"ok": ok_pre, "body": body_pre}

        if args.skip_load:
            if not ok_pre:
                return fail(f"health down at start with --skip-load: {body_pre}")
            st = status_dict()
            id_ok, id_reasons, id_detail = verify_skip_load_identity(st)
            results["skip_load_identity"] = id_detail
            results["skip_load_identity"]["ok"] = id_ok
            results["skip_load_identity"]["reasons"] = id_reasons
            if not id_ok:
                return fail(
                    "refuse --skip-load: config identity mismatch: "
                    + "; ".join(id_reasons)
                )
            print("Skipping load — server healthy and Stage A identity verified.")
            results["phases"]["load"] = "skipped_verified"
        else:
            print("Loading model (single attempt, wait up to 2400s)...")
            msg = load_model(
                MODEL_SPEC,
                CTX,
                rpc_targets=rpc_targets,
                refresh_rpc=refresh_rpc_filtered,
                phone_hosts=phone_hosts_stage_a(),
                wait_timeout=2400,
                schedule_mode="fastest",
                max_retries=0,
            )
            print(msg)
            results["phases"]["load"] = "loaded"
            results["load_message"] = msg

        # Health gate for benchmarks is post-load / verified reuse.
        ok_h, body_h = health()
        results["health_start"] = {"ok": ok_h, "body": body_h}
        if not ok_h:
            return fail(f"health down before benchmarks: {body_h}")

        st = status_dict()
        pid0 = st.get("pid")
        results["meta"] = build_artifact_meta(st, flags=results["cli"], pid=pid0)
        results["prompts"] = {"short": SHORT_PROMPTS, "long": LONG_PROMPTS}

        print("Warmup completion...")
        warm = chat_completion(8, "Say OK.")
        results["warmup"] = warm
        if not warm.get("ok"):
            return fail(f"warmup failed: {warm.get('failure_reason') or warm.get('error')}")

        short_runs: list[dict] = []
        if args.skip_short:
            print("Skipping short benchmark (--skip-short).")
            results["phases"]["short"] = "skipped_incomplete"
            results["short"] = {"runs": [], "summary": summarize_runs([]), "incomplete": True}
        else:
            print("10 short completions (max_tokens=32)...")
            for i, prompt in enumerate(SHORT_PROMPTS, 1):
                row = chat_completion(32, prompt)
                short_runs.append(row)
                print(
                    f"  short {i}/10 ok={row.get('ok')} truncated={row.get('truncated')} "
                    f"ttft_ms={row.get('ttft_ms')} prompt_ms={row.get('prompt_ms')} "
                    f"decode={row.get('decode_tok_s')} wall={row.get('elapsed_s')}s"
                )
                time.sleep(0.4)
            results["short"] = {"runs": short_runs, "summary": summarize_runs(short_runs)}
            results["phases"]["short"] = "done"

        long_runs: list[dict] = []
        print("3 long completions (max_tokens 128/192/256)...")
        for i, (prompt, mt) in enumerate(zip(LONG_PROMPTS, LONG_LIMITS), 1):
            row = chat_completion(mt, prompt)
            row["max_tokens"] = mt
            long_runs.append(row)
            print(
                f"  long {i}/3 max={mt} ok={row.get('ok')} truncated={row.get('truncated')} "
                f"ttft_ms={row.get('ttft_ms')} prompt_ms={row.get('prompt_ms')} "
                f"decode={row.get('decode_tok_s')} wall={row.get('elapsed_s')}s"
            )
            ok_mid, _ = health()
            if not ok_mid:
                results["long"] = {"runs": long_runs, "summary": summarize_runs(long_runs)}
                results["phases"]["long"] = "failed_health"
                return fail("health failed after long completion")
            time.sleep(1)
        results["long"] = {"runs": long_runs, "summary": summarize_runs(long_runs)}
        results["phases"]["long"] = "done"

        soak_rows: list[dict] = []
        soak_errors = 0
        crash = False
        pid_changed = False
        if args.skip_soak:
            print("Skipping soak (--skip-soak).")
            results["phases"]["soak"] = "skipped_incomplete"
            results["soak"] = {
                "iterations": 0,
                "errors": 0,
                "crash": False,
                "pid_changed": False,
                "rows": [],
                "summary": summarize_runs([]),
                "incomplete": True,
            }
        else:
            soak_start = time.time()
            soak_deadline = soak_start + args.soak_minutes * 60
            print(f"Soak ~{args.soak_minutes}m (short request every 30-60s)...")
            n = 0
            while time.time() < soak_deadline:
                n += 1
                row = chat_completion(
                    24, f"Soak ping {n}: reply with one short status sentence."
                )
                entry = {
                    "i": n,
                    "t": utc_stamp(),
                    "ok": row.get("ok"),
                    "elapsed_s": row.get("elapsed_s"),
                    "completion_tokens": row.get("completion_tokens"),
                    "decode_tok_s": row.get("decode_tok_s"),
                    "wall_tok_s": row.get("wall_tok_s"),
                    "ttft_ms": row.get("ttft_ms"),
                    "prompt_ms": row.get("prompt_ms"),
                    "truncated": row.get("truncated"),
                    "empty_content": row.get("empty_content"),
                    "error": row.get("error") or row.get("failure_reason"),
                }
                soak_rows.append(entry)
                if not row.get("ok"):
                    soak_errors += 1
                st_mid = status_dict()
                ok_mid, body_mid = health()
                if pid0 is not None and st_mid.get("pid") not in (None, pid0):
                    pid_changed = True
                    results["failure_reasons"].append(
                        f"pid changed during soak: {pid0} -> {st_mid.get('pid')}"
                    )
                remaining = max(0, soak_deadline - time.time())
                print(
                    f"  soak {n} ok={row.get('ok')} wall={row.get('elapsed_s')}s "
                    f"ttft_ms={row.get('ttft_ms')} health={ok_mid} remain={remaining:.0f}s"
                )
                if not ok_mid or not st_mid.get("running"):
                    crash = True
                    results["crash"] = {"at_iter": n, "health_body": body_mid, "status": {
                        k: st_mid.get(k) for k in ("running", "ready", "healthy", "error", "pid")
                    }}
                    break
                if pid_changed:
                    break
                if time.time() >= soak_deadline:
                    break
                pause = min(random.uniform(30, 60), max(0, soak_deadline - time.time()))
                if pause > 0:
                    time.sleep(pause)
            results["soak"] = {
                "iterations": len(soak_rows),
                "errors": soak_errors,
                "crash": crash,
                "pid_changed": pid_changed,
                "rows": soak_rows,
                "summary": summarize_runs(soak_rows),
            }
            results["phases"]["soak"] = "done" if not crash and not pid_changed else "failed"

        ok_end, body_end = health()
        results["health_end"] = {"ok": ok_end, "body": body_end}
        st_final = status_dict()
        results["meta"] = build_artifact_meta(
            st_final, flags=results["cli"], pid=st_final.get("pid")
        )
        results["ended_utc"] = utc_stamp()

        short_summary = (results.get("short") or {}).get("summary") or {}
        long_summary = (results.get("long") or {}).get("summary") or {}
        short_ok = (
            results["phases"].get("short") == "done"
            and bool(short_summary.get("all_ok"))
            and short_summary.get("n") == 10
        )
        long_ok = (
            results["phases"].get("long") == "done"
            and bool(long_summary.get("all_ok"))
            and long_summary.get("n") == 3
        )
        soak_phase = results["phases"].get("soak")
        soak_ok = (
            soak_phase == "done"
            and not (results.get("soak") or {}).get("crash")
            and (results.get("soak") or {}).get("errors") == 0
            and not (results.get("soak") or {}).get("pid_changed")
            and ok_end
        )
        # Explicit: every short AND every long must pass for stability PASS.
        checks = {
            "health_start_end": bool((results.get("health_start") or {}).get("ok")) and ok_end,
            "short_all_explicit": short_ok,
            "long_all_explicit": long_ok,
            "soak_stable": soak_ok if soak_phase != "skipped_incomplete" else False,
            "phases_complete": all(
                results["phases"].get(k) in {"done", "loaded", "skipped_verified"}
                for k in ("load", "short", "long", "soak")
            ),
        }
        if results["phases"].get("short") == "skipped_incomplete":
            checks["short_all_explicit"] = False
            results["failure_reasons"].append("short phase skipped (incomplete)")
        if results["phases"].get("soak") == "skipped_incomplete":
            checks["soak_stable"] = False
            results["failure_reasons"].append("soak phase skipped (incomplete)")
        if not short_ok and results["phases"].get("short") == "done":
            results["failure_reasons"].append("not every short completion passed")
        if not long_ok:
            results["failure_reasons"].append("not every long completion passed")
        if soak_phase == "done" and not soak_ok:
            results["failure_reasons"].append("soak unstable or health/pid failure")

        passed = all(checks.values())
        results["checks"] = checks
        results["pass"] = passed
        results["verdict"] = "PASS" if passed else "FAIL"
        # Truncation is recorded on each run / summary.n_truncated; not a throughput fail.

        persist(results, json_path, md_path)
        print(f"Wrote {json_path}")
        print(f"Wrote {md_path}")
        print(f"VERDICT: {results['verdict']}")
        return 0 if passed else 2

    except Exception as exc:
        results["exception"] = str(exc)
        results["failure_reasons"].append(f"exception: {exc}")
        results["ended_utc"] = utc_stamp()
        results["verdict"] = "FAIL"
        results["pass"] = False
        try:
            st_now = status_dict()
            results["meta"] = build_artifact_meta(
                st_now, flags=results.get("cli") or {}, pid=st_now.get("pid")
            )
            results["log_tail"] = log_tail(40)
        except Exception:
            pass
        persist(results, json_path, md_path)
        print(f"FAILED exception: {exc}")
        print(f"Partial results: {json_path}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
