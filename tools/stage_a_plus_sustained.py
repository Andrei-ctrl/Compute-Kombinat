#!/usr/bin/env python3
"""Stage A+: integration smoke and sustained back-to-back long completions.

No intentional sleeps between requests. Records duty cycle and compares
first vs last 10-minute decode medians for >10% drop.

Does not edit cluster-dashboard. Implement runner only — do not run full
live soak unless the operator explicitly starts it. The separate two-minute
smoke mode is an integration check, not sustained qualification.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent / "cluster-dashboard"
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS))

from stage_a_common import (  # noqa: E402
    DIAG_DIR,
    EXPECTED_BATCH,
    EXPECTED_CTX,
    EXPECTED_DEVICE,
    EXPECTED_NP,
    EXPECTED_RPC,
    EXPECTED_UBATCH,
    decode_drop_first_vs_last,
    duty_cycle_metrics,
    summarize_runs,
    unique_run_paths,
    utc_stamp,
    write_json,
    write_text,
)
from stage_a_status import (  # noqa: E402
    DEFAULT_DASHBOARD_URL,
    DashboardStatusError,
    fetch_dashboard_state,
    validate_dashboard_status,
)
from stage_a_workload import (  # noqa: E402
    LONG_LIMITS,
    LONG_PROMPTS,
    build_artifact_meta,
    chat_completion,
    health,
    verify_skip_load_identity,
)

DEFAULT_MAX_TOKENS = 256
DROP_THRESHOLD = 0.10
WINDOW_MINUTES = 10.0
SMOKE_DURATION_SECONDS = 120.0
SMOKE_WARMUP_TIMEOUT_SECONDS = 30.0
SMOKE_COMPLETION_TIMEOUT_SECONDS = 120.0
SMOKE_MIN_COMPLETION_TIMEOUT_SECONDS = 0.001


def dynamic_device_from_state(state: dict[str, Any] | None) -> str:
    """Return scheduler-selected device IDs for the current coordinator."""
    if isinstance(state, dict) and isinstance(state.get("llama"), dict):
        llama = state.get("llama")
    else:
        # Callers also pass the already-unwrapped llama object.
        llama = state if isinstance(state, dict) else None
    placement = llama.get("placement") if isinstance(llama, dict) else None
    rows = placement.get("predicted_devices") if isinstance(placement, dict) else None
    ids = [
        str(row.get("id") or "").strip()
        for row in (rows or [])
        if isinstance(row, dict) and str(row.get("id") or "").strip()
    ]
    return ",".join(ids) or EXPECTED_DEVICE


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Stage A+ sustained generation or explicit two-minute integration smoke."
        )
    )
    p.add_argument(
        "--minutes",
        type=int,
        choices=(30, 60),
        help="Sustained duration: 30 or 60 minutes (no intentional sleeps).",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run the fixed two-minute integration smoke (not sustained qualification).",
    )
    p.add_argument(
        "--allow-live-inference",
        action="store_true",
        help="Explicitly authorize live model inference for --smoke.",
    )
    p.add_argument(
        "--skip-load",
        action="store_true",
        help="Require healthy server with verified Stage A config identity.",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Long completion max_tokens (default {DEFAULT_MAX_TOKENS}).",
    )
    p.add_argument(
        "--prompt-index",
        type=int,
        default=0,
        help="Which LONG_PROMPTS entry to cycle (default 0).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DIAG_DIR,
        help=f"Output directory (default {DIAG_DIR}).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned config and exit without contacting the server.",
    )
    p.add_argument(
        "--dashboard-url",
        default=DEFAULT_DASHBOARD_URL,
        help=f"Running dashboard base URL (default {DEFAULT_DASHBOARD_URL}).",
    )
    args = p.parse_args(argv)
    if args.smoke:
        if args.minutes is not None:
            p.error("--smoke has a fixed two-minute duration; do not pass --minutes")
        if not args.allow_live_inference and not args.dry_run:
            p.error("--smoke requires explicit --allow-live-inference opt-in")
        if args.skip_load:
            p.error("--smoke always verifies the running identity; --skip-load is not applicable")
    elif args.minutes is None:
        p.error("either --smoke or --minutes (30 or 60) is required")
    elif args.allow_live_inference:
        p.error("--allow-live-inference is only valid with --smoke")
    return args


def pick_prompt(index: int) -> str:
    if not LONG_PROMPTS:
        return "Write a technical paragraph about distributed LLM inference."
    return LONG_PROMPTS[index % len(LONG_PROMPTS)]


def render_markdown(results: dict) -> str:
    duty = results.get("duty_cycle") or {}
    drop = results.get("decode_drop") or {}
    summary = results.get("summary") or {}
    lines = [
        f"# Stage A+ sustained — {results.get('verdict', 'UNKNOWN')}",
        "",
        f"Run id: `{results.get('run_id')}`",
        f"Minutes: **{results.get('minutes')}** (back-to-back, no intentional sleeps)",
        f"Started UTC: {results.get('started_utc')} → {results.get('ended_utc')}",
        f"RPC: `{EXPECTED_RPC}`",
        f"Device: `{EXPECTED_DEVICE}`",
        f"Flags: ctx {EXPECTED_CTX} / b{EXPECTED_BATCH} / ub{EXPECTED_UBATCH} / np{EXPECTED_NP}",
        f"max_tokens: {results.get('max_tokens')}",
        "",
        "## Duty cycle",
        "",
        f"- Wall elapsed: {duty.get('wall_elapsed_s')} s",
        f"- Request time: {duty.get('request_time_s')} s",
        f"- Idle time: {duty.get('idle_time_s')} s",
        f"- Duty cycle: {duty.get('duty_cycle')}",
        f"- Requests: {duty.get('n_ok')}/{duty.get('n_requests')} ok",
        "",
        "## Throughput summary",
        "",
        f"- Decode tok/s median / mean: {summary.get('decode_tok_s_median')} / {summary.get('decode_tok_s_mean')}",
        f"- Wall tok/s median: {summary.get('wall_tok_s_median')}",
        f"- TTFT ms median (stream first visible): {summary.get('ttft_ms_median')}",
        f"- Truncated (flagged separately): {summary.get('n_truncated')}",
        f"- Empty fails: {summary.get('n_empty')}",
        "",
        "## First vs last window decode",
        "",
        f"- Window: {drop.get('window_minutes')} min",
        f"- First median: {drop.get('first_median')} (n={drop.get('first_n')})",
        f"- Last median: {drop.get('last_median')} (n={drop.get('last_n')})",
        f"- Drop: {drop.get('drop_pct')}% (threshold {float(drop.get('threshold') or 0)*100:.0f}%)",
        f"- Exceeds >10% drop: **{drop.get('exceeds_threshold')}**",
        "",
        "## Health / placement",
        "",
        f"- Health start/end: {(results.get('health_start') or {}).get('ok')} / "
        f"{(results.get('health_end') or {}).get('ok')}",
        f"- Peer/crash: {results.get('crash')}",
        f"- PID changed: {results.get('pid_changed')}",
        "",
        "## Checks",
        "",
        "| Check | Result |",
        "|-------|--------|",
    ]
    for name, val in (results.get("checks") or {}).items():
        status = "PASS" if val is True else "FAIL" if val is False else "INCONCLUSIVE"
        lines.append(f"| {name} | {status} |")
    lines += ["", f"## Verdict: **{results.get('verdict')}**", ""]
    if results.get("failure_reasons"):
        lines.append("Failure reasons:")
        for fr in results["failure_reasons"]:
            lines.append(f"- {fr}")
        lines.append("")
    if results.get("inconclusive_reasons"):
        lines.append("Insufficient evidence:")
        for reason in results["inconclusive_reasons"]:
            lines.append(f"- {reason}")
        lines.append("")
    return "\n".join(lines) + "\n"


def persist(results: dict, json_path: Path, md_path: Path) -> None:
    write_json(json_path, results)
    write_text(md_path, render_markdown(results))


def _dashboard_failure_is_inconclusive(
    state: dict[str, Any], reasons: list[str]
) -> bool:
    """Distinguish unavailable dashboard evidence from an observed mismatch."""
    llama = state.get("llama")
    placement = llama.get("placement") if isinstance(llama, dict) else None
    predicted = (
        placement.get("predicted_devices") or placement.get("devices")
        if isinstance(placement, dict)
        else None
    )
    actual = (
        llama.get("actual_allocation") or llama.get("actual")
        if isinstance(llama, dict)
        else None
    )
    actual_devices = actual.get("devices") if isinstance(actual, dict) else None
    for reason in reasons:
        normalized = reason.lower()
        if "placement device order mismatch" in normalized and not predicted:
            continue
        if "actual allocation device order mismatch" in normalized and not actual_devices:
            continue
        if (
            "mismatch" in normalized
            or "does not match the plan" in normalized
            or "reports coordinator not" in normalized
            or (
                "not active" in normalized
                and "unknown" not in normalized
            )
        ):
            return False

    llama = state.get("llama")
    if not isinstance(llama, dict):
        return True

    pid = llama.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return True
    if any(llama.get(key) is None for key in ("running", "ready", "healthy")):
        return True
    if not llama.get("rpc"):
        return True
    worker_rows = state.get("workers_status")
    if not isinstance(worker_rows, list):
        return True
    workers = {
        str(row.get("endpoint") or "").strip(): row
        for row in worker_rows
        if isinstance(row, dict)
    }
    for endpoint in EXPECTED_RPC.split(","):
        worker = workers.get(endpoint.strip())
        if worker is None or not worker.get("state"):
            return True

    if not predicted:
        return True
    if not isinstance(actual, dict) or not actual_devices:
        return True
    if llama.get("placement_match") is None:
        return True

    incomplete_markers = (
        "missing",
        "cannot verify",
        "does not expose",
        "unavailable",
        "no worker status",
        "state unknown",
    )
    return bool(reasons) and all(
        any(marker in reason.lower() for marker in incomplete_markers)
        for reason in reasons
    )


def _identity_failure_is_inconclusive(reasons: list[str]) -> bool:
    incomplete_markers = ("missing", "cannot verify", "unavailable")
    return bool(reasons) and all(
        any(marker in reason.lower() for marker in incomplete_markers)
        for reason in reasons
    )


def render_smoke_markdown(results: dict[str, Any]) -> str:
    lines = [
        f"# Stage A+ integration smoke — {results.get('verdict', 'SMOKE_FAILED')}",
        "",
        "**This is a two-minute integration smoke, not a 30-minute soak or "
        "sustained qualification.**",
        "",
        f"Run id: `{results.get('run_id')}`",
        f"Target duration: {results.get('target_duration_s')} seconds",
        f"Elapsed duration: {results.get('duration_s')} seconds",
        f"Started UTC: {results.get('started_utc')} → {results.get('ended_utc')}",
        f"RPC: `{EXPECTED_RPC}`",
        f"Device: `{EXPECTED_DEVICE}`",
        f"max_tokens: {results.get('max_tokens')}",
        "",
        "## Smoke checks",
        "",
        "| Check | Result |",
        "|-------|--------|",
    ]
    for name, value in (results.get("checks") or {}).items():
        lines.append(f"| {name} | {'PASS' if value else 'FAIL'} |")
    lines += [
        "",
        f"Requests: {len(results.get('rows') or [])}",
        f"Smoke healthy: **{results.get('smoke_healthy')}**",
        f"## Verdict: **{results.get('verdict')}**",
        "",
        "**Sustained qualification: NOT EVALUATED.**",
        "",
    ]
    if results.get("failure_reasons"):
        lines += ["Failure reasons:", ""]
        lines.extend(f"- {reason}" for reason in results["failure_reasons"])
        lines.append("")
    return "\n".join(lines)


def persist_smoke(results: dict[str, Any], json_path: Path, md_path: Path) -> None:
    write_json(json_path, results)
    write_text(md_path, render_smoke_markdown(results))


def _validate_smoke_placement(
    status_ok: bool, detail: dict[str, Any]
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    placement = detail.get("placement")
    devices = (
        placement.get("predicted_devices") or placement.get("devices") or []
        if isinstance(placement, dict)
        else []
    )
    if not devices:
        reasons.append("dashboard does not expose coordinator placement devices")
    if detail.get("placement_check") != "match":
        reasons.append("dashboard does not confirm actual placement matches the plan")
    return status_ok and not reasons, reasons


def run_smoke(args: argparse.Namespace) -> int:
    """Run an explicitly authorized integration smoke without qualification semantics."""
    json_path, md_path, run_id = unique_run_paths(
        "stage_a_plus_smoke", args.out_dir, extra="2m"
    )
    results: dict[str, Any] = {
        "run_id": run_id,
        "mode": "integration_smoke",
        "qualification": "not_evaluated",
        "sustained_qualification_pass": False,
        "started_utc": utc_stamp(),
        "target_duration_s": SMOKE_DURATION_SECONDS,
        "duration_s": 0.0,
        "duration_reached": False,
        "max_tokens": args.max_tokens,
        "prompt": pick_prompt(args.prompt_index),
        "cli": {
            "smoke": True,
            "allow_live_inference": args.allow_live_inference,
            "max_tokens": args.max_tokens,
            "prompt_index": args.prompt_index,
            "dashboard_url": args.dashboard_url,
        },
        "failure_reasons": [],
        "rows": [],
    }

    def reject_status(label: str, state: dict[str, Any]) -> tuple[bool, dict[str, Any], dict[str, Any] | None]:
        llama = state.get("llama") if isinstance(state, dict) else None
        placement = llama.get("placement") if isinstance(llama, dict) else None
        selected = placement.get("predicted_devices") if isinstance(placement, dict) else None
        dynamic_device = ",".join(
            str(row.get("id") or "").strip()
            for row in (selected or [])
            if isinstance(row, dict) and str(row.get("id") or "").strip()
        ) or EXPECTED_DEVICE
        status_ok, reasons, detail = validate_dashboard_status(
            state,
            expected_device=dynamic_device,
        )
        placement_ok, placement_reasons = _validate_smoke_placement(status_ok, detail)
        reasons.extend(placement_reasons)
        st = state.get("llama")
        results[f"dashboard_status_{label}"] = {
            **detail,
            "ok": placement_ok,
            "reasons": reasons,
        }
        if not placement_ok:
            results["failure_reasons"].append(
                f"dashboard coordinator status validation failed at {label}: "
                + "; ".join(reasons)
            )
        return placement_ok, detail, st if isinstance(st, dict) else None

    def read_status(label: str) -> tuple[bool, dict[str, Any], dict[str, Any] | None]:
        try:
            return reject_status(label, fetch_dashboard_state(args.dashboard_url))
        except DashboardStatusError as exc:
            results[f"dashboard_status_{label}"] = {"ok": False, "error": str(exc)}
            results["failure_reasons"].append(str(exc))
            return False, {"placement_check": "unavailable"}, None

    pid0: int | None = None
    pid_stable = True
    try:
        ok_start, body_start = health()
        results["health_start"] = {"ok": ok_start, "body": body_start}
        if not ok_start:
            results["failure_reasons"].append(f"health down at start: {body_start}")

        status_ok, detail, st0 = read_status("start")
        identity_ok = False
        if st0 is not None:
            identity_ok, identity_reasons, identity_detail = verify_skip_load_identity(
                st0,
                expected_device=dynamic_device_from_state(st0),
            )
            results["identity_status_start"] = {
                **identity_detail,
                "ok": identity_ok,
                "reasons": identity_reasons,
            }
            if not identity_ok:
                results["failure_reasons"].append(
                    "coordinator model/RPC/device identity mismatch: "
                    + "; ".join(identity_reasons)
                )
        else:
            results["identity_status_start"] = {"ok": False, "reasons": ["coordinator unavailable"]}
        pid0 = st0.get("pid") if st0 else None
        if ok_start and status_ok and identity_ok:
            results["meta"] = {
                "pid": pid0,
                "model": st0.get("model"),
                "model_info": st0.get("model_info"),
                "rpc": (detail.get("coordinator") or {}).get("rpc"),
                "placement": detail.get("placement"),
                "placement_check": detail.get("placement_check"),
                "actual_allocation": detail.get("actual_allocation"),
            }
            warm = chat_completion(
                8, "Say OK.", timeout=SMOKE_WARMUP_TIMEOUT_SECONDS
            )
            results["warmup"] = warm
            if not warm.get("ok"):
                results["failure_reasons"].append(
                    f"warmup streamed completion failed: "
                    f"{warm.get('failure_reason') or warm.get('error') or 'invalid response'}"
                )
            else:
                workload_started = time.perf_counter()
                deadline = workload_started + SMOKE_DURATION_SECONDS
                n = 0
                while True:
                    request_started = time.perf_counter()
                    remaining_s = deadline - request_started
                    if remaining_s < SMOKE_MIN_COMPLETION_TIMEOUT_SECONDS:
                        break
                    n += 1
                    prompt = pick_prompt(args.prompt_index + n - 1) + f" Integration smoke #{n}."
                    row = chat_completion(
                        args.max_tokens,
                        prompt,
                        timeout=min(SMOKE_COMPLETION_TIMEOUT_SECONDS, remaining_s),
                    )
                    entry = {
                        "i": n,
                        "t": utc_stamp(),
                        "t_mono": request_started,
                        "ok": bool(row.get("ok")),
                        "elapsed_s": row.get("elapsed_s"),
                        "completion_tokens": row.get("completion_tokens"),
                        "ttft_ms": row.get("ttft_ms"),
                        "decode_tok_s": row.get("decode_tok_s"),
                        "error": row.get("error") or row.get("failure_reason"),
                    }
                    results["rows"].append(entry)
                    if not entry["ok"]:
                        results["failure_reasons"].append(
                            f"streamed completion {n} failed: "
                            f"{entry.get('error') or 'empty/invalid response'}"
                        )
                        break

                    ok_mid, body_mid = health()
                    results["health_last"] = {"ok": ok_mid, "body": body_mid}
                    mid_ok, _, st_mid = read_status("last")
                    id_mid_ok = False
                    if st_mid:
                        id_mid_ok, id_mid_reasons, id_mid_detail = verify_skip_load_identity(
                            st_mid,
                            expected_device=dynamic_device_from_state(st_mid),
                        )
                        results["identity_status_last"] = {
                            **id_mid_detail,
                            "ok": id_mid_ok,
                            "reasons": id_mid_reasons,
                        }
                        if pid0 is not None and st_mid.get("pid") != pid0:
                            pid_stable = False
                            results["failure_reasons"].append(
                                f"coordinator PID changed: {pid0} -> {st_mid.get('pid')}"
                            )
                    else:
                        results["identity_status_last"] = {"ok": False, "reasons": ["coordinator unavailable"]}
                    if not id_mid_ok:
                        reasons = results["identity_status_last"].get("reasons") or []
                        results["failure_reasons"].append(
                            "coordinator model/RPC/device identity changed during smoke: "
                            + "; ".join(reasons)
                        )
                    if not ok_mid:
                        results["failure_reasons"].append(f"health failed during smoke: {body_mid}")
                    if not mid_ok or not id_mid_ok or not ok_mid or not pid_stable:
                        break

                results["duration_s"] = round(time.perf_counter() - workload_started, 3)
                results["duration_reached"] = (
                    results["duration_s"] >= SMOKE_DURATION_SECONDS
                )
                if not results["duration_reached"]:
                    results["failure_reasons"].append(
                        f"smoke stopped early: {results['duration_s']}s "
                        f"< {SMOKE_DURATION_SECONDS}s"
                    )

        ok_end, body_end = health()
        results["health_end"] = {"ok": ok_end, "body": body_end}
        final_ok, final_detail, st_final = read_status("end")
        final_identity_ok = False
        if st_final:
            final_identity_ok, final_reasons, final_identity_detail = verify_skip_load_identity(
                st_final,
                expected_device=dynamic_device_from_state(st_final),
            )
            results["identity_status_end"] = {
                **final_identity_detail,
                "ok": final_identity_ok,
                "reasons": final_reasons,
            }
            if pid0 is not None and st_final.get("pid") != pid0:
                pid_stable = False
                results["failure_reasons"].append(
                    f"coordinator PID changed by final check: {pid0} -> {st_final.get('pid')}"
                )
            results["meta_end"] = {
                "pid": st_final.get("pid"),
                "model": st_final.get("model"),
                "rpc": (final_detail.get("coordinator") or {}).get("rpc"),
                "placement_check": final_detail.get("placement_check"),
                "actual_allocation": final_detail.get("actual_allocation"),
            }
            if not final_identity_ok:
                results["failure_reasons"].append(
                    "coordinator model/RPC/device identity mismatch at end: "
                    + "; ".join(final_reasons)
                )
        if not ok_end:
            results["failure_reasons"].append(f"health down at end: {body_end}")
        results["checks"] = {
            "health_start_end": ok_start and ok_end,
            "coordinator_status_start_end": status_ok and final_ok,
            "coordinator_identity_stable": identity_ok
            and bool((results.get("identity_status_last") or {}).get("ok", identity_ok))
            and final_identity_ok,
            "coordinator_pid_stable": pid_stable
            and bool(st0 and st_final and st0.get("pid") == st_final.get("pid")),
            "warmup": bool((results.get("warmup") or {}).get("ok")),
            "streamed_completions": bool(results["rows"])
            and all(row.get("ok") for row in results["rows"]),
            "duration_reached": bool(results.get("duration_reached")),
            "final_healthy_state": bool(ok_end and final_ok and final_identity_ok),
        }
    except Exception as exc:
        results["exception"] = str(exc)
        results["failure_reasons"].append(f"exception: {exc}")

    results["ended_utc"] = utc_stamp()
    healthy = bool(results.get("checks")) and all(results["checks"].values()) and not results["failure_reasons"]
    results["smoke_healthy"] = healthy
    results["verdict"] = "SMOKE_HEALTHY" if healthy else "SMOKE_FAILED"
    persist_smoke(results, json_path, md_path)
    print(f"Smoke verdict: {results['verdict']}")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0 if healthy else 2


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        if args.dry_run:
            plan = {
                "mode": "integration_smoke",
                "target_duration_s": SMOKE_DURATION_SECONDS,
                "max_tokens": args.max_tokens,
                "note": "dry-run only; no live inference executed",
            }
            print(json.dumps(plan, indent=2))
            return 0
        return run_smoke(args)
    json_path, md_path, run_id = unique_run_paths(
        "stage_a_plus_sustained",
        args.out_dir,
        extra=f"{args.minutes}m",
    )
    prompt = pick_prompt(args.prompt_index)
    results: dict[str, Any] = {
        "run_id": run_id,
        "started_utc": utc_stamp(),
        "minutes": args.minutes,
        "max_tokens": args.max_tokens,
        "prompt": prompt,
        "cli": {
            "minutes": args.minutes,
            "skip_load": args.skip_load,
            "max_tokens": args.max_tokens,
            "prompt_index": args.prompt_index,
            "dashboard_url": args.dashboard_url,
        },
        "failure_reasons": [],
        "inconclusive_reasons": [],
        "rows": [],
    }
    last_status: dict[str, Any] | None = None

    if args.dry_run:
        plan = {
            "run_id": run_id,
            "minutes": args.minutes,
            "max_tokens": args.max_tokens,
            "prompt": prompt,
            "out_json": str(json_path),
            "out_md": str(md_path),
            "expected_rpc": EXPECTED_RPC,
            "expected_device": EXPECTED_DEVICE,
            "note": "dry-run only; no live soak executed",
        }
        print(json.dumps(plan, indent=2))
        return 0

    def finish_early(
        reason: str, *, verdict: str = "FAIL", code: int = 2
    ) -> int:
        nonlocal last_status
        if verdict == "FAIL":
            results["failure_reasons"].append(reason)
        else:
            results["inconclusive_reasons"].append(reason)
        results["ended_utc"] = utc_stamp()
        results["verdict"] = verdict
        results["pass"] = False
        try:
            state = fetch_dashboard_state(args.dashboard_url)
            st = state.get("llama")
            if isinstance(st, dict):
                last_status = st
                results["meta"] = build_artifact_meta(
                    st,
                    flags=results["cli"],
                    pid=st.get("pid"),
                    include_local_log_tail=False,
                )
        except Exception:
            pass
        # Finalize partial duty/drop if any rows exist.
        rows = results.get("rows") or []
        if rows:
            t_mono0 = float(rows[0].get("t_mono") or time.perf_counter())
            wall = time.perf_counter() - t_mono0
            req = sum(float(r.get("elapsed_s") or 0) for r in rows)
            results["duty_cycle"] = duty_cycle_metrics(
                wall_elapsed_s=wall,
                request_time_s=req,
                n_requests=len(rows),
                n_ok=sum(1 for r in rows if r.get("ok")),
            )
            results["summary"] = summarize_runs(rows)
            results["decode_drop"] = decode_drop_first_vs_last(
                rows,
                total_minutes=float(args.minutes),
                window_minutes=WINDOW_MINUTES,
                drop_threshold=DROP_THRESHOLD,
            )
        persist(results, json_path, md_path)
        print(f"{verdict}: {reason}")
        print(f"Wrote {json_path}")
        return code

    try:
        ok_h, body_h = health()
        results["health_start"] = {"ok": ok_h, "body": body_h}
        if not ok_h:
            return finish_early(f"health down at start: {body_h}")

        try:
            state = fetch_dashboard_state(args.dashboard_url)
        except DashboardStatusError as exc:
            results["dashboard_status_start"] = {"ok": False, "error": str(exc)}
            return finish_early(
                f"dashboard status unavailable at preflight: {exc}",
                verdict="INCONCLUSIVE",
            )
        st = state.get("llama")
        status_ok, status_reasons, status_detail = validate_dashboard_status(state)
        results["dashboard_status_start"] = {
            **status_detail,
            "ok": status_ok,
            "reasons": status_reasons,
        }
        if not status_ok:
            reason = "dashboard coordinator status validation failed: " + "; ".join(status_reasons)
            status_verdict = (
                "INCONCLUSIVE"
                if _dashboard_failure_is_inconclusive(state, status_reasons)
                else "FAIL"
            )
            return finish_early(reason, verdict=status_verdict)
        if not isinstance(st, dict):
            return finish_early(
                "dashboard API status is missing coordinator details",
                verdict="INCONCLUSIVE",
            )
        last_status = st
        if args.skip_load:
            id_ok, id_reasons, id_detail = verify_skip_load_identity(st)
            results["skip_load_identity"] = {**id_detail, "ok": id_ok, "reasons": id_reasons}
            if not id_ok:
                reason = "refuse --skip-load: config identity mismatch: " + "; ".join(id_reasons)
                identity_verdict = (
                    "INCONCLUSIVE"
                    if _identity_failure_is_inconclusive(id_reasons)
                    else "FAIL"
                )
                return finish_early(reason, verdict=identity_verdict)
            print("Stage A identity verified; starting sustained generation.")
        else:
            # Sustained harness does not load; require already-loaded matching topology.
            id_ok, id_reasons, id_detail = verify_skip_load_identity(st)
            results["skip_load_identity"] = {**id_detail, "ok": id_ok, "reasons": id_reasons}
            if not id_ok:
                reason = (
                    "running server identity mismatch (load via stage_a_workload first): "
                    + "; ".join(id_reasons)
                )
                identity_verdict = (
                    "INCONCLUSIVE"
                    if _identity_failure_is_inconclusive(id_reasons)
                    else "FAIL"
                )
                return finish_early(reason, verdict=identity_verdict)

        pid0 = st.get("pid")
        results["meta"] = build_artifact_meta(
            st, flags=results["cli"], pid=pid0, include_local_log_tail=False
        )

        print("Warmup...")
        warm = chat_completion(8, "Say OK.")
        results["warmup"] = warm
        if not warm.get("ok"):
            return finish_early(
                f"warmup failed: {warm.get('failure_reason') or warm.get('error')}"
            )

        deadline = time.perf_counter() + args.minutes * 60.0
        t0 = time.perf_counter()
        rows: list[dict] = []
        dashboard_observations = ["PASS"]
        identity_observations = ["PASS"]
        crash = False
        pid_changed = False
        identity_changed = False
        n = 0
        print(
            f"Sustained {args.minutes}m back-to-back long completions "
            f"(max_tokens={args.max_tokens}, no sleeps)..."
        )
        while time.perf_counter() < deadline:
            n += 1
            t_req = time.perf_counter()
            # Rotate long prompt variants for equivalent long workload.
            use_prompt = pick_prompt(args.prompt_index + (n - 1) % max(1, len(LONG_PROMPTS)))
            # Prefer cycling LONG_LIMITS when max_tokens is default family.
            mt = args.max_tokens
            if args.max_tokens == DEFAULT_MAX_TOKENS and LONG_LIMITS:
                mt = LONG_LIMITS[(n - 1) % len(LONG_LIMITS)]
            row = chat_completion(mt, use_prompt + f" Sustained #{n}.")
            entry = {
                "i": n,
                "t": utc_stamp(),
                "t_mono": t_req,
                "ok": row.get("ok"),
                "elapsed_s": row.get("elapsed_s"),
                "completion_tokens": row.get("completion_tokens"),
                "prompt_tokens": row.get("prompt_tokens"),
                "decode_tok_s": row.get("decode_tok_s"),
                "wall_tok_s": row.get("wall_tok_s"),
                "ttft_ms": row.get("ttft_ms"),
                "prompt_ms": row.get("prompt_ms"),
                "truncated": row.get("truncated"),
                "empty_content": row.get("empty_content"),
                "finish_reason": row.get("finish_reason"),
                "max_tokens": mt,
                "preview": row.get("preview"),
                "error": row.get("error") or row.get("failure_reason"),
            }
            rows.append(entry)
            results["rows"] = rows
            ok_mid, body_mid = health()
            print(
                f"  #{n} ok={entry['ok']} truncated={entry['truncated']} "
                f"toks={entry['completion_tokens']} decode={entry['decode_tok_s']} "
                f"ttft_ms={entry['ttft_ms']} wall={entry['elapsed_s']}s"
            )
            if not entry["ok"]:
                results["failure_reasons"].append(
                    f"request {n} failed: {entry.get('error') or 'empty/invalid'}"
                )
            try:
                status_fetch_error = False
                state_mid = fetch_dashboard_state(args.dashboard_url)
                st_mid = state_mid.get("llama")
                status_ok, status_reasons, status_detail = validate_dashboard_status(state_mid)
                if isinstance(st_mid, dict):
                    last_status = st_mid
            except DashboardStatusError as exc:
                status_fetch_error = True
                state_mid = {}
                status_ok = False
                status_reasons = [str(exc)]
                status_detail = {"placement_check": "unavailable"}
                st_mid = None
            results["dashboard_status_last"] = {
                **status_detail,
                "ok": status_ok,
                "reasons": status_reasons,
            }
            if not status_ok:
                status_verdict = (
                    "FAIL"
                    if status_fetch_error
                    else "INCONCLUSIVE"
                    if _dashboard_failure_is_inconclusive(state_mid, status_reasons)
                    else "FAIL"
                )
                dashboard_observations.append(status_verdict)
                status_reason = (
                    "dashboard coordinator status validation failed: "
                    + "; ".join(status_reasons)
                )
                results[
                    "inconclusive_reasons"
                    if status_verdict == "INCONCLUSIVE"
                    else "failure_reasons"
                ].append(status_reason)
                coordinator_down = isinstance(st_mid, dict) and not st_mid.get("running")
                if not ok_mid or coordinator_down:
                    crash = True
                    results["crash"] = {
                        "at_iter": n,
                        "health_body": body_mid,
                        "reason": (
                            "llama-server health endpoint failed"
                            if not ok_mid
                            else "dashboard reports coordinator not running"
                        ),
                    }
                if not ok_mid:
                    results["failure_reasons"].append(
                        f"health failed during sustained run: {body_mid}"
                    )
                break
            if not ok_mid:
                results["failure_reasons"].append(
                    f"health failed during sustained run: {body_mid}"
                )
                crash = True
                results["crash"] = {
                    "at_iter": n,
                    "health_body": body_mid,
                    "reason": "llama-server health endpoint failed",
                }
                break
            id_ok, id_reasons, id_detail = verify_skip_load_identity(st_mid)
            results["identity_status_last"] = {
                **id_detail,
                "ok": id_ok,
                "reasons": id_reasons,
            }
            if not id_ok:
                identity_verdict = (
                    "INCONCLUSIVE"
                    if _identity_failure_is_inconclusive(id_reasons)
                    else "FAIL"
                )
                identity_observations.append(identity_verdict)
                if identity_verdict == "FAIL":
                    identity_changed = True
                    results["failure_reasons"].append(
                        "running server identity changed: " + "; ".join(id_reasons)
                    )
                else:
                    results["inconclusive_reasons"].append(
                        "running server identity could not be verified: "
                        + "; ".join(id_reasons)
                    )
                break
            if pid0 is not None and st_mid.get("pid") != pid0:
                pid_changed = True
                results["failure_reasons"].append(
                    f"pid changed: {pid0} -> {st_mid.get('pid')}"
                )
                break
            # No intentional sleep — immediately continue until deadline.

        wall_elapsed = time.perf_counter() - t0
        request_time = sum(float(r.get("elapsed_s") or 0) for r in rows)
        results["duty_cycle"] = duty_cycle_metrics(
            wall_elapsed_s=wall_elapsed,
            request_time_s=request_time,
            n_requests=len(rows),
            n_ok=sum(1 for r in rows if r.get("ok")),
        )
        results["summary"] = summarize_runs(rows)
        results["decode_drop"] = decode_drop_first_vs_last(
            rows,
            total_minutes=float(args.minutes),
            window_minutes=WINDOW_MINUTES,
            drop_threshold=DROP_THRESHOLD,
        )
        results["crash"] = crash
        results["pid_changed"] = pid_changed
        results["identity_changed"] = identity_changed

        ok_end, body_end = health()
        results["health_end"] = {"ok": ok_end, "body": body_end}
        st_final: dict[str, Any] | None = None
        try:
            state_final = fetch_dashboard_state(args.dashboard_url)
            st_final = state_final.get("llama")
            status_ok, status_reasons, status_detail = validate_dashboard_status(state_final)
            results["dashboard_status_end"] = {
                **status_detail,
                "ok": status_ok,
                "reasons": status_reasons,
            }
            if isinstance(st_final, dict):
                last_status = st_final
                identity_ok, identity_reasons, identity_detail = verify_skip_load_identity(
                    st_final
                )
                results["identity_status_end"] = {
                    **identity_detail,
                    "ok": identity_ok,
                    "reasons": identity_reasons,
                }
                if not identity_ok:
                    identity_verdict = (
                        "INCONCLUSIVE"
                        if _identity_failure_is_inconclusive(identity_reasons)
                        else "FAIL"
                    )
                    identity_observations.append(identity_verdict)
                    if identity_verdict == "FAIL":
                        identity_changed = True
                        results["failure_reasons"].append(
                            "running server identity changed at end: "
                            + "; ".join(identity_reasons)
                        )
                    else:
                        results["inconclusive_reasons"].append(
                            "running server identity could not be verified at end: "
                            + "; ".join(identity_reasons)
                        )
                else:
                    identity_observations.append("PASS")
                if pid0 is not None and st_final.get("pid") != pid0:
                    pid_changed = True
                    results["failure_reasons"].append(
                        f"pid changed by final check: {pid0} -> {st_final.get('pid')}"
                    )
                results["meta"] = build_artifact_meta(
                    st_final,
                    flags=results["cli"],
                    pid=st_final.get("pid"),
                    include_local_log_tail=False,
                )
                results["log_tail"] = st_final.get("log_tail") or []
            if not status_ok:
                status_verdict = (
                    "INCONCLUSIVE"
                    if _dashboard_failure_is_inconclusive(state_final, status_reasons)
                    else "FAIL"
                )
                dashboard_observations.append(status_verdict)
                results[
                    "inconclusive_reasons"
                    if status_verdict == "INCONCLUSIVE"
                    else "failure_reasons"
                ].append(
                    "dashboard coordinator status validation failed at end: "
                    + "; ".join(status_reasons)
                )
            else:
                dashboard_observations.append("PASS")
        except DashboardStatusError as exc:
            results["dashboard_status_end"] = {"ok": False, "error": str(exc)}
            dashboard_observations.append("FAIL")
            results["failure_reasons"].append(str(exc))
        if not isinstance(st_final, dict):
            identity_observations.append("INCONCLUSIVE")
            results["inconclusive_reasons"].append(
                "coordinator identity and PID could not be verified at end"
            )
        if not ok_end:
            results["failure_reasons"].append(f"health down at end: {body_end}")
        results["identity_changed"] = identity_changed
        st_final = last_status or {}
        results["ended_utc"] = utc_stamp()
        results.setdefault("log_tail", st_final.get("log_tail") or [])

        drop = results["decode_drop"]
        all_ok = bool((results["summary"] or {}).get("all_ok")) and len(rows) > 0
        duration_reached = wall_elapsed >= args.minutes * 60.0
        results["duration_s"] = round(wall_elapsed, 3)
        results["duration_reached"] = duration_reached
        drop_data_complete = (
            drop.get("first_n", 0) > 0
            and drop.get("last_n", 0) > 0
            and drop.get("first_median") is not None
            and drop.get("last_median") is not None
            and isinstance(drop.get("exceeds_threshold"), bool)
        )
        dashboard_status_check = (
            False
            if "FAIL" in dashboard_observations
            else None
            if "INCONCLUSIVE" in dashboard_observations
            else True
        )
        identity_check = (
            False
            if "FAIL" in identity_observations
            else None
            if "INCONCLUSIVE" in identity_observations
            else True
        )
        decode_drop_check = (
            None
            if not drop_data_complete
            else not drop.get("exceeds_threshold")
        )
        request_check = (
            None
            if not rows
            else all_ok
        )
        duration_check = True if duration_reached else None
        checks = {
            "health_start_end": ok_h and ok_end,
            "all_requests_valid": request_check,
            "no_crash": not crash,
            "pid_stable": (
                False
                if pid_changed
                else None
                if "INCONCLUSIVE" in dashboard_observations
                else True
            ),
            "identity_stable": identity_check,
            "dashboard_status_available": dashboard_status_check,
            "actual_placement_verified": dashboard_status_check,
            "decode_drop_ok": decode_drop_check,
            "duration_reached": duration_check,
        }
        if drop.get("exceeds_threshold") is True:
            results["failure_reasons"].append(
                f"decode drop {drop.get('drop_pct')}% exceeds 10% "
                f"(first={drop.get('first_median')} last={drop.get('last_median')})"
            )
        elif not drop_data_complete:
            results["inconclusive_reasons"].append(
                "decode degradation could not be evaluated from both required windows"
            )
        if not duration_reached:
            results["inconclusive_reasons"].append(
                f"requested duration not reached: wall {wall_elapsed:.1f}s "
                f"< {args.minutes * 60.0:.1f}s"
            )
        if not rows:
            results["inconclusive_reasons"].append(
                "no sustained requests were observed"
            )
        elif not all_ok:
            results["failure_reasons"].append("not all sustained requests valid")
        if dashboard_status_check is None:
            results["inconclusive_reasons"].append(
                "one or more coordinator status observations were incomplete"
            )
        if identity_check is None:
            results["inconclusive_reasons"].append(
                "one or more coordinator model identity observations were incomplete"
            )
        passed = (
            all(value is True for value in checks.values())
            and not results["failure_reasons"]
            and not results["inconclusive_reasons"]
        )
        results["checks"] = checks
        results["pass"] = passed
        results["verdict"] = (
            "PASS"
            if passed
            else "FAIL"
            if results["failure_reasons"]
            else "INCONCLUSIVE"
        )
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
            state = fetch_dashboard_state(args.dashboard_url)
            st = state.get("llama")
            if isinstance(st, dict):
                last_status = st
                results["meta"] = build_artifact_meta(
                    st,
                    flags=results["cli"],
                    pid=st.get("pid"),
                    include_local_log_tail=False,
                )
                results["log_tail"] = st.get("log_tail") or []
        except Exception:
            pass
        rows = results.get("rows") or []
        if rows:
            results["summary"] = summarize_runs(rows)
            results["decode_drop"] = decode_drop_first_vs_last(
                rows,
                total_minutes=float(args.minutes),
                window_minutes=WINDOW_MINUTES,
                drop_threshold=DROP_THRESHOLD,
            )
        persist(results, json_path, md_path)
        print(f"FAILED exception: {exc}")
        print(f"Partial results: {json_path}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
