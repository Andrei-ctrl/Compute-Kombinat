#!/usr/bin/env python3
"""Pure helpers for Stage A / Stage A+ benchmark harnesses."""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator


_DEFAULT_MODELS_DIR = os.environ.get(
    "MODELS_DIR",
    r"D:\models" if os.name == "nt" else "/var/lib/compute-kombinat/models",
)
DIAG_DIR = Path(
    os.environ.get(
        "COMPUTE_KOMBINAT_DIAGNOSTICS_DIR",
        str(Path(_DEFAULT_MODELS_DIR) / "diagnostics") if os.name == "nt" else "audit_current",
    )
)
MODELS_DIR = Path(_DEFAULT_MODELS_DIR)

EXPECTED_CTX = 2048
EXPECTED_BATCH = 128
EXPECTED_UBATCH = 64
EXPECTED_NP = 1
EXPECTED_DEVICE = "RPC0,RPC1,RPC2,RPC3"
EXPECTED_RPC = os.environ.get(
    "STAGE_A_EXPECTED_RPC",
    "127.0.0.1:50052,100.120.220.60:50053",
).strip()
EXPECTED_MODEL_NAME = "Qwen2.5-14B-Instruct-Q4_K_M.gguf"
MODEL_SPEC = "qwen2.5-14b-instruct-q4_k_m"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_file_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def file_sha256(path: Path | str | None, *, limit: int | None = None) -> str | None:
    """Hash a file; optional byte limit for large models (prefix hash)."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    try:
        with p.open("rb") as fh:
            remaining = limit
            while True:
                chunk_size = 1024 * 1024
                if remaining is not None:
                    if remaining <= 0:
                        break
                    chunk_size = min(chunk_size, remaining)
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
                if remaining is not None:
                    remaining -= len(chunk)
    except OSError:
        return None
    digest = h.hexdigest()
    if limit is not None:
        return f"sha256-prefix:{digest}"
    return f"sha256:{digest}"


def short_hash(*parts: str, n: int = 8) -> str:
    payload = "|".join(parts).encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()[:n]


def unique_run_paths(
    prefix: str,
    diag_dir: Path | None = None,
    *,
    extra: str = "",
) -> tuple[Path, Path, str]:
    """Return (json_path, md_path, run_id) with unique names under diagnostics."""
    root = diag_dir or DIAG_DIR
    root.mkdir(parents=True, exist_ok=True)
    stamp = utc_file_stamp()
    suffix = short_hash(stamp, prefix, extra)
    run_id = f"{prefix}_{stamp}_{suffix}"
    return root / f"{run_id}.json", root / f"{run_id}.md", run_id


def normalize_rpc_list(rpc: str | None) -> list[str]:
    if not rpc:
        return []
    return [p.strip() for p in str(rpc).split(",") if p.strip()]


def normalize_device_csv(device: str | None) -> list[str]:
    if not device:
        return []
    return [p.strip() for p in str(device).split(",") if p.strip()]


def paths_equivalent(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    try:
        return Path(a).resolve().as_posix().lower() == Path(b).resolve().as_posix().lower()
    except OSError:
        return Path(str(a)).name.lower() == Path(str(b)).name.lower()


def model_name_matches(path_or_name: str | None, expected_name: str = EXPECTED_MODEL_NAME) -> bool:
    if not path_or_name:
        return False
    name = Path(str(path_or_name)).name.lower()
    return name == expected_name.lower() or expected_name.lower() in name


_LAUNCH_FLAG_RE = re.compile(
    r"(?:^|\s)(-m|--rpc|-c|-b|-ub|-np|--device|--tensor-split)\s+(\S+)",
    re.IGNORECASE,
)


def parse_launch_command(cmd: str | None) -> dict[str, Any]:
    """Extract identity fields from a llama-server launch command string."""
    out: dict[str, Any] = {
        "model_path": None,
        "rpc": None,
        "ctx": None,
        "batch": None,
        "ubatch": None,
        "np": None,
        "device": None,
        "tensor_split": None,
        "raw": cmd,
    }
    if not cmd:
        return out
    for match in _LAUNCH_FLAG_RE.finditer(cmd):
        key = match.group(1).lower()
        val = match.group(2).strip().strip('"').strip("'")
        if key == "-m":
            out["model_path"] = val
        elif key == "--rpc":
            out["rpc"] = val
        elif key == "-c":
            out["ctx"] = int(val)
        elif key == "-b":
            out["batch"] = int(val)
        elif key == "-ub":
            out["ubatch"] = int(val)
        elif key == "-np":
            out["np"] = int(val)
        elif key == "--device":
            out["device"] = val
        elif key == "--tensor-split":
            out["tensor_split"] = val
    return out


@dataclass
class ConfigIdentity:
    rpc: list[str] = field(default_factory=list)
    device: list[str] = field(default_factory=list)
    ctx: int | None = None
    batch: int | None = None
    ubatch: int | None = None
    np: int | None = None
    model_path: str | None = None
    tensor_split: str | None = None
    source: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "rpc": list(self.rpc),
            "device": list(self.device),
            "ctx": self.ctx,
            "batch": self.batch,
            "ubatch": self.ubatch,
            "np": self.np,
            "model_path": self.model_path,
            "tensor_split": self.tensor_split,
            "source": self.source,
        }


def expected_stage_a_identity(
    *,
    rpc: str = EXPECTED_RPC,
    device: str = EXPECTED_DEVICE,
    model_path: str | None = None,
) -> ConfigIdentity:
    return ConfigIdentity(
        rpc=normalize_rpc_list(rpc),
        device=normalize_device_csv(device),
        ctx=EXPECTED_CTX,
        batch=EXPECTED_BATCH,
        ubatch=EXPECTED_UBATCH,
        np=EXPECTED_NP,
        model_path=model_path,
        source="expected_stage_a",
    )


def compare_config_identity(
    expected: ConfigIdentity,
    actual: ConfigIdentity,
    *,
    require_device: bool = True,
    require_batch: bool = True,
) -> tuple[bool, list[str]]:
    """Return (ok, mismatch reasons). Refuses silent reuse of mismatched topology."""
    reasons: list[str] = []
    if expected.rpc != actual.rpc:
        reasons.append(
            f"rpc mismatch: expected {expected.rpc!r} got {actual.rpc!r}"
        )
    if require_device:
        if not actual.device:
            reasons.append("device order/--device missing on running server (cannot verify)")
        elif expected.device != actual.device:
            reasons.append(
                f"device mismatch: expected {expected.device!r} got {actual.device!r}"
            )
    if expected.ctx is not None and actual.ctx is not None and expected.ctx != actual.ctx:
        reasons.append(f"ctx mismatch: expected {expected.ctx} got {actual.ctx}")
    elif expected.ctx is not None and actual.ctx is None:
        reasons.append("ctx missing on running server (cannot verify)")
    if require_batch:
        if expected.batch is not None and actual.batch is not None and expected.batch != actual.batch:
            reasons.append(f"batch mismatch: expected {expected.batch} got {actual.batch}")
        elif expected.batch is not None and actual.batch is None:
            reasons.append("batch missing on running server (cannot verify)")
        if expected.ubatch is not None and actual.ubatch is not None and expected.ubatch != actual.ubatch:
            reasons.append(f"ubatch mismatch: expected {expected.ubatch} got {actual.ubatch}")
        elif expected.ubatch is not None and actual.ubatch is None:
            reasons.append("ubatch missing on running server (cannot verify)")
    if expected.np is not None and actual.np is not None and expected.np != actual.np:
        reasons.append(f"np mismatch: expected {expected.np} got {actual.np}")
    if expected.model_path and actual.model_path:
        if not paths_equivalent(expected.model_path, actual.model_path) and not (
            model_name_matches(actual.model_path) and model_name_matches(expected.model_path)
        ):
            reasons.append(
                f"model path mismatch: expected {expected.model_path!r} got {actual.model_path!r}"
            )
    elif expected.model_path and not actual.model_path:
        reasons.append("model path missing on running server (cannot verify)")
    elif actual.model_path and not model_name_matches(actual.model_path):
        reasons.append(f"model name mismatch: got {actual.model_path!r}")
    return (len(reasons) == 0, reasons)


def content_is_empty(text: str | None) -> bool:
    return not (text or "").strip()


def first_visible_offset(text: str) -> int | None:
    for i, ch in enumerate(text):
        if not ch.isspace():
            return i
    return None


def truncation_flag(
    *,
    finish_reason: str | None,
    completion_tokens: int | None,
    max_tokens: int | None,
) -> bool:
    """True when generation stopped due to length / hit max_tokens."""
    fr = (finish_reason or "").strip().lower()
    if fr in {"length", "max_tokens", "max_length"}:
        return True
    if (
        max_tokens is not None
        and completion_tokens is not None
        and max_tokens > 0
        and completion_tokens >= max_tokens
    ):
        return True
    return False


def extract_delta_text(chunk: dict) -> str:
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    choice = choices[0] if isinstance(choices[0], dict) else {}
    delta = choice.get("delta") or {}
    if isinstance(delta, dict):
        content = delta.get("content")
        if isinstance(content, str):
            return content
    message = choice.get("message") or {}
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]
    text = choice.get("text")
    return text if isinstance(text, str) else ""


def iter_sse_chunks(
    lines: Iterable[bytes],
    started_at: float,
    *,
    clock=time.perf_counter,
) -> Iterator[tuple[dict[str, Any], float | None]]:
    """Yield parsed SSE chunks and TTFT as soon as the first visible text arrives."""
    content_parts: list[str] = []
    ttft_ms: float | None = None
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        delta = extract_delta_text(chunk)
        if delta:
            content_parts.append(delta)
            if ttft_ms is None and first_visible_offset("".join(content_parts)) is not None:
                ttft_ms = (clock() - started_at) * 1000.0
        yield chunk, ttft_ms


def merge_stream_timings(*parts: dict | None) -> dict:
    out: dict[str, Any] = {}
    for part in parts:
        if isinstance(part, dict):
            out.update(part)
    return out


def summarize_runs(runs: Iterable[dict]) -> dict[str, Any]:
    rows = list(runs)
    ok = [r for r in rows if r.get("ok")]
    walls = [float(r["elapsed_s"]) for r in ok if r.get("elapsed_s") is not None]
    decode = [float(r["decode_tok_s"]) for r in ok if r.get("decode_tok_s") is not None]
    wall_tps = [float(r["wall_tok_s"]) for r in ok if r.get("wall_tok_s") is not None]
    ttfts = [float(r["ttft_ms"]) for r in ok if r.get("ttft_ms") is not None]
    first_events = [
        float(r["first_event_ms"])
        for r in ok
        if r.get("first_event_ms") is not None
    ]
    visible_overhead = [
        float(r["client_visible_overhead_ms"])
        for r in ok
        if r.get("client_visible_overhead_ms") is not None
    ]
    toks = [int(r["completion_tokens"]) for r in ok if r.get("completion_tokens") is not None]
    truncated = sum(1 for r in rows if r.get("truncated"))
    empty = sum(1 for r in rows if r.get("empty_content"))
    return {
        "n": len(rows),
        "n_ok": len(ok),
        "n_fail": len(rows) - len(ok),
        "n_truncated": truncated,
        "n_empty": empty,
        "wall_median_s": round(statistics.median(walls), 3) if walls else None,
        "wall_mean_s": round(statistics.mean(walls), 3) if walls else None,
        "decode_tok_s_median": round(statistics.median(decode), 3) if decode else None,
        "decode_tok_s_mean": round(statistics.mean(decode), 3) if decode else None,
        "wall_tok_s_median": round(statistics.median(wall_tps), 3) if wall_tps else None,
        "ttft_ms_median": round(statistics.median(ttfts), 3) if ttfts else None,
        "first_event_ms_median": round(statistics.median(first_events), 3) if first_events else None,
        "client_visible_overhead_ms_median": round(statistics.median(visible_overhead), 3) if visible_overhead else None,
        "completion_tokens_total": sum(toks) if toks else 0,
        "all_ok": len(ok) == len(rows) and len(rows) > 0,
    }


def duty_cycle_metrics(
    *,
    wall_elapsed_s: float,
    request_time_s: float,
    n_requests: int,
    n_ok: int,
) -> dict[str, Any]:
    wall = max(0.0, float(wall_elapsed_s))
    busy = max(0.0, float(request_time_s))
    return {
        "wall_elapsed_s": round(wall, 3),
        "request_time_s": round(busy, 3),
        "idle_time_s": round(max(0.0, wall - busy), 3),
        "duty_cycle": round(busy / wall, 4) if wall > 0 else None,
        "n_requests": n_requests,
        "n_ok": n_ok,
        "n_fail": n_requests - n_ok,
    }


def window_decode_medians(
    rows: list[dict],
    *,
    start_s: float,
    end_s: float,
    t0: float,
) -> list[float]:
    vals: list[float] = []
    for r in rows:
        ts = r.get("t_mono")
        if ts is None:
            continue
        age = float(ts) - float(t0)
        if start_s <= age < end_s and r.get("ok") and r.get("decode_tok_s") is not None:
            vals.append(float(r["decode_tok_s"]))
    return vals


def decode_drop_first_vs_last(
    rows: list[dict],
    *,
    total_minutes: float,
    window_minutes: float = 10.0,
    drop_threshold: float = 0.10,
) -> dict[str, Any]:
    """Compare median decode in first vs last window; flag >threshold drop."""
    if not rows:
        return {
            "window_minutes": window_minutes,
            "first_median": None,
            "last_median": None,
            "drop_ratio": None,
            "drop_pct": None,
            "exceeds_threshold": None,
            "threshold": drop_threshold,
            "note": "no rows",
        }
    t0 = float(rows[0].get("t_mono") or 0.0)
    total_s = max(float(total_minutes) * 60.0, 1.0)
    win_s = float(window_minutes) * 60.0
    first = window_decode_medians(rows, start_s=0.0, end_s=win_s, t0=t0)
    last_start = max(0.0, total_s - win_s)
    last = window_decode_medians(rows, start_s=last_start, end_s=total_s + 1.0, t0=t0)
    first_med = statistics.median(first) if first else None
    last_med = statistics.median(last) if last else None
    drop_ratio = None
    exceeds = None
    if first_med is not None and last_med is not None and first_med > 0:
        drop_ratio = (first_med - last_med) / first_med
        exceeds = drop_ratio > drop_threshold
    return {
        "window_minutes": window_minutes,
        "first_n": len(first),
        "last_n": len(last),
        "first_median": round(first_med, 4) if first_med is not None else None,
        "last_median": round(last_med, 4) if last_med is not None else None,
        "drop_ratio": round(drop_ratio, 4) if drop_ratio is not None else None,
        "drop_pct": round(drop_ratio * 100.0, 2) if drop_ratio is not None else None,
        "exceeds_threshold": exceeds,
        "threshold": drop_threshold,
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
