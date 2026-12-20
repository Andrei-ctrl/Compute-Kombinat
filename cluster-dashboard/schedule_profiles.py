#!/usr/bin/env python3
"""Adaptive schedule profiles (Stage F): Express / Balanced / Maximum capacity.

Stubs select a validated config from benchmark_db when measurements exist,
accept an explicit manual override, and never invent decode rates or per-device
aggregate tok/s. Profiles invalidate when model, context, runtime, network, or
hardware fingerprints change.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import benchmark_db
import core_profile
import device_profiles

ProfileId = Literal["express", "balanced", "maximum_capacity"]
ProfileSource = Literal["benchmark_db", "manual", "none"]

PROFILE_EXPRESS: ProfileId = "express"
PROFILE_BALANCED: ProfileId = "balanced"
PROFILE_MAXIMUM: ProfileId = "maximum_capacity"

PROFILE_IDS: tuple[ProfileId, ...] = (
    PROFILE_EXPRESS,
    PROFILE_BALANCED,
    PROFILE_MAXIMUM,
)

# Map Stage F names onto layer_split ScheduleMode strings.
PROFILE_TO_SCHEDULE_MODE: dict[ProfileId, str] = {
    PROFILE_EXPRESS: "fastest",
    PROFILE_BALANCED: "balanced",
    PROFILE_MAXIMUM: "max_capacity",
}

PROFILE_GOALS: dict[ProfileId, str] = {
    PROFILE_EXPRESS: "Prefer lowest end-to-end latency from validated benchmarks",
    PROFILE_BALANCED: "Prefer stable latency/capacity tradeoff from validated benchmarks",
    PROFILE_MAXIMUM: "Prefer maximum weight capacity even if a single host wins on speed",
}

API_PROFILE_LABELS: dict[ProfileId, str] = {
    PROFILE_EXPRESS: "Express",
    PROFILE_BALANCED: "Balanced",
    PROFILE_MAXIMUM: "Maximum capacity",
}

API_PROFILE_REQUIREMENTS: dict[ProfileId, tuple[str, ...]] = {
    PROFILE_EXPRESS: ("actual_layer_alloc", "ttft_ms", "e2e_s"),
    PROFILE_BALANCED: (
        "actual_layer_alloc",
        "ttft_ms",
        "prefill_tok_s",
        "decode_tok_s",
        "e2e_s",
    ),
    PROFILE_MAXIMUM: ("actual_layer_alloc", "memory_peak"),
}

_API_METRICS = (
    "ttft_ms",
    "prefill_tok_s",
    "decode_tok_s",
    "e2e_s",
    "peak_ram_mib",
    "peak_vram_mib",
    "temperature",
    "network_rtt_ms",
    "actual_layer_alloc",
)


def _finite_number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(float(value)) else None


def read_benchmark_runs(
    db_path: Path | None = None,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Read recent runs without creating or migrating the benchmark database."""
    path = Path(db_path) if db_path is not None else benchmark_db.DEFAULT_DB_PATH
    if not path.is_file():
        return []

    try:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(runs)").fetchall()
            }
            if not {"id", "created_at", "model_hash", "device_config_key"} <= columns:
                return []
            wanted = (
                "id", "created_at", "model_hash", "device_config_key",
                "device_config_json", "layer_split", "ctx", "decode_tok_s",
                "prefill_tok_s", "network_rtt_ms", "temperature", "engine_version",
                "matrix_id", "ttft_ms", "e2e_s", "peak_ram_mib", "peak_vram_mib",
                "actual_layer_alloc", "network_key", "errors_json", "series_id",
                "benchmark_level", "evidence_level",
            )
            selected = [name for name in wanted if name in columns]
            has_series = "series_id" in columns
            if has_series:
                series_join = (
                    " LEFT JOIN benchmark_series "
                    "ON benchmark_series.series_id = runs.series_id"
                )
                series_filter = (
                    " WHERE runs.series_id IS NULL "
                    "OR benchmark_series.status = 'completed'"
                )
            else:
                series_join = ""
                series_filter = ""
            rows = connection.execute(
                f"SELECT {', '.join('runs.' + name for name in selected if name != 'series_status')}"
                + (", benchmark_series.status AS series_status" if has_series else "")
                + f" FROM runs{series_join}{series_filter} "
                "ORDER BY runs.created_at DESC, runs.id DESC LIMIT ?",
                (max(0, int(limit)),),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()
    except (OSError, sqlite3.Error, ValueError):
        return []


def benchmark_history_records(
    runs: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Serialize measured benchmark history using the stable dashboard contract."""
    history = []
    for run in runs:
        if not _run_series_eligible(run):
            continue
        if benchmark_db.has_run_errors(run.get("errors_json")):
            continue
        run_id = run.get("id")
        config_id = run.get("matrix_id") or run.get("device_config_key")
        if not config_id and run_id is not None:
            config_id = f"run-{run_id}"
        history.append(
            {
                "created_at": run.get("created_at"),
                "config_id": str(config_id) if config_id is not None else None,
                "ttft_ms": _finite_number(run.get("ttft_ms")),
                "prefill_tok_s": _finite_number(run.get("prefill_tok_s")),
                "decode_tok_s": _finite_number(run.get("decode_tok_s")),
                "e2e_s": _finite_number(run.get("e2e_s")),
            }
        )
    return history


def _run_series_eligible(run: dict[str, Any]) -> bool:
    """Keep legacy standalone measurements, but require a completed series marker."""
    series_id = run.get("series_id")
    return series_id is None or run.get("series_status") == "completed"


def _fingerprint_from_dict(value: Any) -> ConfigFingerprint | None:
    if isinstance(value, ConfigFingerprint):
        return value
    if not isinstance(value, dict):
        return None
    model_hash = value.get("model_hash")
    if not isinstance(model_hash, str) or not model_hash.strip():
        return None
    return ConfigFingerprint(
        model_hash=model_hash,
        ctx=(
            value.get("ctx")
            if isinstance(value.get("ctx"), int) and not isinstance(value.get("ctx"), bool)
            else None
        ),
        runtime_version=(
            str(value["runtime_version"])
            if value.get("runtime_version") is not None
            else None
        ),
        network_key=(
            str(value["network_key"]) if value.get("network_key") is not None else None
        ),
        hardware_key=(
            str(value["hardware_key"]) if value.get("hardware_key") is not None else None
        ),
    )


def _fingerprint_missing_fields(fingerprint: ConfigFingerprint) -> list[str]:
    missing = []
    if not fingerprint.model_hash:
        missing.append("model")
    if fingerprint.ctx is None:
        missing.append("ctx")
    if not fingerprint.runtime_version:
        missing.append("runtime")
    if not fingerprint.network_key:
        missing.append("network")
    if not fingerprint.hardware_key:
        missing.append("hardware")
    return missing


def network_key_for_endpoints(endpoints: Any) -> str | None:
    """Hash an ordered, normalized RPC endpoint list; unknown topology stays unknown."""
    if not isinstance(endpoints, (list, tuple)) or not endpoints:
        return None
    normalized = []
    for endpoint in endpoints:
        if not isinstance(endpoint, str) or not endpoint.strip():
            return None
        key = core_profile.normalize_endpoint(endpoint)
        host, separator, port = key.rpartition(":")
        if not separator or not host or not port.isdigit():
            return None
        normalized.append(key)
    if len(set(normalized)) != len(normalized):
        return None
    payload = json.dumps(normalized, separators=(",", ":"))
    return "network-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def current_fingerprint_from_status(
    status: dict[str, Any],
    *,
    runtime_version: str | None,
) -> dict[str, Any] | None:
    """Build a Stage B-compatible fingerprint only from verified live placement."""
    if (
        status.get("running") is not True
        or status.get("ready") is not True
        or status.get("healthy") is not True
        or status.get("orphan") is True
        or status.get("placement_match") is not True
        or status.get("placement_verification") != "runtime_verified"
    ):
        return None
    allocation = status.get("actual_allocation") or status.get("actual")
    if not isinstance(allocation, dict) or not allocation:
        return None

    model = status.get("model_info")
    membership = status.get("membership")
    if not isinstance(model, dict) or not isinstance(membership, dict):
        return None
    model_id = model.get("id")
    quant = model.get("quant")
    ctx = model.get("ctx")
    batch = model.get("batch")
    ubatch = model.get("ubatch")
    n_parallel = model.get("n_parallel")
    if (
        not isinstance(model_id, str)
        or not model_id
        or not isinstance(quant, str)
        or not quant
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (ctx, batch, ubatch, n_parallel)
        )
    ):
        return None
    endpoints = membership.get("endpoints")
    devices = membership.get("devices")
    if not isinstance(devices, list) or not devices:
        return None
    network_key = network_key_for_endpoints(endpoints)
    if network_key is None:
        return None

    return ConfigFingerprint(
        model_hash=benchmark_db.model_hash_for_config(
            model_id=model_id,
            quant=quant,
            ctx=ctx,
            batch=batch,
            ubatch=ubatch,
            n_parallel=n_parallel,
        ),
        ctx=ctx,
        runtime_version=runtime_version,
        network_key=network_key,
        hardware_key=benchmark_db.make_device_config_key(devices),
    ).as_dict()


def _run_fingerprint_mismatches(
    run: dict[str, Any],
    current: ConfigFingerprint,
) -> list[str]:
    mismatches = []
    if run.get("model_hash") != current.model_hash:
        mismatches.append("model")
    if current.ctx is not None:
        if run.get("ctx") is None:
            mismatches.append("ctx_unavailable")
        else:
            try:
                ctx = int(run["ctx"])
            except (TypeError, ValueError):
                mismatches.append("ctx_unavailable")
            else:
                if ctx != current.ctx:
                    mismatches.append("ctx")
    if current.runtime_version is not None:
        if run.get("engine_version") is None:
            mismatches.append("runtime_unavailable")
        elif str(run["engine_version"]) != current.runtime_version:
            mismatches.append("runtime")
    if current.network_key is not None:
        if run.get("network_key") is None:
            mismatches.append("network_unavailable")
        elif str(run["network_key"]) != current.network_key:
            mismatches.append("network")
    if current.hardware_key is not None:
        if run.get("device_config_key") is None:
            mismatches.append("hardware_unavailable")
        elif str(run["device_config_key"]) != current.hardware_key:
            mismatches.append("hardware")
    return mismatches


def _device_measurements(
    store: dict[str, Any] | None,
    fingerprint: ConfigFingerprint | None,
) -> dict[str, dict[str, Any]]:
    if not isinstance(store, dict) or fingerprint is None:
        return {}
    backends = store.get("backends")
    if not isinstance(backends, dict):
        return {}
    measurements = {}
    measured_fields = ("decode_tok_s", "prompt_tok_s", "layer_ms", "rtt_ms", "thermal")
    for endpoint, row in backends.items():
        if not isinstance(endpoint, str) or not isinstance(row, dict):
            continue
        stored_fingerprint = _fingerprint_from_dict(
            row.get("fingerprint") if isinstance(row.get("fingerprint"), dict) else row
        )
        if (
            stored_fingerprint is None
            or _fingerprint_missing_fields(stored_fingerprint)
            or stored_fingerprint.mismatches(fingerprint)
        ):
            continue
        values = {
            key: row[key]
            for key in measured_fields
            if row.get(key) is not None
            and (
                key == "thermal"
                or _finite_number(row.get(key)) is not None
            )
        }
        if values:
            measurements[endpoint] = values
    return measurements


def build_api_profiles(
    runs: Sequence[dict[str, Any]],
    *,
    selected: str | ProfileId | None,
    fingerprint: ConfigFingerprint | dict[str, Any] | None = None,
    device_profile_store: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build measured-evidence profile cards for /api/state.

    Profiles are unavailable until both a complete current fingerprint and
    profile-specific benchmark evidence are present.
    """
    selected_id: ProfileId | None = None
    if selected:
        try:
            selected_id = normalize_profile_id(str(selected))
        except ValueError:
            selected_id = None
    current = _fingerprint_from_dict(fingerprint)
    missing_fingerprint = (
        _fingerprint_missing_fields(current) if current is not None else []
    )
    if missing_fingerprint:
        current = None
    if device_profile_store is None:
        device_profile_store = device_profiles.load_profiles()
    device_metrics = _device_measurements(device_profile_store, current)
    profiles = []

    for profile_id in PROFILE_IDS:
        matching = []
        stale_reasons: set[str] = set()
        for run in runs:
            if not _run_series_eligible(run):
                stale_reasons.add("series_unfinalized")
                continue
            if benchmark_db.has_run_errors(run.get("errors_json")):
                stale_reasons.add("run_failed")
                continue
            if not benchmark_db.is_certified_run(run):
                stale_reasons.add("not_certified")
                continue
            reasons = (
                _run_fingerprint_mismatches(run, current)
                if current is not None
                else ["current_fingerprint_unavailable"]
            )
            if reasons:
                stale_reasons.update(reasons)
            else:
                matching.append(run)

        candidates = []
        missing: set[str] = set()
        for run in matching:
            metrics = {
                key: (
                    run.get(key)
                    if key == "actual_layer_alloc"
                    and isinstance(run.get(key), str)
                    else _finite_number(run.get(key))
                )
                for key in _API_METRICS
            }
            has_memory_peak = (
                _finite_number(run.get("peak_ram_mib")) is not None
                or _finite_number(run.get("peak_vram_mib")) is not None
            )
            complete = True
            for required in API_PROFILE_REQUIREMENTS[profile_id]:
                present = (
                    has_memory_peak
                    if required == "memory_peak"
                    else (
                        isinstance(run.get(required), str) and bool(run[required].strip())
                        if required == "actual_layer_alloc"
                        else _finite_number(run.get(required)) is not None
                    )
                )
                if not present:
                    missing.add(required)
                    complete = False
            if complete:
                candidates.append((run, metrics))

        if profile_id == PROFILE_EXPRESS:
            candidates.sort(
                key=lambda item: (
                    float(item[0]["e2e_s"]),
                    float(item[0]["ttft_ms"]),
                    str(item[0].get("created_at") or ""),
                )
            )
        elif profile_id == PROFILE_BALANCED:
            candidates.sort(
                key=lambda item: (
                    float(item[0]["e2e_s"]),
                    -float(item[0]["decode_tok_s"]),
                    str(item[0].get("created_at") or ""),
                )
            )
        else:
            candidates.sort(
                key=lambda item: str(item[0].get("created_at") or ""),
                reverse=True,
            )

        chosen = candidates[0] if candidates else None
        if chosen is not None:
            run, metrics = chosen
            reason = None
            config_id = run.get("matrix_id") or run.get("device_config_key")
            if not config_id and run.get("id") is not None:
                config_id = f"run-{run['id']}"
            metrics["config_id"] = str(config_id) if config_id is not None else None
            metrics["devices"] = device_metrics
        else:
            metrics = {key: None for key in _API_METRICS}
            metrics["config_id"] = None
            metrics["devices"] = device_metrics
            if current is None:
                unavailable = ", ".join(missing_fingerprint) or "model/context/runtime/network/hardware"
                reason = f"Current {unavailable} fingerprint is unavailable."
            elif stale_reasons:
                reason = "No benchmark matches the current fingerprint: " + ", ".join(sorted(stale_reasons)) + "."
            elif missing:
                reason = "Missing measured evidence: " + ", ".join(sorted(missing)) + "."
            else:
                reason = "No benchmark evidence matches the current fingerprint."

        profiles.append(
            {
                "id": profile_id,
                "label": API_PROFILE_LABELS[profile_id],
                "available": chosen is not None,
                "selected": profile_id == selected_id,
                "reason": reason,
                "metrics": metrics,
            }
        )
    return {"selected": selected_id, "profiles": profiles}


@dataclass(frozen=True)
class ConfigFingerprint:
    """Inputs that must match for a cached profile selection to stay valid."""

    model_hash: str
    ctx: int | None = None
    runtime_version: str | None = None
    network_key: str | None = None
    hardware_key: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_hash": self.model_hash,
            "ctx": self.ctx,
            "runtime_version": self.runtime_version,
            "network_key": self.network_key,
            "hardware_key": self.hardware_key,
        }

    def mismatches(self, other: ConfigFingerprint) -> list[str]:
        changed: list[str] = []
        if self.model_hash != other.model_hash:
            changed.append("model")
        if self.ctx != other.ctx:
            changed.append("ctx")
        if self.runtime_version != other.runtime_version:
            changed.append("runtime")
        if self.network_key != other.network_key:
            changed.append("network")
        if self.hardware_key != other.hardware_key:
            changed.append("hardware")
        return changed


@dataclass(frozen=True)
class ScheduleProfileSpec:
    """Static definition of a named adaptive profile (no invented metrics)."""

    id: ProfileId
    display_name: str
    schedule_mode: str
    goal: str

    def as_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "schedule_mode": self.schedule_mode,
            "goal": self.goal,
        }


@dataclass
class ManualOverride:
    """Operator-chosen placement. Metrics stay None unless caller supplies them."""

    layer_split: str
    decode_tok_s: float | None = None
    prefill_tok_s: float | None = None
    notes: str | None = None
    engine_version: str | None = None


@dataclass
class ProfileSelection:
    """Result of selecting Express / Balanced / Maximum for the current fingerprint."""

    profile_id: ProfileId
    display_name: str
    schedule_mode: str
    source: ProfileSource
    validated: bool
    layer_split: str | None = None
    decode_tok_s: float | None = None
    prefill_tok_s: float | None = None
    fingerprint: ConfigFingerprint | None = None
    invalidated: bool = False
    invalidation_reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    benchmark_run_id: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "schedule_mode": self.schedule_mode,
            "source": self.source,
            "validated": self.validated,
            "layer_split": self.layer_split,
            "decode_tok_s": self.decode_tok_s,
            "prefill_tok_s": self.prefill_tok_s,
            "fingerprint": self.fingerprint.as_dict() if self.fingerprint else None,
            "invalidated": self.invalidated,
            "invalidation_reasons": list(self.invalidation_reasons),
            "notes": list(self.notes),
            "benchmark_run_id": self.benchmark_run_id,
        }


def list_profile_specs() -> list[ScheduleProfileSpec]:
    return [
        ScheduleProfileSpec(
            id=PROFILE_EXPRESS,
            display_name="Express",
            schedule_mode=PROFILE_TO_SCHEDULE_MODE[PROFILE_EXPRESS],
            goal=PROFILE_GOALS[PROFILE_EXPRESS],
        ),
        ScheduleProfileSpec(
            id=PROFILE_BALANCED,
            display_name="Balanced",
            schedule_mode=PROFILE_TO_SCHEDULE_MODE[PROFILE_BALANCED],
            goal=PROFILE_GOALS[PROFILE_BALANCED],
        ),
        ScheduleProfileSpec(
            id=PROFILE_MAXIMUM,
            display_name="Maximum capacity",
            schedule_mode=PROFILE_TO_SCHEDULE_MODE[PROFILE_MAXIMUM],
            goal=PROFILE_GOALS[PROFILE_MAXIMUM],
        ),
    ]


def normalize_profile_id(value: str | None) -> ProfileId:
    raw = (value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "express": PROFILE_EXPRESS,
        "fast": PROFILE_EXPRESS,
        "fastest": PROFILE_EXPRESS,
        "speed": PROFILE_EXPRESS,
        "balanced": PROFILE_BALANCED,
        "balance": PROFILE_BALANCED,
        "maximum": PROFILE_MAXIMUM,
        "maximum_capacity": PROFILE_MAXIMUM,
        "max_capacity": PROFILE_MAXIMUM,
        "max": PROFILE_MAXIMUM,
        "capacity": PROFILE_MAXIMUM,
    }
    if raw not in aliases:
        raise ValueError(
            f"unknown schedule profile {value!r}; expected one of {list(PROFILE_IDS)}"
        )
    return aliases[raw]


def make_fingerprint(
    *,
    model_hash: str,
    ctx: int | None = None,
    runtime_version: str | None = None,
    network_key: str | None = None,
    device_config: Any = None,
    hardware_key: str | None = None,
) -> ConfigFingerprint:
    """Build a fingerprint. hardware_key defaults to benchmark_db device config key."""
    if not model_hash or not isinstance(model_hash, str):
        raise ValueError("model_hash must be a non-empty string")
    hw = hardware_key
    if hw is None and device_config is not None:
        hw = benchmark_db.make_device_config_key(device_config)
    return ConfigFingerprint(
        model_hash=model_hash,
        ctx=ctx,
        runtime_version=runtime_version,
        network_key=network_key,
        hardware_key=hw,
    )


def fingerprint_valid(
    stored: ConfigFingerprint | None,
    current: ConfigFingerprint,
) -> tuple[bool, list[str]]:
    """Return (ok, reasons). Missing stored fingerprint → invalid."""
    if stored is None:
        return False, ["missing_fingerprint"]
    reasons = stored.mismatches(current)
    return (len(reasons) == 0), reasons


def _prefer_metric(profile_id: ProfileId) -> str:
    # All ranked profiles prefer measured decode when present; capacity profile
    # still needs a real measurement to claim speed — never invent one.
    if profile_id == PROFILE_MAXIMUM:
        return "decode_tok_s"
    return "decode_tok_s"


def _run_matches_fingerprint(run: dict[str, Any], fp: ConfigFingerprint) -> list[str]:
    """Soft filters: ctx / engine_version when the run recorded them."""
    reasons: list[str] = []
    if fp.ctx is not None and run.get("ctx") is not None and int(run["ctx"]) != int(fp.ctx):
        reasons.append("ctx")
    if (
        fp.runtime_version is not None
        and run.get("engine_version") is not None
        and str(run["engine_version"]) != str(fp.runtime_version)
    ):
        reasons.append("runtime")
    return reasons


def select_profile(
    profile: str | ProfileId,
    fingerprint: ConfigFingerprint,
    *,
    manual_override: ManualOverride | None = None,
    db_path: Path | None = None,
    previous: ProfileSelection | None = None,
) -> ProfileSelection:
    """Select Express / Balanced / Maximum for the current config fingerprint.

    Precedence:
      1. manual_override (operator choice; metrics only if supplied)
      2. best validated benchmark_db row for (model_hash, hardware_key)
      3. empty selection (source=none) — schedule_mode still returned for UI

    Never assigns a per-device aggregate decode rate without measurements.
    """
    profile_id = normalize_profile_id(profile)
    spec = next(s for s in list_profile_specs() if s.id == profile_id)
    notes: list[str] = []

    invalidated = False
    invalidation_reasons: list[str] = []
    if previous is not None:
        ok, reasons = fingerprint_valid(previous.fingerprint, fingerprint)
        if not ok:
            invalidated = True
            invalidation_reasons = reasons
            notes.append(
                "previous selection invalidated: " + ",".join(reasons or ["unknown"])
            )

    if manual_override is not None:
        if not manual_override.layer_split or not str(manual_override.layer_split).strip():
            raise ValueError("manual_override.layer_split must be non-empty")
        # Manual path: do not invent metrics; keep caller-supplied values only.
        return ProfileSelection(
            profile_id=profile_id,
            display_name=spec.display_name,
            schedule_mode=spec.schedule_mode,
            source="manual",
            validated=True,
            layer_split=str(manual_override.layer_split).strip(),
            decode_tok_s=manual_override.decode_tok_s,
            prefill_tok_s=manual_override.prefill_tok_s,
            fingerprint=fingerprint,
            invalidated=invalidated,
            invalidation_reasons=invalidation_reasons,
            notes=notes
            + (
                [manual_override.notes]
                if manual_override.notes
                else ["manual override; metrics only if supplied"]
            ),
            benchmark_run_id=None,
        )

    missing_fingerprint = _fingerprint_missing_fields(fingerprint)
    if missing_fingerprint:
        notes.append(
            "incomplete fingerprint; cannot reuse benchmark_db: "
            + ",".join(missing_fingerprint)
        )
        return ProfileSelection(
            profile_id=profile_id,
            display_name=spec.display_name,
            schedule_mode=spec.schedule_mode,
            source="none",
            validated=False,
            layer_split=None,
            decode_tok_s=None,
            prefill_tok_s=None,
            fingerprint=fingerprint,
            invalidated=invalidated,
            invalidation_reasons=invalidation_reasons,
            notes=notes,
        )

    hardware_key = fingerprint.hardware_key
    if not hardware_key:
        notes.append("no hardware_key; cannot look up benchmark_db")
        return ProfileSelection(
            profile_id=profile_id,
            display_name=spec.display_name,
            schedule_mode=spec.schedule_mode,
            source="none",
            validated=False,
            layer_split=None,
            decode_tok_s=None,
            prefill_tok_s=None,
            fingerprint=fingerprint,
            invalidated=invalidated,
            invalidation_reasons=invalidation_reasons,
            notes=notes + ["no validated config; measurements required"],
        )

    prefer = _prefer_metric(profile_id)
    best = benchmark_db.best_cached_split(
        fingerprint.model_hash,
        hardware_key,
        db_path=db_path,
        prefer=prefer,
        ctx=fingerprint.ctx,
        engine_version=fingerprint.runtime_version,
        network_key=fingerprint.network_key,
    )
    if best is None:
        stale = benchmark_db.best_cached_split(
            fingerprint.model_hash,
            hardware_key,
            db_path=db_path,
            prefer=prefer,
        )
        stale_reasons = (
            _run_fingerprint_mismatches(stale, fingerprint) if stale is not None else []
        )
        if stale_reasons:
            invalidated = True
            for reason in stale_reasons:
                if reason not in invalidation_reasons:
                    invalidation_reasons.append(reason)
            notes.append("cached benchmark rejected: " + ",".join(stale_reasons))
        notes.append("benchmark_db has no validated split for this model/hardware")
        return ProfileSelection(
            profile_id=profile_id,
            display_name=spec.display_name,
            schedule_mode=spec.schedule_mode,
            source="none",
            validated=False,
            layer_split=None,
            decode_tok_s=None,
            prefill_tok_s=None,
            fingerprint=fingerprint,
            invalidated=invalidated,
            invalidation_reasons=invalidation_reasons,
            notes=notes,
        )

    soft = _run_matches_fingerprint(best, fingerprint)
    if soft:
        # Stale relative to current fingerprint — do not reuse measurements.
        notes.append("cached run fingerprint mismatch: " + ",".join(soft))
        return ProfileSelection(
            profile_id=profile_id,
            display_name=spec.display_name,
            schedule_mode=spec.schedule_mode,
            source="none",
            validated=False,
            layer_split=None,
            decode_tok_s=None,
            prefill_tok_s=None,
            fingerprint=fingerprint,
            invalidated=True,
            invalidation_reasons=list(dict.fromkeys(invalidation_reasons + soft)),
            notes=notes,
            benchmark_run_id=int(best["id"]) if best.get("id") is not None else None,
        )

    decode = best.get("decode_tok_s")
    prefill = best.get("prefill_tok_s")
    # Pass through nulls — never fill with defaults or per-device averages.
    return ProfileSelection(
        profile_id=profile_id,
        display_name=spec.display_name,
        schedule_mode=spec.schedule_mode,
        source="benchmark_db",
        validated=True,
        layer_split=best.get("layer_split"),
        decode_tok_s=float(decode) if isinstance(decode, (int, float)) else None,
        prefill_tok_s=float(prefill) if isinstance(prefill, (int, float)) else None,
        fingerprint=fingerprint,
        invalidated=invalidated,
        invalidation_reasons=invalidation_reasons,
        notes=notes + [f"selected from benchmark_db run id={best.get('id')}"],
        benchmark_run_id=int(best["id"]) if best.get("id") is not None else None,
    )


def device_decode_rates(
    backends: Sequence[dict[str, Any]],
) -> dict[str, float | None]:
    """endpoint → measured decode_tok_s only.

    Endpoints without a real measurement map to None. Never fabricates an
    aggregate cluster rate or copies one device's rate onto another.
    """
    out: dict[str, float | None] = {}
    for row in backends:
        endpoint = str(row.get("endpoint") or row.get("id") or "").strip()
        if not endpoint:
            continue
        raw = row.get("decode_tok_s")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            out[endpoint] = float(raw)
        else:
            out[endpoint] = None
    return out
