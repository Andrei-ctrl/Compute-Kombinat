#!/usr/bin/env python3
"""SQLite store for Adaptive Layer Scheduler benchmark runs.

Cache keys include worker identities so splits are not reused across
different host sets. Never invents measurements — callers supply values
or None.

Stage B matrix runs (B1–B10) store extra columns: load time, TTFT, wall/E2E,
matched output length, RAM/VRAM peaks, network, restarts/errors, and actual
layer allocation. Ranking helpers use median E2E at matched output length;
TTFT is ranked separately.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import statistics
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_DB_PATH = DATA_DIR / "benchmarks.sqlite"

# Benchmark evidence levels (Phase 5.1/5.2).
# - diagnostic: real measurements backed by observed runtime memory/device
#   evidence or stronger; stored and shown, never used for production rankings
#   or performance profiles.
# - certified: requires exact runtime_verified placement evidence with
#   placement_match True; the only level eligible for rankings/profiles.
BENCHMARK_LEVEL_DIAGNOSTIC = "diagnostic"
BENCHMARK_LEVEL_CERTIFIED = "certified"
BENCHMARK_LEVELS: tuple[str, ...] = (
    BENCHMARK_LEVEL_DIAGNOSTIC,
    BENCHMARK_LEVEL_CERTIFIED,
)
EVIDENCE_LEVEL_RUNTIME_VERIFIED = "runtime_verified"
DIAGNOSTIC_EVIDENCE_LEVELS: tuple[str, ...] = (
    "runtime_verified",
    "runtime_memory_observed",
    "runtime_device_observed",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_hash TEXT NOT NULL,
    device_config_key TEXT NOT NULL,
    device_config_json TEXT NOT NULL,
    layer_split TEXT,
    ctx INTEGER,
    decode_tok_s REAL,
    prefill_tok_s REAL,
    peak_memory_mib REAL,
    network_rtt_ms REAL,
    temperature REAL,
    engine_version TEXT,
    created_at TEXT NOT NULL,
    notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_model_device
    ON runs (model_hash, device_config_key, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_created
    ON runs (created_at);
"""

# Stage B / matrix columns added via migration (nullable; never invented).
_MATRIX_COLUMNS: tuple[tuple[str, str], ...] = (
    ("matrix_id", "TEXT"),
    ("matrix_label", "TEXT"),
    ("load_time_s", "REAL"),
    ("ttft_ms", "REAL"),
    ("wall_s", "REAL"),
    ("e2e_s", "REAL"),
    ("output_tokens", "INTEGER"),
    ("peak_ram_mib", "REAL"),
    ("peak_vram_mib", "REAL"),
    ("network_bytes", "REAL"),
    ("restarts", "INTEGER"),
    ("errors_json", "TEXT"),
    ("actual_layer_alloc", "TEXT"),
    ("batch", "INTEGER"),
    ("ubatch", "INTEGER"),
    ("n_parallel", "INTEGER"),
    ("host_mode", "TEXT"),
    ("network_key", "TEXT"),
    ("series_id", "TEXT"),
    ("series_rep", "INTEGER"),
    # Phase 5.1/5.2 benchmark evidence levels. Legacy rows (pre-migration)
    # remain NULL and are treated as certified for ranking compatibility.
    ("benchmark_level", "TEXT"),
    ("evidence_level", "TEXT"),
)

_lock = threading.Lock()
_VALID_RUN_ERRORS_SQL = (
    "(errors_json IS NULL OR TRIM(errors_json) IN ('', '[]', '{}', 'null', '\"\"'))"
)
# Ranking/profile eligibility is confined to certified runs. Legacy rows with
# NULL level/evidence predate the level split and were only written with
# runtime_verified evidence, so they remain eligible.
_CERTIFIED_RUN_SQL = (
    "((benchmark_level IS NULL OR TRIM(benchmark_level) = '' "
    "OR LOWER(TRIM(benchmark_level)) = 'certified') "
    "AND (evidence_level IS NULL OR TRIM(evidence_level) = '' "
    "OR LOWER(TRIM(evidence_level)) = 'runtime_verified'))"
)


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _connect(db_path: Path) -> sqlite3.Connection:
    _ensure_parent(db_path)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _existing_columns(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("PRAGMA table_info(runs)").fetchall()
    return {str(r[1]) for r in rows}


def _migrate_matrix_columns(conn: sqlite3.Connection) -> None:
    """Add Stage B matrix columns if missing. Safe on fresh and legacy DBs."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS benchmark_series (
            series_id TEXT PRIMARY KEY,
            model_hash TEXT NOT NULL,
            matrix_ids_json TEXT NOT NULL,
            repetitions INTEGER NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
            failure_reason TEXT,
            created_at TEXT NOT NULL,
            finalized_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS benchmark_series_cells (
            series_id TEXT NOT NULL,
            matrix_id TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'completed', 'failed')),
            PRIMARY KEY (series_id, matrix_id)
        )
        """
    )
    existing = _existing_columns(conn)
    for name, col_type in _MATRIX_COLUMNS:
        if name in existing:
            continue
        conn.execute(f"ALTER TABLE runs ADD COLUMN {name} {col_type}")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_runs_matrix "
        "ON runs (matrix_id, model_hash, output_tokens, created_at DESC)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_series ON runs (series_id, matrix_id)")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_series_rep "
        "ON runs (series_id, matrix_id, series_rep) WHERE series_id IS NOT NULL"
    )


def begin_matrix_series(
    model_hash: str,
    matrix_ids: list[str],
    repetitions: int,
    *,
    db_path: Path | None = None,
) -> str:
    """Create a non-eligible matrix series before its auditable rows are stored."""
    ids = list(dict.fromkeys(str(matrix_id) for matrix_id in matrix_ids))
    if not model_hash or not ids or any(not matrix_id for matrix_id in ids):
        raise ValueError("model_hash and non-empty matrix_ids are required")
    if int(repetitions) <= 0:
        raise ValueError("repetitions must be positive")
    path = init_db(db_path)
    series_id = str(uuid.uuid4())
    with _lock:
        conn = _connect(path)
        try:
            conn.execute(
                """
                INSERT INTO benchmark_series (
                    series_id, model_hash, matrix_ids_json, repetitions,
                    status, created_at
                ) VALUES (?, ?, ?, ?, 'running', ?)
                """,
                (
                    series_id,
                    model_hash,
                    json.dumps(ids, separators=(",", ":")),
                    int(repetitions),
                    _utcnow_iso(),
                ),
            )
            conn.executemany(
                "INSERT INTO benchmark_series_cells (series_id, matrix_id, status) "
                "VALUES (?, ?, 'pending')",
                [(series_id, matrix_id) for matrix_id in ids],
            )
            conn.commit()
        finally:
            conn.close()
    return series_id


def fail_matrix_series(
    series_id: str,
    reason: str | None = None,
    *,
    db_path: Path | None = None,
) -> bool:
    """Permanently invalidate a series unless it was already finalized."""
    path = init_db(db_path)
    with _lock:
        conn = _connect(path)
        try:
            cur = conn.execute(
                """
                UPDATE benchmark_series
                   SET status = 'failed', failure_reason = ?, finalized_at = ?
                 WHERE series_id = ? AND status != 'completed'
                """,
                (str(reason)[:2000] if reason else None, _utcnow_iso(), series_id),
            )
            if cur.rowcount:
                conn.execute(
                    "UPDATE benchmark_series_cells SET status = 'failed' "
                    "WHERE series_id = ? AND status = 'pending'",
                    (series_id,),
                )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def complete_matrix_series_cell(
    series_id: str,
    matrix_id: str,
    *,
    db_path: Path | None = None,
) -> bool:
    """Persist successful completion and restoration of one matrix cell."""
    path = init_db(db_path)
    with _lock:
        conn = _connect(path)
        try:
            cur = conn.execute(
                """
                UPDATE benchmark_series_cells
                   SET status = 'completed'
                 WHERE series_id = ? AND matrix_id = ? AND status = 'pending'
                   AND EXISTS (
                       SELECT 1 FROM benchmark_series
                        WHERE benchmark_series.series_id = ?
                          AND benchmark_series.status = 'running'
                   )
                """,
                (series_id, matrix_id, series_id),
            )
            conn.commit()
            return cur.rowcount == 1
        finally:
            conn.close()


def finalize_matrix_series(
    series_id: str,
    *,
    db_path: Path | None = None,
) -> bool:
    """Atomically mark a series eligible only when every expected rep succeeded."""
    path = init_db(db_path)
    with _lock:
        conn = _connect(path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            series = conn.execute(
                "SELECT * FROM benchmark_series WHERE series_id = ?",
                (series_id,),
            ).fetchone()
            if series is None or series["status"] != "running":
                conn.rollback()
                return False
            matrix_ids = json.loads(series["matrix_ids_json"])
            expected_reps = int(series["repetitions"])
            cell_states = conn.execute(
                "SELECT matrix_id, status FROM benchmark_series_cells WHERE series_id = ?",
                (series_id,),
            ).fetchall()
            if {
                row["matrix_id"]: row["status"] for row in cell_states
            } != {matrix_id: "completed" for matrix_id in matrix_ids}:
                conn.rollback()
                return False
            for matrix_id in matrix_ids:
                row = conn.execute(
                    f"""
                    SELECT COUNT(*) AS n, COUNT(DISTINCT series_rep) AS reps,
                           MIN(series_rep) AS first_rep, MAX(series_rep) AS last_rep,
                           SUM(CASE WHEN {_VALID_RUN_ERRORS_SQL} THEN 0 ELSE 1 END) AS failed
                      FROM runs
                     WHERE series_id = ? AND matrix_id = ? AND model_hash = ?
                    """,
                    (series_id, matrix_id, series["model_hash"]),
                ).fetchone()
                if (
                    int(row["n"] or 0) != expected_reps
                    or int(row["reps"] or 0) != expected_reps
                    or int(row["first_rep"]) != 0
                    or int(row["last_rep"]) != expected_reps - 1
                    or int(row["failed"] or 0)
                ):
                    conn.rollback()
                    return False
            updated = conn.execute(
                """
                UPDATE benchmark_series
                   SET status = 'completed', finalized_at = ?
                 WHERE series_id = ? AND status = 'running'
                """,
                (_utcnow_iso(), series_id),
            )
            conn.commit()
            return updated.rowcount == 1
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def init_db(db_path: Path | None = None) -> Path:
    """Create schema if needed and migrate matrix columns. Returns DB path."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    with _lock:
        conn = _connect(path)
        try:
            conn.executescript(_SCHEMA)
            _migrate_matrix_columns(conn)
            conn.commit()
        finally:
            conn.close()
    return path


def make_device_config_key(device_config: Any) -> str:
    """Stable cache key that includes worker identities.

    Accepts a JSON string, list of worker dicts/endpoints, or a mapping
    with workers / endpoints / backends.
    """
    workers = _extract_worker_identities(device_config)
    payload = json.dumps(workers, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def model_hash_for_config(
    *,
    model_id: str,
    quant: str,
    ctx: int,
    batch: int,
    ubatch: int,
    n_parallel: int,
    extra: str = "",
) -> str:
    """Stable identity for the model/runtime settings used by Stage B."""
    payload = {
        "model_id": model_id,
        "quant": quant,
        "ctx": int(ctx),
        "batch": int(batch),
        "ubatch": int(ubatch),
        "n_parallel": int(n_parallel),
        "extra": extra or "",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "stageb-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


# Public alias used by callers / tests.
device_config_key = make_device_config_key


def _extract_worker_identities(device_config: Any) -> list[str]:
    if device_config is None:
        return []
    if isinstance(device_config, str):
        text = device_config.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Treat as a single endpoint / identity string.
            return [text]
        return _extract_worker_identities(parsed)

    identities: list[str] = []

    def add(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, str):
            s = item.strip()
            if s:
                identities.append(s)
            return
        if isinstance(item, dict):
            for key in ("id", "endpoint", "host", "worker_id", "name"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    identities.append(val.strip())
                    return
            # Fall back to sorted compact JSON of the dict.
            identities.append(json.dumps(item, sort_keys=True, separators=(",", ":")))
            return
        identities.append(str(item))

    if isinstance(device_config, dict):
        for key in ("workers", "endpoints", "backends", "devices"):
            if key in device_config:
                val = device_config[key]
                if isinstance(val, dict):
                    for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
                        if isinstance(v, dict):
                            add(v if v.get("endpoint") or v.get("id") else {"endpoint": k, **v})
                        else:
                            add(k)
                elif isinstance(val, (list, tuple)):
                    for item in val:
                        add(item)
                else:
                    add(val)
                break
        else:
            # Mapping of endpoint → info
            for k, v in sorted(device_config.items(), key=lambda kv: str(kv[0])):
                if isinstance(v, dict):
                    add({"endpoint": k, **v} if "endpoint" not in v else v)
                else:
                    add(k)
    elif isinstance(device_config, (list, tuple)):
        for item in device_config:
            add(item)
    else:
        add(device_config)

    # Dedupe while sorting for stable keys.
    return sorted(set(identities))


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _as_json_text(device_config_json: Any) -> str:
    if device_config_json is None:
        return "[]"
    if isinstance(device_config_json, str):
        return device_config_json
    return json.dumps(device_config_json, sort_keys=True)


def _optional_json_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True)


def has_run_errors(value: Any) -> bool:
    """Whether an errors_json value records one or more run errors."""
    if value is None:
        return False
    if isinstance(value, str):
        if not value.strip():
            return False
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return True
    return bool(value)


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {k: row[k] for k in row.keys()}


def normalize_benchmark_level(
    value: Any,
    *,
    default: str = BENCHMARK_LEVEL_CERTIFIED,
) -> str:
    """Normalize a requested/stored benchmark level; unknown values fail closed."""
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError("benchmark_level must be a string")
    text = value.strip().lower()
    if not text:
        return default
    if text not in BENCHMARK_LEVELS:
        raise ValueError(
            f"unsupported benchmark_level {value!r}; expected one of {list(BENCHMARK_LEVELS)}"
        )
    return text


def validate_benchmark_evidence_levels(
    benchmark_level: Any = BENCHMARK_LEVEL_CERTIFIED,
    evidence_level: Any = None,
) -> tuple[str, str | None]:
    """Validate level/evidence pairing and return normalized values.

    Certified runs require ``runtime_verified`` evidence. Legacy callers that
    omit both (or pass only the default certified level) keep the historical
    certified behavior. Diagnostic runs accept observed runtime evidence and
    never pretend to be certified.
    """
    level = normalize_benchmark_level(benchmark_level)
    if evidence_level is None:
        if level == BENCHMARK_LEVEL_CERTIFIED:
            return level, EVIDENCE_LEVEL_RUNTIME_VERIFIED
        return level, None
    if not isinstance(evidence_level, str):
        raise ValueError("evidence_level must be a string or None")
    evidence = evidence_level.strip().lower()
    if not evidence:
        if level == BENCHMARK_LEVEL_CERTIFIED:
            return level, EVIDENCE_LEVEL_RUNTIME_VERIFIED
        return level, None
    if level == BENCHMARK_LEVEL_CERTIFIED:
        if evidence != EVIDENCE_LEVEL_RUNTIME_VERIFIED:
            raise ValueError(
                "certified benchmark requires evidence_level='runtime_verified'"
            )
        return level, evidence
    if evidence not in DIAGNOSTIC_EVIDENCE_LEVELS:
        raise ValueError(
            "diagnostic benchmark requires observed runtime memory/device evidence "
            f"({', '.join(DIAGNOSTIC_EVIDENCE_LEVELS)})"
        )
    return level, evidence


def is_certified_run(row: Any) -> bool:
    """Whether a run row is eligible for production rankings and profiles."""
    if not isinstance(row, dict):
        try:
            row = dict(row)
        except (TypeError, ValueError):
            return False
    level = row.get("benchmark_level")
    evidence = row.get("evidence_level")
    level_text = str(level).strip().lower() if level is not None else ""
    evidence_text = str(evidence).strip().lower() if evidence is not None else ""
    if level_text and level_text != BENCHMARK_LEVEL_CERTIFIED:
        return False
    if evidence_text and evidence_text != EVIDENCE_LEVEL_RUNTIME_VERIFIED:
        return False
    return True


def record_run(
    model_hash: str,
    device_config_json: Any,
    layer_split: str | None = None,
    ctx: int | None = None,
    decode_tok_s: float | None = None,
    prefill_tok_s: float | None = None,
    peak_memory_mib: float | None = None,
    network_rtt_ms: float | None = None,
    temperature: float | None = None,
    engine_version: str | None = None,
    notes: str | None = None,
    *,
    matrix_id: str | None = None,
    matrix_label: str | None = None,
    load_time_s: float | None = None,
    ttft_ms: float | None = None,
    wall_s: float | None = None,
    e2e_s: float | None = None,
    output_tokens: int | None = None,
    peak_ram_mib: float | None = None,
    peak_vram_mib: float | None = None,
    network_bytes: float | None = None,
    restarts: int | None = None,
    errors_json: Any = None,
    actual_layer_alloc: Any = None,
    batch: int | None = None,
    ubatch: int | None = None,
    n_parallel: int | None = None,
    host_mode: str | None = None,
    network_key: str | None = None,
    series_id: str | None = None,
    series_rep: int | None = None,
    device_config_key: str | None = None,
    created_at: str | None = None,
    benchmark_level: str = BENCHMARK_LEVEL_CERTIFIED,
    evidence_level: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Insert one benchmark run. Null measurements stay null (never invented).

    If ``device_config_key`` is omitted, it is derived from worker identities
    in ``device_config_json`` via ``make_device_config_key``.

    Stage B fields (matrix_id, load_time_s, ttft_ms, wall/e2e, peaks, …) are
    optional; omit or pass None when unknown.
    """
    if not model_hash or not isinstance(model_hash, str):
        raise ValueError("model_hash must be a non-empty string")
    level, evidence = validate_benchmark_evidence_levels(
        benchmark_level, evidence_level
    )

    cfg_text = _as_json_text(device_config_json)
    key = (
        device_config_key
        if device_config_key is not None
        else make_device_config_key(device_config_json)
    )
    created = created_at or _utcnow_iso()
    path = init_db(db_path)

    # Prefer explicit e2e; fall back to wall when only one is supplied.
    resolved_e2e = e2e_s if e2e_s is not None else wall_s
    resolved_wall = wall_s if wall_s is not None else e2e_s
    # Prefer dedicated RAM peak; keep peak_memory_mib as general/legacy peak.
    resolved_peak_mem = peak_memory_mib if peak_memory_mib is not None else peak_ram_mib

    errors_text = _optional_json_text(errors_json)
    alloc_text = _optional_json_text(actual_layer_alloc)

    with _lock:
        conn = _connect(path)
        try:
            if series_id is not None:
                series = conn.execute(
                    "SELECT model_hash, matrix_ids_json, status, repetitions "
                    "FROM benchmark_series "
                    "WHERE series_id = ?",
                    (series_id,),
                ).fetchone()
                if (
                    series is None
                    or series["status"] != "running"
                    or series["model_hash"] != model_hash
                ):
                    raise ValueError("series_id must identify a running series for this model")
                if matrix_id not in json.loads(series["matrix_ids_json"]):
                    raise ValueError("matrix_id is not part of this benchmark series")
                if series_rep is None:
                    raise ValueError("series_rep is required for a series run")
                if not 0 <= int(series_rep) < int(series["repetitions"]):
                    raise ValueError(
                        "series_rep is outside the expected repetition range"
                    )
            cur = conn.execute(
                """
                INSERT INTO runs (
                    model_hash, device_config_key, device_config_json, layer_split,
                    ctx, decode_tok_s, prefill_tok_s, peak_memory_mib,
                    network_rtt_ms, temperature, engine_version, created_at, notes,
                    matrix_id, matrix_label, load_time_s, ttft_ms, wall_s, e2e_s,
                    output_tokens, peak_ram_mib, peak_vram_mib, network_bytes,
                    restarts, errors_json, actual_layer_alloc, batch, ubatch,
                    n_parallel, host_mode, network_key, series_id, series_rep,
                    benchmark_level, evidence_level
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    model_hash,
                    key,
                    cfg_text,
                    layer_split,
                    ctx,
                    decode_tok_s,
                    prefill_tok_s,
                    resolved_peak_mem,
                    network_rtt_ms,
                    temperature,
                    engine_version,
                    created,
                    notes,
                    matrix_id,
                    matrix_label,
                    load_time_s,
                    ttft_ms,
                    resolved_wall,
                    resolved_e2e,
                    output_tokens,
                    peak_ram_mib,
                    peak_vram_mib,
                    network_bytes,
                    restarts,
                    errors_text,
                    alloc_text,
                    batch,
                    ubatch,
                    n_parallel,
                    host_mode,
                    network_key,
                    series_id,
                    series_rep,
                    level,
                    evidence,
                ),
            )
            conn.commit()
            row_id = int(cur.lastrowid)
        finally:
            conn.close()

    return {
        "id": row_id,
        "model_hash": model_hash,
        "device_config_key": key,
        "layer_split": layer_split,
        "matrix_id": matrix_id,
        "created_at": created,
        "network_key": network_key,
        "series_id": series_id,
        "series_rep": series_rep,
        "benchmark_level": level,
        "evidence_level": evidence,
    }


def best_cached_split(
    model_hash: str,
    device_config_key: str,
    *,
    db_path: Path | None = None,
    prefer: str = "decode_tok_s",
    ctx: int | None = None,
    engine_version: str | None = None,
    network_key: str | None = None,
) -> dict[str, Any] | None:
    """Return the best cached run for (model_hash, device_config_key), or None.

    Prefer higher decode_tok_s by default. Rows without the preferred metric
    are ignored for ranking (we never invent scores).
    """
    if not model_hash or not device_config_key:
        return None
    if prefer not in {"decode_tok_s", "prefill_tok_s"}:
        raise ValueError("prefer must be 'decode_tok_s' or 'prefill_tok_s'")

    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        return None

    order = "DESC"  # higher tok/s is better
    with _lock:
        conn = _connect(path)
        try:
            conn.executescript(_SCHEMA)
            _migrate_matrix_columns(conn)
            conn.commit()
            row = conn.execute(
                f"""
                SELECT * FROM runs
                WHERE model_hash = ?
                  AND device_config_key = ?
                  AND {prefer} IS NOT NULL
                  AND layer_split IS NOT NULL
                  AND layer_split != ''
                  AND {_VALID_RUN_ERRORS_SQL}
                  AND {_CERTIFIED_RUN_SQL}
                  AND (
                      series_id IS NULL OR EXISTS (
                          SELECT 1 FROM benchmark_series
                           WHERE benchmark_series.series_id = runs.series_id
                             AND benchmark_series.status = 'completed'
                      )
                  )
                  AND (? IS NULL OR ctx = ?)
                  AND (? IS NULL OR engine_version = ?)
                  AND (? IS NULL OR network_key = ?)
                ORDER BY {prefer} {order}, created_at DESC
                LIMIT 1
                """,
                (
                    model_hash,
                    device_config_key,
                    ctx,
                    ctx,
                    engine_version,
                    engine_version,
                    network_key,
                    network_key,
                ),
            ).fetchone()
        finally:
            conn.close()

    if row is None:
        return None
    return _row_to_dict(row)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def rank_by_median_e2e(
    model_hash: str,
    *,
    output_tokens: int | None = None,
    output_tokens_tolerance: int = 0,
    matrix_ids: list[str] | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Rank matrix configs by median end-to-end latency at matched output length.

    Uses ``e2e_s`` when present, otherwise ``wall_s``. Rows missing both are
    skipped (never invent latency). Lower median is better.

    When ``output_tokens`` is set, only runs within
    ``±output_tokens_tolerance`` are included (default exact match).
    """
    if not model_hash:
        return []
    if output_tokens_tolerance < 0:
        raise ValueError("output_tokens_tolerance must be >= 0")

    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        return []

    with _lock:
        conn = _connect(path)
        try:
            conn.executescript(_SCHEMA)
            _migrate_matrix_columns(conn)
            conn.commit()
            rows = conn.execute(
                f"""
                SELECT matrix_id, matrix_label, e2e_s, wall_s, output_tokens,
                       device_config_key, layer_split, errors_json
                FROM runs
                WHERE model_hash = ?
                  AND matrix_id IS NOT NULL
                  AND matrix_id != ''
                  AND {_VALID_RUN_ERRORS_SQL}
                  AND {_CERTIFIED_RUN_SQL}
                  AND (
                      series_id IS NULL OR EXISTS (
                          SELECT 1 FROM benchmark_series
                           WHERE benchmark_series.series_id = runs.series_id
                             AND benchmark_series.status = 'completed'
                      )
                  )
                """,
                (model_hash,),
            ).fetchall()
        finally:
            conn.close()

    allowed = set(matrix_ids) if matrix_ids else None
    buckets: dict[str, dict[str, Any]] = {}

    for row in rows:
        mid = row["matrix_id"]
        if allowed is not None and mid not in allowed:
            continue
        if output_tokens is not None:
            ot = row["output_tokens"]
            if ot is None:
                continue
            if abs(int(ot) - int(output_tokens)) > int(output_tokens_tolerance):
                continue
        latency = row["e2e_s"] if row["e2e_s"] is not None else row["wall_s"]
        if latency is None:
            continue
        bucket = buckets.setdefault(
            mid,
            {
                "matrix_id": mid,
                "matrix_label": row["matrix_label"],
                "samples": [],
                "device_config_key": row["device_config_key"],
                "layer_split": row["layer_split"],
            },
        )
        if row["matrix_label"] and not bucket.get("matrix_label"):
            bucket["matrix_label"] = row["matrix_label"]
        if row["layer_split"] and not bucket.get("layer_split"):
            bucket["layer_split"] = row["layer_split"]
        bucket["samples"].append(float(latency))

    ranked: list[dict[str, Any]] = []
    for mid, bucket in buckets.items():
        med = _median(bucket["samples"])
        if med is None:
            continue
        ranked.append(
            {
                "matrix_id": mid,
                "matrix_label": bucket.get("matrix_label"),
                "median_e2e_s": med,
                "n": len(bucket["samples"]),
                "device_config_key": bucket.get("device_config_key"),
                "layer_split": bucket.get("layer_split"),
                "output_tokens": output_tokens,
            }
        )
    ranked.sort(key=lambda r: (r["median_e2e_s"], r["matrix_id"]))
    return ranked


def rank_by_median_ttft(
    model_hash: str,
    *,
    output_tokens: int | None = None,
    output_tokens_tolerance: int = 0,
    matrix_ids: list[str] | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Rank matrix configs by median TTFT (ms). Separate from E2E ranking.

    Rows without ``ttft_ms`` are skipped. Lower median is better.
    """
    if not model_hash:
        return []
    if output_tokens_tolerance < 0:
        raise ValueError("output_tokens_tolerance must be >= 0")

    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        return []

    with _lock:
        conn = _connect(path)
        try:
            conn.executescript(_SCHEMA)
            _migrate_matrix_columns(conn)
            conn.commit()
            rows = conn.execute(
                f"""
                SELECT matrix_id, matrix_label, ttft_ms, output_tokens,
                       device_config_key, errors_json
                FROM runs
                WHERE model_hash = ?
                  AND matrix_id IS NOT NULL
                  AND matrix_id != ''
                  AND ttft_ms IS NOT NULL
                  AND {_VALID_RUN_ERRORS_SQL}
                  AND {_CERTIFIED_RUN_SQL}
                  AND (
                      series_id IS NULL OR EXISTS (
                          SELECT 1 FROM benchmark_series
                           WHERE benchmark_series.series_id = runs.series_id
                             AND benchmark_series.status = 'completed'
                      )
                  )
                """,
                (model_hash,),
            ).fetchall()
        finally:
            conn.close()

    allowed = set(matrix_ids) if matrix_ids else None
    buckets: dict[str, dict[str, Any]] = {}

    for row in rows:
        mid = row["matrix_id"]
        if allowed is not None and mid not in allowed:
            continue
        if output_tokens is not None:
            ot = row["output_tokens"]
            if ot is None:
                continue
            if abs(int(ot) - int(output_tokens)) > int(output_tokens_tolerance):
                continue
        bucket = buckets.setdefault(
            mid,
            {
                "matrix_id": mid,
                "matrix_label": row["matrix_label"],
                "samples": [],
                "device_config_key": row["device_config_key"],
            },
        )
        if row["matrix_label"] and not bucket.get("matrix_label"):
            bucket["matrix_label"] = row["matrix_label"]
        bucket["samples"].append(float(row["ttft_ms"]))

    ranked: list[dict[str, Any]] = []
    for mid, bucket in buckets.items():
        med = _median(bucket["samples"])
        if med is None:
            continue
        ranked.append(
            {
                "matrix_id": mid,
                "matrix_label": bucket.get("matrix_label"),
                "median_ttft_ms": med,
                "n": len(bucket["samples"]),
                "device_config_key": bucket.get("device_config_key"),
                "output_tokens": output_tokens,
            }
        )
    ranked.sort(key=lambda r: (r["median_ttft_ms"], r["matrix_id"]))
    return ranked


def list_matrix_runs(
    model_hash: str | None = None,
    *,
    matrix_id: str | None = None,
    db_path: Path | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Return recent Stage B matrix runs (newest first)."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        return []
    clauses = ["matrix_id IS NOT NULL", "matrix_id != ''"]
    params: list[Any] = []
    if model_hash:
        clauses.append("model_hash = ?")
        params.append(model_hash)
    if matrix_id:
        clauses.append("matrix_id = ?")
        params.append(matrix_id)
    where = " AND ".join(clauses)
    params.append(int(limit))
    with _lock:
        conn = _connect(path)
        try:
            conn.executescript(_SCHEMA)
            _migrate_matrix_columns(conn)
            conn.commit()
            rows = conn.execute(
                f"""
                SELECT * FROM runs
                WHERE {where}
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        finally:
            conn.close()
    return [_row_to_dict(r) for r in rows]


def invalidate_model(model_hash: str, *, db_path: Path | None = None) -> int:
    """Delete all runs for a model_hash. Returns rows deleted."""
    path = init_db(db_path)
    with _lock:
        conn = _connect(path)
        try:
            cur = conn.execute("DELETE FROM runs WHERE model_hash = ?", (model_hash,))
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()


def invalidate_device_config(
    device_config_key: str,
    *,
    model_hash: str | None = None,
    db_path: Path | None = None,
) -> int:
    """Delete runs for a device config key (optionally scoped to one model)."""
    path = init_db(db_path)
    with _lock:
        conn = _connect(path)
        try:
            if model_hash:
                cur = conn.execute(
                    "DELETE FROM runs WHERE device_config_key = ? AND model_hash = ?",
                    (device_config_key, model_hash),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM runs WHERE device_config_key = ?",
                    (device_config_key,),
                )
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()


def invalidate_stale(
    max_age_days: float,
    *,
    db_path: Path | None = None,
    now: datetime | None = None,
) -> int:
    """Delete runs older than max_age_days. Returns rows deleted."""
    if max_age_days < 0:
        raise ValueError("max_age_days must be >= 0")
    path = init_db(db_path)
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    cutoff = (moment - timedelta(days=float(max_age_days))).replace(microsecond=0).isoformat()
    with _lock:
        conn = _connect(path)
        try:
            cur = conn.execute("DELETE FROM runs WHERE created_at < ?", (cutoff,))
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()
