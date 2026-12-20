"""Thread-safe, stdlib-only persistent deployment history.

Deployment records are stored in SQLite with ISO-8601 UTC timestamps so the
dashboard can render an ordered history across coordinator restarts.  Writes
fail closed (database/path errors propagate); read helpers (``recent`` and
``get``) are defensive and return an empty result after logging so state
rendering never crashes because the history database is corrupt or missing.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

_STABLE_KEYS: tuple[str, ...] = (
    "request_id",
    "model",
    "mode",
    "ctx",
    "fingerprint",
    "status",
    "stage",
    "message",
    "error",
    "hint",
    "placement_verification",
    "worker",
    "profile",
    "layers",
    "started_at",
    "updated_at",
    "finished_at",
    "created_at",
)

_ALLOWED_UPDATE_FIELDS: frozenset[str] = frozenset(
    {
        "status",
        "stage",
        "message",
        "error",
        "hint",
        "placement_verification",
        "finished_at",
        "updated_at",
        "request_id",
        "model",
        "mode",
        "ctx",
        "fingerprint",
        "worker",
        "profile",
        "layers",
        "extra",
        "extra_json",
    }
)

_FLEXIBLE_COLUMNS: frozenset[str] = frozenset(
    {"placement_verification", "worker", "profile", "layers"}
)
_TEXT_COLUMNS: frozenset[str] = frozenset(
    {
        "request_id",
        "model",
        "mode",
        "fingerprint",
        "status",
        "stage",
        "message",
        "error",
        "hint",
    }
)

_COLUMNS: tuple[str, ...] = (
    "request_id",
    "model",
    "mode",
    "ctx",
    "fingerprint",
    "status",
    "stage",
    "message",
    "error",
    "hint",
    "placement_verification",
    "worker",
    "profile",
    "layers",
    "started_at",
    "updated_at",
    "finished_at",
    "created_at",
    "extra_json",
)


def default_history_path() -> Path:
    """Return the configured default path without creating any directories."""
    configured = os.environ.get("DEPLOYMENT_HISTORY_PATH", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parent / "data" / "deployments.sqlite3"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _dump_flexible(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(
        _json_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _decode_flexible(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (ValueError, TypeError):
            return raw
    return raw


def _iso_from_epoch(epoch: float) -> str:
    return (
        datetime.fromtimestamp(float(epoch), tz=timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _now_iso() -> str:
    return _iso_from_epoch(time.time())


def _coerce_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return _iso_from_epoch(parsed.timestamp())
    if isinstance(value, bool):
        raise ValueError("timestamp must not be a boolean")
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("timestamp must be finite")
        if number > 1e12:
            number /= 1000.0
        return _iso_from_epoch(number)
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"invalid timestamp: {value!r}") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return _iso_from_epoch(parsed.timestamp())
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    if number > 1e12:
        number /= 1000.0
    return _iso_from_epoch(number)


def _validate_request_id(value: Any) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError("request_id must be a non-empty string")
    text = str(value).strip()
    if not text:
        raise ValueError("request_id must be a non-empty string")
    return text


def _coerce_ctx(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("ctx must be an integer or None")
    if isinstance(value, int):
        return value
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("ctx must be an integer or None") from exc
    return parsed


def _terminal_stage(status: Any) -> str:
    key = str(status or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key in {"ready", "complete", "completed", "success", "succeeded", "ok"}:
        return "READY"
    if key in {"failed", "failure", "error"}:
        return "FAILED"
    if key in {"cancelled", "canceled"}:
        return "CANCELLED"
    if "cancel" in key:
        return "CANCELLED"
    if any(token in key for token in ("fail", "error", "timeout", "abort")):
        return "FAILED"
    if any(token in key for token in ("success", "complete", "ready")):
        return "READY"
    return key.upper() or "FAILED"


def _parse_extra_json(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(_json_safe(dict(raw)))
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError) as exc:
            raise ValueError("extra_json must be valid JSON") from exc
        if not isinstance(parsed, Mapping):
            raise ValueError("extra_json must decode to a JSON object")
        return dict(_json_safe(dict(parsed)))
    raise ValueError("extra_json must be a JSON object or JSON string")


def _parse_filter_bound(value: Any, *, end: bool = False) -> str | None:
    """Validate/convert a history date filter into an ISO-8601 UTC bound.

    Accepts ``YYYY-MM-DD`` dates (expanded to start/end of that UTC day) or
    full ISO-8601 / epoch values via :func:`_coerce_timestamp`.  Invalid input
    raises ``ValueError`` so HTTP handlers can return a clear 400 response.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("date filter must not be a boolean")
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            date.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid date filter: {value!r}") from exc
        suffix = "23:59:59.999999" if end else "00:00:00.000000"
        return f"{text}T{suffix}Z"
    return _coerce_timestamp(text)


class DeploymentHistory:
    """Persistent deployment lifecycle history backed by SQLite."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path: Path = (
            Path(path).expanduser() if path is not None else default_history_path()
        )
        self._lock = threading.RLock()
        self._initialized = False
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------------ setup
    def init(self) -> "DeploymentHistory":
        """Create the parent directory and schema lazily/idempotently."""
        with self._lock:
            self._init_locked()
        return self

    def close(self) -> None:
        """Close the persistent SQLite connection (idempotent)."""
        with self._lock:
            conn = self._conn
            self._conn = None
            self._initialized = False
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass

    def _init_locked(self) -> None:
        parent = self.path.parent
        if str(parent):
            parent.mkdir(parents=True, exist_ok=True)
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(self.path), timeout=5.0, check_same_thread=False
            )
            self._conn.row_factory = sqlite3.Row
        conn = self._conn
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS deployments (
                    request_id TEXT PRIMARY KEY,
                    model TEXT,
                    mode TEXT,
                    ctx INTEGER,
                    fingerprint TEXT,
                    status TEXT,
                    stage TEXT,
                    message TEXT,
                    error TEXT,
                    hint TEXT,
                    placement_verification TEXT,
                    worker TEXT,
                    profile TEXT,
                    layers TEXT,
                    started_at TEXT,
                    updated_at TEXT,
                    finished_at TEXT,
                    created_at TEXT,
                    extra_json TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_deployments_started "
                "ON deployments(started_at DESC)"
            )
            conn.commit()
        except Exception:
            self._conn = None
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            raise
        self._initialized = True

    def _ensure_initialized_locked(self) -> None:
        if self._initialized and self.path.exists():
            return
        self._init_locked()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(
                str(self.path), timeout=5.0, check_same_thread=False
            )
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA busy_timeout=5000")
                conn.execute("PRAGMA synchronous=NORMAL")
            except sqlite3.Error:
                pass
            self._conn = conn
        return self._conn

    # ---------------------------------------------------------------- mapping
    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
        record: dict[str, Any] = {
            "request_id": row["request_id"],
            "model": row["model"],
            "mode": row["mode"],
            "ctx": row["ctx"],
            "fingerprint": row["fingerprint"],
            "status": row["status"],
            "stage": row["stage"],
            "message": row["message"],
            "error": row["error"],
            "hint": row["hint"],
            "placement_verification": _decode_flexible(row["placement_verification"]),
            "worker": _decode_flexible(row["worker"]),
            "profile": _decode_flexible(row["profile"]),
            "layers": _decode_flexible(row["layers"]),
            "started_at": row["started_at"],
            "updated_at": row["updated_at"],
            "finished_at": row["finished_at"],
            "created_at": row["created_at"],
        }
        extra_raw = row["extra_json"]
        if extra_raw:
            try:
                extra = json.loads(extra_raw)
            except (ValueError, TypeError):
                extra = None
            if isinstance(extra, Mapping) and extra:
                record["extra"] = dict(_json_safe(dict(extra)))
        return record

    # ----------------------------------------------------------------- writes
    def start(
        self,
        request_id: str,
        *,
        model: str,
        mode: str | None = None,
        ctx: int | None = None,
        fingerprint: str | None = None,
        started_at: float | None = None,
    ) -> dict[str, Any]:
        """Insert a queued deployment record or reset an existing one."""
        rid = _validate_request_id(request_id)
        model_text = "" if model is None else str(model)
        mode_text = None if mode is None else str(mode)
        fingerprint_text = None if fingerprint is None else str(fingerprint)
        ctx_value = _coerce_ctx(ctx)
        now_iso = _now_iso()
        started_iso = (
            _coerce_timestamp(started_at) if started_at is not None else now_iso
        )
        updated_iso = started_iso

        with self._lock:
            self._ensure_initialized_locked()
            conn = self._connect()
            with conn:
                existing = conn.execute(
                    "SELECT * FROM deployments WHERE request_id = ?",
                    (rid,),
                ).fetchone()
                reset_extra_json: str | None = None
                if existing is not None:
                    # Preserve earlier terminal/failed attempts instead of
                    # silently overwriting their diagnostic history when a
                    # caller reuses a request id.
                    existing_status = str(existing["status"] or "").strip().lower()
                    if existing_status not in {"queued", "running"}:
                        previous_record = self._row_to_record(existing)
                        previous_extra = (
                            dict(previous_record.get("extra") or {})
                            if isinstance(previous_record.get("extra"), Mapping)
                            else {}
                        )
                        prior_attempts = list(
                            previous_extra.pop("prior_attempts", []) or []
                        )
                        snapshot = {
                            key: previous_record.get(key)
                            for key in (
                                "request_id",
                                "model",
                                "mode",
                                "ctx",
                                "fingerprint",
                                "status",
                                "stage",
                                "message",
                                "error",
                                "hint",
                                "placement_verification",
                                "worker",
                                "profile",
                                "layers",
                                "started_at",
                                "updated_at",
                                "finished_at",
                                "created_at",
                            )
                        }
                        if previous_extra:
                            snapshot["extra"] = previous_extra
                        prior_attempts.append(snapshot)
                        prior_attempts = prior_attempts[-20:]
                        reset_extra_json = _dump_flexible({
                            "prior_attempts": prior_attempts
                        })
                    conn.execute(
                        """
                        UPDATE deployments SET
                            model = ?, mode = ?, ctx = ?, fingerprint = ?,
                            status = 'queued', stage = 'QUEUED',
                            message = NULL, error = NULL, hint = NULL,
                            placement_verification = NULL, worker = NULL,
                            profile = NULL, layers = NULL,
                            started_at = ?, updated_at = ?, finished_at = NULL,
                            extra_json = ?
                        WHERE request_id = ?
                        """,
                        (
                            model_text,
                            mode_text,
                            ctx_value,
                            fingerprint_text,
                            started_iso,
                            updated_iso,
                            reset_extra_json,
                            rid,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO deployments (
                            request_id, model, mode, ctx, fingerprint,
                            status, stage, message, error, hint,
                            placement_verification, worker, profile, layers,
                            started_at, updated_at, finished_at, created_at,
                            extra_json
                        ) VALUES (
                            ?, ?, ?, ?, ?, 'queued', 'QUEUED',
                            NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                            ?, ?, NULL, ?, NULL
                        )
                        """,
                        (
                            rid,
                            model_text,
                            mode_text,
                            ctx_value,
                            fingerprint_text,
                            started_iso,
                            updated_iso,
                            now_iso,
                        ),
                    )
            row = conn.execute(
                "SELECT * FROM deployments WHERE request_id = ?", (rid,)
            ).fetchone()
            return self._row_to_record(row)

    def update(self, request_id: str, **fields: Any) -> dict[str, Any]:
        """Update allowed fields on a record, creating a minimal one if absent."""
        rid = _validate_request_id(request_id)
        unknown = sorted(set(fields) - _ALLOWED_UPDATE_FIELDS)
        if unknown:
            raise ValueError(
                "unknown deployment history field(s): " + ", ".join(unknown)
            )

        now_iso = _now_iso()
        columns: dict[str, Any] = {}
        extra_patch: dict[str, Any] | None = None
        extra_touched = False

        if "extra_json" in fields:
            extra_touched = True
            parsed_extra = _parse_extra_json(fields["extra_json"])
            if fields["extra_json"] is not None:
                extra_patch = dict(extra_patch or {})
                extra_patch.update(parsed_extra)
        if "extra" in fields:
            extra_touched = True
            raw_extra = fields["extra"]
            if raw_extra is not None:
                if not isinstance(raw_extra, Mapping):
                    raise ValueError("extra must be a mapping")
                extra_patch = dict(extra_patch or {})
                extra_patch.update(_json_safe(dict(raw_extra)))

        for key, value in fields.items():
            if key in ("extra", "extra_json"):
                continue
            if key == "request_id":
                columns[key] = _validate_request_id(value)
            elif key in ("status", "stage"):
                if value is None:
                    raise ValueError(f"{key} must be a non-empty string")
                text = str(value).strip()
                if not text:
                    raise ValueError(f"{key} must be a non-empty string")
                columns[key] = text
            elif key in _TEXT_COLUMNS:
                columns[key] = None if value is None else str(value)
            elif key == "ctx":
                columns[key] = _coerce_ctx(value)
            elif key in ("finished_at", "updated_at"):
                columns[key] = _coerce_timestamp(value)
            elif key in _FLEXIBLE_COLUMNS:
                columns[key] = _dump_flexible(value)
            else:  # pragma: no cover - guarded by allowed fields check
                raise ValueError(f"unsupported deployment history field: {key}")

        if "updated_at" not in columns or columns["updated_at"] is None:
            columns["updated_at"] = now_iso

        with self._lock:
            self._ensure_initialized_locked()
            conn = self._connect()
            with conn:
                row = conn.execute(
                    "SELECT * FROM deployments WHERE request_id = ?", (rid,)
                ).fetchone()
                if row is None:
                    conn.execute(
                        """
                        INSERT INTO deployments (
                            request_id, model, mode, ctx, fingerprint,
                            status, stage, message, error, hint,
                            placement_verification, worker, profile, layers,
                            started_at, updated_at, finished_at, created_at,
                            extra_json
                        ) VALUES (
                            ?, NULL, NULL, NULL, NULL,
                            'queued', 'QUEUED', NULL, NULL, NULL,
                            NULL, NULL, NULL, NULL,
                            ?, ?, NULL, ?, NULL
                        )
                        """,
                        (rid, now_iso, now_iso, now_iso),
                    )
                    row = conn.execute(
                        "SELECT * FROM deployments WHERE request_id = ?", (rid,)
                    ).fetchone()

                if extra_touched:
                    existing_extra: dict[str, Any] = {}
                    raw_extra = row["extra_json"] if row is not None else None
                    if raw_extra:
                        try:
                            loaded = json.loads(raw_extra)
                        except (ValueError, TypeError):
                            loaded = None
                        if isinstance(loaded, Mapping):
                            existing_extra = dict(_json_safe(dict(loaded)))
                    if extra_patch:
                        existing_extra.update(extra_patch)
                    columns["extra_json"] = (
                        json.dumps(
                            existing_extra,
                            sort_keys=True,
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        if existing_extra
                        else None
                    )

                if columns:
                    assignments = ", ".join(
                        f"{column} = ?" for column in columns
                    )
                    params = list(columns.values()) + [rid]
                    conn.execute(
                        f"UPDATE deployments SET {assignments} "
                        "WHERE request_id = ?",
                        params,
                    )
                target_id = columns.get("request_id", rid)
            row = conn.execute(
                "SELECT * FROM deployments WHERE request_id = ?", (target_id,)
            ).fetchone()
            return self._row_to_record(row)

    def finish(
        self,
        request_id: str,
        status: str,
        *,
        message: str | None = None,
        error: str | None = None,
        hint: str | None = None,
        placement_verification: Any = None,
        finished_at: float | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Mark a deployment terminal with status, stage and finish timestamps."""
        rid = _validate_request_id(request_id)
        if status is None or not str(status).strip():
            raise ValueError("status must be a non-empty string")
        status_text = str(status).strip()
        at_iso = (
            _coerce_timestamp(finished_at) if finished_at is not None else _now_iso()
        )
        fields: dict[str, Any] = {
            "status": status_text,
            "stage": _terminal_stage(status_text),
            "finished_at": at_iso,
            "updated_at": at_iso,
        }
        if message is not None:
            fields["message"] = message
        if error is not None:
            fields["error"] = error
        if hint is not None:
            fields["hint"] = hint
        if placement_verification is not None:
            fields["placement_verification"] = placement_verification
        if extra:
            metadata = dict(extra)
            nested = metadata.pop("extra", None)
            if isinstance(nested, Mapping):
                metadata = {**dict(_json_safe(dict(nested))), **metadata}
            elif nested is not None:
                metadata["extra"] = nested
            fields["extra"] = metadata
        return self.update(rid, **fields)

    # ------------------------------------------------------------------ reads
    def mark_interrupted(
        self,
        *,
        message: str = "Coordinator restarted before deployment finished.",
        now: float | None = None,
    ) -> int:
        """Mark queued/running records failed after a coordinator restart."""
        at_iso = _now_iso() if now is None else _coerce_timestamp(now)
        with self._lock:
            self._ensure_initialized_locked()
            conn = self._connect()
            try:
                with conn:
                    rows = conn.execute(
                        "SELECT request_id FROM deployments "
                        "WHERE status IN ('queued', 'running')"
                    ).fetchall()
                    changed = len(rows)
                    if changed:
                        conn.execute(
                            "UPDATE deployments SET status = 'failed', stage = 'FAILED', "
                            "error = COALESCE(NULLIF(error, ''), ?), "
                            "hint = COALESCE(NULLIF(hint, ''), ?), "
                            "finished_at = COALESCE(finished_at, ?), updated_at = ? "
                            "WHERE status IN ('queued', 'running')",
                            (
                                str(message),
                                "Check coordinator logs and retry the deployment.",
                                at_iso,
                                at_iso,
                            ),
                        )
                    return changed
            except Exception:
                self._conn = None
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
                raise

    def get(self, request_id: str) -> dict[str, Any] | None:
        """Return one record, or None when absent/unreadable (never raises)."""
        try:
            rid = _validate_request_id(request_id)
        except ValueError:
            return None
        with self._lock:
            try:
                if not self.path.exists():
                    return None
                conn = self._connect()
                row = conn.execute(
                    "SELECT * FROM deployments WHERE request_id = ?", (rid,)
                ).fetchone()
                return self._row_to_record(row) if row is not None else None
            except Exception as exc:  # noqa: BLE001 - reads degrade gracefully
                logger.warning("deployment history get failed: %s", exc)
                return None

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return newest records first; limit is clamped to 1..500."""
        try:
            bounded = int(limit)
        except (TypeError, ValueError):
            bounded = 50
        bounded = max(1, min(500, bounded))
        with self._lock:
            try:
                if not self.path.exists():
                    return []
                conn = self._connect()
                rows = conn.execute(
                    "SELECT * FROM deployments "
                    "ORDER BY started_at DESC, rowid DESC LIMIT ?",
                    (bounded,),
                ).fetchall()
                return [self._row_to_record(row) for row in rows]
            except Exception as exc:  # noqa: BLE001 - reads degrade gracefully
                logger.warning("deployment history recent failed: %s", exc)
                return []

    def query(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        model: str | None = None,
        status: str | None = None,
        date_from: Any = None,
        date_to: Any = None,
    ) -> dict[str, Any]:
        """Return one filtered, newest-first page of full records.

        Validation errors raise ``ValueError``; SQLite/path failures degrade to
        an empty page (matching :meth:`recent`/`get`) so state reads never crash.
        """
        try:
            limit_value = int(limit)
            offset_value = int(offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("limit and offset must be integers") from exc
        if limit_value < 1:
            raise ValueError("limit must be at least 1")
        if offset_value < 0:
            raise ValueError("offset must be non-negative")
        limit_value = min(100, limit_value)
        model_text = None if model is None else str(model).strip()
        status_text = None if status is None else str(status).strip()
        if model_text == "":
            model_text = None
        if status_text == "":
            status_text = None
        date_from_iso = _parse_filter_bound(date_from, end=False)
        date_to_iso = _parse_filter_bound(date_to, end=True)
        if date_from_iso and date_to_iso and date_from_iso > date_to_iso:
            raise ValueError("date_from must not be after date_to")
        where: list[str] = []
        params: list[Any] = []
        if model_text is not None:
            where.append("LOWER(COALESCE(model, '')) = LOWER(?)")
            params.append(model_text)
        if status_text is not None:
            where.append("LOWER(COALESCE(status, '')) = LOWER(?)")
            params.append(status_text)
        if date_from_iso is not None:
            where.append("COALESCE(started_at, created_at) >= ?")
            params.append(date_from_iso)
        if date_to_iso is not None:
            where.append("COALESCE(started_at, created_at) <= ?")
            params.append(date_to_iso)
        where_sql = (" WHERE " + " AND ".join(where)) if where else ""
        with self._lock:
            try:
                if not self.path.exists():
                    return {
                        "items": [],
                        "total": 0,
                        "limit": limit_value,
                        "offset": offset_value,
                        "has_more": False,
                    }
                conn = self._connect()
                total_row = conn.execute(
                    f"SELECT COUNT(*) AS total FROM deployments{where_sql}",
                    tuple(params),
                ).fetchone()
                total = int(total_row["total"]) if total_row is not None else 0
                rows = conn.execute(
                    "SELECT * FROM deployments"
                    f"{where_sql} ORDER BY started_at DESC, rowid DESC LIMIT ? OFFSET ?",
                    tuple(params) + (limit_value, offset_value),
                ).fetchall()
                items = [self._row_to_record(row) for row in rows]
                return {
                    "items": items,
                    "total": total,
                    "limit": limit_value,
                    "offset": offset_value,
                    "has_more": offset_value + len(items) < total,
                }
            except Exception as exc:  # noqa: BLE001 - reads degrade gracefully
                logger.warning("deployment history query failed: %s", exc)
                return {
                    "items": [],
                    "total": 0,
                    "limit": limit_value,
                    "offset": offset_value,
                    "has_more": False,
                }

    def export_records(
        self,
        *,
        model: str | None = None,
        status: str | None = None,
        date_from: Any = None,
        date_to: Any = None,
    ) -> list[dict[str, Any]]:
        """Return all full records matching filters, newest first (no logs trim)."""
        model_text = None if model is None else str(model).strip() or None
        status_text = None if status is None else str(status).strip() or None
        date_from_iso = _parse_filter_bound(date_from, end=False)
        date_to_iso = _parse_filter_bound(date_to, end=True)
        if date_from_iso and date_to_iso and date_from_iso > date_to_iso:
            raise ValueError("date_from must not be after date_to")
        where: list[str] = []
        params: list[Any] = []
        if model_text is not None:
            where.append("LOWER(COALESCE(model, '')) = LOWER(?)")
            params.append(model_text)
        if status_text is not None:
            where.append("LOWER(COALESCE(status, '')) = LOWER(?)")
            params.append(status_text)
        if date_from_iso is not None:
            where.append("COALESCE(started_at, created_at) >= ?")
            params.append(date_from_iso)
        if date_to_iso is not None:
            where.append("COALESCE(started_at, created_at) <= ?")
            params.append(date_to_iso)
        where_sql = (" WHERE " + " AND ".join(where)) if where else ""
        with self._lock:
            try:
                if not self.path.exists():
                    return []
                conn = self._connect()
                rows = conn.execute(
                    f"SELECT * FROM deployments{where_sql} "
                    "ORDER BY started_at DESC, rowid DESC",
                    tuple(params),
                ).fetchall()
                return [self._row_to_record(row) for row in rows]
            except Exception as exc:  # noqa: BLE001 - reads degrade gracefully
                logger.warning("deployment history export failed: %s", exc)
                return []

    def clear(self) -> dict[str, int]:
        """Delete all deployment history rows; report removed/remaining counts.

        Missing databases are treated as already empty without creating files.
        Database/path write errors propagate so callers can report failure.
        """
        with self._lock:
            if not self.path.exists():
                return {"cleared": 0, "remaining": 0}
            self._ensure_initialized_locked()
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT COUNT(*) AS total FROM deployments"
                ).fetchone()
                removed = int(existing["total"]) if existing is not None else 0
                with conn:
                    conn.execute("DELETE FROM deployments")
                remaining_row = conn.execute(
                    "SELECT COUNT(*) AS total FROM deployments"
                ).fetchone()
                remaining = int(remaining_row["total"]) if remaining_row is not None else 0
                return {"cleared": removed, "remaining": remaining}
            except Exception:
                self._conn = None
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
                raise


__all__ = ["DeploymentHistory", "default_history_path"]
