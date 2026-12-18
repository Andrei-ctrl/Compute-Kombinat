"""Server-side GGUF model downloads with resumable, verified activation."""

from __future__ import annotations

import hashlib
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Mapping


class ModelManager:
    """Own model files and expose a small thread-safe download state machine."""

    def __init__(self, models_dir: Path, catalog: Callable[[], list[dict]]) -> None:
        self.models_dir = Path(models_dir)
        self.catalog = catalog
        self._lock = threading.Lock()
        self._state = self._idle()

    @staticmethod
    def _idle() -> dict:
        return {
            "running": False, "model": "", "ok": None, "message": "",
            "bytes": 0, "total_bytes": 0, "expected_bytes": 0,
            "percent": 0.0, "speed_bps": 0.0, "path": "", "sha256": "",
        }

    def status(self) -> dict:
        with self._lock:
            return dict(self._state)

    def start(self, model_id: str) -> None:
        rows = {str(row.get("id")): row for row in self.catalog()}
        row = rows.get(str(model_id))
        if not row:
            raise ValueError("Unknown model id.")
        if not str(row.get("url") or "").strip():
            raise ValueError("No download URL for that model.")
        filename = Path(str(row.get("filename") or ""))
        if not filename.name or filename.suffix.lower() != ".gguf" or filename.name != str(filename):
            raise ValueError("Invalid model filename.")
        with self._lock:
            if self._state["running"]:
                raise RuntimeError("A download is already running.")
            self._state = self._idle()
            self._state.update(running=True, model=str(model_id), path=str(self.models_dir / filename))
        threading.Thread(target=self._worker, args=(row,), daemon=True, name="model-download").start()

    def _update(self, **values: object) -> None:
        with self._lock:
            self._state.update(values)

    def _worker(self, row: Mapping[str, object]) -> None:
        filename = Path(str(row["filename"]))
        dest = self.models_dir / filename
        part = dest.with_suffix(dest.suffix + ".part")
        expected = int(row.get("size_bytes") or 0)
        expected_hash = str(row.get("sha256") or "").lower().strip()
        started = time.monotonic()
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            offset = part.stat().st_size if part.exists() else 0
            request = urllib.request.Request(
                str(row["url"]), headers={"User-Agent": "compute-kombinat-model-manager/1.0"}
            )
            if offset:
                request.add_header("Range", f"bytes={offset}-")
            with urllib.request.urlopen(request, timeout=60) as response:
                status = getattr(response, "status", response.getcode())
                if offset and status != 206:
                    offset = 0
                mode = "ab" if offset else "wb"
                content_length = int(response.headers.get("Content-Length") or 0)
                total = offset + content_length if status == 206 else content_length
                expected_total = expected or total
                read = offset
                self._update(bytes=read, total_bytes=total, expected_bytes=expected_total,
                             percent=(read / expected_total * 100) if expected_total else 0.0)
                with part.open(mode) as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        read += len(chunk)
                        elapsed = max(time.monotonic() - started, 0.001)
                        self._update(bytes=read, total_bytes=total, expected_bytes=expected_total,
                                     percent=(read / expected_total * 100) if expected_total else 0.0,
                                     speed_bps=read / elapsed)
            if expected and read != expected:
                raise ValueError(f"Size mismatch: got {read}, expected {expected} bytes.")
            digest = hashlib.sha256()
            with part.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual_hash = digest.hexdigest()
            if expected_hash and actual_hash != expected_hash:
                raise ValueError("SHA256 mismatch.")
            part.replace(dest)
            self._update(running=False, ok=True, message=f"Saved {filename.name} ({read} bytes).",
                         bytes=read, total_bytes=read, expected_bytes=expected or read,
                         percent=100.0, sha256=actual_hash)
        except Exception as exc:  # noqa: BLE001
            self._update(running=False, ok=False, message=str(exc))
