#!/usr/bin/env python3
"""Tests for benchmark_db SQLite store."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import benchmark_db


class BenchmarkDbTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "benchmarks.sqlite"
        benchmark_db.init_db(self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_device_config_key_includes_workers(self):
        a = [{"id": "A", "endpoint": "10.0.0.1:1"}, {"id": "B", "endpoint": "10.0.0.2:1"}]
        b = [{"id": "B", "endpoint": "10.0.0.2:1"}, {"id": "A", "endpoint": "10.0.0.1:1"}]
        c = [{"id": "A", "endpoint": "10.0.0.1:1"}, {"id": "C", "endpoint": "10.0.0.3:1"}]
        self.assertEqual(
            benchmark_db.make_device_config_key(a),
            benchmark_db.make_device_config_key(b),
        )
        self.assertNotEqual(
            benchmark_db.make_device_config_key(a),
            benchmark_db.make_device_config_key(c),
        )

    def test_record_and_best_cached_split(self):
        workers = [
            {"id": "pc", "endpoint": "10.0.0.8:50052"},
            {"id": "phone", "endpoint": "10.0.0.9:50052"},
        ]
        key = benchmark_db.make_device_config_key(workers)

        benchmark_db.record_run(
            "model-abc",
            workers,
            layer_split="4,4",
            ctx=2048,
            decode_tok_s=20.0,
            prefill_tok_s=100.0,
            peak_memory_mib=None,  # unknown — stay null
            network_rtt_ms=9.0,
            temperature=None,
            engine_version="b1",
            notes="warm",
            db_path=self.db,
        )
        benchmark_db.record_run(
            "model-abc",
            workers,
            layer_split="6,2",
            ctx=2048,
            decode_tok_s=28.0,
            prefill_tok_s=90.0,
            engine_version="b1",
            db_path=self.db,
        )
        # Different workers → different cache key; must not win.
        other = [{"id": "pc", "endpoint": "10.0.0.8:50052"}]
        benchmark_db.record_run(
            "model-abc",
            other,
            layer_split="8",
            decode_tok_s=99.0,
            db_path=self.db,
        )

        best = benchmark_db.best_cached_split("model-abc", key, db_path=self.db)
        self.assertIsNotNone(best)
        self.assertEqual(best["layer_split"], "6,2")
        self.assertEqual(best["decode_tok_s"], 28.0)
        self.assertIsNone(best["peak_memory_mib"])

        miss = benchmark_db.best_cached_split("model-abc", "no-such-key", db_path=self.db)
        self.assertIsNone(miss)

    def test_best_ignores_rows_without_metric(self):
        workers = ["w1", "w2"]
        key = benchmark_db.make_device_config_key(workers)
        benchmark_db.record_run(
            "m",
            workers,
            layer_split="1,1",
            decode_tok_s=None,
            db_path=self.db,
        )
        self.assertIsNone(benchmark_db.best_cached_split("m", key, db_path=self.db))

    def test_invalidate_helpers(self):
        workers = ["a", "b"]
        key = benchmark_db.make_device_config_key(workers)
        old = (datetime.now(timezone.utc) - timedelta(days=40)).replace(microsecond=0).isoformat()
        benchmark_db.record_run(
            "m1",
            workers,
            layer_split="2,2",
            decode_tok_s=10.0,
            created_at=old,
            db_path=self.db,
        )
        benchmark_db.record_run(
            "m1",
            workers,
            layer_split="3,1",
            decode_tok_s=12.0,
            db_path=self.db,
        )
        benchmark_db.record_run(
            "m2",
            workers,
            layer_split="1",
            decode_tok_s=5.0,
            db_path=self.db,
        )

        deleted = benchmark_db.invalidate_stale(30, db_path=self.db)
        self.assertEqual(deleted, 1)
        best = benchmark_db.best_cached_split("m1", key, db_path=self.db)
        self.assertEqual(best["layer_split"], "3,1")

        n = benchmark_db.invalidate_model("m2", db_path=self.db)
        self.assertEqual(n, 1)
        self.assertIsNone(
            benchmark_db.best_cached_split(
                "m2", key, db_path=self.db
            )
        )

        n2 = benchmark_db.invalidate_device_config(key, model_hash="m1", db_path=self.db)
        self.assertGreaterEqual(n2, 1)
        self.assertIsNone(benchmark_db.best_cached_split("m1", key, db_path=self.db))

    def test_matrix_rank_helpers(self):
        workers = [{"id": "pc", "endpoint": "127.0.0.1:50052"}]
        for e2e, ttft in ((40.0, 500.0), (44.0, 520.0), (42.0, 510.0)):
            benchmark_db.record_run(
                "stageb-model",
                workers,
                matrix_id="B7",
                matrix_label="Current hetero",
                e2e_s=e2e,
                wall_s=e2e,
                ttft_ms=ttft,
                output_tokens=128,
                load_time_s=30.0,
                peak_ram_mib=12000.0,
                peak_vram_mib=1800.0,
                batch=128,
                ubatch=64,
                n_parallel=1,
                host_mode="distributed",
                db_path=self.db,
            )
        benchmark_db.record_run(
            "stageb-model",
            workers,
            matrix_id="B1",
            matrix_label="PC CPU",
            e2e_s=90.0,
            ttft_ms=2000.0,
            output_tokens=128,
            db_path=self.db,
        )
        e2e = benchmark_db.rank_by_median_e2e(
            "stageb-model", output_tokens=128, db_path=self.db
        )
        self.assertEqual([r["matrix_id"] for r in e2e], ["B7", "B1"])
        self.assertEqual(e2e[0]["median_e2e_s"], 42.0)
        self.assertEqual(e2e[0]["n"], 3)
        ttft = benchmark_db.rank_by_median_ttft(
            "stageb-model", output_tokens=128, db_path=self.db
        )
        self.assertEqual(ttft[0]["matrix_id"], "B7")
        listed = benchmark_db.list_matrix_runs(
            "stageb-model", matrix_id="B7", db_path=self.db
        )
        self.assertEqual(len(listed), 3)
        self.assertEqual(listed[0]["batch"], 128)

    def test_failed_runs_are_excluded_from_rankings_and_cached_splits(self):
        workers = [{"id": "pc", "endpoint": "127.0.0.1:50052"}]
        benchmark_db.record_run(
            "m",
            workers,
            layer_split="valid",
            decode_tok_s=2.0,
            matrix_id="B1",
            e2e_s=10.0,
            ttft_ms=100.0,
            output_tokens=128,
            db_path=self.db,
        )
        benchmark_db.record_run(
            "m",
            workers,
            layer_split="failed",
            decode_tok_s=200.0,
            matrix_id="B1",
            e2e_s=1.0,
            ttft_ms=1.0,
            output_tokens=128,
            errors_json=["generation failed"],
            db_path=self.db,
        )

        key = benchmark_db.make_device_config_key(workers)
        best = benchmark_db.best_cached_split("m", key, db_path=self.db)
        self.assertEqual(best["layer_split"], "valid")
        e2e = benchmark_db.rank_by_median_e2e("m", output_tokens=128, db_path=self.db)
        ttft = benchmark_db.rank_by_median_ttft("m", output_tokens=128, db_path=self.db)
        self.assertEqual(e2e[0]["median_e2e_s"], 10.0)
        self.assertEqual(e2e[0]["n"], 1)
        self.assertEqual(ttft[0]["median_ttft_ms"], 100.0)

    def test_unfinalized_series_is_excluded_from_cache_and_rankings(self):
        workers = [{"id": "pc", "endpoint": "127.0.0.1:50052"}]
        key = benchmark_db.make_device_config_key(workers)
        series_id = benchmark_db.begin_matrix_series(
            "m", ["B1"], 1, db_path=self.db
        )
        benchmark_db.record_run(
            "m",
            workers,
            layer_split="unfinalized",
            decode_tok_s=100.0,
            matrix_id="B1",
            e2e_s=1.0,
            ttft_ms=1.0,
            output_tokens=128,
            series_id=series_id,
            series_rep=0,
            db_path=self.db,
        )

        self.assertIsNone(
            benchmark_db.best_cached_split("m", key, db_path=self.db)
        )
        self.assertEqual(
            benchmark_db.rank_by_median_e2e("m", output_tokens=128, db_path=self.db),
            [],
        )
        self.assertEqual(
            benchmark_db.rank_by_median_ttft("m", output_tokens=128, db_path=self.db),
            [],
        )


    def test_diagnostic_runs_are_excluded_from_rankings_and_profile_cache(self):
        workers = [{"id": "pc", "endpoint": "127.0.0.1:50052"}]
        key = benchmark_db.make_device_config_key(workers)
        # Diagnostic run with tempting high metrics (higher decode, lower e2e).
        diag = benchmark_db.record_run(
            "m",
            workers,
            layer_split="diag-best",
            decode_tok_s=999.0,
            prefill_tok_s=999.0,
            matrix_id="B1",
            matrix_label="B1 diag",
            e2e_s=1.0,
            ttft_ms=1.0,
            output_tokens=128,
            benchmark_level="diagnostic",
            evidence_level="runtime_memory_observed",
            db_path=self.db,
        )
        self.assertEqual(diag["benchmark_level"], "diagnostic")
        self.assertEqual(diag["evidence_level"], "runtime_memory_observed")
        certified = benchmark_db.record_run(
            "m",
            workers,
            layer_split="cert-best",
            decode_tok_s=10.0,
            prefill_tok_s=20.0,
            matrix_id="B1",
            matrix_label="B1 certified",
            e2e_s=10.0,
            ttft_ms=100.0,
            output_tokens=128,
            benchmark_level="certified",
            evidence_level="runtime_verified",
            db_path=self.db,
        )
        self.assertEqual(certified["benchmark_level"], "certified")
        self.assertEqual(certified["evidence_level"], "runtime_verified")
        # A diagnostic run in another matrix must not rank either.
        benchmark_db.record_run(
            "m",
            workers,
            layer_split="diag-only",
            decode_tok_s=9999.0,
            matrix_id="B2",
            matrix_label="B2 diag",
            e2e_s=0.5,
            ttft_ms=0.5,
            output_tokens=128,
            benchmark_level="diagnostic",
            evidence_level="runtime_device_observed",
            db_path=self.db,
        )

        best = benchmark_db.best_cached_split("m", key, db_path=self.db)
        self.assertIsNotNone(best)
        self.assertEqual(best["layer_split"], "cert-best")
        self.assertEqual(best["benchmark_level"], "certified")

        e2e = benchmark_db.rank_by_median_e2e(
            "m", output_tokens=128, db_path=self.db
        )
        self.assertEqual([row["matrix_id"] for row in e2e], ["B1"])
        self.assertEqual(e2e[0]["median_e2e_s"], 10.0)
        self.assertEqual(e2e[0]["n"], 1)
        ttft = benchmark_db.rank_by_median_ttft(
            "m", output_tokens=128, db_path=self.db
        )
        self.assertEqual([row["matrix_id"] for row in ttft], ["B1"])
        self.assertEqual(ttft[0]["median_ttft_ms"], 100.0)
        self.assertEqual(ttft[0]["n"], 1)

        # Diagnostic rows remain visible in raw matrix listings with levels.
        listed = benchmark_db.list_matrix_runs("m", db_path=self.db)
        self.assertEqual(len(listed), 3)
        by_layer = {row["layer_split"]: row for row in listed}
        self.assertEqual(by_layer["diag-best"]["benchmark_level"], "diagnostic")
        self.assertEqual(
            by_layer["diag-best"]["evidence_level"], "runtime_memory_observed"
        )
        self.assertEqual(by_layer["cert-best"]["benchmark_level"], "certified")
        self.assertTrue(benchmark_db.is_certified_run(by_layer["cert-best"]))
        self.assertFalse(benchmark_db.is_certified_run(by_layer["diag-best"]))

    def test_benchmark_level_validation_fails_closed(self):
        workers = ["w1"]
        valid = {
            "layer_split": "1",
            "decode_tok_s": 1.0,
            "db_path": self.db,
        }
        benchmark_db.record_run(
            "m",
            workers,
            matrix_id="B1",
            benchmark_level="diagnostic",
            **valid,
        )
        # Direct diagnostic runs without explicit evidence stay unclassified
        # (never invented) and still cannot rank.
        self.assertEqual(benchmark_db.best_cached_split(
            "m", benchmark_db.make_device_config_key(workers), db_path=self.db
        ), None)

        bad_cases = (
            {"benchmark_level": "certified", "evidence_level": "runtime_memory_observed"},
            {"benchmark_level": "certified", "evidence_level": "runtime_device_observed"},
            {"benchmark_level": "diagnostic", "evidence_level": "runtime_split_only"},
            {"benchmark_level": "diagnostic", "evidence_level": "health_verified"},
            {"benchmark_level": "unknown"},
            {"benchmark_level": 123},
            {"benchmark_level": "certified", "evidence_level": 42},
        )
        for overrides in bad_cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    benchmark_db.record_run(
                        "m",
                        workers,
                        layer_split="bad",
                        decode_tok_s=2.0,
                        db_path=self.db,
                        **overrides,
                    )
        # Rejecting bad levels did not insert rows.
        self.assertEqual(len(benchmark_db.list_matrix_runs("m", db_path=self.db)), 1)

    def test_legacy_database_migration_keeps_existing_rows_certified_eligible(self):
        legacy_path = Path(self._tmp.name) / "legacy.sqlite"
        connection = sqlite3.connect(str(legacy_path))
        try:
            connection.executescript(
                """
                CREATE TABLE runs (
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
                """
            )
            workers_json = json.dumps([{"id": "pc", "endpoint": "127.0.0.1:50052"}])
            legacy_key = benchmark_db.make_device_config_key(
                [{"id": "pc", "endpoint": "127.0.0.1:50052"}]
            )
            connection.execute(
                "INSERT INTO runs (model_hash, device_config_key, device_config_json, "
                "layer_split, ctx, decode_tok_s, prefill_tok_s, engine_version, "
                "created_at, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "legacy-model",
                    legacy_key,
                    workers_json,
                    "3,1",
                    2048,
                    42.0,
                    100.0,
                    "b100",
                    "2026-12-01T00:00:00+00:00",
                    "legacy verified run",
                ),
            )
            connection.commit()
        finally:
            connection.close()

        benchmark_db.init_db(legacy_path)
        connection = sqlite3.connect(str(legacy_path))
        try:
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(runs)").fetchall()
            }
            self.assertIn("benchmark_level", columns)
            self.assertIn("evidence_level", columns)
            stored = connection.execute(
                "SELECT benchmark_level, evidence_level FROM runs"
            ).fetchone()
            self.assertEqual(stored, (None, None))
        finally:
            connection.close()

        # Legacy rows predate the split and remain certified-eligible.
        best = benchmark_db.best_cached_split(
            "legacy-model", legacy_key, db_path=legacy_path
        )
        self.assertIsNotNone(best)
        self.assertEqual(best["layer_split"], "3,1")
        self.assertTrue(benchmark_db.is_certified_run(best))
        # New diagnostic rows in the migrated schema are excluded.
        benchmark_db.record_run(
            "legacy-model",
            [{"id": "pc", "endpoint": "127.0.0.1:50052"}],
            layer_split="diag",
            decode_tok_s=999.0,
            benchmark_level="diagnostic",
            evidence_level="runtime_memory_observed",
            db_path=legacy_path,
        )
        best_after = benchmark_db.best_cached_split(
            "legacy-model", legacy_key, db_path=legacy_path
        )
        self.assertEqual(best_after["layer_split"], "3,1")

if __name__ == "__main__":
    unittest.main()
