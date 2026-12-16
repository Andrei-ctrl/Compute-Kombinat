#!/usr/bin/env python3
"""Tests for benchmark_db SQLite store."""

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
