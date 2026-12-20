#!/usr/bin/env python3
"""Tests for schedule_profiles Stage F stubs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import benchmark_db
import schedule_profiles as sp


class ScheduleProfilesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "benchmarks.sqlite"
        benchmark_db.init_db(self.db)
        self.workers = [
            {"id": "pc", "endpoint": "10.0.0.8:50052"},
            {"id": "server", "endpoint": "10.0.0.1:50052"},
        ]
        self.hw_key = benchmark_db.make_device_config_key(self.workers)
        self.fp = sp.make_fingerprint(
            model_hash="model-14b",
            ctx=2048,
            runtime_version="b5000",
            network_key="lan-v1",
            hardware_key=self.hw_key,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_list_three_named_profiles(self):
        specs = sp.list_profile_specs()
        ids = [s.id for s in specs]
        self.assertEqual(ids, ["express", "balanced", "maximum_capacity"])
        names = [s.display_name for s in specs]
        self.assertEqual(names, ["Express", "Balanced", "Maximum capacity"])
        self.assertEqual(specs[0].schedule_mode, "fastest")
        self.assertEqual(specs[1].schedule_mode, "balanced")
        self.assertEqual(specs[2].schedule_mode, "max_capacity")

    def test_select_none_without_benchmarks(self):
        sel = sp.select_profile("express", self.fp, db_path=self.db)
        self.assertEqual(sel.source, "none")
        self.assertFalse(sel.validated)
        self.assertIsNone(sel.layer_split)
        self.assertIsNone(sel.decode_tok_s)

    def test_select_from_benchmark_db(self):
        benchmark_db.record_run(
            "model-14b",
            self.workers,
            layer_split="20,28",
            ctx=2048,
            decode_tok_s=1.8,
            prefill_tok_s=4.0,
            engine_version="b5000",
            network_key=self.fp.network_key,
            db_path=self.db,
        )
        sel = sp.select_profile("balanced", self.fp, db_path=self.db)
        self.assertEqual(sel.source, "benchmark_db")
        self.assertTrue(sel.validated)
        self.assertEqual(sel.layer_split, "20,28")
        self.assertEqual(sel.decode_tok_s, 1.8)
        self.assertEqual(sel.prefill_tok_s, 4.0)
        self.assertIsNotNone(sel.benchmark_run_id)

    def test_manual_override_wins_without_inventing_metrics(self):
        benchmark_db.record_run(
            "model-14b",
            self.workers,
            layer_split="10,38",
            ctx=2048,
            decode_tok_s=2.5,
            engine_version="b5000",
            db_path=self.db,
        )
        override = sp.ManualOverride(layer_split="24,24", notes="operator pick")
        sel = sp.select_profile(
            "maximum_capacity",
            self.fp,
            manual_override=override,
            db_path=self.db,
        )
        self.assertEqual(sel.source, "manual")
        self.assertEqual(sel.layer_split, "24,24")
        self.assertIsNone(sel.decode_tok_s)
        self.assertTrue(sel.validated)

    def test_manual_override_preserves_supplied_metrics_only(self):
        override = sp.ManualOverride(
            layer_split="8,40",
            decode_tok_s=1.5,
            prefill_tok_s=None,
        )
        sel = sp.select_profile("express", self.fp, manual_override=override)
        self.assertEqual(sel.decode_tok_s, 1.5)
        self.assertIsNone(sel.prefill_tok_s)

    def test_invalidate_on_model_ctx_runtime_network_hardware_change(self):
        benchmark_db.record_run(
            "model-14b",
            self.workers,
            layer_split="20,28",
            ctx=2048,
            decode_tok_s=1.8,
            engine_version="b5000",
            network_key=self.fp.network_key,
            db_path=self.db,
        )
        prev = sp.select_profile("express", self.fp, db_path=self.db)
        self.assertTrue(prev.validated)

        cases = [
            sp.make_fingerprint(
                model_hash="model-32b",
                ctx=2048,
                runtime_version="b5000",
                network_key="lan-v1",
                hardware_key=self.hw_key,
            ),
            sp.make_fingerprint(
                model_hash="model-14b",
                ctx=4096,
                runtime_version="b5000",
                network_key="lan-v1",
                hardware_key=self.hw_key,
            ),
            sp.make_fingerprint(
                model_hash="model-14b",
                ctx=2048,
                runtime_version="b9999",
                network_key="lan-v1",
                hardware_key=self.hw_key,
            ),
            sp.make_fingerprint(
                model_hash="model-14b",
                ctx=2048,
                runtime_version="b5000",
                network_key="wan-v2",
                hardware_key=self.hw_key,
            ),
            sp.make_fingerprint(
                model_hash="model-14b",
                ctx=2048,
                runtime_version="b5000",
                network_key="lan-v1",
                hardware_key="different-hw",
            ),
        ]
        expected = ["model", "ctx", "runtime", "network", "hardware"]
        for new_fp, reason in zip(cases, expected):
            ok, reasons = sp.fingerprint_valid(prev.fingerprint, new_fp)
            self.assertFalse(ok)
            self.assertIn(reason, reasons)
            sel = sp.select_profile("express", new_fp, db_path=self.db, previous=prev)
            self.assertTrue(sel.invalidated)
            self.assertIn(reason, sel.invalidation_reasons)

    def test_cached_run_ctx_mismatch_rejects_reuse(self):
        benchmark_db.record_run(
            "model-14b",
            self.workers,
            layer_split="20,28",
            ctx=1024,
            decode_tok_s=3.0,
            engine_version="b5000",
            network_key=self.fp.network_key,
            db_path=self.db,
        )
        sel = sp.select_profile("express", self.fp, db_path=self.db)
        self.assertEqual(sel.source, "none")
        self.assertFalse(sel.validated)
        self.assertIsNone(sel.layer_split)
        self.assertIsNone(sel.decode_tok_s)
        self.assertIn("ctx", sel.invalidation_reasons)

    def test_never_assign_aggregate_decode_without_measurements(self):
        rates = sp.device_decode_rates(
            [
                {"endpoint": "a:1", "decode_tok_s": 2.0},
                {"endpoint": "b:1"},  # missing
                {"endpoint": "c:1", "decode_tok_s": None},
            ]
        )
        self.assertEqual(rates["a:1"], 2.0)
        self.assertIsNone(rates["b:1"])
        self.assertIsNone(rates["c:1"])
        # No invented cluster aggregate key.
        self.assertNotIn("aggregate", rates)
        self.assertNotIn("*", rates)

    def test_normalize_aliases(self):
        self.assertEqual(sp.normalize_profile_id("Express"), "express")
        self.assertEqual(sp.normalize_profile_id("max_capacity"), "maximum_capacity")
        self.assertEqual(sp.normalize_profile_id("Maximum capacity"), "maximum_capacity")
        with self.assertRaises(ValueError):
            sp.normalize_profile_id("turbo")

    def test_benchmark_history_keeps_contract_and_nulls_gaps(self):
        history = sp.benchmark_history_records(
            [
                {
                    "id": 7,
                    "matrix_id": "B3",
                    "created_at": "2026-12-16T10:00:00+00:00",
                    "ttft_ms": 125,
                    "prefill_tok_s": None,
                    "decode_tok_s": 1.2,
                    "e2e_s": float("nan"),
                }
            ]
        )
        self.assertEqual(
            set(history[0]),
            {"created_at", "config_id", "ttft_ms", "prefill_tok_s", "decode_tok_s", "e2e_s"},
        )
        self.assertEqual(history[0]["config_id"], "B3")
        self.assertEqual(history[0]["ttft_ms"], 125)
        self.assertIsNone(history[0]["prefill_tok_s"])
        self.assertEqual(history[0]["decode_tok_s"], 1.2)
        self.assertIsNone(history[0]["e2e_s"])

    def test_read_benchmark_runs_includes_non_matrix_measurements(self):
        run = benchmark_db.record_run(
            "model-14b",
            self.workers,
            layer_split="20,28",
            ctx=2048,
            decode_tok_s=None,
            created_at="2026-12-16T10:00:00+00:00",
            db_path=self.db,
        )
        runs = sp.read_benchmark_runs(self.db)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["id"], run["id"])
        self.assertIsNone(runs[0]["matrix_id"])
        history = sp.benchmark_history_records(runs)
        self.assertEqual(history[0]["config_id"], self.hw_key)
        self.assertIsNone(history[0]["decode_tok_s"])

    def test_profiles_require_complete_fingerprint_and_profile_evidence(self):
        complete_run = {
            "id": 1,
            "created_at": "2026-12-16T10:00:00+00:00",
            "matrix_id": "B3",
            "model_hash": self.fp.model_hash,
            "device_config_key": self.hw_key,
            "ctx": 2048,
            "engine_version": "b5000",
            "network_key": "lan-v1",
            "ttft_ms": 150.0,
            "prefill_tok_s": 4.0,
            "decode_tok_s": 1.8,
            "e2e_s": 10.0,
            "actual_layer_alloc": "20,28",
            "peak_ram_mib": 12000.0,
            "peak_vram_mib": None,
        }
        state = sp.build_api_profiles(
            [complete_run],
            selected="balanced",
            fingerprint=self.fp,
            device_profile_store={
                "backends": {
                    "pc:1": {
                        "fingerprint": self.fp.as_dict(),
                        "decode_tok_s": 1.1,
                        "rtt_ms": None,
                        "thermal": None,
                    }
                }
            },
        )
        self.assertEqual(state["selected"], "balanced")
        by_id = {profile["id"]: profile for profile in state["profiles"]}
        self.assertTrue(by_id["express"]["available"])
        self.assertTrue(by_id["balanced"]["available"])
        self.assertTrue(by_id["maximum_capacity"]["available"])
        self.assertTrue(by_id["balanced"]["selected"])
        self.assertFalse(by_id["express"]["selected"])
        self.assertEqual(by_id["balanced"]["metrics"]["devices"], {"pc:1": {"decode_tok_s": 1.1}})
        self.assertIsNone(by_id["balanced"]["metrics"]["temperature"])
        self.assertIsNone(by_id["balanced"]["metrics"]["network_rtt_ms"])

        incomplete = dict(complete_run, ttft_ms=None, actual_layer_alloc=None, peak_ram_mib=None)
        unavailable = sp.build_api_profiles(
            [incomplete],
            selected="balanced",
            fingerprint=self.fp,
            device_profile_store={"backends": {}},
        )
        gaps = {profile["id"]: profile for profile in unavailable["profiles"]}
        self.assertFalse(gaps["express"]["available"])
        self.assertIn("ttft_ms", gaps["express"]["reason"])
        self.assertFalse(gaps["maximum_capacity"]["available"])
        self.assertIn("actual_layer_alloc", gaps["maximum_capacity"]["reason"])

    def test_device_profile_metrics_are_hidden_for_stale_fingerprints(self):
        state = sp.build_api_profiles(
            [],
            selected="express",
            fingerprint=self.fp,
            device_profile_store={
                "backends": {
                    "pc:1": {
                        "fingerprint": {
                            **self.fp.as_dict(),
                            "network_key": "old-network",
                        },
                        "decode_tok_s": 1.1,
                        "rtt_ms": 8.0,
                    }
                }
            },
        )
        self.assertEqual(state["profiles"][0]["metrics"]["devices"], {})

    def test_profiles_reject_stale_network_and_fingerprint_gaps(self):
        run = {
            "model_hash": self.fp.model_hash,
            "device_config_key": self.hw_key,
            "ctx": 2048,
            "engine_version": "b5000",
            "network_key": "old-network",
            "ttft_ms": 100.0,
            "e2e_s": 5.0,
        }
        stale = sp.build_api_profiles(
            [run],
            selected="express",
            fingerprint=self.fp,
            device_profile_store={"backends": {}},
        )
        express = stale["profiles"][0]
        self.assertFalse(express["available"])
        self.assertIn("network", express["reason"])
        self.assertTrue(express["selected"])

        incomplete_fp = sp.make_fingerprint(
            model_hash=self.fp.model_hash,
            ctx=self.fp.ctx,
            runtime_version=self.fp.runtime_version,
            hardware_key=self.fp.hardware_key,
        )
        no_network_evidence = sp.build_api_profiles(
            [dict(run, network_key="lan-v1")],
            selected="express",
            fingerprint=incomplete_fp,
            device_profile_store={"backends": {}},
        )
        self.assertFalse(no_network_evidence["profiles"][0]["available"])
        self.assertIn("network", no_network_evidence["profiles"][0]["reason"])

    def test_current_fingerprint_uses_verified_live_topology(self):
        status = {
            "running": True,
            "ready": True,
            "healthy": True,
            "orphan": False,
            "placement_match": True,
            "placement_verification": "runtime_verified",
            "actual_allocation": {"devices": [{"id": "pc"}, {"id": "server"}]},
            "model_info": {
                "id": "qwen2.5-14b-instruct-q4_k_m",
                "quant": "Q4_K_M",
                "ctx": 2048,
                "batch": 128,
                "ubatch": 64,
                "n_parallel": 1,
            },
            "membership": {
                "endpoints": ["10.0.0.8:50052", "10.0.0.1:50053"],
                "devices": self.workers,
            },
        }
        fingerprint = sp.current_fingerprint_from_status(
            status,
            runtime_version="b5000",
        )

        self.assertEqual(fingerprint["runtime_version"], "b5000")
        self.assertEqual(
            fingerprint["network_key"],
            sp.network_key_for_endpoints(status["membership"]["endpoints"]),
        )
        self.assertEqual(fingerprint["hardware_key"], self.hw_key)
        self.assertEqual(
            fingerprint["model_hash"],
            benchmark_db.model_hash_for_config(
                model_id="qwen2.5-14b-instruct-q4_k_m",
                quant="Q4_K_M",
                ctx=2048,
                batch=128,
                ubatch=64,
                n_parallel=1,
            ),
        )
        self.assertIsNone(
            sp.current_fingerprint_from_status(
                dict(status, orphan=True),
                runtime_version="b5000",
            )
        )

    def test_current_fingerprint_rejects_launch_only_placement(self):
        status = {
            "running": True,
            "ready": True,
            "healthy": True,
            "orphan": False,
            "placement_match": True,
            "placement_verification": "launch_verified",
            "actual_allocation": {"devices": [{"id": "RPC0", "layers": [0, 1]}]},
            "model_info": {
                "id": "demo",
                "quant": "Q4_K_M",
                "ctx": 2048,
                "batch": 128,
                "ubatch": 64,
                "n_parallel": 1,
            },
            "membership": {
                "devices": [{"id": "RPC0"}],
                "endpoints": ["127.0.0.1:50052"],
            },
        }
        self.assertIsNone(sp.current_fingerprint_from_status(status, runtime_version="b1"))

    def test_failed_runs_are_not_profile_or_history_evidence(self):
        run = {
            "id": 13,
            "created_at": "2026-12-16T10:00:00+00:00",
            "matrix_id": "B3",
            "model_hash": self.fp.model_hash,
            "device_config_key": self.hw_key,
            "ctx": self.fp.ctx,
            "engine_version": self.fp.runtime_version,
            "network_key": self.fp.network_key,
            "ttft_ms": 100.0,
            "prefill_tok_s": 4.0,
            "decode_tok_s": 2.0,
            "e2e_s": 5.0,
            "actual_layer_alloc": "20,28",
            "peak_ram_mib": 1000.0,
            "errors_json": '["generation failed"]',
        }
        profiles = sp.build_api_profiles(
            [run],
            selected="express",
            fingerprint=self.fp,
            device_profile_store={"backends": {}},
        )
        self.assertFalse(profiles["profiles"][0]["available"])
        self.assertIn("run_failed", profiles["profiles"][0]["reason"])
        self.assertEqual(sp.benchmark_history_records([run]), [])

    def test_unfinalized_series_is_not_stage_f_evidence(self):
        run = {
            "id": 14,
            "created_at": "2026-12-16T10:00:00+00:00",
            "series_id": "still-running",
            "series_status": "running",
            "matrix_id": "B3",
            "model_hash": self.fp.model_hash,
            "device_config_key": self.hw_key,
            "ctx": self.fp.ctx,
            "engine_version": self.fp.runtime_version,
            "network_key": self.fp.network_key,
            "ttft_ms": 100.0,
            "prefill_tok_s": 4.0,
            "decode_tok_s": 2.0,
            "e2e_s": 5.0,
            "actual_layer_alloc": "20,28",
            "peak_ram_mib": 1000.0,
        }
        profiles = sp.build_api_profiles(
            [run],
            selected="express",
            fingerprint=self.fp,
            device_profile_store={"backends": {}},
        )
        self.assertFalse(profiles["profiles"][0]["available"])
        self.assertIn("series_unfinalized", profiles["profiles"][0]["reason"])
        self.assertEqual(sp.benchmark_history_records([run]), [])

        series_id = benchmark_db.begin_matrix_series(
            self.fp.model_hash, ["B3"], 1, db_path=self.db
        )
        benchmark_db.record_run(
            self.fp.model_hash,
            self.workers,
            layer_split="20,28",
            ctx=self.fp.ctx,
            decode_tok_s=2.0,
            engine_version=self.fp.runtime_version,
            matrix_id="B3",
            network_key=self.fp.network_key,
            series_id=series_id,
            series_rep=0,
            db_path=self.db,
        )
        self.assertEqual(sp.read_benchmark_runs(self.db), [])


    def test_diagnostic_runs_excluded_from_api_profiles_and_certified_included(self):
        base = {
            "created_at": "2026-12-16T10:00:00+00:00",
            "matrix_id": "B3",
            "model_hash": self.fp.model_hash,
            "device_config_key": self.hw_key,
            "ctx": 2048,
            "engine_version": "b5000",
            "network_key": "lan-v1",
            "ttft_ms": 150.0,
            "prefill_tok_s": 4.0,
            "decode_tok_s": 1.8,
            "e2e_s": 10.0,
            "actual_layer_alloc": "20,28",
            "peak_ram_mib": 12000.0,
            "peak_vram_mib": None,
        }
        diagnostic = dict(
            base,
            id=21,
            benchmark_level="diagnostic",
            evidence_level="runtime_memory_observed",
            decode_tok_s=99.0,
            e2e_s=1.0,
        )
        profiles = sp.build_api_profiles(
            [diagnostic],
            selected="express",
            fingerprint=self.fp,
            device_profile_store={"backends": {}},
        )
        self.assertFalse(profiles["profiles"][0]["available"])
        self.assertIn("not_certified", profiles["profiles"][0]["reason"])
        self.assertIsNone(profiles["profiles"][0]["metrics"]["config_id"])

        certified = dict(
            base,
            id=22,
            benchmark_level="certified",
            evidence_level="runtime_verified",
        )
        profiles = sp.build_api_profiles(
            [diagnostic, certified],
            selected="express",
            fingerprint=self.fp,
            device_profile_store={"backends": {}},
        )
        self.assertTrue(profiles["profiles"][0]["available"])
        self.assertEqual(profiles["profiles"][0]["metrics"]["decode_tok_s"], 1.8)
        self.assertEqual(profiles["profiles"][0]["metrics"]["config_id"], "B3")

    def test_read_benchmark_runs_selects_levels_and_legacy_db_is_compatible(self):
        run = benchmark_db.record_run(
            "model-14b",
            self.workers,
            layer_split="20,28",
            ctx=2048,
            decode_tok_s=1.8,
            benchmark_level="diagnostic",
            evidence_level="runtime_memory_observed",
            db_path=self.db,
        )
        runs = sp.read_benchmark_runs(self.db)
        self.assertEqual(runs[0]["id"], run["id"])
        self.assertEqual(runs[0]["benchmark_level"], "diagnostic")
        self.assertEqual(runs[0]["evidence_level"], "runtime_memory_observed")

        legacy_path = Path(self._tmp.name) / "legacy.sqlite"
        import sqlite3

        conn = sqlite3.connect(legacy_path)
        conn.execute(
            "CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "model_hash TEXT NOT NULL, device_config_key TEXT NOT NULL, "
            "device_config_json TEXT NOT NULL, layer_split TEXT, ctx INTEGER, "
            "decode_tok_s REAL, prefill_tok_s REAL, peak_memory_mib REAL, "
            "network_rtt_ms REAL, temperature REAL, engine_version TEXT, "
            "created_at TEXT NOT NULL, notes TEXT, matrix_id TEXT, "
            "ttft_ms REAL, e2e_s REAL, wall_s REAL, peak_ram_mib REAL, "
            "peak_vram_mib REAL, actual_layer_alloc TEXT, errors_json TEXT, "
            "network_key TEXT)"
        )
        conn.execute(
            "INSERT INTO runs (model_hash, device_config_key, device_config_json, "
            "layer_split, ctx, decode_tok_s, prefill_tok_s, engine_version, "
            "created_at, matrix_id, ttft_ms, e2e_s, peak_ram_mib, "
            "actual_layer_alloc, network_key) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "model-14b",
                self.hw_key,
                "[]",
                "20,28",
                2048,
                1.8,
                4.0,
                "b5000",
                "2026-12-16T10:00:00+00:00",
                "B3",
                150.0,
                10.0,
                12000.0,
                "20,28",
                "lan-v1",
            ),
        )
        conn.commit()
        conn.close()

        legacy_runs = sp.read_benchmark_runs(legacy_path)
        self.assertEqual(len(legacy_runs), 1)
        self.assertNotIn("benchmark_level", legacy_runs[0])
        self.assertTrue(benchmark_db.is_certified_run(legacy_runs[0]))
        legacy_fp = sp.make_fingerprint(
            model_hash="model-14b",
            ctx=2048,
            runtime_version="b5000",
            network_key="lan-v1",
            hardware_key=self.hw_key,
        )
        profiles = sp.build_api_profiles(
            legacy_runs,
            selected="express",
            fingerprint=legacy_fp,
            device_profile_store={"backends": {}},
        )
        self.assertTrue(profiles["profiles"][0]["available"])
        self.assertEqual(profiles["profiles"][0]["metrics"]["decode_tok_s"], 1.8)


if __name__ == "__main__":
    unittest.main()
