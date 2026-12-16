#!/usr/bin/env python3
"""Focused, mocked tests for the benchmark preparation adapter."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import bench_matrix  # noqa: E402
import bench_prepare_adapter  # noqa: E402


def completed(payload=None, *, returncode=0, stderr=""):
    stdout = "" if payload is None else (
        payload if isinstance(payload, str) else __import__("json").dumps(payload)
    )
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def operator_values(cfg, settings=None):
    return {
        "host": "mock-host",
        "binary": "mock-binary",
        "devices": ["mock-device"],
        "settings": settings or {
            "snapshot_command": ["mock", "snapshot", "{matrix_id}", "{binary}", "{device_0}"],
            "prepare_command": ["mock", "prepare", "{host}", "{settings}"],
            "observe_command": ["mock", "observe", "{devices_csv}", "{matrix_id}"],
            "restore_command": ["mock", "restore", "{original_state}"],
        },
    }


class BenchPrepareAdapterTests(unittest.TestCase):
    def test_import_and_factory_construction_have_no_actions(self):
        with patch("subprocess.run") as run, patch(
            "urllib.request.urlopen"
        ) as urlopen:
            adapter = bench_prepare_adapter.factory()
            self.assertIsInstance(
                adapter, bench_prepare_adapter.BenchmarkPreparationAdapter
            )
        run.assert_not_called()
        urlopen.assert_not_called()

    def test_argument_arrays_no_shell_and_placeholder_expansion(self):
        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        cell = operator_values(cfg)
        calls = []

        def runner(argv, **kwargs):
            calls.append((argv, kwargs))
            return completed({
                "configuration": {**cfg.runtime_config(), "operator": cell},
                "ready": True,
                "placement_match": True,
                "actual_layer_alloc": {"mock-device": 1},
            })

        adapter = bench_prepare_adapter.create_adapter(runner=runner)
        adapter.snapshot(cfg, {}, cell)
        self.assertEqual(
            calls[0][0],
            ["mock", "snapshot", "B1", "mock-binary", "mock-device"],
        )
        self.assertNotIn("shell", calls[0][1])

    def test_lifecycle_prepare_observe_restore_mocked(self):
        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        cell = operator_values(cfg)
        original = {
            "configuration": {**cfg.runtime_config(), "operator": cell},
            "ready": True,
            "placement_match": True,
            "actual_layer_alloc": {"mock-device": 1},
        }
        responses = [
            completed(original),
            completed({"ok": True}),
            completed(original),
            completed({"ok": True}),
            completed(original),
        ]

        def runner(argv, **kwargs):
            del kwargs
            return responses.pop(0)

        adapter = bench_prepare_adapter.create_adapter(runner=runner)
        snapshot = adapter.snapshot(cfg, {}, cell)
        adapter.prepare(cfg, {}, cell, snapshot)
        observed = adapter.observe(cfg, {}, cell)
        adapter.restore(cfg, {}, snapshot)
        self.assertEqual(observed, original)
        self.assertEqual(responses, [])

    def test_missing_commands_fail_closed_without_action(self):
        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        cell = operator_values(cfg, {"snapshot_command": ["mock", "snapshot"]})
        adapter = bench_prepare_adapter.create_adapter(
            runner=lambda *_args, **_kwargs: self.fail("runner must not execute")
        )
        with self.assertRaisesRegex(
            bench_prepare_adapter.PreparationAdapterError, "prepare_command"
        ):
            adapter.prepare(cfg, {}, cell, {"original": True})

    def test_observe_rejects_wrong_configuration_allocation_and_readiness(self):
        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        cell = operator_values(cfg)
        cases = [
            {"configuration": {}, "ready": True, "placement_match": True, "actual_layer_alloc": {"mock": 1}},
            {"configuration": {**cfg.runtime_config(), "operator": cell}, "ready": False, "placement_match": True, "actual_layer_alloc": {"mock": 1}},
            {"configuration": {**cfg.runtime_config(), "operator": cell}, "ready": True, "placement_match": True, "actual_layer_alloc": {}},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                adapter = bench_prepare_adapter.create_adapter(
                    runner=lambda *_args, **_kwargs: completed(payload)
                )
                with self.assertRaises(bench_prepare_adapter.PreparationAdapterError):
                    adapter.observe(cfg, {}, cell)

    def test_rpc_endpoints_must_be_ordered_explicit_nonduplicate_list(self):
        cfg = bench_matrix.MATRIX_BY_ID["B7"]
        cell = operator_values(cfg)
        base = {
            "configuration": {**cfg.runtime_config(), "operator": cell},
            "ready": True,
            "placement_match": True,
            "actual_layer_alloc": {"RPC0": 16},
        }
        for endpoints in (None, [], ["10.0.0.1:50052", "10.0.0.1:50052"]):
            payload = dict(base)
            if endpoints is not None:
                payload["network_endpoints"] = endpoints
            adapter = bench_prepare_adapter.create_adapter(
                runner=lambda *_args, **_kwargs: completed(payload)
            )
            with self.assertRaises(bench_prepare_adapter.PreparationAdapterError):
                adapter.observe(cfg, {}, cell)

        payload = dict(base)
        payload["network_endpoints"] = ["10.0.0.1:50052", "10.0.0.2:50053"]
        adapter = bench_prepare_adapter.create_adapter(
            runner=lambda *_args, **_kwargs: completed(payload)
        )
        observed = adapter.observe(cfg, {}, cell)
        self.assertEqual(
            observed["network_endpoints"],
            ["10.0.0.1:50052", "10.0.0.2:50053"],
        )

    def test_restore_fails_closed_if_observation_changes_and_restores(self):
        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        cell = operator_values(cfg)
        original = {
            "configuration": {**cfg.runtime_config(), "operator": cell},
            "ready": True,
            "placement_match": True,
            "actual_layer_alloc": {"mock-device": 1},
        }
        changed = dict(original)
        changed["actual_layer_alloc"] = {"other-device": 1}

        def runner(argv, **kwargs):
            del kwargs
            if "prepare" in argv:
                return completed({"ok": True})
            if "restore" in argv:
                return completed({"ok": True})
            return completed(changed)

        adapter = bench_prepare_adapter.create_adapter(runner=runner)
        adapter.prepare(cfg, {}, cell, original)
        with self.assertRaisesRegex(
            bench_prepare_adapter.PreparationAdapterError, "restored state"
        ):
            adapter.restore(cfg, {}, original)

    def test_restore_accepts_original_config_different_from_requested_b_cell(self):
        requested = bench_matrix.MATRIX_BY_ID["B1"]
        original_cfg = bench_matrix.MATRIX_BY_ID["B2"]
        cell = operator_values(requested)
        original = {
            "configuration": {
                **original_cfg.runtime_config(),
                "operator": {
                    "host": "pre-existing-host",
                    "binary": "pre-existing-binary",
                    "devices": ["pre-existing-device"],
                    "settings": {"pre_existing": True},
                },
            },
            "ready": True,
            "placement_match": True,
            "actual_layer_alloc": {"pre-existing-device": 1},
        }

        def runner(argv, **kwargs):
            del kwargs
            if "prepare" in argv:
                return completed({"ok": True})
            if "restore" in argv:
                return completed({"ok": True})
            return completed(original)

        adapter = bench_prepare_adapter.create_adapter(runner=runner)
        adapter.prepare(requested, {}, cell, original)
        adapter.restore(requested, {}, original)

    def test_restore_accepts_rpc_mode_difference_in_original_state(self):
        requested = bench_matrix.MATRIX_BY_ID["B7"]
        original_cfg = bench_matrix.MATRIX_BY_ID["B1"]
        cell = operator_values(requested)
        original = {
            "configuration": {
                **original_cfg.runtime_config(),
                "operator": {
                    "host": "pre-existing-host",
                    "binary": "pre-existing-binary",
                    "devices": ["pre-existing-device"],
                    "settings": {"pre_existing": True},
                },
            },
            "ready": True,
            "placement_match": True,
            "actual_layer_alloc": {"pre-existing-device": 1},
        }

        def runner(argv, **kwargs):
            del kwargs
            if "snapshot" in argv:
                return completed(original)
            if "prepare" in argv:
                return completed({"ok": True})
            if "restore" in argv:
                return completed({"ok": True})
            return completed(original)

        adapter = bench_prepare_adapter.create_adapter(runner=runner)
        baseline = adapter.snapshot(requested, {}, cell)
        adapter.prepare(requested, {}, cell, baseline)
        adapter.restore(requested, {}, baseline)

    def test_snapshot_and_restore_reject_incomplete_baseline(self):
        cfg = bench_matrix.MATRIX_BY_ID["B1"]
        cell = operator_values(cfg)

        adapter = bench_prepare_adapter.create_adapter(
            runner=lambda *_args, **_kwargs: completed({})
        )
        with self.assertRaisesRegex(
            bench_prepare_adapter.PreparationAdapterError,
            "snapshot lacks explicit original configuration",
        ):
            adapter.snapshot(cfg, {}, cell)

        incomplete = {"configuration": cfg.runtime_config()}
        adapter = bench_prepare_adapter.create_adapter(
            runner=lambda *_args, **_kwargs: completed(incomplete)
        )
        adapter.prepare(cfg, {}, cell, incomplete)
        with self.assertRaisesRegex(
            bench_prepare_adapter.PreparationAdapterError,
            "snapshot lacks readiness evidence",
        ):
            adapter.restore(cfg, {}, incomplete)


if __name__ == "__main__":
    unittest.main()
