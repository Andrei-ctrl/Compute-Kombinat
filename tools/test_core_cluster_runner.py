"""Mocked safety tests for the core-cluster runner."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core_cluster_runner as runner


ENDPOINTS = ["127.0.0.1:50052", "100.120.220.60:50053"]
DEVICES = ["RPC0", "RPC1"]
EXPECTED_PLACEMENT = [
    {"id": "RPC0", "layers": 12},
    {"id": "RPC1", "layers": 18},
]


def config() -> dict:
    return {
        "dashboard_url": "http://127.0.0.1:8787",
        "coordinator": {"host": "127.0.0.1", "port": 8080, "pid": 4821},
        "core_rpc_endpoints": list(ENDPOINTS),
        "model": {
            "name": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            "path": r"D:\models\Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        },
        "device_order": list(DEVICES),
        "actual_placement": [dict(row) for row in EXPECTED_PLACEMENT],
    }


def snapshot() -> dict:
    return {
        "llama": {
            "pid": 4821,
            "orphan": False,
            "host": "127.0.0.1",
            "port": 8080,
            "running": True,
            "ready": True,
            "healthy": True,
            "rpc": ",".join(ENDPOINTS),
            "model": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            "model_info": {"path": r"D:\models\Qwen2.5-14B-Instruct-Q4_K_M.gguf"},
            "placement": {"predicted_devices": [{"id": device} for device in DEVICES]},
            "actual": {"devices": [dict(row) for row in EXPECTED_PLACEMENT]},
            "placement_match": True,
        },
        "workers_status": [
            {"endpoint": endpoint, "state": "READY"} for endpoint in ENDPOINTS
        ],
    }


def recovery_config() -> dict:
    return {
        "enabled": True,
        "adapter_name": "operator-controlled-test-adapter",
        "target_host": "operator-host.example",
        "binary_path": r"C:\operator\llama-server.exe",
        "model_path": r"D:\models\Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "core_rpc_endpoints": list(ENDPOINTS),
        "device_mapping": [
            {"device_id": "RPC0", "endpoint": ENDPOINTS[0], "backend_device": "operator-device-0"},
            {"device_id": "RPC1", "endpoint": ENDPOINTS[1], "backend_device": "operator-device-1"},
        ],
        "expected_placement": list(EXPECTED_PLACEMENT),
        "rollback_model_path": r"D:\models\rollback.gguf",
        "rollback_placement": list(EXPECTED_PLACEMENT),
    }


class FakeAdapter:
    def __init__(self, *, action=None, restore=None):
        self.action = action or {"ok": True}
        self.restore_result = restore or {"ok": True}
        self.calls = []

    def snapshot(self, config):
        self.calls.append(("snapshot", config))
        return {"before": "state"}

    def recover(self, config, *, max_attempts):
        self.calls.append(("recover", max_attempts))
        return self.action

    def restore(self, config, state):
        self.calls.append(("restore", state))
        return self.restore_result


class CoreClusterPreflightTests(unittest.TestCase):
    def test_accepts_exact_dashboard_owned_core_and_actual_placement(self):
        result = runner.validate_snapshot(snapshot(), config())
        self.assertTrue(result["ok"], result["reasons"])
        self.assertEqual(result["coordinator"]["pid"], 4821)
        self.assertEqual(result["actual_placement"], EXPECTED_PLACEMENT)

    def test_rejects_missing_pid(self):
        state = snapshot()
        state["llama"]["pid"] = None
        result = runner.validate_snapshot(state, config())
        self.assertFalse(result["ok"])
        self.assertTrue(any("positive coordinator PID" in reason for reason in result["reasons"]))

    def test_rejects_orphan_even_when_pid_matches(self):
        state = snapshot()
        state["llama"]["orphan"] = True
        result = runner.validate_snapshot(state, config())
        self.assertFalse(result["ok"])
        self.assertTrue(any("dashboard-managed" in reason for reason in result["reasons"]))

    def test_rejects_wrong_pid_model_worker_endpoint_and_placement(self):
        state = snapshot()
        state["llama"]["pid"] = 9999
        state["llama"]["rpc"] = ENDPOINTS[1] + "," + ENDPOINTS[0]
        state["llama"]["model_info"]["path"] = r"D:\models\other.gguf"
        state["workers_status"][1]["state"] = "FAILED"
        state["llama"]["actual"]["devices"][0]["layers"] = 11
        state["llama"]["placement_match"] = False
        result = runner.validate_snapshot(state, config())
        joined = "\n".join(result["reasons"])
        self.assertFalse(result["ok"])
        for expected in ("PID mismatch", "endpoint order mismatch", "model path mismatch",
                         "not ready", "actual layer placement mismatch", "does not confirm"):
            self.assertIn(expected, joined)

    def test_rejects_unverified_ownership_and_duplicate_worker_status(self):
        state = snapshot()
        state["llama"].pop("orphan")
        state["workers_status"].append(dict(state["workers_status"][0]))
        result = runner.validate_snapshot(state, config())
        self.assertFalse(result["ok"])
        self.assertTrue(any("ownership is not verified" in r for r in result["reasons"]))
        self.assertTrue(any("duplicate worker status" in r for r in result["reasons"]))

    def test_configuration_requires_explicit_order_and_expected_pid(self):
        incomplete = config()
        del incomplete["coordinator"]["pid"]
        with self.assertRaisesRegex(runner.PreflightError, "coordinator.pid"):
            runner.validate_config(incomplete)

        duplicates = config()
        duplicates["core_rpc_endpoints"].append(ENDPOINTS[0])
        with self.assertRaisesRegex(runner.PreflightError, "duplicates"):
            runner.validate_config(duplicates)

    def test_fetch_is_one_read_only_dashboard_get(self):
        body = json.dumps(snapshot()).encode("utf-8")

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def read(self):
                return body

        with patch.object(runner.urllib.request, "urlopen", return_value=Response()) as open_url:
            self.assertEqual(
                runner.fetch_dashboard_state("http://127.0.0.1:8787"),
                snapshot(),
            )
        request = open_url.call_args.args[0]
        self.assertEqual(request.method, "GET")
        self.assertEqual(request.full_url, "http://127.0.0.1:8787/api/state")


class RecoveryScaffoldingTests(unittest.TestCase):
    def _config_with_recovery(self):
        value = config()
        value["recovery"] = recovery_config()
        return value

    def test_recovery_is_disabled_without_both_flags_and_does_not_call_adapter(self):
        adapter = FakeAdapter()
        result = runner.run_bounded_recovery(
            self._config_with_recovery(),
            {"ok": True},
            adapter,
            lambda: {"ok": True},
            enable_recovery=True,
            recover=False,
        )
        self.assertEqual(result["state"], "disabled")
        self.assertEqual(adapter.calls, [])

    def test_recovery_requires_passing_preflight_and_complete_config(self):
        adapter = FakeAdapter()
        failed_preflight = runner.run_bounded_recovery(
            self._config_with_recovery(), {"ok": False}, adapter, lambda: {"ok": True},
            enable_recovery=True, recover=True,
        )
        self.assertEqual(failed_preflight["state"], "rejected")
        self.assertEqual(adapter.calls, [])

        bad_config = self._config_with_recovery()
        del bad_config["recovery"]["device_mapping"]
        result = runner.run_bounded_recovery(
            bad_config, {"ok": True}, adapter, lambda: {"ok": True},
            enable_recovery=True, recover=True,
        )
        self.assertEqual(result["state"], "rejected")
        self.assertEqual(adapter.calls, [])

    def test_default_adapter_is_fail_closed_and_never_takes_action(self):
        result = runner.run_bounded_recovery(
            self._config_with_recovery(),
            {"ok": True},
            adapter=None,
            verify=lambda: {"ok": True},
            enable_recovery=True,
            recover=True,
        )
        self.assertEqual(result["state"], "unimplemented")
        self.assertIn("no action was taken", result["reason"])
        with self.assertRaisesRegex(NotImplementedError, "no production control adapter"):
            runner.UnimplementedControlAdapter().recover({}, max_attempts=1)

    def test_explicit_adapter_factory_is_loaded_and_validated(self):
        adapter = FakeAdapter()

        class Module:
            @staticmethod
            def factory(value):
                self.assertEqual(value, {"id": 7})
                return adapter

        with patch.object(runner.importlib, "import_module", return_value=Module):
            loaded = runner.load_control_adapter("operator.adapter:factory", {"id": 7})
        self.assertIs(loaded, adapter)

    def test_adapter_loader_rejects_missing_factory(self):
        with self.assertRaisesRegex(runner.PreflightError, "cannot load recovery adapter"):
            runner.load_control_adapter("tools.core_cluster_runner:missing", {})

    def test_successful_recovery_is_bounded_to_one_attempt(self):
        adapter = FakeAdapter()
        result = runner.run_bounded_recovery(
            self._config_with_recovery(), {"ok": True}, adapter, lambda: {"ok": True},
            enable_recovery=True, recover=True,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["attempts"], 1)
        self.assertIn(("recover", runner.MAX_RECOVERY_ATTEMPTS), adapter.calls)
        self.assertFalse(any(call[0] == "restore" for call in adapter.calls))

    def test_failed_postcondition_rolls_back_once(self):
        adapter = FakeAdapter()
        result = runner.run_bounded_recovery(
            self._config_with_recovery(), {"ok": True}, adapter, lambda: {"ok": False},
            enable_recovery=True, recover=True,
        )
        self.assertEqual(result["state"], "rolled_back")
        self.assertEqual(sum(call[0] == "recover" for call in adapter.calls), 1)
        self.assertEqual(sum(call[0] == "restore" for call in adapter.calls), 1)

    def test_failed_recovery_reports_rollback_failure(self):
        adapter = FakeAdapter(action={"ok": False}, restore={"ok": False})
        result = runner.run_bounded_recovery(
            self._config_with_recovery(), {"ok": True}, adapter, lambda: {"ok": True},
            enable_recovery=True, recover=True,
        )
        self.assertEqual(result["state"], "rollback_failed")
        self.assertEqual(sum(call[0] == "recover" for call in adapter.calls), 1)
        self.assertEqual(sum(call[0] == "restore" for call in adapter.calls), 1)

    def test_recovery_config_rejects_guessed_or_mismatched_core_mapping(self):
        recovery = recovery_config()
        recovery["core_rpc_endpoints"] = list(reversed(ENDPOINTS))
        with self.assertRaisesRegex(runner.RecoveryError, "exactly match"):
            runner.validate_recovery_config(recovery, ENDPOINTS)


if __name__ == "__main__":
    unittest.main()
