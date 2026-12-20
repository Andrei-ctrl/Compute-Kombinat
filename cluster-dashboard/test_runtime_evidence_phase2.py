"""Focused runtime evidence, stale-placement and failure-recovery regressions."""

from __future__ import annotations

import json
import tempfile
from contextlib import ExitStack, contextmanager
import time
import unittest
from pathlib import Path
from unittest import mock

import deployment_history
import distributed
import placement_evidence
import server
import worker_states


WIN = "192.168.250.3:50052"
LINUX = "127.0.0.1:50053"
PC_ENDPOINT = WIN




@contextmanager
def _patches(*patchers):
    with ExitStack() as stack:
        for patcher in patchers:
            stack.enter_context(patcher)
        yield


class FakeProcess:
    def __init__(self, pid: int = 4242, exit_code: int | None = None) -> None:
        self.pid = pid
        self._code = exit_code
        self.terminated = False
        self.killed = False

    def poll(self):
        return self._code

    def terminate(self) -> None:
        self.terminated = True
        if self._code is None:
            self._code = -15

    def wait(self, timeout=None):
        if self._code is None:
            self._code = -15
        return self._code

    def kill(self) -> None:
        self.killed = True
        self._code = -9


def _plan(path: Path, model_id: str = "candidate", name: str | None = None) -> dict:
    endpoint = PC_ENDPOINT
    device_key = f"{endpoint}|RPC0"
    row = {
        "id": "RPC0",
        "runtime_device_id": "RPC0",
        "probe_id": "RPC0",
        "device_key": device_key,
        "backend_id": device_key,
        "endpoint": endpoint,
        "kind": "gpu",
        "layers": 10,
        "layer_range": [0, 10],
        "split": 10,
    }
    placement = {
        "ok": True,
        "mode": "fastest",
        "n_layers": 10,
        "tensor_split": "1",
        "rpc_endpoints": [endpoint],
        "runtime_device_ids": ["RPC0"],
        "device_keys": [device_key],
        "placement_indices": [0],
        "device_enumeration": [dict(row)],
        "predicted_devices": [dict(row)],
        "devices": [dict(row)],
    }
    membership = {
        "profile": "core",
        "endpoints": [endpoint],
        "device_ids": ["RPC0"],
        "device_keys": [device_key],
        "devices": [dict(row)],
        "rpc": endpoint,
    }
    return {
        "profile": "core",
        "membership": membership,
        "placement": placement,
        "tensor_split": "1",
        "rpc": endpoint,
        "devices": [dict(row)],
        "candidate": {
            "id": model_id,
            "name": name or model_id,
            "path": str(path),
            "ctx": 2048,
            "schedule_mode": "fastest",
            "endpoints": [endpoint],
            "rpc": endpoint,
            "tensor_split": "1",
            "runtime_flags": {},
        },
        "meta": {"id": model_id, "name": name or model_id},
        "path": path,
        "mode": "fastest",
        "ctx": 2048,
    }


def _runtime_actual(*, observed_layers: int | None = 10, source: str = "runtime_log") -> dict:
    device_key = f"{PC_ENDPOINT}|RPC0"
    row = {
        "id": "RPC0",
        "runtime_device_id": "RPC0",
        "device_key": device_key,
        "backend_id": device_key,
        "endpoint": PC_ENDPOINT,
        "placement_index": 0,
        "observed_layers": observed_layers,
        "layers_observed": observed_layers is not None,
        "layers": observed_layers,
        "observed_model_mib": 20.0,
    }
    return {
        "tensor_split": "1",
        "devices": [row],
        "source": source,
        "device_observed": True,
        "layers_observed": observed_layers is not None,
        "memory_observed": True,
        "evidence": "unit-test",
    }


class PlacementEvidenceSeparationTests(unittest.TestCase):
    def test_buffer_only_logs_are_observed_memory_not_verified_layers(self):
        placement = _plan(Path("model.gguf"))["placement"]
        lines = [
            "load_tensors: tensor_split = 1",
            f"load_tensors: RPC0[{PC_ENDPOINT}] model buffer size = 20 MiB",
        ]
        actual = placement_evidence.parse_actual_allocation(lines, placement=placement)
        self.assertIsNotNone(actual)
        self.assertFalse(actual["layers_observed"])
        self.assertEqual([row["observed_layers"] for row in actual["devices"]], [None])
        self.assertEqual([row["layers_observed"] for row in actual["devices"]], [False])
        match = placement_evidence.placement_match(placement, actual)
        self.assertIsNone(match)
        verification = placement_evidence.placement_verification(actual, match)
        self.assertEqual(verification, "runtime_memory_observed")
        evidence = placement_evidence.build_placement_evidence(
            placement,
            actual,
            match=match,
            verification=verification,
            identity={
                "deployment_id": "dep-1",
                "model_id": "candidate",
                "model_path": "model.gguf",
                "process": {"pid": 123, "alive": True},
            },
        )
        self.assertEqual(evidence["deployment_id"], "dep-1")
        self.assertEqual(evidence["model_id"], "candidate")
        self.assertEqual(evidence["process"]["pid"], 123)
        self.assertEqual(evidence["requested"]["source"], "requested_plan")
        self.assertEqual(
            evidence["requested"]["devices"][0]["requested_layers"], 10
        )
        self.assertEqual(evidence["observed"]["evidence_kind"], "device_memory_buffers")
        self.assertFalse(evidence["observed"]["layers_observed"])
        self.assertIsNone(evidence["observed"]["devices"][0]["observed_layers"])
        self.assertFalse(evidence["verified"]["exact_layer_placement_verified"])
        self.assertTrue(evidence["verified"]["operational_serving"])
        self.assertIsNone(evidence["verified"]["verified_devices"])

    def test_explicit_layer_assignments_promote_only_with_real_layer_lines(self):
        actual = placement_evidence.parse_actual_allocation(
            [
                "tensor_split = 8,8",
                "RPC0: layers 0-7",
                "RPC1 (127.0.0.1:50053): assigned 8 layers",
            ]
        )
        self.assertIsNotNone(actual)
        self.assertTrue(actual["layers_observed"])
        self.assertEqual([row["observed_layers"] for row in actual["devices"]], [8, 8])
        verification = placement_evidence.placement_verification(actual, True)
        self.assertEqual(verification, "runtime_verified")
        evidence = placement_evidence.build_placement_evidence(
            None, actual, match=True, verification=verification
        )
        self.assertIsNone(evidence["requested"])
        self.assertTrue(evidence["observed"]["layers_observed"])
        self.assertTrue(evidence["verified"]["exact_layer_placement_verified"])
        self.assertEqual(
            [row["observed_layers"] for row in evidence["verified"]["verified_devices"]],
            [8, 8],
        )

    def test_split_only_evidence_never_claims_layers(self):
        actual = placement_evidence.parse_actual_allocation(["tensor_split = 8,8"])
        evidence = placement_evidence.build_placement_evidence(
            None, actual, match=True, verification=placement_evidence.placement_verification(actual, True)
        )
        self.assertEqual(evidence["observed"]["evidence_kind"], "split_only")
        self.assertFalse(evidence["observed"]["layers_observed"])
        self.assertFalse(evidence["verified"]["exact_layer_placement_verified"])


class RuntimeFailureStateTests(unittest.TestCase):
    def setUp(self):
        distributed.reset_deployment_for_tests()
        worker_states.reset_worker_states_for_tests()
        self.addCleanup(distributed.reset_deployment_for_tests)
        self.addCleanup(worker_states.reset_worker_states_for_tests)

    def test_cleanup_clears_active_placement_and_reports_exit(self):
        proc = FakeProcess(pid=9001)
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "coordinator.json"
            state_path.write_text("{}", encoding="utf-8")
            actual = _runtime_actual()
            with _patches(
                mock.patch.object(distributed, "COORDINATOR_STATE_PATH", state_path),
                mock.patch.object(distributed, "_proc", proc),
                mock.patch.object(distributed, "_log_thread", None),
                mock.patch.object(distributed, "_ready", True),
                mock.patch.object(
                    distributed,
                    "_loaded",
                    {
                        "id": "candidate",
                        "name": "candidate",
                        "path": "candidate.gguf",
                        "ctx": 2048,
                        "deployment_id": "dep-failed",
                    },
                ),
                mock.patch.object(
                    distributed, "_placement", _plan(Path("candidate.gguf"))["placement"]
                ),
                mock.patch.object(distributed, "_actual_allocation", actual),
                mock.patch.object(distributed, "_tensor_split", "1"),
                mock.patch.object(distributed, "_rpc_used", PC_ENDPOINT),
                mock.patch.object(distributed, "_schedule_mode", "fastest"),
                mock.patch.object(
                    distributed,
                    "_launch_membership",
                    _plan(Path("candidate.gguf"))["membership"],
                ),
                mock.patch.object(
                    distributed,
                    "_active_deployment",
                    {"deployment_id": "dep-failed", "model_id": "candidate"},
                ),
                mock.patch.object(
                    distributed,
                    "_load_diagnostics",
                    {
                        "deployment_id": "dep-failed",
                        "model_id": "candidate",
                        "model_path": "candidate.gguf",
                        "attempts": [{"attempt": 1, "reason": "timeout", "exit_code": -15}],
                    },
                ),
                mock.patch.object(
                    distributed,
                    "_log_lines",
                    [f"load_tensors: RPC0[{PC_ENDPOINT}] model buffer size = 20 MiB"],
                ),
                mock.patch.object(distributed, "_allocation_lines", []),
                mock.patch.object(distributed, "_diag_session", None),
                mock.patch.object(distributed, "server_healthy", return_value=False),
            ):
                cleanup = distributed._cleanup_incomplete_process()
                self.assertEqual(cleanup["exit_code"], -15)
                self.assertEqual(cleanup["reason"], "terminated")
                self.assertFalse(state_path.exists())
                self.assertIsNone(distributed._loaded)
                self.assertIsNone(distributed._placement)
                self.assertIsNone(distributed._actual_allocation)
                status = distributed.status_dict()
        self.assertFalse(status["running"])
        self.assertIsNone(status["placement"])
        self.assertIsNone(status["actual_allocation"])
        self.assertIsNone(status["placement_match"])
        self.assertEqual(status["placement_verification"], "unavailable")
        self.assertIsNone(status["requested_placement"])
        self.assertIsNone(status["observed_placement"])
        self.assertFalse(status["verified_placement"]["exact_layer_placement_verified"])
        self.assertFalse(status["verified_placement"]["operational_serving"])
        self.assertEqual(status["placement_evidence"]["deployment_id"], "dep-failed")
        self.assertIsNone(status["placement_evidence"]["observed"])
        self.assertTrue(status["log_tail"])

    def test_timeout_failure_records_cleanup_exit_and_clears_stale_state(self):
        plan = _plan(Path("candidate.gguf"))
        proc = FakeProcess(pid=9100)

        def fake_start(*_args, **_kwargs):
            distributed._proc = proc
            distributed._ready = False
            distributed._loaded = {
                "id": "candidate",
                "name": "candidate",
                "path": "candidate.gguf",
                "ctx": 2048,
                "deployment_id": (
                    distributed._active_deployment or {}
                ).get("deployment_id"),
            }
            distributed._placement = plan["placement"]
            distributed._actual_allocation = None
            distributed._log_lines[:] = [
                f"load_tensors: RPC0[{PC_ENDPOINT}] model buffer size = 20 MiB"
            ]
            distributed._allocation_lines[:] = list(distributed._log_lines)

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "coordinator.json"
            state_path.write_text("{}", encoding="utf-8")
            with _patches(
                mock.patch.object(distributed, "COORDINATOR_STATE_PATH", state_path),
                mock.patch.object(distributed, "_capture_last_known_good", return_value=None),
                mock.patch.object(
                    distributed,
                    "resolve_model_path",
                    return_value=(Path("candidate.gguf"), {"id": "candidate", "name": "candidate"}),
                ),
                mock.patch.object(distributed, "prepare_launch_plan", return_value=plan),
                mock.patch.object(distributed, "_start_server_process", side_effect=fake_start),
                mock.patch.object(distributed, "_poll_health", return_value=False),
                mock.patch.object(distributed, "refresh_actual_allocation"),
                mock.patch.object(distributed, "_persist_coordinator_state"),
                mock.patch.object(distributed, "_record_run", None),
                mock.patch.object(distributed, "_qualify_loaded_workers"),
                mock.patch.object(distributed, "_log_lines", []),
                mock.patch.object(distributed, "_allocation_lines", []),
                mock.patch.object(distributed, "_log_thread", None),
                mock.patch.object(distributed, "_diag_session", None),
                mock.patch.object(distributed, "_proc", None),
                mock.patch.object(distributed, "_ready", False),
                mock.patch.object(distributed, "_loaded", None),
                mock.patch.object(distributed, "_placement", None),
                mock.patch.object(distributed, "_actual_allocation", None),
                mock.patch.object(distributed, "_active_deployment", None),
                mock.patch.object(distributed, "_load_diagnostics", None),
                mock.patch.object(distributed, "server_healthy", return_value=False),
            ):
                with self.assertRaises(RuntimeError) as raised:
                    distributed.load_model(
                        "candidate",
                        2048,
                        rpc_targets=lambda: PC_ENDPOINT,
                        refresh_rpc=lambda **_kwargs: [],
                        phone_hosts=set(),
                        profile={"name": "core", "endpoints": [PC_ENDPOINT]},
                        max_retries=0,
                        deployment_id="dep-timeout-1",
                    )
                diagnostics = distributed.load_diagnostics()
                status = distributed.status_dict()
                self.assertFalse(state_path.exists())
        self.assertIn("did not become ready (exit None)", str(raised.exception))
        self.assertIn("Timed out waiting for readiness", str(raised.exception))
        attempts = diagnostics["attempts"]
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]["attempt"], 1)
        self.assertEqual(attempts[0]["reason"], "timeout")
        self.assertTrue(attempts[0]["timed_out"])
        self.assertEqual(attempts[0]["exit_code"], -15)
        self.assertEqual(attempts[0]["cleanup"]["exit_code"], -15)
        self.assertEqual(attempts[0]["cleanup_reason"], "terminated")
        self.assertEqual(diagnostics["deployment_id"], "dep-timeout-1")
        self.assertEqual(diagnostics["model_id"], "candidate")
        self.assertFalse(status["running"])
        self.assertIsNone(status["placement"])
        self.assertIsNone(status["actual"])
        self.assertEqual(status["placement_verification"], "unavailable")
        self.assertEqual(status["placement_evidence"]["deployment_id"], "dep-timeout-1")
        self.assertEqual(status["placement_evidence"]["process"]["pid"], 9100)
        self.assertFalse(status["placement_evidence"]["process"]["alive"])
        self.assertEqual(status["placement_evidence"]["process"]["exit_code"], -15)
        self.assertIsNone(status["placement_evidence"]["observed"])
        self.assertFalse(status["verified_placement"]["operational_serving"])
        self.assertIsNotNone(status["load_diagnostics"])
        self.assertTrue(status["log_tail"])

    def test_retry_failures_preserve_each_attempt(self):
        plan = _plan(Path("candidate.gguf"))
        errors = iter(["first start failed", "second start failed"])

        def fail_start(*_args, **_kwargs):
            raise OSError(next(errors))

        with _patches(
            mock.patch.object(distributed, "COORDINATOR_STATE_PATH", Path("/nonexistent/state.json")),
            mock.patch.object(distributed, "_capture_last_known_good", return_value=None),
            mock.patch.object(
                distributed,
                "resolve_model_path",
                return_value=(Path("candidate.gguf"), {"id": "candidate", "name": "candidate"}),
            ),
            mock.patch.object(distributed, "prepare_launch_plan", return_value=plan),
            mock.patch.object(distributed, "_start_server_process", side_effect=fail_start),
            mock.patch.object(distributed.time, "sleep"),
            mock.patch.object(distributed, "_proc", None),
            mock.patch.object(distributed, "_ready", False),
            mock.patch.object(distributed, "_loaded", None),
            mock.patch.object(distributed, "_placement", None),
            mock.patch.object(distributed, "_actual_allocation", None),
            mock.patch.object(distributed, "_active_deployment", None),
            mock.patch.object(distributed, "_load_diagnostics", None),
            mock.patch.object(distributed, "server_healthy", return_value=False),
        ):
            with self.assertRaises(RuntimeError) as raised:
                distributed.load_model(
                    "candidate",
                    2048,
                    rpc_targets=lambda: PC_ENDPOINT,
                    refresh_rpc=lambda **_kwargs: [],
                    phone_hosts=set(),
                    profile={"name": "core", "endpoints": [PC_ENDPOINT]},
                    max_retries=1,
                    deployment_id="dep-retry-1",
                )
            diagnostics = distributed.load_diagnostics()
        self.assertIn("second start failed", str(raised.exception))
        attempts = diagnostics["attempts"]
        self.assertEqual(len(attempts), 2)
        self.assertEqual([item["attempt"] for item in attempts], [1, 2])
        self.assertIn("first start failed", attempts[0]["error"])
        self.assertIn("second start failed", attempts[1]["error"])
        self.assertEqual(attempts[0]["reason"], "process_start_failed")
        self.assertEqual(attempts[1]["reason"], "process_start_failed")
        self.assertEqual(diagnostics["status"], "failed")

    def test_new_replacement_failure_never_leaves_old_or_candidate_placement_active(self):
        old_plan = _plan(Path("old.gguf"), model_id="old", name="old")
        new_plan = _plan(Path("new.gguf"), model_id="new", name="new")
        old_proc = FakeProcess(pid=9200)
        new_proc = FakeProcess(pid=9300)
        old_actual = _runtime_actual()

        def fake_start(path_arg, *_args, **_kwargs):
            if str(path_arg) == "new.gguf":
                distributed._proc = new_proc
                distributed._ready = False
                distributed._loaded = {
                    "id": "new",
                    "name": "new",
                    "path": "new.gguf",
                    "ctx": 2048,
                }
                distributed._placement = new_plan["placement"]
                distributed._actual_allocation = None
            else:
                distributed._proc = old_proc
                distributed._ready = True

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "coordinator.json"
            state_path.write_text("{}", encoding="utf-8")
            with _patches(
                mock.patch.object(distributed, "COORDINATOR_STATE_PATH", state_path),
                mock.patch.object(distributed, "_capture_last_known_good", return_value=None),
                mock.patch.object(
                    distributed,
                    "resolve_model_path",
                    side_effect=lambda spec: (
                        Path("new.gguf"),
                        {"id": "new", "name": "new"},
                    ),
                ),
                mock.patch.object(distributed, "prepare_launch_plan", return_value=new_plan),
                mock.patch.object(distributed, "_start_server_process", side_effect=fake_start),
                mock.patch.object(distributed, "_poll_health", return_value=False),
                mock.patch.object(distributed, "refresh_actual_allocation"),
                mock.patch.object(distributed, "_persist_coordinator_state"),
                mock.patch.object(distributed, "_record_run", None),
                mock.patch.object(distributed, "_qualify_loaded_workers"),
                mock.patch.object(distributed, "_log_lines", []),
                mock.patch.object(distributed, "_allocation_lines", []),
                mock.patch.object(distributed, "_log_thread", None),
                mock.patch.object(distributed, "_diag_session", None),
                mock.patch.object(distributed, "_proc", old_proc),
                mock.patch.object(distributed, "_ready", True),
                mock.patch.object(
                    distributed,
                    "_loaded",
                    {
                        "id": "old",
                        "name": "old",
                        "path": "old.gguf",
                        "ctx": 2048,
                        "deployment_id": "dep-old",
                        "actual_placement": distributed.actual_placement_fingerprint(old_actual),
                    },
                ),
                mock.patch.object(distributed, "_placement", old_plan["placement"]),
                mock.patch.object(distributed, "_actual_allocation", old_actual),
                mock.patch.object(distributed, "_launch_membership", old_plan["membership"]),
                mock.patch.object(
                    distributed,
                    "_active_deployment",
                    {
                        "deployment_id": "dep-old",
                        "model_id": "old",
                        "model_path": "old.gguf",
                        "pid": old_proc.pid,
                    },
                ),
                mock.patch.object(distributed, "_load_diagnostics", None),
                mock.patch.object(distributed, "server_healthy", return_value=False),
            ):
                with self.assertRaises(RuntimeError):
                    distributed.load_model(
                        "new",
                        2048,
                        rpc_targets=lambda: PC_ENDPOINT,
                        refresh_rpc=lambda **_kwargs: [],
                        phone_hosts=set(),
                        profile={"name": "core", "endpoints": [PC_ENDPOINT]},
                        max_retries=0,
                        deployment_id="dep-new-fail",
                    )
                status = distributed.status_dict()
                diagnostics = distributed.load_diagnostics()
        self.assertTrue(old_proc.terminated)
        self.assertTrue(new_proc.terminated)
        self.assertFalse(status["running"])
        self.assertIsNone(status["model_info"])
        self.assertIsNone(status["placement"])
        self.assertIsNone(status["actual"])
        self.assertIsNone(status["membership"])
        self.assertEqual(status["placement_verification"], "unavailable")
        self.assertFalse(status["verified_placement"]["operational_serving"])
        self.assertIsNone(status["requested_placement"])
        self.assertIsNone(status["observed_placement"])
        self.assertEqual(status["placement_evidence"]["deployment_id"], "dep-new-fail")
        self.assertEqual(status["placement_evidence"]["model_id"], "new")
        self.assertEqual(diagnostics["deployment_id"], "dep-new-fail")
        self.assertEqual(diagnostics["attempts"][0]["reason"], "timeout")

    def test_successful_load_associates_evidence_with_deployment_model_process(self):
        plan = _plan(Path("candidate.gguf"))
        proc = FakeProcess(pid=9400)
        actual = _runtime_actual()

        def fake_start(*_args, **_kwargs):
            distributed._proc = proc
            distributed._ready = False
            distributed._loaded = {
                "id": "candidate",
                "name": "candidate",
                "path": "candidate.gguf",
                "ctx": 2048,
            }
            distributed._placement = plan["placement"]
            distributed._actual_allocation = None

        with _patches(
            mock.patch.object(distributed, "COORDINATOR_STATE_PATH", Path("/nonexistent/state.json")),
            mock.patch.object(distributed, "_capture_last_known_good", return_value=None),
            mock.patch.object(
                distributed,
                "resolve_model_path",
                return_value=(Path("candidate.gguf"), {"id": "candidate", "name": "candidate"}),
            ),
            mock.patch.object(distributed, "prepare_launch_plan", return_value=plan),
            mock.patch.object(distributed, "_start_server_process", side_effect=fake_start),
            mock.patch.object(distributed, "_poll_health", return_value=True),
            mock.patch.object(distributed, "refresh_actual_allocation"),
            mock.patch.object(distributed, "runtime_process_allocation", return_value=actual),
            mock.patch.object(distributed, "_persist_coordinator_state"),
            mock.patch.object(distributed, "_record_run", None),
            mock.patch.object(distributed, "_qualify_loaded_workers"),
            mock.patch.object(distributed, "_proc", None),
            mock.patch.object(distributed, "_ready", False),
            mock.patch.object(distributed, "_loaded", None),
            mock.patch.object(distributed, "_placement", None),
            mock.patch.object(distributed, "_actual_allocation", None),
            mock.patch.object(distributed, "_active_deployment", None),
            mock.patch.object(distributed, "_load_diagnostics", None),
            mock.patch.object(distributed, "server_healthy", return_value=True),
        ):
            distributed.load_model(
                "candidate",
                2048,
                rpc_targets=lambda: PC_ENDPOINT,
                refresh_rpc=lambda **_kwargs: [],
                phone_hosts=set(),
                profile={"name": "core", "endpoints": [PC_ENDPOINT]},
                max_retries=0,
                deployment_id="dep-success-1",
            )
            status = distributed.status_dict()
        self.assertTrue(status["running"])
        self.assertEqual(status["deployment_id"], "dep-success-1")
        evidence = status["placement_evidence"]
        self.assertEqual(evidence["deployment_id"], "dep-success-1")
        self.assertEqual(evidence["model_id"], "candidate")
        self.assertEqual(evidence["model_path"], "candidate.gguf")
        self.assertEqual(evidence["process"]["pid"], 9400)
        self.assertTrue(evidence["process"]["alive"])
        self.assertEqual(evidence["requested"]["devices"][0]["requested_layers"], 10)
        self.assertEqual(evidence["observed"]["devices"][0]["observed_layers"], 10)
        self.assertTrue(evidence["verified"]["exact_layer_placement_verified"])
        self.assertEqual(evidence["verification"], "runtime_verified")
        self.assertEqual(status["actual"]["deployment_id"], "dep-success-1")
        self.assertEqual(status["actual"]["process"]["pid"], 9400)

    def test_health_only_fallback_does_not_fabricate_observed_layers(self):
        plan = _plan(Path("candidate.gguf"))
        proc = FakeProcess(pid=9450)

        def fake_start(*_args, **_kwargs):
            distributed._proc = proc
            distributed._ready = False
            distributed._loaded = {
                "id": "candidate",
                "name": "candidate",
                "path": "candidate.gguf",
                "ctx": 2048,
            }
            distributed._placement = plan["placement"]
            distributed._actual_allocation = None

        qualify = mock.Mock()
        with _patches(
            mock.patch.object(distributed, "COORDINATOR_STATE_PATH", Path("/nonexistent/state.json")),
            mock.patch.object(distributed, "_capture_last_known_good", return_value=None),
            mock.patch.object(
                distributed,
                "resolve_model_path",
                return_value=(Path("candidate.gguf"), {"id": "candidate", "name": "candidate"}),
            ),
            mock.patch.object(distributed, "prepare_launch_plan", return_value=plan),
            mock.patch.object(distributed, "_start_server_process", side_effect=fake_start),
            mock.patch.object(distributed, "_poll_health", return_value=True),
            mock.patch.object(distributed, "refresh_actual_allocation"),
            mock.patch.object(distributed, "runtime_process_allocation", return_value=None),
            mock.patch.object(distributed, "_persist_coordinator_state"),
            mock.patch.object(distributed, "_record_run", None),
            mock.patch.object(distributed, "_qualify_loaded_workers", new=qualify),
            mock.patch.object(distributed, "_proc", None),
            mock.patch.object(distributed, "_ready", False),
            mock.patch.object(distributed, "_loaded", None),
            mock.patch.object(distributed, "_placement", None),
            mock.patch.object(distributed, "_actual_allocation", None),
            mock.patch.object(distributed, "_active_deployment", None),
            mock.patch.object(distributed, "_load_diagnostics", None),
            mock.patch.object(distributed, "server_healthy", return_value=True),
        ):
            distributed.load_model(
                "candidate",
                2048,
                rpc_targets=lambda: PC_ENDPOINT,
                refresh_rpc=lambda **_kwargs: [],
                phone_hosts=set(),
                profile={"name": "core", "endpoints": [PC_ENDPOINT]},
                max_retries=0,
                deployment_id="dep-health-1",
            )
            status = distributed.status_dict()
            qualify.assert_not_called()
        self.assertEqual(status["placement_verification"], "health_verified")
        self.assertEqual(status["actual"]["source"], "health_verified")
        self.assertFalse(status["actual"]["layers_observed"])
        self.assertEqual(status["actual"]["devices"][0]["observed_layers"], None)
        self.assertIsNone(status["actual"]["devices"][0]["layers"])
        self.assertFalse(status["placement_evidence"]["verified"]["exact_layer_placement_verified"])
        self.assertIsNone(status["placement_evidence"]["observed"]["devices"][0]["observed_layers"])

    def test_capture_last_known_good_accepts_operational_memory_observed_placement(self):
        actual = _runtime_actual(observed_layers=None)
        loaded = {
            "id": "known-good",
            "path": "known-good.gguf",
            "ctx": 2048,
            "actual_placement": distributed.actual_placement_fingerprint(actual),
        }
        profile = {
            "profile": "core",
            "endpoints": [PC_ENDPOINT],
            "devices": [{"id": "RPC0", "endpoint": PC_ENDPOINT, "device_key": f"{PC_ENDPOINT}|RPC0"}],
        }
        placement = _plan(Path("known-good.gguf"))["placement"]
        with _patches(
            mock.patch.object(distributed, "_proc", FakeProcess(pid=9500)),
            mock.patch.object(distributed, "_ready", True),
            mock.patch.object(distributed, "_loaded", loaded),
            mock.patch.object(distributed, "_launch_membership", profile),
            mock.patch.object(distributed, "_placement", placement),
            mock.patch.object(distributed, "_actual_allocation", actual),
        ):
            snapshot = distributed._capture_last_known_good()
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.model_id, "known-good")


class AutoRestoreTests(unittest.TestCase):
    def setUp(self):
        distributed.reset_deployment_for_tests()
        worker_states.reset_worker_states_for_tests()
        self.addCleanup(distributed.reset_deployment_for_tests)
        self.addCleanup(worker_states.reset_worker_states_for_tests)

    def test_failed_replacement_restores_known_good_without_hiding_original_failure(self):
        candidate_plan = _plan(Path("candidate.gguf"))
        restore_plan = _plan(Path("known-good.gguf"), model_id="known-good", name="known-good")
        snapshot = distributed.LastKnownGoodSnapshot(
            path="known-good.gguf",
            model_id="known-good",
            ctx=2048,
            profile=restore_plan["membership"],
            loaded={
                "id": "known-good",
                "name": "known-good",
                "path": "known-good.gguf",
                "ctx": 2048,
                "schedule_mode": "fastest",
            },
            placement=restore_plan["placement"],
            actual_allocation=_runtime_actual(),
        )
        old_proc = FakeProcess(pid=9600)
        candidate_proc = FakeProcess(pid=9650)
        restore_proc = FakeProcess(pid=9700)

        def resolve(spec):
            if spec == "known-good.gguf" or spec == snapshot.path:
                return Path("known-good.gguf"), {"id": "known-good", "name": "known-good"}
            return Path("candidate.gguf"), {"id": "candidate", "name": "candidate"}

        def prepare(path_arg, *_args, **_kwargs):
            if str(path_arg) == "known-good.gguf":
                return restore_plan
            return candidate_plan

        def fake_start(path_arg, *_args, **_kwargs):
            if str(path_arg) == "known-good.gguf":
                distributed._proc = restore_proc
                distributed._loaded = {
                    "id": "known-good",
                    "name": "known-good",
                    "path": "known-good.gguf",
                    "ctx": 2048,
                }
                distributed._placement = restore_plan["placement"]
                distributed._actual_allocation = None
            else:
                distributed._proc = candidate_proc
                distributed._loaded = {
                    "id": "candidate",
                    "name": "candidate",
                    "path": "candidate.gguf",
                    "ctx": 2048,
                }
                distributed._placement = candidate_plan["placement"]
                distributed._actual_allocation = None
            distributed._ready = False

        def poll_health(_timeout, _cancel=None):
            ready_now = distributed._proc is restore_proc
            if ready_now:
                distributed._ready = True
            return ready_now

        def runtime_alloc(pid, _predicted):
            if pid != restore_proc.pid:
                return None
            return _runtime_actual()

        with _patches(
            mock.patch.object(distributed, "COORDINATOR_STATE_PATH", Path("/nonexistent/state.json")),
            mock.patch.object(distributed, "_capture_last_known_good", return_value=snapshot),
            mock.patch.object(distributed, "resolve_model_path", side_effect=resolve),
            mock.patch.object(distributed, "prepare_launch_plan", side_effect=prepare),
            mock.patch.object(distributed, "_start_server_process", side_effect=fake_start),
            mock.patch.object(distributed, "_poll_health", side_effect=poll_health),
            mock.patch.object(distributed, "refresh_actual_allocation"),
            mock.patch.object(distributed, "runtime_process_allocation", side_effect=runtime_alloc),
            mock.patch.object(distributed, "_persist_coordinator_state"),
            mock.patch.object(distributed, "_record_run", None),
            mock.patch.object(distributed, "_qualify_loaded_workers"),
            mock.patch.object(distributed, "_proc", old_proc),
            mock.patch.object(distributed, "_ready", True),
            mock.patch.object(
                distributed,
                "_loaded",
                {
                    **snapshot.loaded,
                    "deployment_id": "dep-known-good",
                    "actual_placement": distributed.actual_placement_fingerprint(
                        snapshot.actual_allocation
                    ),
                },
            ),
            mock.patch.object(distributed, "_placement", snapshot.placement),
            mock.patch.object(distributed, "_actual_allocation", snapshot.actual_allocation),
            mock.patch.object(distributed, "_launch_membership", snapshot.profile),
            mock.patch.object(distributed, "_log_lines", []),
            mock.patch.object(distributed, "_allocation_lines", []),
            mock.patch.object(distributed, "_log_thread", None),
            mock.patch.object(distributed, "_diag_session", None),
            mock.patch.object(
                distributed,
                "_active_deployment",
                {
                    "deployment_id": "dep-known-good",
                    "model_id": "known-good",
                    "model_path": "known-good.gguf",
                    "pid": old_proc.pid,
                },
            ),
            mock.patch.object(distributed, "_load_diagnostics", None),
            mock.patch.object(distributed, "server_healthy", return_value=True),
        ):
            with self.assertRaises(distributed.LoadRecoveryError) as raised:
                distributed.load_model(
                    "candidate",
                    2048,
                    rpc_targets=lambda: PC_ENDPOINT,
                    refresh_rpc=lambda **_kwargs: [],
                    phone_hosts=set(),
                    profile={"name": "core", "endpoints": [PC_ENDPOINT]},
                    max_retries=0,
                    canary_runner=lambda *_a, **_k: {"ok": True},
                    deployment_id="dep-candidate",
                )
            status = distributed.status_dict()
            diagnostics = distributed.load_diagnostics()
        error = raised.exception
        self.assertIn("did not become ready (exit None)", error.load_error)
        self.assertTrue(error.recovery_result["accepting_requests"])
        self.assertTrue(error.recovery_result["restored"])
        self.assertEqual(error.recovery_result["restored_model"], "known-good")
        self.assertEqual(error.recovery_result["placement_verification"], "runtime_verified")
        self.assertIn("did not become ready (exit None)", error.recovery_result["original_error"])
        self.assertTrue(candidate_proc.terminated)
        self.assertTrue(status["running"])
        self.assertEqual(status["model"], "known-good")
        self.assertEqual(status["deployment_id"], "dep-candidate-restore")
        self.assertEqual(status["placement_evidence"]["deployment_id"], "dep-candidate-restore")
        self.assertTrue(status["placement_evidence"]["verified"]["exact_layer_placement_verified"])
        self.assertEqual(diagnostics["deployment_id"], "dep-candidate")
        self.assertEqual(diagnostics["status"], "failed")
        self.assertEqual(diagnostics["attempts"][0]["reason"], "timeout")
        self.assertTrue(diagnostics["recovery"]["restored"])


class DeploymentHistoryPreservationTests(unittest.TestCase):
    def test_reusing_request_id_preserves_prior_failed_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            history = deployment_history.DeploymentHistory(Path(tmp) / "history.sqlite3")
            history.start("req-shared", model="old")
            history.update(
                "req-shared",
                status="running",
                stage="ALLOCATING_BUFFERS",
                extra={"attempts": [{"attempt": 1, "reason": "timeout"}]},
            )
            history.finish(
                "req-shared",
                "failed",
                error="old failure",
                hint="retry old",
                extra={"exit_code": -15, "exit_reason": "timeout"},
            )
            restarted = history.start("req-shared", model="new")
            self.assertEqual(restarted["status"], "queued")
            self.assertEqual(restarted["model"], "new")
            prior = restarted["extra"]["prior_attempts"]
            self.assertEqual(len(prior), 1)
            self.assertEqual(prior[0]["status"], "failed")
            self.assertEqual(prior[0]["error"], "old failure")
            self.assertEqual(prior[0]["extra"]["exit_code"], -15)
            self.assertEqual(prior[0]["extra"]["attempts"][0]["reason"], "timeout")
            history.finish("req-shared", "failed", error="new failure")
            final = history.get("req-shared")
            self.assertEqual(final["error"], "new failure")
            self.assertEqual(final["extra"]["prior_attempts"][0]["error"], "old failure")


class ServerRuntimeEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.original_history = server.DEPLOYMENT_HISTORY
        self.original_job = dict(server._job)
        self.tempdir = tempfile.TemporaryDirectory()
        server.DEPLOYMENT_HISTORY = deployment_history.DeploymentHistory(
            Path(self.tempdir.name) / "deployments.sqlite3"
        )
        server._job.clear()
        server._job.update(self.original_job)
        self.original_cache = {
            key: server._cache.get(key)
            for key in (
                "state",
                "state_at",
                "state_refresh_error",
                "schedule_model",
                "schedule_mode",
                "schedule_ctx",
                "auto_distribute",
                "schedule_plan",
            )
        }
        self.original_refreshing = server._state_refreshing
        self.original_generation = server._state_refresh_generation
        worker_states.reset_worker_states_for_tests()
        distributed.reset_deployment_for_tests()

    def tearDown(self):
        server.DEPLOYMENT_HISTORY = self.original_history
        server._job.clear()
        server._job.update(self.original_job)
        for key, value in self.original_cache.items():
            server._cache[key] = value
        server._state_refreshing = self.original_refreshing
        server._state_refresh_generation = self.original_generation
        worker_states.reset_worker_states_for_tests()
        distributed.reset_deployment_for_tests()
        self.tempdir.cleanup()

    def test_failed_job_history_includes_attempt_exit_reason_and_code(self):
        diagnostics = {
            "deployment_id": "req-timeout-1",
            "model_id": "fixture",
            "model_path": "fixture.gguf",
            "attempts": [
                {
                    "attempt": 1,
                    "status": "failed",
                    "reason": "timeout",
                    "timed_out": True,
                    "exit_code": -15,
                    "cleanup_reason": "terminated",
                    "error": "llama-server did not become ready (exit None).",
                }
            ],
            "recovery": None,
        }
        server._history_start("req-timeout-1", model="fixture")
        with _patches(
            mock.patch.object(
                server,
                "load_llama_model",
                side_effect=RuntimeError(
                    "llama-server did not become ready (exit None). Timed out waiting for readiness after 600s."
                ),
            ),
            mock.patch.object(server, "last_load_diagnostics", return_value=diagnostics),
            mock.patch.object(server, "_invalidate_state_cache"),
            mock.patch.object(server, "_schedule_post_job_refresh"),
        ):
            server.run_job(
                "llama_load",
                model="fixture",
                ctx=2048,
                request_id="req-timeout-1",
            )
        record = server.DEPLOYMENT_HISTORY.get("req-timeout-1")
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["extra"]["exit_code"], -15)
        self.assertEqual(record["extra"]["exit_reason"], "timeout")
        self.assertEqual(record["extra"]["reason"], "timeout")
        self.assertTrue(record["extra"]["timed_out"])
        self.assertEqual(record["extra"]["attempts"][0]["exit_code"], -15)
        self.assertEqual(record["extra"]["category"], "timeout")
        self.assertEqual(server._job["failure"]["details"]["exit_code"], -15)
        self.assertEqual(server._job["failure"]["details"]["attempts"][0]["reason"], "timeout")

    def test_failed_replacement_history_records_original_failure_and_restoration(self):
        diagnostics = {
            "deployment_id": "req-restore-1",
            "model_id": "candidate",
            "model_path": "candidate.gguf",
            "attempts": [
                {
                    "attempt": 1,
                    "status": "failed",
                    "reason": "timeout",
                    "timed_out": True,
                    "exit_code": -15,
                    "cleanup_reason": "terminated",
                }
            ],
            "recovery": {
                "restored": True,
                "accepting_requests": True,
                "restored_model": "known-good",
                "placement_verification": "runtime_verified",
                "original_error": "llama-server did not become ready (exit None).",
            },
        }
        recovery_result = diagnostics["recovery"]
        server._history_start("req-restore-1", model="candidate")
        with _patches(
            mock.patch.object(
                server,
                "load_llama_model",
                side_effect=distributed.LoadRecoveryError(
                    "llama-server did not become ready (exit None). Timed out waiting for readiness after 600s.",
                    recovery_result,
                ),
            ),
            mock.patch.object(server, "last_load_diagnostics", return_value=diagnostics),
            mock.patch.object(server, "_invalidate_state_cache"),
            mock.patch.object(server, "_schedule_post_job_refresh"),
        ):
            server.run_job(
                "llama_load",
                model="candidate",
                ctx=2048,
                request_id="req-restore-1",
            )
        record = server.DEPLOYMENT_HISTORY.get("req-restore-1")
        self.assertEqual(record["status"], "failed")
        self.assertIn("did not become ready (exit None)", record["error"])
        self.assertIn("restored", record["error"])
        self.assertTrue(record["extra"]["recovery"]["restored"])
        self.assertEqual(record["extra"]["exit_code"], -15)
        self.assertEqual(
            record["extra"]["recovery"]["original_error"],
            "llama-server did not become ready (exit None).",
        )
        self.assertTrue(
            server._job["failure"]["details"]["recovery"]["restored"]
        )

    def test_new_request_via_reused_id_does_not_overwrite_old_failed_record(self):
        server._history_start("req-old", model="old")
        server._history_finish("req-old", "failed", error="old failed")
        new_id = server._request_id_from_body({"request_id": "req-old"})
        self.assertNotEqual(new_id, "req-old")
        self.assertTrue(new_id)
        self.assertEqual(
            server.DEPLOYMENT_HISTORY.get("req-old")["error"], "old failed"
        )

    def test_cached_state_clears_active_placement_when_live_llama_failed(self):
        endpoint = PC_ENDPOINT
        old_observed = "2026-12-19T10:00:00+00:00"
        worker_states.note_individually_verified(endpoint, name="pc")
        worker_states.note_jointly_verified(endpoint, name="pc")
        worker_states.mark_inference_qualified(endpoint, name="pc")
        worker_states.mark_active_worker(endpoint, name="pc", detail="serving")
        cached_state = {
            "llama": {
                "running": True,
                "ready": True,
                "healthy": True,
                "model": "old-model",
                "placement_verification": "runtime_verified",
            },
            "device_state": {
                "placement": {
                    "active": True,
                    "verification": "runtime_verified",
                    "source": "runtime_log",
                    "observed_at": old_observed,
                    "active_endpoints": [endpoint],
                },
                "active_members": [endpoint],
                "placement_observed_at": old_observed,
                "freshness": {"placement_observed_at": old_observed},
                "machines": [],
            },
            "machines": [
                {
                    "name": "pc",
                    "ip": "192.168.250.3",
                    "online": True,
                    "worker": "up",
                    "active_member": True,
                    "inference_member": True,
                    "serving": True,
                    "layer_actual": 0.5,
                    "layer_actual_parts": [{"share": 0.5}],
                    "device_state": {
                        "state": "serving",
                        "online": True,
                        "worker": "up",
                        "active_member": True,
                        "inference_member": True,
                        "serving": True,
                        "placement_observed_at": old_observed,
                        "freshness": {
                            "active_member": True,
                            "inference_member": True,
                            "serving": True,
                            "placement_observed_at": old_observed,
                        },
                    },
                }
            ],
            "workers_status": [
                {
                    "name": "pc",
                    "endpoint": endpoint,
                    "state": "READY",
                    "active_member": True,
                    "active_placement": True,
                    "inference_member": True,
                    "serving": True,
                }
            ],
            "worker_ladder": list(worker_states.snapshot()),
            "inference_members": [endpoint],
        }
        server._cache["state"] = cached_state
        server._cache["state_at"] = 0.0
        server._cache["state_refresh_error"] = None
        server._state_refreshing = False
        failed_llama = {
            "running": False,
            "ready": False,
            "healthy": False,
            "orphan": False,
            "placement": None,
            "actual": None,
            "membership": None,
            "placement_verification": "unavailable",
            "placement_match": None,
            "model": None,
            "deployment": {"state": "FAILED"},
        }
        schedule = mock.Mock()
        with _patches(
            mock.patch.object(server, "llama_status", return_value=failed_llama),
            mock.patch.object(server, "_schedule_state_refresh", new=schedule),
        ):
            snapshot = server.current_state()
        schedule.assert_called_once_with()
        self.assertFalse(snapshot["llama"]["running"])
        placement = snapshot["device_state"]["placement"]
        self.assertFalse(placement["active"])
        self.assertEqual(placement["active_endpoints"], [])
        self.assertIsNone(placement["observed_at"])
        self.assertEqual(placement["verification"], "unavailable")
        self.assertEqual(snapshot["device_state"]["active_members"], [])
        self.assertIsNone(snapshot["device_state"]["placement_observed_at"])
        machine = snapshot["machines"][0]
        self.assertFalse(machine["serving"])
        self.assertFalse(machine["inference_member"])
        self.assertFalse(machine["active_member"])
        self.assertIsNone(machine["layer_actual"])
        self.assertEqual(machine["layer_actual_parts"], [])
        self.assertNotEqual(machine["device_state"]["state"], "serving")
        self.assertFalse(machine["device_state"]["serving"])
        self.assertFalse(machine["device_state"]["active_member"])
        self.assertIsNone(machine["device_state"]["placement_observed_at"])
        worker = snapshot["workers_status"][0]
        self.assertFalse(worker["serving"])
        self.assertFalse(worker["inference_member"])
        self.assertFalse(worker["active_member"])
        self.assertNotIn(endpoint, snapshot["inference_members"])
        # The cached original object was not mutated in place.
        self.assertTrue(cached_state["device_state"]["placement"]["active"])


if __name__ == "__main__":
    unittest.main()
