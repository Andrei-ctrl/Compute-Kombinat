#!/usr/bin/env python3
"""Focused recovery/replan/server-state tests for stalled model loads."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import deployment_history
import distributed
import load_progress as lp
import load_stall as ls
import mobile_runtime
import server
import worker_states


HEALTHY = "127.0.0.1:50052"
FAILED = "127.0.0.1:50053"


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class FakeProcess:
    def __init__(self, pid: int = 1000) -> None:
        self.pid = int(pid)
        self.code: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.code

    def terminate(self) -> None:
        self.terminated = True
        if self.code is None:
            self.code = -15

    def kill(self) -> None:
        self.killed = True
        self.code = -9

    def wait(self, timeout=None):
        if self.code is None:
            self.code = -15
        return self.code


class HealthyResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def make_plan(rows, endpoints):
    endpoints = list(endpoints)
    split = ",".join(["1"] * max(1, len(rows)))
    return {
        "candidate": {
            "id": "fake",
            "name": "fake",
            "path": "fake.gguf",
            "ctx": 2048,
            "schedule_mode": "fastest",
            "endpoints": endpoints,
            "rpc": ",".join(endpoints),
            "tensor_split": "1",
            "runtime_flags": {},
        },
        "membership": {
            "profile": "core",
            "endpoints": endpoints,
            "devices": [dict(row) for row in rows],
            "device_ids": [row["id"] for row in rows],
            "rpc": ",".join(endpoints),
        },
        "placement": {
            "ok": True,
            "mode": "fastest",
            "tensor_split": split,
            "predicted_devices": [dict(row) for row in rows],
            "devices": [dict(row) for row in rows],
            "rpc_endpoints": endpoints,
        },
        "tensor_split": split,
        "rpc": ",".join(endpoints),
        "devices": [dict(row) for row in rows],
        "meta": {"id": "fake", "name": "fake"},
        "path": Path("fake.gguf"),
        "mode": "fastest",
        "ctx": 2048,
    }


def rows_for(endpoints):
    return [
        {
            "id": f"RPC{index}",
            "endpoint": endpoint,
            "kind": "server-cpu",
            "layers": 8,
        }
        for index, endpoint in enumerate(endpoints)
    ]


class LoadScenario:
    """Deterministic load_model harness with fake clock, process and sockets."""

    def __init__(
        self,
        *,
        plans=None,
        prepare_side_effect=None,
        socket_sampler=None,
        failed_endpoints=None,
        health_ready=None,
        inactivity_timeout_s: float = 3.0,
        stall_replan_retries: int = 1,
        stall_recovery_enabled: bool = True,
        wait_timeout: float = 10.0,
        max_retries: int = 0,
        profile=None,
        endpoints=None,
        phone_hosts=None,
        cancel_check=None,
        stage_observer=None,
        progress_sleep_hook=None,
        extra_kwargs=None,
        mobile_preflight_result=None,
    ) -> None:
        self.clock = FakeClock(1000.0)
        self.starts: list[FakeProcess] = []
        self.prep_calls: list[list[str] | None] = []
        self.plans = list(plans or [])
        self.prepare_side_effect = prepare_side_effect
        self.socket_sampler = socket_sampler
        normalized_failed = {
            ls.normalize_endpoint(ep) for ep in (failed_endpoints or [])
        }
        self.failed_endpoints = normalized_failed
        self.health_ready = health_ready or (lambda scenario: False)
        self.inactivity_timeout_s = inactivity_timeout_s
        self.stall_replan_retries = stall_replan_retries
        self.stall_recovery_enabled = stall_recovery_enabled
        self.wait_timeout = wait_timeout
        self.max_retries = max_retries
        self.endpoints = list(endpoints or [HEALTHY, FAILED])
        self.profile = profile or {
            "name": "core",
            "endpoints": list(self.endpoints),
        }
        self.phone_hosts = set(phone_hosts or set())
        self.cancel_check = cancel_check
        self.stage_observer = stage_observer
        self.progress_sleep_hook = progress_sleep_hook
        self.extra_kwargs = dict(extra_kwargs or {})
        self.mobile_preflight_result = mobile_preflight_result
        self.exception: Exception | None = None
        self.result: str | None = None

    def _prep(self, *args, **kwargs):
        excluded = kwargs.get("excluded_endpoints")
        self.prep_calls.append(list(excluded) if excluded is not None else None)
        if self.prepare_side_effect is not None:
            return self.prepare_side_effect(self, *args, **kwargs)
        if not self.plans:
            raise AssertionError("unexpected prepare_launch_plan call with no plan")
        return self.plans.pop(0)

    def _start(self, *args, **kwargs):
        proc = FakeProcess(pid=1000 + len(self.starts))
        distributed._proc = proc
        distributed._loaded = {
            "id": "fake",
            "name": "fake",
            "path": "fake.gguf",
            "ctx": 2048,
            "endpoints": [],
        }
        distributed._ready = False
        self.starts.append(proc)

    def _default_sampler(self, endpoints):
        sockets = []
        for index, endpoint in enumerate(endpoints):
            parsed = ls.split_endpoint(endpoint)
            if parsed is None:
                continue
            host, port = parsed
            tx = 5000 if ls.normalize_endpoint(endpoint) in self.failed_endpoints else 0
            sockets.append(
                {
                    "local_address": "127.0.0.1",
                    "local_port": 40000 + index,
                    "remote_address": host,
                    "remote_port": port,
                    "state": "ESTABLISHED",
                    "state_code": "01",
                    "send_queue_bytes": tx,
                    "recv_queue_bytes": 0,
                    "inode": index + 1,
                }
            )
        return {"available": True, "sockets": sockets}

    def _sampler(self, endpoints=None):
        endpoints = list(endpoints or [])
        if self.socket_sampler is not None:
            return self.socket_sampler(endpoints, self)
        return self._default_sampler(endpoints)

    def _sleep(self, seconds):
        if self.progress_sleep_hook is not None:
            self.progress_sleep_hook(self)
        self.clock.advance(1.0)

    def _urlopen(self, *args, **kwargs):
        if self.health_ready(self):
            return HealthyResponse()
        raise urllib.error.URLError("refused")

    def run(self, *, deployment_id: str = "dep-stall"):
        options = {
            "rpc_targets": lambda: ",".join(self.endpoints),
            "refresh_rpc": lambda **kwargs: [],
            "phone_hosts": set(self.phone_hosts),
            "profile": self.profile,
            "max_retries": self.max_retries,
            "joint_list_devices": lambda rpc: rows_for(self.endpoints),
            "progress_clock": self.clock,
            "progress_sleep": self._sleep,
            "progress_socket_sampler": self._sampler,
            "progress_sample_interval_s": 0.0,
            "progress_poll_interval_s": 0.4,
            "inactivity_timeout_s": self.inactivity_timeout_s,
            "stall_replan_retries": self.stall_replan_retries,
            "stall_recovery_enabled": self.stall_recovery_enabled,
            "wait_timeout": self.wait_timeout,
            "deployment_id": deployment_id,
            "cancel_check": self.cancel_check,
            "stage_observer": self.stage_observer,
        }
        options.update(self.extra_kwargs)
        preflight = self.mobile_preflight_result or {
            "ok": True,
            "required": False,
            "mode": "none",
            "endpoints": [],
            "failed_endpoints": [],
            "failure_code": "",
            "failure_reason": "",
            "results": [],
            "failures": [],
        }
        with ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(
                    distributed, "_capture_last_known_good", return_value=None
                )
            )
            stack.enter_context(
                mock.patch.object(
                    distributed,
                    "resolve_model_path",
                    return_value=(Path("fake.gguf"), {"id": "fake", "name": "fake"}),
                )
            )
            stack.enter_context(
                mock.patch.object(
                    distributed, "prepare_launch_plan", side_effect=self._prep
                )
            )
            stack.enter_context(
                mock.patch.object(
                    distributed, "_start_server_process", side_effect=self._start
                )
            )
            stack.enter_context(
                mock.patch.object(
                    distributed,
                    "_admit_mobile_preflight",
                    return_value=dict(preflight),
                )
            )
            stack.enter_context(
                mock.patch.object(distributed, "refresh_actual_allocation")
            )
            stack.enter_context(
                mock.patch.object(distributed, "_qualify_loaded_workers")
            )
            stack.enter_context(
                mock.patch.object(distributed, "runtime_process_allocation", return_value=None)
            )
            stack.enter_context(
                mock.patch.object(distributed, "_persist_coordinator_state")
            )
            stack.enter_context(mock.patch.object(distributed, "_record_run", None))
            stack.enter_context(
                mock.patch.object(distributed, "server_healthy", return_value=False)
            )
            stack.enter_context(
                mock.patch.object(
                    distributed.urllib.request, "urlopen", side_effect=self._urlopen
                )
            )
            stack.enter_context(
                mock.patch.object(
                    distributed,
                    "COORDINATOR_STATE_PATH",
                    Path("/nonexistent/compute-kombinat-stall-state.json"),
                )
            )
            for name, value in (
                ("_proc", None),
                ("_ready", False),
                ("_loaded", None),
                ("_placement", None),
                ("_actual_allocation", None),
                ("_launch_membership", None),
                ("_active_deployment", None),
                ("_diag_session", None),
                ("_log_thread", None),
                ("_log_lines", []),
                ("_allocation_lines", []),
            ):
                stack.enter_context(mock.patch.object(distributed, name, value))
            try:
                self.result = distributed.load_model("fake", 2048, **options)
            except Exception as exc:  # noqa: BLE001 - tests inspect the exception
                self.exception = exc
                raise
            return self.result

    @property
    def diagnostics(self):
        return distributed.load_diagnostics()

    @property
    def progress(self):
        return distributed.load_progress_snapshot()


class StallRecoveryTests(unittest.TestCase):
    def setUp(self):
        worker_states.reset_worker_states_for_tests()
        mobile_runtime.reset_runtime_monitor_for_tests()
        distributed.reset_deployment_for_tests()
        self.addCleanup(worker_states.reset_worker_states_for_tests)
        self.addCleanup(mobile_runtime.reset_runtime_monitor_for_tests)
        self.addCleanup(distributed.reset_deployment_for_tests)

    def _two_endpoint_plans(self):
        rows = rows_for([HEALTHY, FAILED])
        retry_rows = rows_for([HEALTHY])
        return [
            make_plan(rows, [HEALTHY, FAILED]),
            make_plan(retry_rows, [HEALTHY]),
        ]

    def test_stalled_rpc_endpoint_replans_excludes_endpoint_and_persists_fields(self):
        scenario = LoadScenario(
            plans=self._two_endpoint_plans(),
            failed_endpoints=[FAILED],
            health_ready=lambda s: len(s.starts) >= 2,
        )
        message = scenario.run()
        self.assertIn("is served", message)
        self.assertEqual(
            scenario.prep_calls,
            [None, ["127.0.0.1:50053"]],
        )
        self.assertTrue(worker_states.is_quarantined(FAILED))
        self.assertFalse(worker_states.is_quarantined(HEALTHY))

        diag = scenario.diagnostics
        self.assertEqual(diag["status"], "succeeded")
        self.assertEqual(diag["failed_endpoint"], FAILED)
        self.assertEqual(diag["failure_category"], "stalled_rpc_endpoint")
        self.assertEqual(diag["failed_phase"], "ALLOCATING_BUFFERS")
        self.assertEqual(diag["stall_diagnostics"]["classification"]["category"], "stalled_rpc_endpoint")
        self.assertEqual(
            diag["stall_diagnostics"]["classification"]["stalled_endpoint"], FAILED
        )
        self.assertIsNotNone(diag["last_progress"])
        self.assertTrue(diag["retry_result"]["attempted"])
        self.assertTrue(diag["retry_result"]["succeeded"])
        self.assertEqual(diag["retry_result"]["count"], 1)
        self.assertEqual(diag["retry_result"]["excluded_endpoint"], FAILED)
        self.assertEqual(diag["final_placement"]["endpoints"], [HEALTHY])
        self.assertEqual(diag["excluded_endpoints"], [FAILED]);

        attempts = diag["attempts"]
        self.assertEqual(len(attempts), 2)
        failed_attempt, succeeded_attempt = attempts
        self.assertEqual(failed_attempt["status"], "failed")
        self.assertFalse(failed_attempt["cancelled"])
        self.assertEqual(failed_attempt["reason"], "stalled_load")
        self.assertEqual(failed_attempt["failure_category"], "stalled_rpc_endpoint")
        self.assertEqual(failed_attempt["excluded_endpoint"], FAILED)
        self.assertEqual(
            failed_attempt["stall_diagnostics"]["classification"]["stalled_endpoint"],
            FAILED,
        )
        self.assertEqual(failed_attempt["stall_diagnostics"]["stage"], "ALLOCATING_BUFFERS")
        self.assertEqual(failed_attempt["cleanup"]["reason"], "terminated")
        self.assertEqual(failed_attempt["cleanup"]["exit_code"], -15)
        self.assertTrue(failed_attempt["cleanup"]["process_gone"])
        self.assertTrue(failed_attempt["retry"]["planned"])
        self.assertEqual(failed_attempt["retry"]["outcome"], "succeeded")
        self.assertEqual(failed_attempt["final_placement"]["endpoints"], [HEALTHY])

        self.assertEqual(succeeded_attempt["status"], "succeeded")
        self.assertEqual(succeeded_attempt["excluded_endpoint"], FAILED)
        self.assertEqual(succeeded_attempt["retry"]["outcome"], "succeeded")
        self.assertEqual(succeeded_attempt["final_placement"]["endpoints"], [HEALTHY])

        snapshot = scenario.progress
        self.assertFalse(snapshot["active"])
        self.assertEqual(snapshot["status"], "succeeded")
        self.assertEqual(snapshot["failure_category"], "stalled_rpc_endpoint")
        self.assertEqual(snapshot["failed_endpoint"], FAILED)
        self.assertEqual(snapshot["retry_result"]["succeeded"], True)
        self.assertEqual(snapshot["final_placement"]["endpoints"], [HEALTHY])
        self.assertIsNotNone(snapshot["stall_diagnostics"])
        self.assertIsNotNone(snapshot["classification"])
        json.dumps(snapshot)
        # Only the remaining endpoint is tracked after the fresh retry plan.
        self.assertEqual([row["endpoint"] for row in snapshot["endpoints"]], [HEALTHY])

    def test_retry_failure_is_bounded_and_preserves_cleanup_and_final_reason(self):
        scenario = LoadScenario(
            plans=self._two_endpoint_plans(),
            failed_endpoints=[FAILED],
            health_ready=lambda s: False,
            stall_replan_retries=1,
        )
        with self.assertRaises(RuntimeError) as raised:
            scenario.run()
        self.assertEqual(len(scenario.prep_calls), 2)
        self.assertEqual(scenario.prep_calls[1], [FAILED])
        message = str(raised.exception)
        self.assertIn("stalled", message.lower())
        self.assertIn("Cleanup terminated", message)
        self.assertTrue(worker_states.is_quarantined(FAILED))

        diag = scenario.diagnostics
        self.assertEqual(diag["status"], "failed")
        self.assertEqual(len(diag["attempts"]), 2)
        self.assertEqual(diag["attempts"][0]["status"], "failed")
        self.assertEqual(diag["attempts"][0]["cleanup"]["reason"], "terminated")
        self.assertEqual(diag["attempts"][1]["status"], "failed")
        self.assertTrue(diag["attempts"][1]["cleanup"]["process_gone"])
        self.assertTrue(diag["retry_result"]["attempted"])
        self.assertFalse(diag["retry_result"]["succeeded"])
        self.assertEqual(diag["retry_result"]["count"], 1)
        self.assertEqual(diag["excluded_endpoints"], [FAILED])
        self.assertEqual(diag["failed_phase"], "ALLOCATING_BUFFERS")
        self.assertIsNotNone(diag["stall_diagnostics"])
        snapshot = scenario.progress
        self.assertFalse(snapshot["active"])
        self.assertEqual(snapshot["status"], "failed")
        self.assertIsNotNone(snapshot["final_failure_category"])
        json.dumps(snapshot)

    def test_stall_replan_retries_zero_does_not_replan(self):
        scenario = LoadScenario(
            plans=[make_plan(rows_for([HEALTHY, FAILED]), [HEALTHY, FAILED])],
            failed_endpoints=[FAILED],
            stall_replan_retries=0,
        )
        with self.assertRaises(RuntimeError) as raised:
            scenario.run()
        self.assertIn("Automatic stall replan not attempted", str(raised.exception))
        self.assertEqual(scenario.prep_calls, [None])
        diag = scenario.diagnostics
        self.assertEqual(len(diag["attempts"]), 1)
        self.assertFalse(diag["retry_result"]["attempted"])
        self.assertEqual(diag["retry_result"]["count"], 0)
        self.assertEqual(diag["retry_result"]["reason"], "stall_replan_limit_reached")
        self.assertTrue(worker_states.is_quarantined(FAILED))
        self.assertEqual(diag["attempts"][0]["cleanup"]["reason"], "terminated")

    def test_insufficient_capacity_without_failed_endpoint_fails_precisely(self):
        def prepare(scenario, *args, **kwargs):
            if kwargs.get("excluded_endpoints"):
                raise RuntimeError(
                    "Model does not fit the cluster: remaining workers cannot fit 20000 MiB"
                )
            return make_plan(rows_for([HEALTHY, FAILED]), [HEALTHY, FAILED])

        scenario = LoadScenario(
            prepare_side_effect=prepare,
            failed_endpoints=[FAILED],
            stall_replan_retries=1,
        )
        with self.assertRaises(RuntimeError) as raised:
            scenario.run()
        message = str(raised.exception)
        self.assertIn("Insufficient capacity", message)
        self.assertIn(FAILED, message)
        self.assertIn("does not fit", message)
        # No third/same-placement retry after deterministic capacity failure.
        self.assertEqual(scenario.prep_calls, [None, [FAILED]])
        self.assertTrue(worker_states.is_quarantined(FAILED))

        diag = scenario.diagnostics
        self.assertEqual(diag["status"], "failed")
        self.assertEqual(diag["failure_category"], "stalled_rpc_endpoint")
        self.assertEqual(diag["final_failure_category"], "resources")
        self.assertEqual(diag["retry_result"]["succeeded"], False)
        self.assertEqual(
            diag["retry_result"]["reason"], "stall_replan_capacity_insufficient"
        )
        self.assertEqual(diag["excluded_endpoints"], [FAILED])
        self.assertEqual(len(diag["attempts"]), 2)
        self.assertEqual(
            diag["attempts"][1]["reason"], "stall_replan_capacity_insufficient"
        )
        self.assertEqual(diag["attempts"][1]["failure_category"], "resources")
        self.assertEqual(diag["attempts"][1]["excluded_endpoint"], FAILED)
        self.assertEqual(diag["attempts"][1]["cleanup"]["process_gone"], True)
        self.assertEqual(
            diag["attempts"][0]["retry"]["outcome"], "failed"
        )
        snapshot = scenario.progress
        self.assertEqual(snapshot["classification"]["category"], "resources")
        self.assertEqual(snapshot["failure_category"], "stalled_rpc_endpoint")
        self.assertEqual(snapshot["final_failure_category"], "resources")

    def test_fresh_plan_still_containing_failed_endpoint_is_rejected(self):
        same_plan = make_plan(rows_for([HEALTHY, FAILED]), [HEALTHY, FAILED])

        def prepare(scenario, *args, **kwargs):
            return same_plan

        scenario = LoadScenario(
            prepare_side_effect=prepare,
            failed_endpoints=[FAILED],
            stall_replan_retries=1,
        )
        with self.assertRaises(RuntimeError) as raised:
            scenario.run()
        self.assertIn("refusing same-placement retry", str(raised.exception))
        self.assertIn(FAILED, str(raised.exception))
        self.assertEqual(scenario.prep_calls, [None, [FAILED]])
        diag = scenario.diagnostics
        self.assertEqual(len(diag["attempts"]), 2)
        self.assertEqual(
            diag["attempts"][1]["reason"],
            "stall_replan_includes_excluded_endpoint",
        )
        self.assertEqual(
            diag["retry_result"]["reason"],
            "stall_replan_includes_excluded_endpoint",
        )
        self.assertTrue(worker_states.is_quarantined(FAILED))

    def test_real_prepare_plan_excludes_quarantined_and_explicit_endpoints(self):
        devices = [
            {
                "id": "RPC0",
                "endpoint": HEALTHY,
                "total_mib": 16000,
                "free_mib": 8000,
            },
            {
                "id": "RPC1",
                "endpoint": FAILED,
                "total_mib": 16000,
                "free_mib": 8000,
            },
        ]
        worker_states.quarantine(FAILED, reason="stalled_rpc_endpoint")
        joint = mock.Mock(return_value=devices)
        estimate = mock.Mock(
            return_value={
                "ok": True,
                "mode": "fastest",
                "tensor_split": "1",
                "n_layers": 10,
                "predicted_devices": [dict(devices[0], layers=10, split=1)],
                "devices": [dict(devices[0], layers=10, split=1)],
            }
        )
        with (
            mock.patch.object(distributed, "model_file_mib", return_value=100.0),
            mock.patch.object(distributed, "estimate_placement", estimate),
            mock.patch.object(
                distributed, "_validate_plan_admission", return_value={"ok": True}
            ),
            mock.patch.object(distributed, "_record_admission_evidence"),
            mock.patch.object(distributed, "safe_tensor_split_override", return_value=None),
        ):
            plan = distributed.prepare_launch_plan(
                Path("model.gguf"),
                {"approx_params": 1_000_000},
                2048,
                "fastest",
                rpc_targets=lambda: f"{HEALTHY},{FAILED}",
                refresh_rpc=lambda **kwargs: devices,
                phone_hosts=set(),
                joint_list_devices=joint,
                profile={"name": "core", "endpoints": [HEALTHY, FAILED]},
            )
            self.assertEqual(joint.call_args.args[0], HEALTHY)
            self.assertEqual(plan["membership"]["endpoints"], [HEALTHY])
            self.assertEqual(
                [row["endpoint"] for row in plan["placement"]["predicted_devices"]],
                [HEALTHY],
            )

            # Explicit exclusion works even when worker_states is clean.
            worker_states.reset_worker_states_for_tests()
            explicit_plan = distributed.prepare_launch_plan(
                Path("model.gguf"),
                {"approx_params": 1_000_000},
                2048,
                "fastest",
                rpc_targets=lambda: f"{HEALTHY},{FAILED}",
                refresh_rpc=lambda **kwargs: devices,
                phone_hosts=set(),
                joint_list_devices=joint,
                profile={"name": "core", "endpoints": [HEALTHY, FAILED]},
                excluded_endpoints=[FAILED],
            )
            self.assertEqual(explicit_plan["membership"]["endpoints"], [HEALTHY])

            worker_states.reset_worker_states_for_tests()
            with self.assertRaises(RuntimeError) as raised:
                distributed.prepare_launch_plan(
                    Path("model.gguf"),
                    {"approx_params": 1_000_000},
                    2048,
                    "fastest",
                    rpc_targets=lambda: f"{HEALTHY},{FAILED}",
                    refresh_rpc=lambda **kwargs: devices,
                    phone_hosts=set(),
                    joint_list_devices=joint,
                    profile={"name": "core", "endpoints": [HEALTHY, FAILED]},
                    excluded_endpoints=[HEALTHY, FAILED],
                )
            self.assertIn("Insufficient capacity", str(raised.exception))

    def test_operator_cancel_remains_clean_manual_cancellation(self):
        cancel_state = {"cancelled": False}

        def observe(stage, _message=None):
            if stage == "ALLOCATING_BUFFERS":
                cancel_state["cancelled"] = True

        scenario = LoadScenario(
            plans=[make_plan(rows_for([HEALTHY, FAILED]), [HEALTHY, FAILED])],
            failed_endpoints=[FAILED],
            cancel_check=lambda: cancel_state["cancelled"],
            stage_observer=observe,
        )
        with self.assertRaises(distributed.LoadCancelled):
            scenario.run()
        self.assertEqual(scenario.prep_calls, [None])
        self.assertFalse(worker_states.is_quarantined(FAILED))
        diag = scenario.diagnostics
        self.assertEqual(len(diag["attempts"]), 1)
        attempt = diag["attempts"][0]
        self.assertEqual(attempt["status"], "cancelled")
        self.assertTrue(attempt["cancelled"])
        self.assertEqual(attempt["reason"], "cancelled")
        self.assertEqual(attempt["cleanup"]["reason"], "terminated")
        self.assertIsNone(diag["retry_result"])
        self.assertEqual(diag["final_failure_category"], "cancelled")
        snapshot = scenario.progress
        self.assertFalse(snapshot["active"])
        self.assertEqual(snapshot["status"], "cancelled")
        self.assertEqual(snapshot["classification"]["category"], "cancelled")
        self.assertEqual(snapshot["failure_category"], "cancelled")
        self.assertEqual(snapshot["final_failure_category"], "cancelled")

    def test_stall_recovery_disabled_does_not_auto_replan_or_quarantine(self):
        scenario = LoadScenario(
            plans=[make_plan(rows_for([HEALTHY, FAILED]), [HEALTHY, FAILED])],
            failed_endpoints=[FAILED],
            inactivity_timeout_s=2.0,
            stall_recovery_enabled=False,
            wait_timeout=5.0,
            max_retries=0,
        )
        with self.assertRaises(RuntimeError) as raised:
            scenario.run()
        self.assertIn("Timed out waiting for readiness", str(raised.exception))
        self.assertEqual(scenario.prep_calls, [None])
        self.assertFalse(worker_states.is_quarantined(FAILED))
        diag = scenario.diagnostics
        self.assertEqual(len(diag["attempts"]), 1)
        self.assertEqual(diag["attempts"][0]["reason"], "timeout")
        self.assertIsNone(diag["retry_result"])
        self.assertEqual(diag["failure_category"], "timeout")
        self.assertEqual(diag["attempts"][0]["cleanup"]["reason"], "terminated")

    def test_active_slow_transfer_never_triggers_recovery_or_quarantine(self):
        calls = {"count": 0}

        def draining_sampler(endpoints, scenario):
            calls["count"] += 1
            sockets = []
            for index, endpoint in enumerate(endpoints):
                parsed = ls.split_endpoint(endpoint)
                if parsed is None:
                    continue
                host, port = parsed
                tx = max(1, 50000 - calls["count"] * 500)
                sockets.append(
                    {
                        "local_address": "127.0.0.1",
                        "local_port": 40000 + index,
                        "remote_address": host,
                        "remote_port": port,
                        "state": "ESTABLISHED",
                        "state_code": "01",
                        "send_queue_bytes": tx,
                        "recv_queue_bytes": 0,
                        "inode": index + 1,
                    }
                )
            return {"available": True, "sockets": sockets}

        seen_categories = []
        scenario = LoadScenario(
            plans=[make_plan(rows_for([HEALTHY, FAILED]), [HEALTHY, FAILED])],
            socket_sampler=draining_sampler,
            inactivity_timeout_s=2.0,
            stall_replan_retries=1,
            wait_timeout=30.0,
        )
        scenario.cancel_check = lambda: scenario.clock.now >= 1006

        def hook(sc):
            seen_categories.append(
                sc.progress["classification"]["category"]
            )

        scenario.progress_sleep_hook = hook
        with self.assertRaises(distributed.LoadCancelled):
            scenario.run()
        self.assertEqual(scenario.prep_calls, [None])
        self.assertFalse(worker_states.is_quarantined(FAILED))
        self.assertIn("active_slow_transfer", seen_categories)
        self.assertNotIn("stalled_rpc_endpoint", seen_categories)
        diag = scenario.diagnostics
        self.assertEqual(len(diag["attempts"]), 1)
        self.assertTrue(diag["attempts"][0]["cancelled"])
        self.assertIsNone(diag["stall_diagnostics"])
        self.assertIsNone(diag["retry_result"])
        snapshot = scenario.progress
        self.assertEqual(snapshot["classification"]["category"], "cancelled")
        self.assertEqual(snapshot["status"], "cancelled")

    def test_mobile_endpoint_stall_is_quarantined_once_and_replanned(self):
        phone = "10.0.1.1:50052"
        phone_row = {
            "id": "RPC1",
            "endpoint": phone,
            "kind": "phone",
            "mobile": True,
            "phone": True,
            "device_key": f"phone|{phone}",
            "layers": 2,
        }
        plan1 = make_plan([rows_for([HEALTHY])[0], phone_row], [HEALTHY, phone])
        plan2 = make_plan(rows_for([HEALTHY]), [HEALTHY])
        scenario = LoadScenario(
            endpoints=[HEALTHY, phone],
            profile={"name": "core", "endpoints": [HEALTHY, phone]},
            plans=[plan1, plan2],
            failed_endpoints=[phone],
            phone_hosts={"10.0.1.1"},
            health_ready=lambda s: len(s.starts) >= 2,
        )
        message = scenario.run()
        self.assertIn("is served", message)
        self.assertEqual(scenario.prep_calls, [None, [phone]])
        self.assertTrue(worker_states.is_quarantined(phone))
        monitor = mobile_runtime.runtime_snapshot()
        self.assertIn(phone, monitor["endpoints"])
        entry = monitor["endpoints"][phone]
        self.assertEqual(entry["failure_count"], 1)
        self.assertTrue(entry["quarantined"])
        self.assertTrue(entry["unavailable"])
        diag = scenario.diagnostics
        self.assertEqual(diag["failed_endpoint"], phone)
        self.assertEqual(diag["failure_category"], "stalled_rpc_endpoint")
        self.assertTrue(diag["retry_result"]["succeeded"])
        self.assertEqual(diag["final_placement"]["endpoints"], [HEALTHY])
        # Exactly one quarantine event for the failed phone.
        failed_events = [
            event
            for event in monitor["events"]
            if event.get("type") == "failed" and event.get("endpoint") == phone
        ]
        self.assertEqual(len(failed_events), 1)


class FakeHandler:
    def __init__(self, path, body=b"{}", client_ip="127.0.0.1", headers=None):
        self.path = path
        self.headers = {
            "Content-Length": str(len(body)),
            "Host": "127.0.0.1:8787",
            "Origin": "http://127.0.0.1:8787",
        }
        if headers:
            self.headers.update(headers)
        self.client_address = (client_ip, 1234)
        self.rfile = io.BytesIO(body)
        self.responses = []
        self._send = lambda code, payload, content_type, extra_headers=None: self.responses.append(
            (code, payload, content_type, extra_headers)
        )
        self.send_response = mock.Mock()
        self.send_header = mock.Mock()
        self.end_headers = mock.Mock()
        self.wfile = io.BytesIO()


class ServerStateAndHistoryStallTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.original_history = server.DEPLOYMENT_HISTORY
        self.original_job = dict(server._job)
        self.original_cache = {
            key: server._cache.get(key)
            for key in (
                "state",
                "state_at",
                "schedule_model",
                "schedule_mode",
                "schedule_ctx",
                "auto_distribute",
                "schedule_plan",
            )
        }
        server.DEPLOYMENT_HISTORY = deployment_history.DeploymentHistory(
            Path(self.tempdir.name) / "deployments.sqlite3"
        )
        server._job.clear()
        server._job.update(self.original_job)
        server.CANCEL_LOAD.clear()
        worker_states.reset_worker_states_for_tests()
        mobile_runtime.reset_runtime_monitor_for_tests()
        distributed.reset_deployment_for_tests()

    def tearDown(self):
        server.DEPLOYMENT_HISTORY = self.original_history
        server._job.clear()
        server._job.update(self.original_job)
        for key, value in self.original_cache.items():
            server._cache[key] = value
        server.CANCEL_LOAD.clear()
        worker_states.reset_worker_states_for_tests()
        mobile_runtime.reset_runtime_monitor_for_tests()
        distributed.reset_deployment_for_tests()
        self.tempdir.cleanup()

    def _two_endpoint_plans(self):
        return [
            make_plan(rows_for([HEALTHY, FAILED]), [HEALTHY, FAILED]),
            make_plan(rows_for([HEALTHY]), [HEALTHY]),
        ]

    def test_api_state_load_progress_during_after_load_and_history_extra(self):
        server._history_start("req-stall-ok", model="fixture")
        live_snapshots = []
        scenario = None

        def hook(sc):
            if len(live_snapshots) < 1:
                snapshot = server._state_snapshot(
                    {"job": dict(server._job), "llama": {}}, captured_at=sc.clock.now
                )
                live_snapshots.append(snapshot)

        scenario = LoadScenario(
            plans=self._two_endpoint_plans(),
            failed_endpoints=[FAILED],
            health_ready=lambda s: len(s.starts) >= 2,
            progress_sleep_hook=hook,
        )

        def fake_load(model, ctx, **kwargs):
            scenario.endpoints = [HEALTHY, FAILED]
            scenario.profile = {
                "name": "core",
                "endpoints": [HEALTHY, FAILED],
            }
            return scenario.run(deployment_id=kwargs.get("deployment_id"))

        with (
            mock.patch.object(server, "load_llama_model", side_effect=fake_load),
            mock.patch.object(server, "_invalidate_state_cache"),
            mock.patch.object(server, "_schedule_post_job_refresh"),
            mock.patch.object(server, "configured_launch_profile", return_value={"name": "core", "endpoints": [HEALTHY, FAILED]}),
            mock.patch.object(server, "profile_refresh_scope", return_value="core"),
            mock.patch.object(server, "_current_coordinator_memory", return_value=None),
        ):
            server.run_job(
                "llama_load",
                model="fixture",
                ctx=2048,
                request_id="req-stall-ok",
            )

        self.assertTrue(live_snapshots)
        live_state = live_snapshots[0]
        self.assertIn("load_progress", live_state)
        self.assertIn("load_progress", live_state["job"])
        live_progress = live_state["load_progress"]
        self.assertTrue(live_progress["active"])
        self.assertEqual(live_progress["progress_source"], "stage_estimate")
        self.assertIn(
            "diagnostics_quality", live_progress
        )
        self.assertEqual(live_progress["schema_version"], 1)
        self.assertEqual(live_state["job"]["load_progress"]["active"], True)
        self.assertTrue(live_progress["endpoints"])

        record = server.DEPLOYMENT_HISTORY.get("req-stall-ok")
        self.assertEqual(record["status"], "completed")
        extra = record["extra"]
        self.assertIsNotNone(extra["stall_diagnostics"])
        self.assertEqual(extra["failed_endpoint"], FAILED)
        self.assertEqual(extra["failure_category"], "stalled_rpc_endpoint")
        self.assertEqual(extra["failed_phase"], "ALLOCATING_BUFFERS")
        self.assertIsNotNone(extra["last_progress"])
        self.assertTrue(extra["retry_result"]["succeeded"])
        self.assertEqual(extra["retry_result"]["excluded_endpoint"], FAILED)
        self.assertEqual(extra["final_placement"]["endpoints"], [HEALTHY])
        self.assertEqual(len(extra["attempts"]), 2)
        self.assertEqual(extra["attempts"][0]["excluded_endpoint"], FAILED)
        self.assertEqual(extra["attempts"][0]["failure_category"], "stalled_rpc_endpoint")
        self.assertEqual(extra["attempts"][0]["cleanup"]["reason"], "terminated")
        self.assertTrue(extra["attempts"][0]["retry"]["planned"])
        self.assertEqual(extra["attempts"][1]["final_placement"]["endpoints"], [HEALTHY])

        fake = FakeHandler("/api/state")
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(
                server,
                "current_state",
                return_value={
                    "machines": [],
                    "llama": {"running": True},
                    "job": dict(server._job),
                },
            ),
            mock.patch.object(server, "backend_info_payload", return_value={"schema_version": 2}),
        ):
            server.Handler.do_GET(fake)
        code, payload, _ctype, _headers = fake.responses[0]
        self.assertEqual(code, 200)
        progress = payload["load_progress"]
        self.assertFalse(progress["active"])
        self.assertEqual(progress["status"], "succeeded")
        self.assertEqual(progress["retry_result"]["succeeded"], True)
        self.assertEqual(progress["final_placement"]["endpoints"], [HEALTHY])
        self.assertIsNotNone(progress["stall_diagnostics"])
        self.assertIsNotNone(progress["classification"])
        self.assertEqual(payload["job"]["load_progress"], progress)
        self.assertEqual(payload["llama"]["load_progress"], progress)

    def test_failed_stall_history_extra_records_final_category_and_precise_reason(self):
        server._history_start("req-stall-fail", model="fixture")

        def prepare(scenario, *args, **kwargs):
            if kwargs.get("excluded_endpoints"):
                raise RuntimeError(
                    "Model does not fit the cluster: remaining capacity insufficient"
                )
            return make_plan(rows_for([HEALTHY, FAILED]), [HEALTHY, FAILED])

        scenario = LoadScenario(
            prepare_side_effect=prepare,
            failed_endpoints=[FAILED],
            stall_replan_retries=1,
        )

        def fake_load(model, ctx, **kwargs):
            return scenario.run(deployment_id=kwargs.get("deployment_id"))

        with (
            mock.patch.object(server, "load_llama_model", side_effect=fake_load),
            mock.patch.object(server, "_invalidate_state_cache"),
            mock.patch.object(server, "_schedule_post_job_refresh"),
            mock.patch.object(server, "configured_launch_profile", return_value={"name": "core", "endpoints": [HEALTHY, FAILED]}),
            mock.patch.object(server, "profile_refresh_scope", return_value="core"),
            mock.patch.object(server, "_current_coordinator_memory", return_value=None),
        ):
            server.run_job(
                "llama_load",
                model="fixture",
                ctx=2048,
                request_id="req-stall-fail",
            )

        record = server.DEPLOYMENT_HISTORY.get("req-stall-fail")
        self.assertEqual(record["status"], "failed")
        self.assertIn("Insufficient capacity", record["error"])
        extra = record["extra"]
        self.assertEqual(extra["category"], "resources")
        self.assertEqual(extra["failure_category"], "stalled_rpc_endpoint")
        self.assertEqual(extra["final_failure_category"], "resources")
        self.assertIsNotNone(extra["stall_diagnostics"])
        self.assertEqual(extra["failed_endpoint"], FAILED)
        self.assertEqual(extra["retry_result"]["succeeded"], False)
        self.assertEqual(
            extra["retry_result"]["reason"], "stall_replan_capacity_insufficient"
        )
        self.assertEqual(extra["attempts"][0]["cleanup"]["reason"], "terminated")
        self.assertEqual(
            extra["attempts"][1]["reason"], "stall_replan_capacity_insufficient"
        )
        job = server._job
        self.assertEqual(job["failure"]["category"], "resources")
        self.assertEqual(job["failure"]["details"]["stall_diagnostics"]["classification"]["stalled_endpoint"], FAILED)
        self.assertIn("stall_diagnostics", job["load_progress"])
        self.assertEqual(job["load_progress"]["final_failure_category"], "resources")


if __name__ == "__main__":
    unittest.main()
