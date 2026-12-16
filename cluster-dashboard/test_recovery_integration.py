"""Mocked integration tests for the Stage C recovery adapter.

All coordinator, RPC, allocation, and HTTP interactions are replaced with
deterministic mocks; these tests never contact a worker or load a model.
"""

from __future__ import annotations

import json
import unittest
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest import mock

import distributed
import recovery
import worker_states
from core_profile import LaunchProfile


CORE = LaunchProfile(
    name="core",
    endpoints=("127.0.0.1:50052", "cluster-server:50052"),
    members=("pc", "cluster-server"),
)
PC_DEVICE = {
    "id": "RPC0",
    "endpoint": CORE.endpoints[0],
    "total_mib": 12000,
    "free_mib": 9000,
    "online": True,
}
FAILED_DEVICE = {
    "id": "RPC1",
    "endpoint": CORE.endpoints[1],
    "total_mib": 8000,
    "free_mib": 5000,
    "online": True,
}
PLACEMENT = {
    "ok": True,
    "tensor_split": "1",
    "predicted_devices": [{"id": "RPC0", "endpoint": CORE.endpoints[0], "layers": 10}],
}


class _MockResponse:
    status = 200

    def __init__(self, content: str) -> None:
        self.content = content

    def __enter__(self) -> "_MockResponse":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps({"content": self.content}).encode()


class RecoveryIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        recovery.reset_recovery_for_tests()
        worker_states.reset_worker_states_for_tests()
        distributed.reset_deployment_for_tests()

    def tearDown(self) -> None:
        worker_states.reset_worker_states_for_tests()
        recovery.reset_recovery_for_tests()
        distributed.reset_deployment_for_tests()

    @contextmanager
    def _wired_mocks(self, *, actual_split: str = "8", canary_text: str = "ok"):
        stack = ExitStack()
        devices = [dict(PC_DEVICE), dict(FAILED_DEVICE)]
        membership = {
            "profile": "core",
            "endpoints": list(CORE.endpoints),
            "devices": devices,
        }
        loaded = {
            "id": "fixture-model",
            "path": r"D:\models\fixture.gguf",
            "ctx": 2048,
            "schedule_mode": "fastest",
        }
        actual = {
            "tensor_split": actual_split,
            "devices": [{"id": "RPC0", "layers": 10}],
            "source": "mock-runtime-allocation",
        }
        stack.enter_context(mock.patch.object(distributed, "_loaded", loaded))
        stack.enter_context(mock.patch.object(distributed, "_launch_membership", membership))
        stack.enter_context(mock.patch.object(distributed, "_placement", {"weight_mib": 100}))
        stack.enter_context(mock.patch.object(distributed, "_actual_allocation", actual))
        stack.enter_context(mock.patch.object(distributed, "_refresh_rpc_cb", lambda **_k: devices))
        stack.enter_context(mock.patch.object(distributed, "_joint_list_devices_cb", lambda _rpc: devices))
        stack.enter_context(mock.patch.object(distributed, "get_core_profile", return_value=CORE))
        stack.enter_context(mock.patch.object(distributed, "model_file_mib", return_value=100.0))
        stack.enter_context(mock.patch.object(distributed, "_meta_for_path", return_value={"approx_params": 1_000_000}))
        stack.enter_context(mock.patch.object(distributed, "estimate_placement", return_value=dict(PLACEMENT)))
        stack.enter_context(mock.patch.object(distributed, "unload", return_value="unloaded"))
        reload_call = stack.enter_context(mock.patch.object(distributed, "load_model"))
        allocation_refresh = stack.enter_context(
            mock.patch.object(distributed, "refresh_actual_allocation", return_value=actual)
        )
        health_check = stack.enter_context(mock.patch.object(distributed, "server_healthy", return_value=True))
        stack.enter_context(mock.patch.object(distributed, "llama_base_url", return_value="http://llama.test:8080"))
        canary_call = stack.enter_context(
            mock.patch.object(
                distributed.urllib.request,
                "urlopen",
                return_value=_MockResponse(canary_text),
            )
        )
        try:
            yield {
                "devices": devices,
                "reload": reload_call,
                "allocation_refresh": allocation_refresh,
                "health_check": health_check,
                "canary": canary_call,
            }
        finally:
            stack.close()

    def test_load_time_loss_reloads_only_remaining_core_and_checks_allocation_canary(self) -> None:
        with self._wired_mocks() as calls:
            result = distributed.recover_worker_loss(
                failed_endpoint=CORE.endpoints[1],
                loss_phase=recovery.LOSS_LOAD_TIME,
            )

        self.assertTrue(result["accepting_requests"])
        self.assertEqual(result["loss_phase"], recovery.LOSS_LOAD_TIME)
        self.assertEqual(result["reload_count"], 1)
        self.assertTrue(recovery.is_quarantined(CORE.endpoints[1]))
        calls["reload"].assert_called_once()
        reload_kwargs = calls["reload"].call_args.kwargs
        self.assertEqual(reload_kwargs["profile"]["endpoints"], [CORE.endpoints[0]])
        self.assertEqual(reload_kwargs["rpc_targets"](), CORE.endpoints[0])
        calls["allocation_refresh"].assert_called_once()
        calls["health_check"].assert_called_once()
        calls["canary"].assert_called_once()
        request = calls["canary"].call_args.args[0]
        self.assertEqual(request.full_url, "http://llama.test:8080/completion")
        self.assertEqual(result["placement"]["tensor_split"], "1")

    def test_mid_generation_loss_preserves_history_and_never_replays_or_switches(self) -> None:
        messages = [
            {"role": "user", "content": "keep this prompt"},
            {"role": "assistant", "content": "earlier response"},
        ]
        with self._wired_mocks() as calls:
            result = distributed.recover_worker_loss(
                failed_endpoint=CORE.endpoints[1],
                loss_phase=recovery.LOSS_MID_GENERATION,
                generation_active=True,
                session_id="integration-session",
                conversation_messages=messages,
                partial_assistant_text="incomplete fragment",
            )

        handoff = result["conversation_handoff"]
        self.assertTrue(result["accepting_requests"])
        self.assertTrue(handoff["preserve_history"])
        self.assertEqual(handoff["messages"], messages)
        self.assertEqual(handoff["session_id"], "integration-session")
        self.assertEqual(handoff["partial_assistant_text"], "incomplete fragment")
        self.assertTrue(handoff["generation_interrupted"])
        self.assertTrue(handoff["incomplete"])
        self.assertFalse(handoff["auto_replay"])
        self.assertFalse(handoff["user_request_replayed"])
        self.assertFalse(handoff["engine_switched"])
        self.assertEqual(handoff["engine"], "llama.cpp-rpc")
        calls["reload"].assert_called_once()

    def test_allocation_mismatch_stops_before_canary_and_keeps_quarantine(self) -> None:
        with self._wired_mocks(actual_split="1,1") as calls:
            result = distributed.recover_worker_loss(
                failed_endpoint=CORE.endpoints[1],
                loss_phase=recovery.LOSS_LOAD_TIME,
            )

        self.assertFalse(result["accepting_requests"])
        self.assertIn("placement", result["reason"].lower())
        self.assertFalse(result["engine_switched"])
        self.assertFalse(result["user_request_replayed"])
        self.assertTrue(recovery.is_quarantined(CORE.endpoints[1]))
        calls["allocation_refresh"].assert_called_once()
        calls["canary"].assert_not_called()

    def test_empty_canary_stops_and_shared_recovery_budget_is_bounded(self) -> None:
        messages = [{"role": "user", "content": "do not replay"}]
        with self._wired_mocks(canary_text="") as calls:
            first = distributed.recover_worker_loss(
                failed_endpoint=CORE.endpoints[1],
                loss_phase=recovery.LOSS_MID_GENERATION,
                generation_active=True,
                conversation_messages=messages,
                partial_assistant_text="cut off",
            )
            second = distributed.recover_worker_loss(
                failed_endpoint=CORE.endpoints[1],
                loss_phase=recovery.LOSS_LOAD_TIME,
            )

        self.assertFalse(first["accepting_requests"])
        self.assertFalse(first["canary_passed"])
        self.assertTrue(first["conversation_handoff"]["incomplete"])
        self.assertEqual(first["conversation_handoff"]["messages"], messages)
        self.assertFalse(first["conversation_handoff"]["auto_replay"])
        self.assertFalse(first["engine_switched"])
        self.assertFalse(second["accepting_requests"])
        self.assertIn("recovery attempts exhausted", second["reason"])
        self.assertEqual(calls["reload"].call_count, 1)
        self.assertEqual(calls["canary"].call_count, 1)
        worker = worker_states.get_worker(CORE.endpoints[1])
        self.assertEqual(worker["recovery_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
