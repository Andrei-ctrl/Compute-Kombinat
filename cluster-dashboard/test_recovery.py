"""Mock-first tests for Stage C recovery state machine (INFERENCE_PLAN §4)."""

from __future__ import annotations

import unittest
import threading
from typing import Any

import recovery
from core_profile import LaunchProfile


def _core() -> LaunchProfile:
    return LaunchProfile(
        name="core",
        endpoints=("127.0.0.1:50052", "cluster-server:50052"),
        members=("pc", "cluster-server"),
    )


def _ok_deps(**overrides: Any) -> recovery.RecoveryDeps:
    """Deps that succeed through canary unless overridden."""

    def capture_diagnostics(**_k: Any) -> dict[str, Any]:
        return {"ok": True, "path": "/tmp/diag-mock"}

    def check_capacity(**_k: Any) -> dict[str, Any]:
        return {"ok": True, "allocatable_mib": 9000, "required_mib": 8000}

    def recalculate_placement(**_k: Any) -> dict[str, Any]:
        return {
            "ok": True,
            "tensor_split": "0.55,0.45",
            "predicted_devices": [
                {"endpoint": "127.0.0.1:50052"},
                {"endpoint": "cluster-server:50052"},
            ],
        }

    def reload_coordinator(**_k: Any) -> dict[str, Any]:
        return {"ok": True, "message": "core reloaded"}

    def run_canary(**_k: Any) -> dict[str, Any]:
        return {"ok": True, "detail": "canary tokens ok"}

    kwargs = dict(
        capture_diagnostics=capture_diagnostics,
        check_capacity=check_capacity,
        recalculate_placement=recalculate_placement,
        reload_coordinator=reload_coordinator,
        run_canary=run_canary,
        health_check=lambda: True,
        verify_placement=lambda _p: True,
        clock=lambda: 1000.0,
    )
    kwargs.update(overrides)
    return recovery.RecoveryDeps(**kwargs)


class RecoveryMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        recovery.reset_recovery_for_tests()
        try:
            import worker_states

            worker_states.reset_worker_states_for_tests()
        except ImportError:
            pass

    def test_dependency_timeouts_are_positive_and_bounded(self) -> None:
        for kwargs in (
            {"step_timeout_seconds": 0},
            {"step_timeout_seconds": recovery.MAX_STEP_TIMEOUT_SECONDS + 1},
            {"reload_timeout_seconds": 0},
            {"reload_timeout_seconds": recovery.MAX_RELOAD_TIMEOUT_SECONDS + 1},
            {"canary_timeout_seconds": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                recovery.RecoveryDeps(**kwargs)

    def test_mid_generation_loss_successful_canary_path(self) -> None:
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "partial"},
        ]
        result = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            failed_name="cluster-server",
            loss_phase=recovery.LOSS_MID_GENERATION,
            generation_active=True,
            partial_assistant_text="partial reply…",
            conversation_messages=messages,
            session_id="sess-1",
            model_id="qwen2.5-14b-instruct-q4_k_m",
            model_path=r"D:\models\Qwen.gguf",
            ctx=2048,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(),
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["outcome"], recovery.OUTCOME_RESUMED)
        self.assertEqual(result["state"], recovery.STATE_SERVICE_RESUMED)
        self.assertTrue(result["accepting_requests"])
        self.assertTrue(result["canary_passed"])
        self.assertEqual(result["reload_count"], 1)
        self.assertFalse(result["engine_switched"])
        self.assertFalse(result["user_request_replayed"])
        self.assertIn("cluster-server:50052", result["quarantined_endpoints"])
        self.assertTrue(recovery.is_quarantined("cluster-server:50052"))
        import worker_states

        worker = worker_states.get_worker("cluster-server:50052")
        self.assertEqual(worker["recovery_attempts"], 1)
        self.assertIn(
            "recovery_attempt_claimed",
            [step["step"] for step in result["steps"]],
        )

        handoff = result["conversation_handoff"]
        self.assertTrue(handoff["preserve_history"])
        self.assertTrue(handoff["generation_interrupted"])
        self.assertTrue(handoff["incomplete"])
        self.assertFalse(handoff["auto_replay"])
        self.assertFalse(handoff["user_request_replayed"])
        self.assertFalse(handoff["engine_switched"])
        self.assertEqual(handoff["engine"], recovery.ENGINE_ID)
        self.assertEqual(handoff["session_id"], "sess-1")
        self.assertEqual(handoff["messages"], messages)
        self.assertEqual(handoff["partial_assistant_text"], "partial reply…")

        step_names = [s["step"] for s in result["steps"]]
        self.assertIn("generation_interrupted", step_names)
        self.assertIn("diagnostics_captured", step_names)
        self.assertIn("worker_quarantined", step_names)
        self.assertIn("checking_capacity", step_names)
        self.assertIn("placement_recalculated", step_names)
        self.assertIn("coordinator_reloading", step_names)
        self.assertIn("canary", step_names)
        self.assertIn("service_resumed", step_names)

    def test_load_time_loss_successful_canary_path(self) -> None:
        result = recovery.handle_worker_loss(
            failed_endpoint="127.0.0.1:50052",
            failed_name="pc",
            loss_phase=recovery.LOSS_LOAD_TIME,
            generation_active=False,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            # Remaining peer alone still "fits" under mock capacity.
            deps=_ok_deps(
                check_capacity=lambda **_k: {
                    "ok": True,
                    "allocatable_mib": 6000,
                    "required_mib": 5000,
                    "note": "server-only fit",
                },
                recalculate_placement=lambda **_k: {
                    "ok": True,
                    "tensor_split": "1.0",
                    "predicted_devices": [{"endpoint": "cluster-server:50052"}],
                },
            ),
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["loss_phase"], recovery.LOSS_LOAD_TIME)
        self.assertEqual(result["outcome"], recovery.OUTCOME_RESUMED)
        handoff = result["conversation_handoff"]
        # Load-time loss with generation_active=False → not interrupted mid-gen
        self.assertFalse(handoff["generation_interrupted"])
        self.assertFalse(handoff["incomplete"])
        self.assertFalse(handoff["auto_replay"])
        step_names = [s["step"] for s in result["steps"]]
        self.assertNotIn("generation_interrupted", step_names)
        self.assertIn("service_resumed", step_names)

    def test_capacity_insufficient_actionable_stop(self) -> None:
        result = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_MID_GENERATION,
            generation_active=True,
            partial_assistant_text="cut off",
            conversation_messages=[{"role": "user", "content": "q"}],
            session_id="s2",
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(
                check_capacity=lambda **_k: {
                    "ok": False,
                    "error": "remaining core free 1200 MiB < required 8000 MiB",
                    "allocatable_mib": 1200,
                    "required_mib": 8000,
                }
            ),
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["outcome"], recovery.OUTCOME_STOPPED)
        self.assertEqual(result["state"], recovery.STATE_STOPPED)
        self.assertFalse(result["accepting_requests"])
        self.assertIsNone(result["canary_passed"])
        self.assertEqual(result["reload_count"], 0)
        self.assertIn("insufficient capacity", result["reason"].lower())
        self.assertIn("ollama", result["reason"].lower())  # explicit no-switch note
        # Handoff still preserved
        self.assertTrue(result["conversation_handoff"]["preserve_history"])
        self.assertTrue(result["conversation_handoff"]["incomplete"])
        self.assertFalse(result["user_request_replayed"])
        self.assertFalse(result["engine_switched"])
        # Peer still quarantined even when we stop
        self.assertTrue(recovery.is_quarantined("cluster-server:50052"))
        # Reload must not have been attempted
        step_names = [s["step"] for s in result["steps"]]
        self.assertNotIn("coordinator_reloading", step_names)
        self.assertIn("stopped", step_names)

    def test_no_remaining_core_endpoints_stops(self) -> None:
        # Only one active core endpoint, and it fails.
        solo = LaunchProfile(
            name="core",
            endpoints=("127.0.0.1:50052",),
            members=("pc",),
        )
        result = recovery.handle_worker_loss(
            failed_endpoint="127.0.0.1:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=solo,
            active_endpoints=["127.0.0.1:50052"],
            deps=_ok_deps(),
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["outcome"], recovery.OUTCOME_STOPPED)
        self.assertIn("no remaining validated core", result["reason"].lower())

    def test_canary_failure_stops_without_replay(self) -> None:
        result = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_MID_GENERATION,
            generation_active=True,
            conversation_messages=[{"role": "user", "content": "x"}],
            partial_assistant_text="y",
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(run_canary=lambda **_k: {"ok": False, "detail": "empty completion"}),
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["outcome"], recovery.OUTCOME_STOPPED)
        self.assertFalse(result["canary_passed"])
        self.assertEqual(result["reload_count"], 1)
        self.assertIn("canary", result["reason"].lower())
        self.assertFalse(result["user_request_replayed"])
        self.assertFalse(result["conversation_handoff"]["auto_replay"])

    def test_reload_budget_never_unlimited(self) -> None:
        deps = _ok_deps()
        # First recovery consumes the single reload slot.
        first = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=deps,
        )
        self.assertTrue(first["ok"])
        self.assertEqual(first["reload_count"], 1)

        # Clear quarantine so the second event can evaluate capacity again,
        # but session reload budget remains exhausted.
        recovery.requalify_peer("cluster-server:50052", explicit=True)
        second = recovery.handle_worker_loss(
            failed_endpoint="127.0.0.1:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=deps,
        )
        self.assertFalse(second["ok"])
        self.assertEqual(second["outcome"], recovery.OUTCOME_STOPPED)
        self.assertIn("reload budget exhausted", second["reason"].lower())
        self.assertEqual(recovery.MAX_CORE_RELOADS, 1)

    def test_worker_recovery_budget_is_shared_and_exhausted(self) -> None:
        import worker_states

        deps = _ok_deps()
        first = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_MID_GENERATION,
            generation_active=True,
            conversation_messages=[{"role": "user", "content": "hello"}],
            partial_assistant_text="partial",
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=deps,
        )
        self.assertTrue(first["ok"])
        self.assertEqual(worker_states.get_worker("cluster-server:50052")["recovery_attempts"], 1)

        # A second recovery event cannot bypass the worker's shared budget.
        second = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=deps,
        )
        self.assertFalse(second["ok"])
        self.assertIn("recovery attempts exhausted", second["reason"])
        self.assertEqual(second["reload_count"], 0)
        self.assertEqual(worker_states.get_worker("cluster-server:50052")["recovery_attempts"], 1)

    def test_successful_recovery_stays_quarantined_after_probe(self) -> None:
        import watchdog
        import worker_states

        watchdog.reset_watchdog_for_tests()
        endpoint = "cluster-server:50052"
        result = recovery.handle_worker_loss(
            failed_endpoint=endpoint,
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(),
        )
        self.assertTrue(result["ok"])

        row = watchdog.build_workers_status(
            [{"name": "server", "endpoint": endpoint}],
            port_open=lambda *_a, **_k: True,
            list_devices=lambda _ep: [
                {"id": "RPC1", "endpoint": endpoint, "total_mib": 4096, "free_mib": 2048}
            ],
        )[0]
        self.assertEqual(row["membership"], worker_states.QUARANTINED)
        self.assertFalse(row["inference_member"])
        self.assertEqual(worker_states.get_worker(endpoint)["recovery_attempts"], 1)

    def test_requalify_requires_explicit_flag(self) -> None:
        recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(
                check_capacity=lambda **_k: {"ok": False, "error": "force stop early"},
            ),
        )
        self.assertTrue(recovery.is_quarantined("cluster-server:50052"))

        denied = recovery.requalify_peer("cluster-server:50052", explicit=False)
        self.assertFalse(denied["ok"])
        self.assertTrue(recovery.is_quarantined("cluster-server:50052"))

        allowed = recovery.requalify_peer(
            "cluster-server:50052",
            explicit=True,
            operator="stage-d",
            notes="soak passed",
        )
        self.assertTrue(allowed["ok"])
        self.assertFalse(recovery.is_quarantined("cluster-server:50052"))

    def test_requalify_without_explicit_opt_in_is_denied(self) -> None:
        endpoint = "cluster-server:50052"
        worker_states_endpoint = endpoint
        import worker_states

        worker_states.quarantine(worker_states_endpoint, reason="lost")
        denied = recovery.requalify_peer(endpoint)
        self.assertFalse(denied["ok"])
        self.assertTrue(recovery.is_quarantined(endpoint))

    def test_capacity_timeout_stops_without_reload(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def hangs(**_kwargs: Any) -> dict[str, Any]:
            started.set()
            release.wait(1)
            return {"ok": True}

        try:
            result = recovery.handle_worker_loss(
                failed_endpoint="cluster-server:50052",
                loss_phase=recovery.LOSS_LOAD_TIME,
                core_profile=_core(),
                active_endpoints=list(_core().endpoints),
                deps=_ok_deps(check_capacity=hangs, step_timeout_seconds=0.02),
            )
        finally:
            release.set()

        self.assertTrue(started.is_set())
        self.assertFalse(result["ok"])
        self.assertEqual(result["reload_count"], 0)
        self.assertIn("timed out", result["reason"])
        self.assertTrue(recovery.is_quarantined("cluster-server:50052"))

    def test_reload_timeout_consumes_budget_and_stays_stopped(self) -> None:
        started = threading.Event()
        release = threading.Event()
        reload_calls: list[str] = []

        def hangs(**_kwargs: Any) -> dict[str, Any]:
            reload_calls.append("reload")
            started.set()
            release.wait(1)
            return {"ok": True}

        try:
            first = recovery.handle_worker_loss(
                failed_endpoint="cluster-server:50052",
                loss_phase=recovery.LOSS_LOAD_TIME,
                core_profile=_core(),
                active_endpoints=list(_core().endpoints),
                deps=_ok_deps(
                    reload_coordinator=hangs,
                    reload_timeout_seconds=0.02,
                ),
            )
        finally:
            release.set()

        self.assertTrue(started.is_set())
        self.assertFalse(first["ok"])
        self.assertEqual(first["reload_count"], 1)
        self.assertIn("timed out", first["reason"])
        self.assertEqual(recovery.recovery_status()["reload_count_session"], 1)
        self.assertTrue(recovery.is_quarantined("cluster-server:50052"))

        # A failed attempt cannot be retried by another worker in this session.
        recovery.requalify_peer("cluster-server:50052", explicit=True)
        second = recovery.handle_worker_loss(
            failed_endpoint="127.0.0.1:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(reload_coordinator=lambda **_k: reload_calls.append("unexpected")),
        )
        self.assertFalse(second["ok"])
        self.assertIn("reload budget exhausted", second["reason"])
        self.assertEqual(reload_calls, ["reload"])

    def test_reload_exception_rolls_back_to_stopped_quarantined_state(self) -> None:
        messages = [{"role": "user", "content": "keep history"}]

        def fail_reload(**_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("mock coordinator failure")

        result = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_MID_GENERATION,
            generation_active=True,
            conversation_messages=messages,
            partial_assistant_text="partial",
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(reload_coordinator=fail_reload),
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["state"], recovery.STATE_STOPPED)
        self.assertEqual(result["reload_count"], 1)
        self.assertEqual(result["conversation_handoff"]["messages"], messages)
        self.assertEqual(
            result["conversation_handoff"]["partial_assistant_text"], "partial"
        )
        self.assertFalse(result["conversation_handoff"]["auto_replay"])
        self.assertTrue(recovery.is_quarantined("cluster-server:50052"))
        self.assertEqual(recovery.recovery_status()["reload_count_session"], 1)

    def test_canary_timeout_stops_without_replaying_interrupted_request(self) -> None:
        started = threading.Event()
        release = threading.Event()
        messages = [{"role": "user", "content": "single request"}]

        def hangs(**_kwargs: Any) -> dict[str, Any]:
            started.set()
            release.wait(1)
            return {"ok": True, "text": "late"}

        try:
            result = recovery.handle_worker_loss(
                failed_endpoint="cluster-server:50052",
                loss_phase=recovery.LOSS_MID_GENERATION,
                generation_active=True,
                conversation_messages=messages,
                partial_assistant_text="partial",
                core_profile=_core(),
                active_endpoints=list(_core().endpoints),
                deps=_ok_deps(run_canary=hangs, canary_timeout_seconds=0.02),
            )
        finally:
            release.set()

        self.assertTrue(started.is_set())
        self.assertFalse(result["ok"])
        self.assertFalse(result["accepting_requests"])
        self.assertIn("canary completion failed", result["reason"])
        self.assertTrue(
            any("timed out" in str(step).lower() for step in result["steps"])
        )
        handoff = result["conversation_handoff"]
        self.assertEqual(handoff["messages"], messages)
        self.assertEqual(handoff["partial_assistant_text"], "partial")
        self.assertFalse(handoff["auto_replay"])
        self.assertFalse(handoff["user_request_replayed"])
        self.assertTrue(recovery.is_quarantined("cluster-server:50052"))

    def test_never_silently_switches_engine(self) -> None:
        result = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_MID_GENERATION,
            generation_active=True,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(),
        )
        self.assertEqual(result["conversation_handoff"]["engine"], "llama.cpp-rpc")
        self.assertFalse(result["engine_switched"])
        # Module has no Ollama entry points
        self.assertFalse(hasattr(recovery, "switch_to_ollama"))
        self.assertFalse(hasattr(recovery, "fallback_engine"))

    def test_health_failure_after_reload_stops(self) -> None:
        result = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(health_check=lambda: False),
        )
        self.assertFalse(result["ok"])
        self.assertIn("health", result["reason"].lower())
        self.assertFalse(result["accepting_requests"])

    def test_placement_verify_failure_stops(self) -> None:
        result = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(verify_placement=lambda _p: False),
        )
        self.assertFalse(result["ok"])
        self.assertIn("placement", result["reason"].lower())

    def test_phones_excluded_from_remaining_core(self) -> None:
        """Discovered phones in active_endpoints must not enter recovery reload set."""
        seen: dict[str, Any] = {}

        def check_capacity(**kwargs: Any) -> dict[str, Any]:
            seen["endpoints"] = list(kwargs.get("endpoints") or [])
            return {"ok": True, "allocatable_mib": 9000, "required_mib": 100}

        result = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=[
                "127.0.0.1:50052",
                "cluster-server:50052",
                "100.120.223.74:50052",  # S23 — not core
            ],
            deps=_ok_deps(check_capacity=check_capacity),
        )
        self.assertTrue(result["ok"])
        self.assertEqual(seen["endpoints"], ["127.0.0.1:50052"])

    def test_recovery_status_snapshot(self) -> None:
        recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(),
        )
        status = recovery.recovery_status()
        self.assertEqual(status["state"], recovery.STATE_SERVICE_RESUMED)
        self.assertEqual(status["max_core_reloads"], 1)
        self.assertEqual(status["engine"], recovery.ENGINE_ID)
        self.assertIn("cluster-server:50052", status["quarantined"])
        self.assertIsNotNone(status["last_result"])

    def test_invalid_loss_phase_raises(self) -> None:
        with self.assertRaises(ValueError):
            recovery.handle_worker_loss(
                failed_endpoint="127.0.0.1:50052",
                loss_phase="mystery",
                deps=_ok_deps(),
            )

    def test_missing_deps_fail_closed(self) -> None:
        # No check_capacity wired → stop (never pretend success / switch engine).
        result = recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_LOAD_TIME,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=recovery.RecoveryDeps(),
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["outcome"], recovery.OUTCOME_STOPPED)


class RecoveryHooksContractTests(unittest.TestCase):
    """Document expected call sequence for distributed.load_model wiring."""

    def setUp(self) -> None:
        recovery.reset_recovery_for_tests()
        try:
            import worker_states

            worker_states.reset_worker_states_for_tests()
        except ImportError:
            pass

    def test_deps_receive_core_only_endpoints_on_reload(self) -> None:
        calls: list[str] = []

        def reload_coordinator(**kwargs: Any) -> dict[str, Any]:
            calls.append("reload")
            self.assertEqual(kwargs["endpoints"], ["127.0.0.1:50052"])
            self.assertEqual(kwargs["loss_phase"], recovery.LOSS_MID_GENERATION)
            self.assertTrue(kwargs["placement"]["ok"])
            return {"ok": True, "message": "reloaded"}

        recovery.handle_worker_loss(
            failed_endpoint="cluster-server:50052",
            loss_phase=recovery.LOSS_MID_GENERATION,
            generation_active=True,
            core_profile=_core(),
            active_endpoints=list(_core().endpoints),
            deps=_ok_deps(reload_coordinator=reload_coordinator),
        )
        self.assertEqual(calls, ["reload"])


if __name__ == "__main__":
    unittest.main()
