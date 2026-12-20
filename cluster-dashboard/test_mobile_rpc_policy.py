#!/usr/bin/env python3
"""Fail-safe mobile/phone RPC placement policy and overhead budget regressions."""

from __future__ import annotations

from contextlib import contextmanager
import os
import unittest
from unittest import mock

import core_profile
import distributed
import launch_plan as lp
import membership_policy as mp
import memory_accounting
import memory_admission
import mobile_rpc_policy
import server
from layer_split import build_budgets, schedule_layers
import worker_states


ENV_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED",
    "MOBILE_RPC_ENABLED",
    "COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB",
    "MOBILE_WORKER_OVERHEAD_MIB",
)
DISABLED_CODE = mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE
DISABLED_REASON = mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON


@contextmanager
def _env(**values):
    base = {key: "" for key in ENV_KEYS}
    base.update({key: str(value) for key, value in values.items()})
    with mock.patch.dict(os.environ, base):
        yield


def _desktop(**extra):
    row = {
        "id": "RPC0",
        "endpoint": "10.0.0.1:50052",
        "total_mib": 32000,
        "free_mib": 24000,
        "kind": "server-cpu",
        "device_key": "server|cpu",
    }
    row.update(extra)
    return row


def _phone(
    endpoint="10.0.1.1:50052",
    *,
    total_mib=16000,
    free_mib=7000,
    allocatable_mib=None,
    ident="P1",
    qualified=True,
    rpc_compatible=True,
    **extra,
):
    row = {
        "id": ident,
        "endpoint": endpoint,
        "total_mib": total_mib,
        "free_mib": free_mib,
        "kind": "phone",
        "platform": "android",
        "device_key": f"phone|{ident}",
        "qualified": qualified,
        "rpc_compatible": rpc_compatible,
    }
    if allocatable_mib is not None:
        row["allocatable_mib"] = allocatable_mib
    row.update(extra)
    return row


def _argv(rpc: str, devices: str, split: str) -> list[str]:
    return [
        "llama-server",
        "--rpc",
        rpc,
        "--device",
        devices,
        "--tensor-split",
        split,
    ]


class PolicyHelperTests(unittest.TestCase):
    def test_defaults_are_disabled_with_measured_overhead_and_evidence(self):
        with _env():
            self.assertFalse(mobile_rpc_policy.mobile_rpc_enabled())
            self.assertEqual(
                mobile_rpc_policy.mobile_worker_overhead_mib(),
                mobile_rpc_policy.DEFAULT_MOBILE_WORKER_OVERHEAD_MIB,
            )
            self.assertAlmostEqual(
                mobile_rpc_policy.mobile_worker_overhead_mib(), 4403.0, places=2
            )
            meta = mobile_rpc_policy.policy_metadata()
            self.assertFalse(meta["enabled"])
            self.assertEqual(meta["disabled_code"], DISABLED_CODE)
            self.assertEqual(meta["disabled_reason"], DISABLED_REASON)
            self.assertIn("493 MB", meta["overhead_evidence"])
            self.assertIn("~4.3 GiB", meta["overhead_evidence"])
            self.assertEqual(meta["overhead_source"], mobile_rpc_policy.DEFAULT_OVERHEAD_SOURCE)

    def test_env_aliases_opt_in_and_override_overhead(self):
        with _env(MOBILE_RPC_ENABLED="true"):
            self.assertTrue(mobile_rpc_policy.mobile_rpc_enabled())
            self.assertEqual(mobile_rpc_policy.mobile_worker_overhead_mib(), 4403.0)
        with _env(
            COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1",
            MOBILE_WORKER_OVERHEAD_MIB="358",
        ):
            self.assertTrue(mobile_rpc_policy.mobile_rpc_enabled())
            self.assertEqual(mobile_rpc_policy.mobile_worker_overhead_mib(), 358.0)
            self.assertEqual(
                mobile_rpc_policy.mobile_worker_overhead_source(),
                "MOBILE_WORKER_OVERHEAD_MIB",
            )
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="0", MOBILE_RPC_ENABLED="1"):
            self.assertFalse(mobile_rpc_policy.mobile_rpc_enabled())

    def test_explicit_allocatable_preferred_over_free_and_nested_sources(self):
        with _env():
            basis, source = mobile_rpc_policy.mobile_memory_basis_mib(
                {"free_mib": 4000, "allocatable_mib": 9000}
            )
            self.assertEqual((basis, source), (9000.0, "allocatable_mib"))
            basis, source = mobile_rpc_policy.mobile_memory_basis_mib(
                {"free_mib": 6000}
            )
            self.assertEqual((basis, source), (6000.0, "free_mib"))
            self.assertEqual(
                mobile_rpc_policy.explicit_allocatable_mib(
                    {"mdns": {"txt": {"allocatable_mib": "7500"}}}
                ),
                7500.0,
            )
            self.assertEqual(
                mobile_rpc_policy.explicit_allocatable_mib(
                    {"registry": {"metrics": {"allocatable_mib": 8200}}}
                ),
                8200.0,
            )


class DefaultDisabledPolicyTests(unittest.TestCase):
    def test_collective_desktop_only_placement_succeeds_and_excludes_phone_explicitly(self):
        with _env():
            plan = schedule_layers(
                [_desktop(), _phone(free_mib=7000, total_mib=8000)],
                model_mib=2000.0,
                n_layers=20,
                mode="collective",
                kv_mib=64,
                min_devices=1,
            )
        self.assertTrue(plan.ok, plan.error)
        self.assertEqual([row["endpoint"] for row in plan.devices], ["10.0.0.1:50052"])
        self.assertFalse(any(row.get("mobile") for row in plan.devices))
        self.assertEqual(plan.qualified_phones, 0)
        excluded = next(row for row in plan.excluded if row["mobile"])
        self.assertEqual(excluded["code"], DISABLED_CODE)
        self.assertEqual(excluded["reason"], DISABLED_REASON)
        self.assertEqual(excluded["qualified"], True)
        payload = plan.as_dict()
        self.assertFalse(payload["mobile_rpc_policy"]["enabled"])
        self.assertEqual(payload["mobile_rpc_policy"]["worker_overhead_mib"], 4403.0)
        self.assertEqual(payload["mobile_rpc_policy"]["overhead_source"], mobile_rpc_policy.DEFAULT_OVERHEAD_SOURCE)

    def test_launch_planner_excludes_phone_by_default_and_rejects_required_phone(self):
        observations = [
            lp.PlacementObservation(
                backend_id="server-cpu",
                endpoint="10.0.0.1:50052",
                kind="server-cpu",
                free_mib=24000.0,
                total_mib=32000.0,
            ),
            lp.PlacementObservation(
                backend_id="phone",
                endpoint="10.0.1.1:50052",
                kind="phone",
                free_mib=12000.0,
                total_mib=16000.0,
                metadata={"qualified": True, "rpc_compatible": True},
            ),
        ]
        request = lp.PlacementRequest(model_path="/models/qwen.gguf", schedule_mode="collective")
        with _env():
            plan = lp.plan_placement(
                request,
                observations,
                model_weight_mib=2000.0,
                n_layers=20,
            )
            self.assertEqual([slot.backend_id for slot in plan.slots], ["server-cpu"])
            with self.assertRaises(lp.PlacementPlanningError) as raised:
                lp.plan_placement(
                    lp.PlacementRequest(
                        model_path="/models/qwen.gguf",
                        schedule_mode="collective",
                        required_backend_ids=("phone",),
                    ),
                    observations,
                    model_weight_mib=2000.0,
                    n_layers=20,
                )
            self.assertIn(DISABLED_REASON, str(raised.exception))
            self.assertIn(DISABLED_CODE, str(raised.exception))

            with self.assertRaises(lp.PlacementPlanningError) as raised_only:
                lp.plan_placement(
                    lp.PlacementRequest(
                        model_path="/models/qwen.gguf",
                        required_backend_ids=("phone",),
                    ),
                    [observations[1]],
                    model_weight_mib=2000.0,
                    n_layers=20,
                )
            self.assertIn(DISABLED_REASON, str(raised_only.exception))

    def test_capacity_accounting_excludes_qualified_phone_and_partition_keeps_candidate(self):
        phone = _phone(free_mib=12000, total_mib=16000, allocatable_mib=12000)
        with _env():
            rpc_rows, mobile_rows = memory_accounting.partition_mobile_devices(
                [phone], phone_hosts={"10.0.1.1"}
            )
            self.assertEqual(rpc_rows, [])
            self.assertEqual(len(mobile_rows), 1)
            summary = memory_accounting.cluster_capacity(
                [phone],
                phone_hosts={"10.0.1.1"},
                online_endpoints={"10.0.1.1:50052"},
            )
        self.assertEqual(summary.deployable_endpoints, [])
        self.assertEqual(len(summary.mobile_candidates), 1)
        account = summary.endpoints[0]
        self.assertFalse(account.deployable)
        self.assertEqual(account.excluded_reason, DISABLED_REASON)
        self.assertEqual(account.exclusion, DISABLED_CODE)
        self.assertEqual(account.mobile_worker_overhead_source, mobile_rpc_policy.DEFAULT_OVERHEAD_SOURCE)
        state = summary.as_dict()
        self.assertFalse(state["mobile_rpc_policy"]["enabled"])
        self.assertEqual(state["allocatable_mib"], 0.0)

    def test_admission_rejects_phone_slot_while_disabled(self):
        row = _phone(
            free_mib=12000,
            total_mib=16000,
            allocatable_mib=12000,
            ident="RPC0",
            layers=1,
            split=1,
            layer_range=[0, 1],
        )
        placement = {"tensor_split": "1", "predicted_devices": [row]}
        with _env(), self.assertRaises(memory_admission.AdmissionError) as raised:
            memory_admission.validate_launch_admission(
                argv=_argv("10.0.1.1:50052", "RPC0", "1"),
                devices=[row],
                placement=placement,
                layer_sizes_mib=[100],
                kv_mib=0,
            )
        exc = raised.exception
        self.assertEqual(exc.code, DISABLED_CODE)
        self.assertIn(DISABLED_REASON, str(exc))
        self.assertEqual(exc.evidence["mobile_rpc_policy"]["enabled"], False)
        self.assertEqual(exc.evidence["exclusion_code"], DISABLED_CODE)

    def test_collective_membership_excludes_phones_while_disabled(self):
        devices = [
            {
                "id": "RPC0",
                "endpoint": "10.0.0.1:50052",
                "total_mib": 32000,
                "free_mib": 24000,
                "kind": "server-cpu",
            },
            {
                "id": "RPC1",
                "endpoint": "10.0.1.1:50052",
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "phone",
                "qualified": True,
                "rpc_compatible": True,
            },
        ]
        with _env():
            kept = core_profile.filter_to_collective_devices(devices)
            self.assertEqual({row["endpoint"] for row in kept}, {"10.0.0.1:50052"})
            policy = core_profile.collective_membership_policy()
            self.assertFalse(policy.allow_mobile)
            membership = distributed.freeze_launch_membership(
                [dict(row) for row in devices],
                profile=core_profile.get_collective_profile(),
                joint_ok=True,
                require_all=False,
            )
            self.membership_endpoints = membership["endpoints"]
            self.assertEqual(membership["endpoints"], ["10.0.0.1:50052"])
        # Launch target filtering removes qualified phones too while paused.
        cache_backup = {
            key: server._cache.get(key)
            for key in ("live", "endpoints", "state", "phone_hosts")
        }
        try:
            with server._lock:
                server._cache["live"] = [
                    {"endpoint": "10.0.0.1:50052", "name": "server", "mobile": False},
                    {"endpoint": "10.0.1.1:50052", "name": "phone", "mobile": True},
                ]
                server._cache["endpoints"] = "10.0.0.1:50052,10.0.1.1:50052"
                server._cache["state"] = {"phone_hosts": ["10.0.1.1"], "machines": []}
                server._cache["phone_hosts"] = {"10.0.1.1"}
            with _env():
                self.assertEqual(
                    server.launch_rpc_targets(scope="all"),
                    "10.0.0.1:50052",
                )
            with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"), mock.patch.object(
                server,
                "_qualified_mobile_endpoints",
                return_value={"10.0.1.1:50052"},
            ):
                self.assertIn("10.0.1.1:50052", server.launch_rpc_targets(scope="all"))
        finally:
            with server._lock:
                for key, value in cache_backup.items():
                    if value is None:
                        server._cache.pop(key, None)
                    else:
                        server._cache[key] = value
        self.assertEqual(self.membership_endpoints, ["10.0.0.1:50052"])

    def test_lifecycle_and_preview_explain_policy_not_protocol_mismatch(self):
        with _env():
            lifecycle = mp.device_lifecycle(
                {
                    "endpoint": "10.0.1.1:50052",
                    "platform": "android",
                    "online": True,
                    "worker": "up",
                    "free_mib": 12000,
                    "memory_source": "mdns_available",
                    "rpc_compatible": True,
                    "qualified": True,
                    "protocol": {
                        "detected": "12.0.0",
                        "required": "12.0.0",
                        "compatible": True,
                        "status": "compatible",
                    },
                }
            )
            self.assertEqual(lifecycle["exclusion_code"], DISABLED_CODE)
            self.assertEqual(lifecycle["exclusion_reason"], DISABLED_REASON)
            self.assertEqual(lifecycle["participation"], "Excluded")
            self.assertNotEqual(lifecycle["exclusion_code"], "rpc_protocol_mismatch")

            # Real active placement remains visible as serving (no fake state).
            active = mp.device_lifecycle(
                {
                    "endpoint": "10.0.1.1:50052",
                    "platform": "android",
                    "online": True,
                    "worker": "up",
                    "free_mib": 12000,
                    "memory_source": "verified_placement",
                    "rpc_compatible": True,
                    "qualified": True,
                    "serving": True,
                    "active_member": True,
                }
            )
            self.assertEqual(active["participation"], "Serving")
            self.assertTrue(active["serving"])

        worker_state = {
            "endpoint": "10.0.1.1:50052",
            "state": "READY",
            "platform": "android",
            "mobile": True,
            "membership": worker_states.INFERENCE_QUALIFIED,
            "qualification": {
                "qualified": True,
                "explicit": True,
                "state": "InferenceQualified",
                "protocol": {
                    "detected": "12.0.0",
                    "required": "12.0.0",
                    "compatible": True,
                    "status": "compatible",
                },
            },
            "resources": {"memory_available_mib": 12000, "memory_total_mib": 16000},
        }
        with _env():
            worker_lifecycle = server.describe_worker_lifecycle(worker_state)
            machine_lifecycle = server.describe_machine_lifecycle(
                {
                    "endpoint": "10.0.1.1:50052",
                    "platform": "android",
                    "mobile": True,
                    "os": "android",
                    "online": True,
                    "worker": "up",
                    "ram_free": 12000 * 1024 * 1024,
                    "memory_source": "mdns_available",
                    "qualified": True,
                    "rpc_compatible": True,
                    "rpc_protocol": "12.0.0",
                    "expected_protocol": "12.0.0",
                    "protocol": {
                        "detected": "12.0.0",
                        "required": "12.0.0",
                        "compatible": True,
                        "status": "compatible",
                    },
                }
            )
        self.assertEqual(worker_lifecycle["exclusion_code"], DISABLED_CODE)
        self.assertEqual(worker_lifecycle["exclusion_reason"], DISABLED_REASON)
        self.assertFalse(worker_lifecycle["serving"])
        self.assertEqual(machine_lifecycle["exclusion_code"], DISABLED_CODE)
        self.assertEqual(machine_lifecycle["exclusion_reason"], DISABLED_REASON)
        self.assertEqual(machine_lifecycle["participation"], "Excluded")

    def test_preview_qualified_candidate_propagates_policy_exclusion(self):
        endpoint = "10.0.1.5:50052"
        state = {
            "rpc": [
                {
                    "endpoint": endpoint,
                    "kind": "phone",
                    "total_mib": 16000,
                    "free_mib": 12000,
                    "allocatable_mib": 12000,
                    "qualified": True,
                    "rpc_compatible": True,
                }
            ],
            "online_worker_endpoints": [endpoint],
            "phone_hosts": ["10.0.1.5"],
            "machines": [
                {
                    "name": "qualified",
                    "ip": "10.0.1.5",
                    "mobile": True,
                    "os": "android",
                    "qualified": True,
                    "rpc_compatible": True,
                    "protocol": {
                        "detected": "12.0.0",
                        "required": "12.0.0",
                        "compatible": True,
                        "status": "compatible",
                    },
                }
            ],
            "memory_accounting": {
                "mobile_candidates": [
                    {
                        "endpoint": endpoint,
                        "kind": "phone",
                        "physical_total_mib": 16000,
                        "reported_free_mib": 12000,
                        "memory_basis_mib": 12000,
                        "memory_basis_source": "allocatable_mib",
                        "deployable": False,
                    }
                ]
            },
        }
        preview = {
            "ok": True,
            "available": True,
            "error": None,
            "warnings": [],
            "model": {"model_id": "fixture", "n_layers": 10},
            "ctx": 2048,
            "mode": "collective",
            "auto_distribute": True,
            "plan": {"ok": True, "n_layers": 10, "devices": [], "excluded": []},
            "devices": [],
            "excluded": [],
            "capacity": {"sufficient": True, "deficit_mib": 0},
            "fingerprint": "fp",
            "computed_at": 1.0,
        }
        with _env(), mock.patch.object(
            server, "build_placement_preview", return_value=preview
        ):
            result = server._preview_for_state(state, "fixture")
        row = next(item for item in result["excluded"] if item["endpoint"] == endpoint)
        self.assertEqual(row["code"], DISABLED_CODE)
        self.assertEqual(row["reason"], DISABLED_REASON)
        self.assertTrue(row["qualified"])
        self.assertNotEqual(row["code"], "rpc_protocol_mismatch")


class OptInMobileBudgetTests(unittest.TestCase):
    def test_enabled_7000_mib_with_2665_weights_fails_closed_with_overhead_deficit(self):
        phone = _phone(
            free_mib=7000,
            total_mib=7000,
            allocatable_mib=7000,
        )
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            plan = schedule_layers(
                [phone],
                model_mib=2665.0,
                n_layers=10,
                mode="fastest",
                kv_mib=0,
                min_devices=1,
            )
            self.assertFalse(plan.ok)
            self.assertIn("2665", plan.error)
            self.assertIn("1509", plan.error)
            self.assertIn("4403", plan.error)
            self.assertIn("overhead", plan.error.lower())
            self.assertEqual(plan.devices, [])
            # Existing ~0.35 GiB assumptions (358 MiB) would have fit; 4.3 GiB
            # measured overhead does not.
            payload = plan.as_dict()
            self.assertTrue(payload["mobile_rpc_policy"]["enabled"])
            self.assertEqual(payload["mobile_worker_overhead_mib"], 4403.0)
            self.assertEqual(payload["mobile_worker_overhead_source"], mobile_rpc_policy.DEFAULT_OVERHEAD_SOURCE)

            # Pure launch planner fails closed with overhead in the error.
            obs = [
                lp.PlacementObservation(
                    backend_id="phone",
                    endpoint="10.0.1.1:50052",
                    kind="phone",
                    free_mib=7000.0,
                    allocatable_mib=7000.0,
                    total_mib=7000.0,
                    metadata={"qualified": True, "rpc_compatible": True},
                )
            ]
            with self.assertRaises(lp.PlacementPlanningError) as raised:
                lp.plan_placement(
                    lp.PlacementRequest(model_path="/models/qwen.gguf"),
                    obs,
                    model_weight_mib=2665.0,
                    n_layers=1,
                )
            self.assertIn("4403", str(raised.exception))
            self.assertIn("overhead", str(raised.exception).lower())
            self.assertIn("shortfall", str(raised.exception).lower())

            # Admission/recomputed per-slot budget reports the exact formula.
            row = _phone(
                free_mib=7000,
                total_mib=7000,
                allocatable_mib=7000,
                ident="RPC0",
                layers=1,
                split=1,
                layer_range=[0, 1],
            )
            placement = {"tensor_split": "1", "predicted_devices": [row]}
            with self.assertRaises(memory_admission.AdmissionError) as admitted:
                memory_admission.validate_launch_admission(
                    argv=_argv("10.0.1.1:50052", "RPC0", "1"),
                    devices=[row],
                    placement=placement,
                    layer_sizes_mib=[2665.0],
                    kv_mib=0,
                )
            exc = admitted.exception
            self.assertEqual(exc.code, "capacity_deficit")
            deficit = exc.deficits[0]
            self.assertAlmostEqual(
                deficit["usable_mib"],
                7000.0 - 4403.0 - 768.0 - 192.0 - 128.0,
                places=2,
            )
            self.assertAlmostEqual(
                deficit["deficit_mib"],
                2665.0 - (7000.0 - 4403.0 - 768.0 - 192.0 - 128.0),
                places=2,
            )
            self.assertEqual(
                deficit["reserves_mib"]["mobile_worker_overhead_mib"], 4403.0
            )
            self.assertEqual(deficit["memory_basis_source"], "allocatable_mib")
            self.assertEqual(deficit["budget_source"], "recomputed_from_allocatable")
            self.assertEqual(
                exc.evidence["mobile_rpc_policy"]["worker_overhead_mib"], 4403.0
            )

    def test_enabled_uses_allocatable_minus_overhead_and_reserves_consistently(self):
        phone = _phone(
            free_mib=4000,
            total_mib=16000,
            allocatable_mib=12000,
        )
        expected_usable = 12000.0 - 4403.0 - 768.0 - 192.0 - 128.0
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            plan = schedule_layers(
                [phone],
                model_mib=2665.0,
                n_layers=10,
                mode="fastest",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(plan.ok, plan.error)
            device = plan.devices[0]
            self.assertAlmostEqual(device["usable_mib"], expected_usable, places=2)
            self.assertEqual(device["memory_basis_mib"], 12000.0)
            self.assertEqual(device["memory_basis_source"], "allocatable_mib")
            self.assertEqual(device["mobile_worker_overhead_mib"], 4403.0)
            self.assertEqual(
                device["mobile_worker_overhead_source"],
                mobile_rpc_policy.DEFAULT_OVERHEAD_SOURCE,
            )
            self.assertEqual(device["allocatable_mib"], 12000.0)

            summary = memory_accounting.cluster_capacity(
                [phone],
                phone_hosts={"10.0.1.1"},
                online_endpoints={"10.0.1.1:50052"},
            )
            self.assertEqual(len(summary.deployable_endpoints), 1)
            account = summary.deployable_endpoints[0]
            self.assertAlmostEqual(account.allocatable_mib, expected_usable, places=2)
            self.assertAlmostEqual(
                account.reserves.mobile_worker_overhead_mib, 4403.0, places=2
            )
            self.assertEqual(account.memory_basis_source, "allocatable_mib")
            state = summary.as_dict()
            self.assertTrue(state["mobile_rpc_policy"]["enabled"])
            self.assertEqual(state["mobile_worker_overhead_mib"], 4403.0)
            self.assertEqual(state["endpoints"][0]["memory_basis_mib"], 12000.0)

            row = _phone(
                free_mib=4000,
                total_mib=16000,
                allocatable_mib=12000,
                ident="RPC0",
                layers=1,
                split=1,
                layer_range=[0, 1],
            )
            placement = {"tensor_split": "1", "predicted_devices": [row]}
            result = memory_admission.validate_launch_admission(
                argv=_argv("10.0.1.1:50052", "RPC0", "1"),
                devices=[row],
                placement=placement,
                layer_sizes_mib=[2665.0],
                kv_mib=0,
            )
            self.assertTrue(result["ok"])
            evidence = result["devices"][0]
            self.assertAlmostEqual(evidence["usable_mib"], expected_usable, places=2)
            self.assertEqual(evidence["budget_source"], "recomputed_from_allocatable")
            self.assertEqual(
                evidence["reserves_mib"]["mobile_worker_overhead_mib"], 4403.0
            )
            self.assertEqual(evidence["memory_basis_mib"], 12000.0)
            self.assertEqual(evidence["memory_basis_source"], "allocatable_mib")
            self.assertEqual(
                result["mobile_rpc_policy"]["worker_overhead_mib"], 4403.0
            )

            launch_plan = lp.plan_placement(
                lp.PlacementRequest(model_path="/models/qwen.gguf"),
                [
                    lp.PlacementObservation(
                        backend_id="phone",
                        endpoint="10.0.1.1:50052",
                        kind="phone",
                        free_mib=4000.0,
                        allocatable_mib=12000.0,
                        total_mib=16000.0,
                        metadata={"qualified": True, "rpc_compatible": True},
                    )
                ],
                model_weight_mib=2665.0,
                n_layers=1,
                reserve_mib_by_kind={"phone": 768.0 + 192.0 + 128.0},
            )
            slot = launch_plan.slots[0]
            self.assertAlmostEqual(slot.budget_mib, expected_usable, places=2)
            self.assertEqual(
                slot.sample_provenance["memory_basis_source"], "allocatable_mib"
            )
            self.assertEqual(
                slot.sample_provenance["mobile_worker_overhead_mib"], 4403.0
            )
            self.assertEqual(
                launch_plan.sample_provenance["mobile_rpc_policy"][
                    "worker_overhead_mib_by_backend"
                ]["phone"],
                4403.0,
            )

    def test_allocatable_below_overhead_and_free_fails_closed_no_silent_placement(self):
        # Raw free 9000 would have looked large, but explicit allocatable 3500
        # is below the measured overhead and must fail closed.
        phone = _phone(
            free_mib=9000,
            total_mib=16000,
            allocatable_mib=3500,
        )
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            budgets, excluded = build_budgets(
                [phone],
                phone_hosts={"10.0.1.1"},
                online_endpoints={"10.0.1.1:50052"},
            )
        self.assertEqual(budgets, [])
        self.assertEqual(len(excluded), 1)
        self.assertEqual(excluded[0].excluded_code, "no_usable_memory")
        self.assertEqual(excluded[0].memory_basis_mib, 3500.0)
        self.assertEqual(excluded[0].memory_basis_source, "allocatable_mib")
        self.assertEqual(excluded[0].mobile_worker_overhead_mib, 4403.0)

    def test_custom_overhead_env_is_applied_and_recorded(self):
        phone = _phone(
            free_mib=4000,
            total_mib=16000,
            allocatable_mib=12000,
        )
        expected = 12000.0 - 1234.0 - 768.0 - 192.0 - 128.0
        with _env(
            COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1",
            COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB="1234",
        ):
            plan = schedule_layers(
                [phone],
                model_mib=2665.0,
                n_layers=10,
                mode="fastest",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(plan.ok, plan.error)
            self.assertAlmostEqual(plan.devices[0]["usable_mib"], expected, places=2)
            self.assertEqual(plan.devices[0]["mobile_worker_overhead_mib"], 1234.0)
            self.assertEqual(
                plan.devices[0]["mobile_worker_overhead_source"],
                "COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB",
            )
            summary = memory_accounting.cluster_capacity(
                [phone],
                phone_hosts={"10.0.1.1"},
                online_endpoints={"10.0.1.1:50052"},
            )
            state = summary.as_dict()
            self.assertEqual(state["mobile_rpc_policy"]["worker_overhead_mib"], 1234.0)
            self.assertEqual(
                state["mobile_rpc_policy"]["overhead_source"],
                "COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB",
            )
            self.assertAlmostEqual(
                summary.deployable_endpoints[0].allocatable_mib, expected, places=2
            )

    def test_enabled_still_excludes_unqualified_and_mismatched_phones(self):
        candidates = [
            _desktop(),
            _phone(free_mib=12000, total_mib=16000, qualified=True, rpc_compatible=True),
            _phone(
                endpoint="10.0.2.1:50052",
                ident="CAND",
                free_mib=12000,
                total_mib=16000,
                qualified=False,
            ),
            _phone(
                endpoint="10.0.3.1:50052",
                ident="MISM",
                free_mib=12000,
                total_mib=16000,
                rpc_compatible=False,
                probe_error="RPC server version mismatch: 7.0.0",
            ),
        ]
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            plan = schedule_layers(
                candidates,
                model_mib=2000.0,
                n_layers=20,
                mode="collective",
                kv_mib=64,
                min_devices=1,
            )
        self.assertTrue(plan.ok, plan.error)
        by_id = {row["id"]: row for row in plan.excluded}
        self.assertEqual(by_id["CAND"]["code"], "phone_awaiting_qualification")
        self.assertIn("awaiting qualification", by_id["CAND"]["reason"])
        self.assertEqual(by_id["MISM"]["code"], "rpc_protocol_mismatch")
        self.assertEqual(by_id["MISM"]["reason"], "RPC 7 detected · RPC 12 required")
        self.assertEqual(len([row for row in plan.devices if row.get("mobile")]), 1)
        self.assertEqual(plan.qualified_phones, 1)

    def test_enabled_preserves_mandatory_phone_quota(self):
        devices = [
            _desktop(),
            _phone(free_mib=12000, total_mib=16000),
        ]
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            plan = schedule_layers(
                devices,
                model_mib=8566.0,
                n_layers=48,
                mode="collective",
                kv_mib=512,
                min_devices=1,
            )
        self.assertTrue(plan.ok, plan.error)
        self.assertEqual(plan.qualified_phones, 1)
        self.assertEqual(plan.phone_min_layers, 8)
        phone_row = next(row for row in plan.devices if row.get("mobile"))
        self.assertGreaterEqual(phone_row["layers"], 8)
        self.assertGreater(plan.phone_min_layers, 0)

    def test_mdns_and_registry_allocatable_mib_propagation(self):
        item = {"ram_total": None, "ram_free": None}
        mdns = {
            "service_name": "PrivateLM Galaxy._privatelm._tcp.local",
            "ip": "10.0.1.1",
            "worker_id": "worker-s23",
            "ram_mb": 6100,
            "total_ram_mb": 7000,
            "allocatable_mib": 6800,
        }
        peer = {"name": "galaxy-s23", "ip": "10.0.1.1", "os": "android", "mobile": True}
        server._apply_mobile_telemetry(item, peer, mdns, [])
        self.assertEqual(item["allocatable_mib"], 6800.0)
        self.assertEqual(item["allocatable_mib_source"], "mdns")

        registry_row = {
            "device_id": "galaxy-s23",
            "name": "galaxy-s23",
            "agent_state": "ready",
            "stale": False,
            "metrics": {"memory_total_mib": 7000, "memory_available_mib": 6100},
            "allocatable_mib": 6900,
        }
        item2 = {"ram_total": None, "ram_free": None}
        server._apply_mobile_telemetry(item2, peer, mdns, [registry_row])
        self.assertEqual(item2["allocatable_mib"], 6900.0)
        self.assertEqual(item2["allocatable_mib_source"], "worker_registry")

        rows = server._annotate_rpc_device_qualification(
            [
                {
                    "id": "RPC0",
                    "endpoint": "10.0.1.1:50052",
                    "kind": "phone",
                    "total_mib": 7000,
                    "free_mib": 6100,
                }
            ],
            phone_hosts={"10.0.1.1"},
            mdns_by_ip={"10.0.1.1": mdns},
            registry_rows=[],
            failures={},
        )
        self.assertEqual(rows[0]["allocatable_mib"], 6800.0)


if __name__ == "__main__":
    unittest.main()
