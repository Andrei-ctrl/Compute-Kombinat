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
    "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
    "MOBILE_MIN_LAYER_SHARE",
)
DISABLED_CODE = mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE
DISABLED_REASON = mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON


@contextmanager
def _env(**values):
    base = {key: "" for key in ENV_KEYS}
    # Explicit opt-in/kill-switch tests: default helper tests below target the
    # explicit global kill-switch; opt-in values still override it.
    if not any(key in values for key in ("COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED", "MOBILE_RPC_ENABLED")):
        base["COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED"] = "0"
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
        "sustained_qualification": True,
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
    def test_defaults_are_dynamic_enabled_with_measured_overhead_and_evidence(self):
        clean = {key: "" for key in ENV_KEYS}
        with mock.patch.dict(os.environ, clean):
            self.assertTrue(mobile_rpc_policy.mobile_rpc_enabled())
            self.assertEqual(
                mobile_rpc_policy.mobile_worker_overhead_mib(),
                mobile_rpc_policy.DEFAULT_MOBILE_WORKER_OVERHEAD_MIB,
            )
            self.assertAlmostEqual(
                mobile_rpc_policy.mobile_worker_overhead_mib(), 4403.0, places=2
            )
            meta = mobile_rpc_policy.policy_metadata()
            self.assertTrue(meta["enabled"])
            self.assertTrue(meta["dynamic_per_device_admission"])
            self.assertIn("493 MB", meta["overhead_evidence"])
            self.assertIn("~4.3 GiB", meta["overhead_evidence"])
            self.assertEqual(meta["overhead_source"], mobile_rpc_policy.DEFAULT_OVERHEAD_SOURCE)
        with _env():
            self.assertFalse(mobile_rpc_policy.mobile_rpc_enabled())
            meta = mobile_rpc_policy.policy_metadata()
            self.assertFalse(meta["enabled"])
            self.assertEqual(meta["disabled_code"], DISABLED_CODE)
            self.assertEqual(meta["disabled_reason"], DISABLED_REASON)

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
                metadata={"qualified": True, "rpc_compatible": True, "sustained_qualification": True},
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
            state = summary.as_dict()
        self.assertEqual(summary.deployable_endpoints, [])
        self.assertEqual(len(summary.mobile_candidates), 1)
        account = summary.endpoints[0]
        self.assertFalse(account.deployable)
        self.assertEqual(account.excluded_reason, DISABLED_REASON)
        self.assertEqual(account.exclusion, DISABLED_CODE)
        self.assertEqual(account.mobile_worker_overhead_source, mobile_rpc_policy.DEFAULT_OVERHEAD_SOURCE)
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
                    metadata={"qualified": True, "rpc_compatible": True, "sustained_qualification": True},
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
                        metadata={"qualified": True, "rpc_compatible": True, "sustained_qualification": True},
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
        self.assertEqual(excluded[0].excluded_code, mobile_rpc_policy.MOBILE_INSUFFICIENT_MEMORY_CODE)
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



class MobileMinLayerSharePolicyTests(unittest.TestCase):
    def test_default_static_quota_policy_preserved(self):
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            self.assertEqual(lp.phone_quota_percent(1), 15)
            self.assertEqual(lp.phone_quota_percent(2), 15)
            self.assertEqual(lp.phone_quota_percent(3), 10)
            self.assertEqual(
                [lp.phone_minimum_layers(n, 48) for n in range(1, 6)],
                [8, 8, 5, 5, 5],
            )
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(1), 0.15)
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(2), 0.15)
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(3), 0.10)
            self.assertIn(
                "15pct",
                mobile_rpc_policy.mobile_min_layer_share_source(1),
            )
            self.assertIn(
                "10pct",
                mobile_rpc_policy.mobile_min_layer_share_source(3),
            )
            # 40 * 15% is an exact integer boundary and must not round up to 7.
            self.assertEqual(lp.phone_minimum_layers(1, 40), 6)
            self.assertEqual(lp.phone_minimum_layers(1, 41), 7)
            meta = mobile_rpc_policy.policy_metadata()
            self.assertEqual(
                meta["mobile_min_layer_share_default_single_or_pair"], 0.15
            )
            self.assertEqual(meta["mobile_min_layer_share_default_multi"], 0.10)
            self.assertEqual(meta["mobile_min_layer_share_max"], 0.5)
            self.assertIn(
                "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
                meta["mobile_min_layer_share_env_keys"],
            )

    def test_configurable_share_parses_validates_clamps_and_rounds_up(self):
        with _env(COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE="0.25"):
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(1), 0.25)
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(5), 0.25)
            self.assertEqual(
                mobile_rpc_policy.mobile_min_layer_share_source(1),
                "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
            )
            self.assertEqual(lp.phone_quota_percent(1), 25)
            self.assertEqual(lp.phone_minimum_layers(1, 10), 3)  # 2.5 -> 3
            self.assertEqual(lp.phone_minimum_layers(1, 12), 3)  # 3.0 -> 3
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share_layers(1, 10), 3)
        with _env(MOBILE_MIN_LAYER_SHARE="12%"):
            self.assertAlmostEqual(mobile_rpc_policy.mobile_min_layer_share(3), 0.12)
            self.assertEqual(
                mobile_rpc_policy.mobile_min_layer_share_source(3),
                "MOBILE_MIN_LAYER_SHARE",
            )
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share_layers(3, 50), 6)
            self.assertEqual(lp.phone_quota_percent(3), 12)
        with _env(COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE="0.9"):
            # Finite out-of-range values clamp to the safe 0.5 maximum.
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(1), 0.5)
            self.assertIn(
                "clamped",
                mobile_rpc_policy.mobile_min_layer_share_source(1),
            )
        with _env(MOBILE_MIN_LAYER_SHARE="-5%"):
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(1), 0.0)
            self.assertIn(
                "clamped",
                mobile_rpc_policy.mobile_min_layer_share_source(1),
            )
            # Policy helper reports 0 layers for 0 share; planners still enforce
            # at least one layer for every participating qualified phone.
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share_layers(1, 20), 0)
        for bad in ("nan", "inf", "-inf", "abc"):
            with self.subTest(bad=bad), _env(
                COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE=bad
            ):
                self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(1), 0.15)
                self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(3), 0.10)
                source = mobile_rpc_policy.mobile_min_layer_share_source(1)
                self.assertIn("invalid_COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE", source)
                self.assertIn("15pct", source)
        with _env(
            COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE="0.2",
            MOBILE_MIN_LAYER_SHARE="0.4",
        ):
            self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(1), 0.2)

    def test_configurable_share_exposed_in_plan_launch_plan_and_preview(self):
        devices = [
            _desktop(),
            _phone(free_mib=12000, total_mib=16000, allocatable_mib=12000),
        ]
        with _env(
            COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1",
            COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE="0.25",
        ):
            plan = schedule_layers(
                devices,
                model_mib=1000.0,
                n_layers=10,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(plan.ok, plan.error)
            self.assertEqual(plan.phone_min_layers, 3)
            self.assertEqual(plan.phone_quota_percent, 25)
            self.assertEqual(plan.phone_quota_total_layers, 3)
            self.assertEqual(plan.mobile_min_layer_share, 0.25)
            self.assertEqual(
                plan.mobile_min_layer_share_source,
                "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
            )
            payload = plan.as_dict()
            self.assertEqual(payload["mobile_min_layer_share"], 0.25)
            self.assertEqual(
                payload["mobile_min_layer_share_source"],
                "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
            )
            self.assertEqual(
                payload["mobile_rpc_policy"]["mobile_min_layer_share"], 0.25
            )
            self.assertEqual(payload["phone_quota"]["min_layer_share"], 0.25)
            self.assertEqual(
                payload["phone_quota"]["min_layer_share_source"],
                "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
            )
            phone_row = next(row for row in plan.devices if row.get("mobile"))
            self.assertGreaterEqual(phone_row["layers"], 3)
            self.assertEqual(phone_row["phone_min_layers"], 3)
            self.assertEqual(phone_row["mobile_min_layer_share"], 0.25)

            launch_plan = lp.plan_placement(
                lp.PlacementRequest(
                    model_path="/models/qwen.gguf",
                    schedule_mode="collective",
                ),
                [
                    lp.PlacementObservation(
                        backend_id="desktop",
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
                        allocatable_mib=12000.0,
                        total_mib=16000.0,
                        metadata={"qualified": True, "rpc_compatible": True, "sustained_qualification": True},
                    ),
                ],
                model_weight_mib=1000.0,
                n_layers=10,
                reserve_mib_by_kind={"phone": 768.0 + 192.0 + 128.0},
            )
            phone_slot = next(slot for slot in launch_plan.slots if slot.kind == "phone")
            self.assertGreaterEqual(phone_slot.layers, 3)
            self.assertEqual(
                launch_plan.sample_provenance["mobile_min_layer_share"], 0.25
            )
            self.assertEqual(
                launch_plan.sample_provenance["mobile_min_layer_share_source"],
                "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
            )
            self.assertEqual(
                launch_plan.sample_provenance["mobile_rpc_policy"][
                    "mobile_min_layer_share"
                ],
                0.25,
            )

            preview_plan = distributed.estimate_placement(
                [dict(row) for row in devices],
                1000.0,
                2048,
                1_000_000_000,
                None,
                mode="collective",
                n_layers=10,
                kv_mib=0.0,
                min_devices=1,
            )
            self.assertTrue(preview_plan["ok"], preview_plan.get("error"))
            self.assertEqual(preview_plan["mobile_min_layer_share"], 0.25)
            self.assertEqual(
                preview_plan["mobile_min_layer_share_source"],
                "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
            )
            preview = distributed.build_placement_preview(
                "/tmp/does-not-exist-mobile-policy.gguf",
                rpc_devices=[dict(row) for row in devices],
                mode="collective",
                phone_hosts={"10.0.1.1"},
            )
            self.assertFalse(preview["ok"])
            self.assertEqual(preview["mobile_min_layer_share"], 0.25)
            self.assertEqual(
                preview["mobile_min_layer_share_source"],
                "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
            )
            self.assertEqual(
                preview["mobile_rpc_policy"]["mobile_min_layer_share_source"],
                "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
            )

    def test_configured_zero_share_never_assigns_zero_layers(self):
        devices = [
            _desktop(),
            _phone(free_mib=12000, total_mib=16000),
        ]
        with _env(
            COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1",
            COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE="0",
        ):
            plan = schedule_layers(
                devices,
                model_mib=1000.0,
                n_layers=10,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(plan.ok, plan.error)
            self.assertEqual(plan.phone_min_layers, 1)
            self.assertEqual(plan.phone_quota_percent, 0)
            self.assertEqual(plan.mobile_min_layer_share, 0.0)
            self.assertTrue(all(row["layers"] >= 1 for row in plan.devices))
            phone = next(row for row in plan.devices if row.get("mobile"))
            self.assertGreaterEqual(phone["layers"], 1)

            obs = [
                lp.PlacementObservation(
                    backend_id="desktop",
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
                    allocatable_mib=12000.0,
                    total_mib=16000.0,
                    metadata={"qualified": True, "rpc_compatible": True, "sustained_qualification": True},
                ),
            ]
            launch_plan = lp.plan_placement(
                lp.PlacementRequest(
                    model_path="/models/qwen.gguf",
                    schedule_mode="collective",
                ),
                obs,
                model_weight_mib=1000.0,
                n_layers=10,
                reserve_mib_by_kind={"phone": 1088.0},
            )
            self.assertTrue(all(slot.layers >= 1 for slot in launch_plan.slots))
            phone_slot = next(slot for slot in launch_plan.slots if slot.kind == "phone")
            self.assertGreaterEqual(phone_slot.layers, 1)

    def test_min_share_infeasible_cases_fail_closed_with_reason_and_no_devices(self):
        with _env(
            COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1",
            COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE="0.5",
        ):
            # Too few layers for 5 phones x ceil(50% of 4) = 10 required.
            phones = [_phone(endpoint=f"10.0.{i}.1:50052", ident=f"P{i}") for i in range(1, 6)]
            too_few = schedule_layers(
                phones,
                model_mib=400.0,
                n_layers=4,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertFalse(too_few.ok)
            self.assertEqual(too_few.devices, [])
            self.assertIn("Mandatory phone layer quota exceeds model layers", too_few.error)
            self.assertIn("10 required", too_few.error)
            self.assertIn("4 deployable", too_few.error)
            self.assertIn("COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE", too_few.error)
            self.assertIn("min share source", too_few.error)
            self.assertNotIn(0, [row.get("layers", 0) for row in too_few.devices])

            # Quota consumes all layers, leaving no layer for the desktop.
            no_desktop = schedule_layers(
                [_desktop(), _phone(ident="A"), _phone(endpoint="10.0.2.1:50052", ident="B")],
                model_mib=100.0,
                n_layers=2,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertFalse(no_desktop.ok)
            self.assertEqual(no_desktop.devices, [])
            self.assertIn("leaves no layer for desktop/Linux workers", no_desktop.error)
            self.assertIn("2 required of 2 available", no_desktop.error)
            self.assertIn("0 layer(s) for desktop", no_desktop.error)
            self.assertIn("COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE", no_desktop.error)

            # Phone memory cannot hold 50% of a 5000 MiB / 10-layer model.
            deficit = schedule_layers(
                [
                    _desktop(),
                    _phone(
                        free_mib=7500,
                        total_mib=8000,
                        allocatable_mib=7500,
                    ),
                ],
                model_mib=5000.0,
                n_layers=10,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertFalse(deficit.ok)
            self.assertEqual(deficit.devices, [])
            self.assertIn("Phone layer quota memory deficit", deficit.error)
            self.assertIn("requires at least 5 layer(s)", deficit.error)
            self.assertIn("4403", deficit.error)
            self.assertIn("overhead", deficit.error.lower())
            self.assertIn("minimum weight", deficit.error)
            self.assertIn("shortfall", deficit.error)
            self.assertIn("50% min share source", deficit.error)
            self.assertIn("COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE", deficit.error)
            self.assertIn("10 layer(s) available", deficit.error)

            # Launch planner fails closed with the same required/available
            # layers+memory and min-share source semantics.
            with self.assertRaises(lp.PlacementPlanningError) as raised:
                lp.plan_placement(
                    lp.PlacementRequest(
                        model_path="/models/qwen.gguf",
                        schedule_mode="collective",
                    ),
                    [
                        lp.PlacementObservation(
                            backend_id="desktop",
                            endpoint="10.0.0.1:50052",
                            kind="server-cpu",
                            free_mib=24000.0,
                            total_mib=32000.0,
                        ),
                        lp.PlacementObservation(
                            backend_id="phone",
                            endpoint="10.0.1.1:50052",
                            kind="phone",
                            free_mib=7000.0,
                            allocatable_mib=7000.0,
                            total_mib=8000.0,
                            metadata={"qualified": True, "rpc_compatible": True, "sustained_qualification": True},
                        ),
                    ],
                    model_weight_mib=5000.0,
                    n_layers=10,
                    reserve_mib_by_kind={"phone": 1088.0},
                )
            message = str(raised.exception)
            self.assertIn("phone quota memory deficit", message)
            self.assertIn("requires at least 5 layer(s)", message)
            self.assertIn("2500.0 MiB", message)
            self.assertIn("1509.0 MiB", message)
            self.assertIn("50% min share", message)
            self.assertIn("COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE", message)
            self.assertIn("10 available layer(s)", message)
            self.assertIn("4403", message)
            self.assertIn("overhead", message.lower())

    def test_overhead_excluded_qualified_phone_is_excluded_independently_with_desktop(self):
        desktop = _desktop()
        phone = _phone(
            free_mib=9000,
            total_mib=16000,
            allocatable_mib=5000,  # below measured overhead + reserves
        )
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            plan = schedule_layers(
                [desktop, phone],
                model_mib=1000.0,
                n_layers=10,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(plan.ok, plan.error)
            self.assertEqual([row["endpoint"] for row in plan.devices], [desktop["endpoint"]])
            self.assertEqual(plan.qualified_phones, 0)
            excluded = next(row for row in plan.excluded if row["mobile"])
            self.assertEqual(
                excluded["code"],
                mobile_rpc_policy.MOBILE_INSUFFICIENT_MEMORY_CODE,
            )
            self.assertIn("insufficient allocatable memory", excluded["reason"])
            self.assertEqual(excluded["memory_basis_source"], "allocatable_mib")
            self.assertEqual(excluded["memory_basis_mib"], 5000.0)
            self.assertEqual(excluded["mobile_worker_overhead_mib"], 4403.0)
            self.assertGreater(excluded["deficit_mib"], 0.0)

    def test_allocatable_mib_preferred_over_raw_free_across_planner_capacity_admission(self):
        model_mib = 1000.0
        n_layers = 10
        # allocatable 5000 fails while raw free 7000/allocatable 8000 succeeds.
        fail_phone = _phone(
            endpoint="10.0.1.1:50052",
            free_mib=7000,
            total_mib=16000,
            allocatable_mib=5000,
        )
        ok_phone = _phone(
            endpoint="10.0.1.1:50052",
            free_mib=4000,
            total_mib=16000,
            allocatable_mib=8000,
        )
        expected_usable = 8000.0 - 4403.0 - 768.0 - 192.0 - 128.0  # 2509 MiB
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            failed_plan = schedule_layers(
                [fail_phone],
                model_mib=model_mib,
                n_layers=n_layers,
                mode="fastest",
                kv_mib=0,
                min_devices=1,
            )
            self.assertFalse(failed_plan.ok)
            self.assertEqual(failed_plan.devices, [])
            self.assertIn("4403", failed_plan.error)
            self.assertIn("overhead", failed_plan.error.lower())
            failed_summary = memory_accounting.cluster_capacity(
                [fail_phone],
                phone_hosts={"10.0.1.1"},
                online_endpoints={"10.0.1.1:50052"},
            )
            self.assertEqual(failed_summary.deployable_endpoints, [])
            self.assertEqual(failed_summary.allocatable_mib, 0.0)
            failed_account = failed_summary.endpoints[0]
            self.assertFalse(failed_account.deployable)
            self.assertEqual(failed_account.memory_basis_mib, 5000.0)
            self.assertEqual(failed_account.memory_basis_source, "allocatable_mib")
            self.assertEqual(failed_account.exclusion, mobile_rpc_policy.MOBILE_INSUFFICIENT_MEMORY_CODE)
            self.assertIn("4403", failed_account.excluded_reason)
            fail_row = dict(fail_phone)
            fail_row.update(
                id="RPC0", layers=1, split=1, layer_range=[0, 1]
            )
            with self.assertRaises(memory_admission.AdmissionError) as failed_ad:
                memory_admission.validate_launch_admission(
                    argv=_argv("10.0.1.1:50052", "RPC0", "1"),
                    devices=[fail_row],
                    placement={"tensor_split": "1", "predicted_devices": [fail_row]},
                    layer_sizes_mib=[model_mib],
                    kv_mib=0,
                )
            fail_deficit = failed_ad.exception.deficits[0]
            self.assertEqual(fail_deficit["memory_basis_mib"], 5000.0)
            self.assertEqual(fail_deficit["memory_basis_source"], "allocatable_mib")
            self.assertEqual(
                fail_deficit["reserves_mib"]["mobile_worker_overhead_mib"], 4403.0
            )
            self.assertAlmostEqual(fail_deficit["usable_mib"], 0.0, places=2)

            ok_plan = schedule_layers(
                [ok_phone],
                model_mib=model_mib,
                n_layers=n_layers,
                mode="fastest",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(ok_plan.ok, ok_plan.error)
            device = ok_plan.devices[0]
            self.assertAlmostEqual(device["usable_mib"], expected_usable, places=2)
            self.assertEqual(device["memory_basis_mib"], 8000.0)
            self.assertEqual(device["memory_basis_source"], "allocatable_mib")
            self.assertEqual(device["allocatable_mib"], 8000.0)
            ok_summary = memory_accounting.cluster_capacity(
                [ok_phone],
                phone_hosts={"10.0.1.1"},
                online_endpoints={"10.0.1.1:50052"},
            )
            self.assertEqual(len(ok_summary.deployable_endpoints), 1)
            account = ok_summary.deployable_endpoints[0]
            self.assertAlmostEqual(account.allocatable_mib, expected_usable, places=2)
            self.assertEqual(account.memory_basis_mib, 8000.0)
            self.assertEqual(account.memory_basis_source, "allocatable_mib")
            self.assertAlmostEqual(
                account.reserves.mobile_worker_overhead_mib, 4403.0, places=2
            )
            ok_row = dict(ok_phone)
            ok_row.update(
                id="RPC0", layers=1, split=1, layer_range=[0, 1]
            )
            admitted = memory_admission.validate_launch_admission(
                argv=_argv("10.0.1.1:50052", "RPC0", "1"),
                devices=[ok_row],
                placement={"tensor_split": "1", "predicted_devices": [ok_row]},
                layer_sizes_mib=[model_mib],
                kv_mib=0,
            )
            self.assertTrue(admitted["ok"])
            evidence = admitted["devices"][0]
            self.assertAlmostEqual(evidence["usable_mib"], expected_usable, places=2)
            self.assertEqual(evidence["memory_basis_mib"], 8000.0)
            self.assertEqual(evidence["memory_basis_source"], "allocatable_mib")
            self.assertEqual(
                evidence["reserves_mib"]["mobile_worker_overhead_mib"], 4403.0
            )

            obs_fail = lp.PlacementObservation(
                backend_id="phone",
                endpoint="10.0.1.1:50052",
                kind="phone",
                free_mib=7000.0,
                allocatable_mib=5000.0,
                total_mib=16000.0,
                metadata={"qualified": True, "rpc_compatible": True, "sustained_qualification": True},
            )
            with self.assertRaises(lp.PlacementPlanningError) as raised:
                lp.plan_placement(
                    lp.PlacementRequest(model_path="/models/qwen.gguf"),
                    [obs_fail],
                    model_weight_mib=model_mib,
                    n_layers=n_layers,
                )
            self.assertIn("allocatable_mib 5000 MiB", str(raised.exception))
            self.assertIn("4403", str(raised.exception))
            self.assertIn("overhead", str(raised.exception).lower())

            obs_ok = lp.PlacementObservation(
                backend_id="phone",
                endpoint="10.0.1.1:50052",
                kind="phone",
                free_mib=4000.0,
                allocatable_mib=8000.0,
                total_mib=16000.0,
                metadata={"qualified": True, "rpc_compatible": True, "sustained_qualification": True},
            )
            planned = lp.plan_placement(
                lp.PlacementRequest(model_path="/models/qwen.gguf"),
                [obs_ok],
                model_weight_mib=model_mib,
                n_layers=n_layers,
            )
            slot = planned.slots[0]
            self.assertAlmostEqual(slot.budget_mib, expected_usable, places=2)
            self.assertEqual(
                slot.sample_provenance["memory_basis_source"], "allocatable_mib"
            )
            self.assertEqual(
                slot.sample_provenance["mobile_worker_overhead_mib"], 4403.0
            )

    def test_overhead_reserve_formula_consistent_and_not_double_subtracted(self):
        phone = _phone(
            free_mib=4000,
            total_mib=16000,
            allocatable_mib=9000,
        )
        custom_overhead = 2000.0
        expected = 9000.0 - custom_overhead - 768.0 - 192.0 - 128.0
        with _env(
            COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1",
            COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB=str(int(custom_overhead)),
        ):
            plan = schedule_layers(
                [phone],
                model_mib=1000.0,
                n_layers=10,
                mode="fastest",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(plan.ok, plan.error)
            self.assertAlmostEqual(plan.devices[0]["usable_mib"], expected, places=2)
            summary = memory_accounting.cluster_capacity(
                [phone],
                phone_hosts={"10.0.1.1"},
                online_endpoints={"10.0.1.1:50052"},
            )
            account = summary.deployable_endpoints[0]
            self.assertAlmostEqual(account.allocatable_mib, expected, places=2)
            self.assertAlmostEqual(
                account.reserves.mobile_worker_overhead_mib, custom_overhead, places=2
            )
            row = dict(phone)
            row.update(id="RPC0", layers=1, split=1, layer_range=[0, 1])
            admitted = memory_admission.validate_launch_admission(
                argv=_argv("10.0.1.1:50052", "RPC0", "1"),
                devices=[row],
                placement={"tensor_split": "1", "predicted_devices": [row]},
                layer_sizes_mib=[1000.0],
                kv_mib=0,
            )
            evidence = admitted["devices"][0]
            self.assertAlmostEqual(evidence["usable_mib"], expected, places=2)
            self.assertAlmostEqual(
                evidence["reserves_mib"]["mobile_worker_overhead_mib"],
                custom_overhead,
                places=2,
            )
            self.assertAlmostEqual(
                evidence["reserves_mib"]["reserves_total_mib"],
                custom_overhead + 768.0 + 192.0 + 128.0,
                places=2,
            )
            planned = lp.plan_placement(
                lp.PlacementRequest(model_path="/models/qwen.gguf"),
                [
                    lp.PlacementObservation(
                        backend_id="phone",
                        endpoint="10.0.1.1:50052",
                        kind="phone",
                        free_mib=4000.0,
                        allocatable_mib=9000.0,
                        total_mib=16000.0,
                        metadata={"qualified": True, "rpc_compatible": True, "sustained_qualification": True},
                    )
                ],
                model_weight_mib=1000.0,
                n_layers=10,
            )
            slot = planned.slots[0]
            self.assertAlmostEqual(slot.budget_mib, expected, places=2)
            self.assertEqual(
                slot.sample_provenance["mobile_worker_overhead_mib"], custom_overhead
            )

            # Admission recomputes the per-device contract budget from explicit
            # allocatable telemetry (never trusts a stale precomputed number
            # without evidence) and subtracts overhead exactly once.
            precomputed = {
                "id": "RPC0",
                "endpoint": "10.0.1.1:50052",
                "total_mib": 16000,
                "free_mib": 4000,
                "allocatable_mib": 9000,
                "kind": "phone",
                "platform": "android",
                "qualified": True,
                "rpc_compatible": True,
                "usable_mib": expected,
                "weight_budget_mib": expected,
                "layers": 1,
                "split": 1,
                "layer_range": [0, 1],
            }
            pre_admitted = memory_admission.validate_launch_admission(
                argv=_argv("10.0.1.1:50052", "RPC0", "1"),
                devices=[precomputed],
                placement={
                    "tensor_split": "1",
                    "predicted_devices": [precomputed],
                },
                layer_sizes_mib=[1000.0],
                kv_mib=0,
            )
            pre_evidence = pre_admitted["devices"][0]
            self.assertAlmostEqual(pre_evidence["usable_mib"], expected, places=2)
            self.assertEqual(pre_evidence["budget_source"], "recomputed_from_allocatable")
            self.assertEqual(
                pre_evidence["reserves_mib"]["mobile_worker_overhead_mib"],
                custom_overhead,
            )

    def test_unified_phone_pool_counted_once_consistently_in_planner_capacity_admission(self):
        rows = [
            _phone(
                endpoint="100.1.1.1:50052",
                ident="P1",
                free_mib=7000,
                total_mib=8000,
                allocatable_mib=7000,
                shared_group="unified:100.1.1.1",
            ),
            _phone(
                endpoint="100.1.1.1:50053",
                ident="P2",
                free_mib=7000,
                total_mib=8000,
                allocatable_mib=7000,
                shared_group="unified:100.1.1.1",
            ),
        ]
        pool_usable = 7000.0 - 768.0 - 2 * (192.0 + 128.0) - 4403.0
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            too_big = schedule_layers(
                [dict(row) for row in rows],
                model_mib=1400.0,
                n_layers=4,
                mode="collective",
                kv_mib=0,
                phone_hosts={"100.1.1.1"},
                min_devices=1,
            )
            self.assertFalse(too_big.ok)
            self.assertEqual(too_big.devices, [])
            self.assertIn("4403", too_big.error)
            self.assertIn("overhead", too_big.error.lower())

            fits = schedule_layers(
                [dict(row) for row in rows],
                model_mib=1000.0,
                n_layers=4,
                mode="collective",
                kv_mib=0,
                phone_hosts={"100.1.1.1"},
                min_devices=1,
            )
            self.assertTrue(fits.ok, fits.error)
            self.assertAlmostEqual(
                sum(row["usable_mib"] for row in fits.devices),
                pool_usable,
                places=2,
            )
            self.assertTrue(all(row["layers"] >= 1 for row in fits.devices))

            summary = memory_accounting.cluster_capacity(
                [dict(row) for row in rows],
                phone_hosts={"100.1.1.1"},
                online_endpoints={"100.1.1.1:50052", "100.1.1.1:50053"},
            )
            self.assertAlmostEqual(summary.allocatable_mib, pool_usable, places=2)
            self.assertAlmostEqual(summary.allocatable_mib, pool_usable, places=2)
            state = summary.as_dict()
            self.assertEqual(state["mobile_worker_overhead_mib"], 4403.0)
            self.assertEqual(state["safety_reserve_mib"], 768.0)

            admission_rows = []
            for index, row in enumerate(rows):
                item = dict(row)
                item.update(
                    id=f"RPC{index}",
                    layers=1,
                    split=1,
                    layer_range=[index, index + 1],
                )
                admission_rows.append(item)
            placement = {
                "tensor_split": "1,1",
                "predicted_devices": admission_rows,
            }
            argv = _argv(
                "100.1.1.1:50052,100.1.1.1:50053", "RPC0,RPC1", "1,1"
            )
            with self.assertRaises(memory_admission.AdmissionError) as raised:
                memory_admission.validate_launch_admission(
                    argv=argv,
                    devices=admission_rows,
                    placement=placement,
                    layer_sizes_mib=[700.0, 700.0],
                    kv_mib=0,
                    phone_hosts={"100.1.1.1"},
                )
            self.assertEqual(raised.exception.code, "capacity_deficit")
            shared_deficit = next(
                row for row in raised.exception.deficits if row.get("shared_pool")
            )
            self.assertAlmostEqual(shared_deficit["usable_mib"], pool_usable, places=2)
            self.assertEqual(
                shared_deficit["reserves_mib"]["mobile_worker_overhead_mib"], 4403.0
            )
            admitted = memory_admission.validate_launch_admission(
                argv=argv,
                devices=admission_rows,
                placement=placement,
                layer_sizes_mib=[500.0, 500.0],
                kv_mib=0,
                phone_hosts={"100.1.1.1"},
            )
            self.assertTrue(admitted["ok"])

    def test_admission_rejects_phone_below_mandatory_min_share(self):
        desktop = _desktop(ident="RPC0", layers=9, split=9, layer_range=[0, 9])
        phone = _phone(
            free_mib=12000,
            total_mib=16000,
            allocatable_mib=12000,
            ident="RPC1",
            layers=1,
            split=1,
            layer_range=[9, 10],
        )
        placement = {"tensor_split": "9,1", "predicted_devices": [desktop, phone]}
        with _env(COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1"):
            with self.assertRaises(memory_admission.AdmissionError) as raised:
                memory_admission.validate_launch_admission(
                    argv=_argv(
                        "10.0.0.1:50052,10.0.1.1:50052",
                        "RPC0,RPC1",
                        "9,1",
                    ),
                    devices=[desktop, phone],
                    placement=placement,
                    layer_sizes_mib=[100.0] * 10,
                    kv_mib=0,
                )
        exc = raised.exception
        self.assertEqual(exc.code, "phone_layer_quota")
        self.assertIn("requires at least 2 layer(s)", str(exc))
        self.assertIn("assigned 1 of 10 available layer(s)", str(exc))
        self.assertIn("15% min share source", str(exc))
        self.assertIn("4403 MiB", str(exc))
        self.assertIn("overhead", str(exc).lower())
        deficit = exc.deficits[0]
        self.assertEqual(deficit["required_layers"], 2)
        self.assertEqual(deficit["assigned_layers"], 1)
        self.assertEqual(deficit["available_layers"], 10)
        self.assertEqual(deficit["memory_basis_mib"], 12000.0)
        self.assertEqual(deficit["memory_basis_source"], "allocatable_mib")
        self.assertEqual(
            exc.evidence["mobile_min_layer_share_source"],
            "default_policy_1_2_phones_15pct",
        )

    def test_unqualified_mismatch_excluded_with_custom_share_and_gate_disabled_excludes_regardless(self):
        with _env(
            COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="1",
            COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE="0.5",
        ):
            plan = schedule_layers(
                [
                    _desktop(),
                    _phone(free_mib=12000, total_mib=16000),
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
                ],
                model_mib=1000.0,
                n_layers=10,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
        self.assertTrue(plan.ok, plan.error)
        self.assertEqual(plan.qualified_phones, 1)
        self.assertEqual(plan.phone_min_layers, 5)
        by_id = {row["id"]: row for row in plan.excluded}
        self.assertEqual(by_id["CAND"]["code"], "phone_awaiting_qualification")
        self.assertEqual(by_id["MISM"]["code"], "rpc_protocol_mismatch")
        self.assertEqual(
            len([row for row in plan.devices if row.get("mobile")]), 1
        )

        # Gate disabled still excludes every phone regardless of configured share.
        with _env(
            COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED="0",
            COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE="0.5",
        ):
            disabled = schedule_layers(
                [_desktop(), _phone(free_mib=12000, total_mib=16000)],
                model_mib=1000.0,
                n_layers=10,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(disabled.ok, disabled.error)
            self.assertEqual(
                [row["endpoint"] for row in disabled.devices],
                ["10.0.0.1:50052"],
            )
            self.assertEqual(disabled.devices[0]["layers"], 10)
            self.assertEqual(disabled.qualified_phones, 0)
            self.assertEqual(disabled.phone_min_layers, 0)
            self.assertEqual(disabled.mobile_min_layer_share, 0.0)
            excluded = next(row for row in disabled.excluded if row["mobile"])
            self.assertEqual(excluded["code"], DISABLED_CODE)
            self.assertEqual(excluded["reason"], DISABLED_REASON)
            payload = disabled.as_dict()
            self.assertEqual(
                payload["phone_quota"]["min_layers_per_phone"], 0
            )
            self.assertFalse(payload["mobile_rpc_policy"]["enabled"])


if __name__ == "__main__":
    unittest.main()
