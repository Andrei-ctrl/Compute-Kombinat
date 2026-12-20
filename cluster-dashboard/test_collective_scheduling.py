#!/usr/bin/env python3
"""Phase 3.2-3.4 collective profile, phone quota and lifecycle tests."""

from __future__ import annotations

from contextlib import contextmanager
import itertools
import os
import types
import unittest
from unittest import mock

import core_profile
import distributed
import launch_plan as lp
import membership_policy as mp
import memory_accounting
import server
from layer_split import schedule_layers
import worker_states


@contextmanager
def _mobile_rpc_enabled(*, overhead_mib=None):
    updates = {"COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "1"}
    if overhead_mib is not None:
        updates["COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB"] = str(overhead_mib)
    with mock.patch.dict(os.environ, updates):
        yield


def _device(endpoint, total, free, ident="RPC0", **extra):
    row = {
        "id": ident,
        "endpoint": endpoint,
        "total_mib": total,
        "free_mib": free,
    }
    row.update(extra)
    return row


def _qualified_phone(index, *, free=12000, total=16000, **extra):
    row = _device(
        f"10.0.{index}.1:50052",
        total,
        free,
        f"P{index}",
        kind="phone",
        device_key=f"phone|{index}",
        platform="android",
        qualified=True,
        rpc_compatible=True,
        sustained_qualification=True,
    )
    row.update(extra)
    return row


class PhoneQuotaSchedulingTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(
            os.environ, {"COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "1"}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_quota_math_for_one_to_five_qualified_phones(self):
        self.assertEqual(
            [lp.phone_minimum_layers(n, 48) for n in range(1, 6)],
            [8, 8, 5, 5, 5],
        )
        self.assertEqual(
            [lp.phone_minimum_layers(n, 40) for n in range(1, 6)],
            [6, 6, 4, 4, 4],
        )
        self.assertEqual(
            [lp.phone_quota_percent(n) for n in range(1, 6)],
            [15, 15, 10, 10, 10],
        )
        self.assertEqual(lp.phone_minimum_layers(0, 48), 0)
        self.assertEqual(lp.phone_minimum_layers(1, 0), 0)

    def test_qwen14b_48_layers_illustrative_allocations_for_1_to_5_phones(self):
        n_layers = 48
        model_mib = 8566.0
        for phone_count in range(1, 6):
            with self.subTest(phones=phone_count):
                devices = [
                    _device(
                        "10.0.0.1:50052",
                        32000,
                        24000,
                        "PC",
                        kind="server-cpu",
                        device_key="server|cpu",
                    )
                ]
                devices.extend(
                    _qualified_phone(i) for i in range(1, phone_count + 1)
                )
                plan = schedule_layers(
                    devices,
                    model_mib=model_mib,
                    n_layers=n_layers,
                    mode="collective",
                    kv_mib=512,
                    min_devices=1,
                )
                self.assertTrue(plan.ok, plan.error)
                self.assertEqual(plan.mode, "collective")
                self.assertEqual(plan.qualified_phones, phone_count)
                minimum = lp.phone_minimum_layers(phone_count, n_layers)
                self.assertEqual(plan.phone_min_layers, minimum)
                phones = [row for row in plan.devices if row.get("mobile")]
                desktops = [row for row in plan.devices if not row.get("mobile")]
                self.assertEqual(len(phones), phone_count)
                self.assertGreaterEqual(len(desktops), 1)
                for phone in phones:
                    self.assertGreaterEqual(phone["layers"], minimum)
                    self.assertGreaterEqual(phone["planned_layers"], minimum)
                    self.assertTrue(phone["qualified"])
                    self.assertEqual(phone["status"], "Available")
                    self.assertIn("memory_used_mib", phone)
                    self.assertIn("memory_available_mib", phone)
                    self.assertIn("protocol", phone)
                self.assertGreaterEqual(desktops[0]["layers"], 1)
                # Ranges/splits remain contiguous and sum exactly.
                cursor = 0
                for row in plan.devices:
                    self.assertEqual(row["layer_range"][0], cursor)
                    self.assertEqual(
                        row["layer_range"][1] - row["layer_range"][0],
                        row["layers"],
                    )
                    self.assertEqual(row["split"], row["layers"])
                    cursor = row["layer_range"][1]
                self.assertEqual(cursor, n_layers)
                self.assertEqual(
                    sum(row["layers"] for row in plan.devices), n_layers
                )
                self.assertEqual(plan.tensor_split, ",".join(
                    str(row["split"]) for row in plan.devices
                ))

    def test_qwen35_40_trunk_layers_illustrative_allocations_for_1_to_5_phones(self):
        n_layers = 40
        model_mib = 16000.0
        for phone_count in range(1, 6):
            with self.subTest(phones=phone_count):
                devices = [
                    _device(
                        "10.0.0.1:50052",
                        40000,
                        30000,
                        "PC",
                        kind="server-cpu",
                        device_key="server|cpu",
                    )
                ]
                devices.extend(
                    _qualified_phone(i, free=12000)
                    for i in range(1, phone_count + 1)
                )
                plan = schedule_layers(
                    devices,
                    model_mib=model_mib,
                    n_layers=n_layers,
                    mode="collective",
                    kv_mib=512,
                    min_devices=1,
                )
                self.assertTrue(plan.ok, plan.error)
                minimum = lp.phone_minimum_layers(phone_count, n_layers)
                self.assertEqual(plan.phone_min_layers, minimum)
                phones = [row for row in plan.devices if row.get("mobile")]
                self.assertEqual(len(phones), phone_count)
                for phone in phones:
                    self.assertGreaterEqual(phone["layers"], minimum)
                desktops = [row for row in plan.devices if not row.get("mobile")]
                self.assertGreaterEqual(desktops[0]["layers"], 1)
                self.assertEqual(sum(row["layers"] for row in plan.devices), n_layers)

    def test_optimizer_may_assign_above_mandatory_phone_minimum(self):
        devices = [
            _device(
                "10.0.0.1:50052",
                32000,
                24000,
                "PC",
                kind="server-cpu",
                device_key="server|cpu",
            ),
            _qualified_phone(1, sustained_qualification=True),
        ]
        plan = schedule_layers(
            devices,
            model_mib=8566.0,
            n_layers=48,
            mode="collective",
            kv_mib=512,
            min_devices=1,
        )
        self.assertTrue(plan.ok, plan.error)
        phone = next(row for row in plan.devices if row["mobile"])
        self.assertGreaterEqual(phone["layers"], plan.phone_min_layers)
        self.assertGreater(phone["layers"], plan.phone_min_layers)

    def test_unqualified_and_protocol_mismatch_phones_are_excluded(self):
        devices = [
            _device(
                "10.0.0.1:50052",
                32000,
                24000,
                "PC",
                kind="server-cpu",
            ),
            _device(
                "10.0.2.1:50052",
                8000,
                7000,
                "CAND",
                kind="phone",
                platform="android",
                qualified=False,
            ),
            _device(
                "10.0.2.2:50052",
                8000,
                7000,
                "CAND2",
                kind="phone",
                platform="android",
                device_state="candidate",
            ),
            _device(
                "10.0.2.3:50052",
                8000,
                7000,
                "MISM",
                kind="phone",
                platform="android",
                rpc_compatible=False,
                probe_error="RPC server version mismatch: 7.0.0",
            ),
        ]
        plan = schedule_layers(
            devices,
            model_mib=2000.0,
            n_layers=20,
            mode="collective",
            kv_mib=64,
            min_devices=1,
        )
        self.assertTrue(plan.ok, plan.error)
        self.assertFalse(any(row.get("mobile") for row in plan.devices))
        self.assertEqual(plan.qualified_phones, 0)
        by_id = {row["id"]: row for row in plan.excluded}
        self.assertEqual(by_id["CAND"]["code"], "phone_awaiting_qualification")
        self.assertIn("awaiting qualification", by_id["CAND"]["reason"])
        self.assertEqual(by_id["CAND2"]["code"], "phone_awaiting_qualification")
        self.assertEqual(by_id["MISM"]["code"], "rpc_protocol_mismatch")
        self.assertEqual(by_id["MISM"]["reason"], "RPC 7 detected · RPC 12 required")

    def test_phone_memory_deficit_fails_with_actionable_error(self):
        devices = [
            _device(
                "10.0.0.1:50052",
                32000,
                24000,
                "PC",
                kind="server-cpu",
            ),
            _qualified_phone(1, free=6000),
        ]
        plan = schedule_layers(
            devices,
            model_mib=8566.0,
            n_layers=48,
            mode="collective",
            kv_mib=512,
            min_devices=1,
        )
        self.assertFalse(plan.ok)
        self.assertIn("Phone layer quota memory deficit", plan.error)
        self.assertIn("requires at least 8 layer(s)", plan.error)
        self.assertIn("shortfall", plan.error)
        self.assertIn("Free memory", plan.error)

    def test_phone_quota_exceeding_layers_or_desktop_share_fails(self):
        # 5 phones x 10% rounded up = 5 layers leaves no desktop layer in 5.
        devices = [_device("10.0.0.1:50052", 16000, 12000, "PC", kind="server-cpu")]
        devices.extend(_qualified_phone(i) for i in range(1, 6))
        plan = schedule_layers(
            devices,
            model_mib=500.0,
            n_layers=5,
            mode="collective",
            kv_mib=32,
            min_devices=1,
        )
        self.assertFalse(plan.ok)
        self.assertIn("quota", plan.error.lower())
        # 5 phones x 1 layer = 5 > 4 layers.
        tiny = schedule_layers(
            devices,
            model_mib=400.0,
            n_layers=4,
            mode="collective",
            kv_mib=32,
            min_devices=1,
        )
        self.assertFalse(tiny.ok)
        self.assertIn("Mandatory phone layer quota exceeds", tiny.error)

    def test_insufficient_other_memory_deficit_is_unchanged(self):
        plan = schedule_layers(
            [_device("10.0.0.1:1", 16000, 500, "A", kind="server-cpu")],
            model_mib=5000,
            n_layers=10,
            min_devices=1,
            kv_mib=32,
        )
        self.assertFalse(plan.ok)
        self.assertIn("Need", plan.error)

    def test_collective_includes_all_qualified_machines_while_express_optimizes_speed(self):
        devices = [
            _device("10.0.0.1:50052", 32000, 24000, "fast", kind="server-cpu", device_key="fast"),
            _device("10.0.0.2:50052", 32000, 24000, "slow", kind="pc-cpu", device_key="slow"),
            _qualified_phone(1),
        ]
        timings = {"fast": 1.0, "slow": 20.0, "phone|1": 5.0}
        collective = schedule_layers(
            devices,
            model_mib=8000.0,
            n_layers=40,
            mode="collective",
            kv_mib=256,
            min_devices=1,
            layer_ms_by_device=timings,
        )
        express = schedule_layers(
            devices,
            model_mib=8000.0,
            n_layers=40,
            mode="express",
            kv_mib=256,
            min_devices=1,
            layer_ms_by_device=timings,
        )
        self.assertTrue(collective.ok, collective.error)
        self.assertTrue(express.ok, express.error)
        self.assertEqual(express.mode, "fastest")
        collective_keys = {row["device_key"] for row in collective.devices}
        express_keys = {row["device_key"] for row in express.devices}
        self.assertEqual(collective_keys, {"fast", "slow", "phone|1"})
        self.assertIn("phone|1", express_keys)
        self.assertNotIn("slow", express_keys)
        phone = next(row for row in express.devices if row["mobile"])
        self.assertGreaterEqual(phone["layers"], 6)  # 15% of 40 rounded up
        slow = next(row for row in collective.devices if row["device_key"] == "slow")
        self.assertGreaterEqual(slow["layers"], 1)

    def test_core_fallback_excludes_phones(self):
        devices = [
            _device("10.0.0.1:50052", 32000, 24000, "PC", kind="server-cpu"),
            _qualified_phone(1),
        ]
        plan = schedule_layers(
            devices,
            model_mib=2000.0,
            n_layers=20,
            mode="core",
            kv_mib=64,
            min_devices=1,
        )
        self.assertTrue(plan.ok, plan.error)
        self.assertFalse(any(row.get("mobile") for row in plan.devices))
        self.assertTrue(
            any(
                row.get("code") == "core_profile_excludes_mobile"
                for row in plan.excluded
            )
        )

    def test_launch_planner_enforces_phone_floor_and_emits_runtime_split(self):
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
                free_mib=7000.0,
                total_mib=8000.0,
                metadata={"qualified": True, "rpc_compatible": True},
            ),
        ]
        request = lp.PlacementRequest(model_path="/models/qwen.gguf", schedule_mode="collective")
        plan = lp.plan_placement(
            request,
            observations,
            model_weight_mib=8566.0,
            n_layers=48,
            prediction_blocks=1,
        )
        phone = next(slot for slot in plan.slots if slot.kind == "phone")
        self.assertGreaterEqual(phone.layers, 8)
        self.assertEqual(plan.n_layers, 48)
        # Runtime split includes output + prediction units once (50 units total).
        self.assertEqual(
            sum(int(part) for part in plan.tensor_split.split(",")),
            50,
        )
        self.assertEqual(sum(slot.layers for slot in plan.slots), 48)


class CollectiveProfileTests(unittest.TestCase):
    def test_launch_profile_normalization_and_new_config_default(self):
        self.assertEqual(core_profile.normalize_launch_profile_name("collective"), "collective")
        self.assertEqual(core_profile.normalize_launch_profile_name("all-qualified"), "collective")
        self.assertEqual(core_profile.normalize_launch_profile_name("Core"), "core")
        self.assertEqual(core_profile.normalize_launch_profile_name("server_only"), "server-only")
        with self.assertRaises(ValueError):
            core_profile.normalize_launch_profile_name("turbo")
        # New/empty config migrates to collective, explicit legacy stays core.
        self.assertEqual(core_profile.migrate_profile_config({}).name, "collective")
        self.assertEqual(mp.migrate_config({}).name, "collective")
        legacy = core_profile.migrate_profile_config({"LAUNCH_PROFILE": "core"})
        self.assertEqual(legacy.name, "core")
        self.assertFalse(legacy.allow_mobile)

    def test_schedule_profile_aliases_and_manual_representation(self):
        self.assertEqual(core_profile.normalize_schedule_profile_name("Express"), "express")
        self.assertEqual(core_profile.profile_schedule_mode("Express"), "fastest")
        self.assertEqual(core_profile.profile_schedule_mode("fastest"), "fastest")
        self.assertEqual(core_profile.profile_schedule_mode("Maximum capacity"), "max_capacity")
        self.assertEqual(core_profile.profile_schedule_mode("collective"), "collective")
        self.assertEqual(core_profile.profile_schedule_mode("core"), "core")
        manual = core_profile.schedule_profile_spec("manual")
        self.assertTrue(manual["manual"])
        self.assertIsNone(manual["schedule_mode"])
        specs = {row["id"]: row for row in core_profile.list_schedule_profiles()}
        self.assertIn("collective", specs)
        self.assertIn("core", specs)
        self.assertIn("manual", specs)

    def test_collective_membership_policy_includes_only_qualified_phones(self):
        with _mobile_rpc_enabled():
            policy = core_profile.collective_membership_policy()
            self.assertEqual(policy.name, "collective")
            self.assertTrue(policy.allow_mobile)
            candidates = [
                mp.MembershipCandidate(
                    device_id="server",
                    backend_id="rpc0",
                    platform="linux",
                    endpoint_observation=mp.TransportObservation(
                        endpoint="10.0.0.1:50052", transport="lan", observed_at=990.0
                    ),
                    memory=mp.MemoryMeasurement(
                        total_mib=32000,
                        available_mib=24000,
                        provenance="measured",
                        quality="measured",
                        observed_at=990.0,
                    ),
                    capabilities=mp.Capabilities(rpc_compatible=True, mobile=False, backends=("cpu",)),
                    qualification=mp.QualificationEvidence(state="InferenceQualified", serving=True),
                ),
                mp.MembershipCandidate(
                    device_id="phone",
                    backend_id="rpc0",
                    platform="android",
                    endpoint_observation=mp.TransportObservation(
                        endpoint="10.0.1.1:50052", transport="lan", observed_at=990.0
                    ),
                    memory=mp.MemoryMeasurement(
                        total_mib=8000,
                        available_mib=5000,
                        provenance="measured",
                        quality="measured",
                        observed_at=990.0,
                    ),
                    capabilities=mp.Capabilities(rpc_compatible=True, mobile=True, backends=("vulkan",)),
                    qualification=mp.QualificationEvidence(state="InferenceQualified", serving=False),
                ),
                mp.MembershipCandidate(
                    device_id="candidate-phone",
                    backend_id="rpc0",
                    platform="android",
                    endpoint_observation=mp.TransportObservation(
                        endpoint="10.0.1.2:50052", transport="lan", observed_at=990.0
                    ),
                    memory=mp.MemoryMeasurement(
                        total_mib=8000,
                        available_mib=5000,
                        provenance="measured",
                        quality="measured",
                        observed_at=990.0,
                    ),
                    capabilities=mp.Capabilities(rpc_compatible=True, mobile=True, backends=("vulkan",)),
                    qualification=mp.QualificationEvidence(state="Reachable", serving=False),
                ),
                mp.MembershipCandidate(
                    device_id="bad-protocol-phone",
                    backend_id="rpc0",
                    platform="android",
                    endpoint_observation=mp.TransportObservation(
                        endpoint="10.0.1.3:50052", transport="lan", observed_at=990.0
                    ),
                    memory=mp.MemoryMeasurement(
                        total_mib=8000,
                        available_mib=5000,
                        provenance="measured",
                        quality="measured",
                        observed_at=990.0,
                    ),
                    capabilities=mp.Capabilities(rpc_compatible=False, mobile=True, backends=("vulkan",)),
                    qualification=mp.QualificationEvidence(state="InferenceQualified", serving=False),
                ),
            ]
            decision = mp.evaluate_membership(policy, candidates, {"now_seconds": 1000.0})
            self.assertTrue(decision.ok)
            self.assertEqual([m.device_id for m in decision.selected], ["server", "phone"])
            reasons = {e.device_id: e.reason for e in decision.excluded}
            self.assertEqual(reasons["candidate-phone"], "unqualified")
            self.assertEqual(reasons["bad-protocol-phone"], "phone_not_rpc_compatible")


    def test_collective_freeze_membership_is_order_independent_and_excludes_candidates(self):
        with _mobile_rpc_enabled():
            devices = [
                {
                    "id": "RPC0",
                    "endpoint": "10.0.0.1:50052",
                    "total_mib": 16000,
                    "free_mib": 12000,
                    "kind": "server-cpu",
                },
                {
                    "id": "RPC1",
                    "endpoint": "10.0.1.1:50052",
                    "total_mib": 8000,
                    "free_mib": 6000,
                    "kind": "phone",
                    "qualified": True,
                    "rpc_compatible": True,
                },
                {
                    "id": "RPC2",
                    "endpoint": "10.0.1.2:50052",
                    "total_mib": 8000,
                    "free_mib": 6000,
                    "kind": "phone",
                    "qualified": False,
                },
            ]
            profile = core_profile.get_collective_profile()
            results = set()
            for permutation in itertools.permutations(devices):
                membership = distributed.freeze_launch_membership(
                    [dict(row) for row in permutation],
                    profile=profile,
                    joint_ok=True,
                    require_all=False,
                )
                results.add(
                    (
                        tuple(membership["endpoints"]),
                        tuple(membership["device_keys"]),
                        membership["profile"],
                    )
                )
            self.assertEqual(len(results), 1)
            endpoints, keys, name = next(iter(results))
            self.assertEqual(name, "collective")
            self.assertEqual(len(endpoints), 2)
            self.assertTrue(any("10.0.1.1:50052" in key for key in keys))
            self.assertFalse(any("10.0.1.2:50052" in key for key in keys))


    def test_server_configured_launch_profile_supports_collective(self):
        profile = server.configured_launch_profile("collective")
        self.assertEqual(profile.name, "collective")
        self.assertEqual(server.profile_refresh_scope(profile), "all")
        self.assertEqual(server.configured_launch_profile("core").name, "core")


class LifecycleAndProtocolTests(unittest.TestCase):
    def test_parse_actual_probe_protocol_mismatch_output(self):
        parsed = server.parse_rpc_probe_failure(
            "failed to list devices\nRPC server version mismatch: 7.0.0\n"
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["worker_protocol"], "7.0.0")
        self.assertEqual(parsed["reason"], "RPC 7 detected · RPC 12 required")
        self.assertIsNone(mp.parse_rpc_protocol_mismatch("RPC0: 10.0.0.1:50052 (8000 MiB, 4000 MiB free)"))
        # Override required protocol explicitly when probe text does not state it.
        custom = mp.parse_rpc_protocol_mismatch(
            "RPC server version mismatch: 9.1.2", expected_protocol="10.0.0"
        )
        self.assertEqual(custom["reason"], "RPC 9 detected · RPC 10 required")

    def test_server_records_probe_failure_and_exposes_reason(self):
        server._cache["rpc_probe_failures"] = {}
        server._record_rpc_probe_failure(
            "10.0.1.1:50052", "RPC server version mismatch: 7.0.0"
        )
        failures = server._rpc_probe_failures_snapshot()
        failure = failures["10.0.1.1:50052"]
        self.assertEqual(failure["reason"], "RPC 7 detected · RPC 12 required")
        row = {
            "name": "galaxy-s23",
            "endpoint": "10.0.1.1:50052",
            "state": "HANDSHAKE_FAILED",
            "platform": "android",
            "mobile": True,
            "membership": "Reachable",
        }
        lifecycle = server.describe_worker_lifecycle(row, failure=failure)
        self.assertEqual(lifecycle["exclusion_code"], "rpc_protocol_mismatch")
        self.assertEqual(lifecycle["exclusion_reason"], "RPC 7 detected · RPC 12 required")
        server._clear_rpc_probe_failures(["10.0.1.1:50052"])

    def test_probe_cli_captures_protocol_mismatch_from_output(self):
        server._cache["rpc_probe_failures"] = {}
        proc = types.SimpleNamespace(
            stdout="",
            stderr="failed to list devices\nRPC server version mismatch: 7.0.0\n",
        )
        with (
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=proc),
        ):
            devices = server._probe_rpc_devices_cli("10.0.1.1:50052")
        self.assertEqual(devices, [])
        failure = server._rpc_probe_failures_snapshot()["10.0.1.1:50052"]
        self.assertEqual(failure["reason"], "RPC 7 detected · RPC 12 required")
        server._clear_rpc_probe_failures(["10.0.1.1:50052"])

    def test_rpc_device_annotation_excludes_candidate_phone_without_ladder_membership(self):
        worker_states.reset_worker_states_for_tests()
        rows = server._annotate_rpc_device_qualification(
            [
                {
                    "id": "RPC0",
                    "endpoint": "10.0.1.1:50052",
                    "kind": "phone",
                    "total_mib": 8000,
                    "free_mib": 6000,
                    "online": True,
                    "worker": "up",
                }
            ],
            phone_hosts={"10.0.1.1"},
            failures={},
        )
        self.assertTrue(rows[0]["mobile"])
        self.assertFalse(rows[0]["qualified"])
        lifecycle = server.describe_machine_lifecycle(rows[0])
        self.assertEqual(lifecycle["exclusion_reason"], "Phone awaiting qualification")

    def test_lifecycle_exclusions_cover_offline_qualification_and_memory(self):
        offline = mp.device_lifecycle(
            {"endpoint": "10.0.1.1:50052", "platform": "ios", "online": False}
        )
        self.assertEqual(offline["exclusion_code"], "offline")
        self.assertEqual(offline["exclusion_reason"], "iPhone offline")
        self.assertEqual(offline["lifecycle_stage"], "Reachable")

        awaiting = mp.device_lifecycle(
            {
                "endpoint": "10.0.1.2:50052",
                "platform": "android",
                "online": True,
                "ram_free": 4096 * 1024 * 1024,
                "rpc_compatible": True,
                "qualified": False,
                "device_state": "candidate",
            }
        )
        self.assertEqual(awaiting["exclusion_code"], "phone_awaiting_qualification")
        self.assertEqual(awaiting["exclusion_reason"], "Phone awaiting qualification")

        memory = mp.device_lifecycle(
            {
                "endpoint": "10.0.1.3:50052",
                "platform": "android",
                "online": True,
                "ram_free": 2048 * 1024 * 1024,
                "rpc_compatible": True,
                "qualified": True,
                "required_memory_mib": 4096,
            }
        )
        self.assertEqual(memory["exclusion_code"], "insufficient_memory")
        self.assertIn("Insufficient memory", memory["exclusion_reason"])
        self.assertIn("shortfall", memory["exclusion_reason"])

    def test_lifecycle_stage_order_available_serving_and_standby(self):
        base = {
            "endpoint": "10.0.0.1:50052",
            "platform": "linux",
            "online": True,
            "worker": "up",
            "ram_free": 8 * 1024 * 1024 * 1024,
            "memory_source": "local_memory",
            "qualified": True,
            "rpc_compatible": True,
        }
        available = mp.device_lifecycle(base)
        self.assertEqual(available["participation"], "Standby")
        self.assertTrue(available["available"])
        serving = mp.device_lifecycle({**base, "serving": True})
        self.assertEqual(serving["participation"], "Serving")
        self.assertEqual(
            [item["stage"] for item in serving["stages"]],
            [
                "Discovered",
                "Reachable",
                "Protocol compatible",
                "Memory verified",
                "RPC qualified",
                "Available",
                "Serving",
            ],
        )

    def test_worker_state_sync_probe_remains_discovery_only(self):
        worker_states.reset_worker_states_for_tests()
        row = worker_states.sync_from_probe(
            "10.0.1.9:50052", tcp_ok=True, list_devices_ok=True
        )
        self.assertEqual(row["state"], worker_states.INDIVIDUALLY_VERIFIED)
        lifecycle = server.describe_worker_lifecycle(
            {
                "endpoint": "10.0.1.9:50052",
                "state": "READY",
                "membership": row["state"],
                "resources": {"memory_available_mib": 4096, "memory_total_mib": 8192},
            }
        )
        self.assertEqual(lifecycle["exclusion_code"], "rpc_unqualified")

    def test_memory_accounting_qualified_phone_capacity(self):
        with _mobile_rpc_enabled():
            unqualified = _device(
                "10.0.1.1:50052",
                8000,
                6000,
                "P0",
                kind="phone",
                qualified=False,
            )
            summary = memory_accounting.cluster_capacity(
                [unqualified],
                phone_hosts={"10.0.1.1"},
                online_endpoints={"10.0.1.1:50052"},
            )
            self.assertEqual(summary.deployable_endpoints, [])
            self.assertEqual(len(summary.mobile_candidates), 1)

            qualified = _qualified_phone(1, free=6000)
            summary = memory_accounting.cluster_capacity(
                [qualified],
                phone_hosts={"10.0.1.1"},
                online_endpoints={"10.0.1.1:50052"},
            )
            self.assertEqual(
                [row.endpoint for row in summary.deployable_endpoints],
                ["10.0.1.1:50052"],
            )
            self.assertEqual(len(summary.mobile_candidates), 0)


if __name__ == "__main__":
    unittest.main()
