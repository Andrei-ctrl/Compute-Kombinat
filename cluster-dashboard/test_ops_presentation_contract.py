"""Focused contract tests for physical placement presentation and history failure fields."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import dashboard_presentation as dp
import deployment_history


def _qwen35_preview_state():
    """Two physical RPC machines carrying four planned RPC slots (40 layers)."""
    return {
        "online": 99,
        "workers_up": 99,
        "total_machines": 99,
        "updated": "12:00:00",
        "telemetry_observed_at": "2026-12-20T12:00:00Z",
        "llama": {"running": True, "ready": True, "healthy": True, "model": "Qwen3.5-35B"},
        "machines": [
            {
                "name": "cluster-server",
                "os": "linux",
                "ip": "192.168.250.14",
                "lan_ip": "192.168.250.14",
                "tailscale_ip": "100.120.220.60",
                "online": True,
                "lan_online": False,
                "tailscale_online": True,
                "worker": "up",
                "serving": True,
                "unit_title": "Central Plant",
                "role": "Ubuntu server · llama.cpp",
                "ram_total": int(15.5 * 1024**3),
                "ram_free": int(7.5 * 1024**3),
                "planned_layers": 31,
                "actual_layers": None,
                "allocatable_mib": 12000,
                "gpus": [
                    {
                        "name": "NVIDIA GeForce GTX 960M",
                        "total": int(2.24 * 1024**3),
                        "free": int(0.07 * 1024**3),
                    }
                ],
                "devices": [
                    {
                        "endpoint": "127.0.0.1:50053",
                        "kind": "server-gpu",
                        "id": "RPC2",
                        "runtime_device_id": "RPC2",
                        "device_key": "127.0.0.1:50053|RPC2",
                        "planned_layers": 4,
                        "layers": 4,
                        "name": "NVIDIA GeForce GTX 960M",
                        "total_mib": 2294,
                        "free_mib": 72,
                    },
                    {
                        "endpoint": "127.0.0.1:50053",
                        "kind": "server-cpu",
                        "id": "RPC3",
                        "runtime_device_id": "RPC3",
                        "device_key": "127.0.0.1:50053|RPC3",
                        "planned_layers": 27,
                        "layers": 27,
                        "total_mib": 15872,
                        "free_mib": 2000,
                    },
                ],
                "layer_parts": [
                    {
                        "name": "GTX 960M",
                        "kind": "server-gpu",
                        "endpoint": "127.0.0.1:50053",
                        "id": "RPC2",
                        "runtime_device_id": "RPC2",
                        "device_key": "127.0.0.1:50053|RPC2",
                        "layers": 4,
                        "planned_layers": 4,
                        "layer_range": [0, 4],
                        "selected": True,
                        "exclusion_code": "",
                    },
                    {
                        "name": "CPU",
                        "kind": "server-cpu",
                        "endpoint": "127.0.0.1:50053",
                        "id": "RPC3",
                        "runtime_device_id": "RPC3",
                        "device_key": "127.0.0.1:50053|RPC3",
                        "layers": 27,
                        "planned_layers": 27,
                        "layer_range": [4, 31],
                        "selected": True,
                        "exclusion_code": "",
                    },
                ],
                "layer_actual_parts": [],
                "freshness": {
                    "telemetry_observed_at": "2026-12-20T12:00:00Z",
                    "memory_observed_at": "2026-12-20T12:00:00Z",
                },
                "qualification_gates": {"canary": {"passed": True}},
                "protocol": {
                    "detected": "12.0.0",
                    "required": "12.0.0",
                    "status": "compatible",
                    "source": "probe_output",
                    "fresh": True,
                    "observed_at": "2026-12-20T12:00:00Z",
                },
                "device_state": {
                    "state": "serving",
                    "serving": True,
                    "qualified": True,
                    "lifecycle_stage": "SERVING",
                },
            },
            {
                "name": "cluster-pc",
                "os": "windows",
                "ip": "192.168.250.3",
                "lan_ip": "192.168.250.3",
                "tailscale_ip": "100.120.221.9",
                "online": True,
                "lan_online": True,
                "tailscale_online": True,
                "worker": "up",
                "serving": True,
                "unit_title": "Workstation",
                "role": "Windows desktop · llama.cpp",
                "ram_total": int(32 * 1024**3),
                "ram_free": int(16 * 1024**3),
                "planned_layers": 9,
                "actual_layers": None,
                "allocatable_mib": 20000,
                "gpus": [
                    {
                        "name": "NVIDIA GeForce GTX 1050",
                        "total": int(2.05 * 1024**3),
                        "free": int(1.5 * 1024**3),
                    }
                ],
                "devices": [
                    {
                        "endpoint": "192.168.250.3:50052",
                        "kind": "gpu",
                        "id": "RPC0",
                        "runtime_device_id": "RPC0",
                        "device_key": "192.168.250.3:50052|RPC0",
                        "planned_layers": 2,
                        "layers": 2,
                        "name": "NVIDIA GeForce GTX 1050",
                        "total_mib": 2047,
                        "free_mib": 1605,
                    },
                    {
                        "endpoint": "192.168.250.3:50052",
                        "kind": "pc-cpu",
                        "id": "RPC1",
                        "runtime_device_id": "RPC1",
                        "device_key": "192.168.250.3:50052|RPC1",
                        "planned_layers": 7,
                        "layers": 7,
                        "total_mib": 16269,
                        "free_mib": 3000,
                    },
                ],
                "layer_parts": [
                    {
                        "name": "GTX 1050",
                        "kind": "gpu",
                        "endpoint": "192.168.250.3:50052",
                        "id": "RPC0",
                        "runtime_device_id": "RPC0",
                        "device_key": "192.168.250.3:50052|RPC0",
                        "layers": 2,
                        "planned_layers": 2,
                        "layer_range": [31, 33],
                        "selected": True,
                        "exclusion_code": "",
                    },
                    {
                        "name": "CPU",
                        "kind": "pc-cpu",
                        "endpoint": "192.168.250.3:50052",
                        "id": "RPC1",
                        "runtime_device_id": "RPC1",
                        "device_key": "192.168.250.3:50052|RPC1",
                        "layers": 7,
                        "planned_layers": 7,
                        "layer_range": [33, 40],
                        "selected": True,
                        "exclusion_code": "",
                    },
                ],
                "layer_actual_parts": [],
                "freshness": {
                    "telemetry_observed_at": "2026-12-20T12:00:00Z",
                    "memory_observed_at": "2026-12-20T12:00:00Z",
                },
                "protocol": {
                    "detected": "12.0.0",
                    "required": "12.0.0",
                    "status": "compatible",
                    "source": "probe_output",
                    "fresh": True,
                    "observed_at": "2026-12-20T12:00:00Z",
                },
                "device_state": {
                    "state": "serving",
                    "serving": True,
                    "qualified": True,
                    "lifecycle_stage": "SERVING",
                },
            },
        ],
        "rpc": [
            {
                "endpoint": "192.168.250.3:50052",
                "kind": "gpu",
                "id": "RPC0",
                "runtime_device_id": "RPC0",
                "device_key": "192.168.250.3:50052|RPC0",
                "planned_layers": 2,
                "layers": 2,
                "actual_layers": None,
                "split": 2,
                "layer_range": [31, 33],
                "selected": True,
                "status": "Available",
                "name": "NVIDIA GeForce GTX 1050",
                "total_mib": 2047,
                "free_mib": 1605,
            },
            {
                "endpoint": "192.168.250.3:50052",
                "kind": "pc-cpu",
                "id": "RPC1",
                "runtime_device_id": "RPC1",
                "device_key": "192.168.250.3:50052|RPC1",
                "planned_layers": 7,
                "layers": 7,
                "actual_layers": None,
                "split": 7,
                "layer_range": [33, 40],
                "selected": True,
                "status": "Available",
                "total_mib": 16269,
                "free_mib": 3000,
            },
            {
                "endpoint": "127.0.0.1:50053",
                "kind": "server-gpu",
                "id": "RPC2",
                "runtime_device_id": "RPC2",
                "device_key": "127.0.0.1:50053|RPC2",
                "planned_layers": 4,
                "layers": 4,
                "actual_layers": None,
                "split": 4,
                "layer_range": [0, 4],
                "selected": True,
                "status": "Available",
                "name": "NVIDIA GeForce GTX 960M",
                "total_mib": 2294,
                "free_mib": 72,
            },
            {
                "endpoint": "127.0.0.1:50053",
                "kind": "server-cpu",
                "id": "RPC3",
                "runtime_device_id": "RPC3",
                "device_key": "127.0.0.1:50053|RPC3",
                "planned_layers": 27,
                "layers": 27,
                "actual_layers": None,
                "split": 27,
                "layer_range": [4, 31],
                "selected": True,
                "status": "Available",
                "total_mib": 15872,
                "free_mib": 2000,
            },
        ],
        "workers_status": [
            {
                "name": "cluster-server",
                "endpoint": "127.0.0.1:50053",
                "state": "READY",
                "worker": "up",
                "serving": True,
                "updated_at": "2026-12-20T12:00:00Z",
            },
            {
                "name": "cluster-pc",
                "endpoint": "192.168.250.3:50052",
                "state": "READY",
                "worker": "up",
                "serving": True,
                "updated_at": "2026-12-20T12:00:00Z",
            },
        ],
    }


def _add_phone_machines(state):
    for index, (name, os_name, ip) in enumerate(
        [
            ("galaxy-s10", "android", "192.168.250.17"),
            ("galaxy-s23", "android", "192.168.250.16"),
            ("iphone-15", "iOS", "192.168.250.8"),
        ]
    ):
        state["machines"].append(
            {
                "name": name,
                "os": os_name,
                "mobile": True,
                "ip": ip,
                "online": True,
                "lan_online": True,
                "tailscale_online": True,
                "worker": "up",
                "serving": False,
                "planned_layers": 0,
                "actual_layers": None,
                "gpus": [],
                "devices": [
                    {
                        "endpoint": f"{ip}:50052",
                        "kind": "phone",
                        "device_key": f"phone|{name}",
                        "mobile": True,
                        "unified": True,
                        "planned_layers": 0,
                        "layers": 0,
                        "actual_layers": None,
                        "selected": False,
                        "not_selected": True,
                        "excluded": True,
                        "selection_state": "not_selected",
                        "exclusion_code": "not_selected",
                        "exclusion_reason": "Not selected in active placement",
                        "total_mib": 7072 - index * 100,
                        "free_mib": 3493,
                    }
                ],
                "layer_parts": [],
                "layer_actual_parts": [],
                "freshness": {"telemetry_observed_at": "2026-12-20T12:00:00Z"},
            }
        )
    state["placement_preview"] = {
        "mobile_rpc_policy": {
            "enabled": False,
            "disabled_code": "mobile_rpc_disabled_worker_overhead",
            "disabled_reason": "Mobile RPC placement paused until phone worker memory-overhead fix is verified",
        }
    }
    return state


def _phone_state():
    return {
        "machines": [
            {
                "name": "galaxy-s23",
                "os": "android",
                "mobile": True,
                "ip": "192.168.250.16",
                "online": True,
                "lan_online": True,
                "tailscale_online": False,
                "worker": "up",
                "serving": False,
                "planned_layers": 0,
                "actual_layers": None,
                "gpus": [],
                "devices": [
                    {
                        "endpoint": "192.168.250.16:50052",
                        "kind": "phone",
                        "id": "phone1",
                        "device_key": "phone|s23",
                        "mobile": True,
                        "unified": True,
                        "planned_layers": 0,
                        "layers": 0,
                        "selected": False,
                        "not_selected": True,
                        "excluded": True,
                        "selection_state": "not_selected",
                        "exclusion_code": "not_selected",
                        "exclusion_reason": "Not selected in active placement",
                        "total_mib": 7072,
                        "free_mib": 3493,
                    }
                ],
                "layer_parts": [],
                "layer_actual_parts": [],
                "freshness": {"telemetry_observed_at": "2026-12-20T12:00:00Z"},
            }
        ]
    }


class PhysicalPlacementModelTests(unittest.TestCase):
    def test_physical_machine_vs_rpc_slot_counts_and_single_rows(self):
        state = _add_phone_machines(_qwen35_preview_state())
        ops = dp.build_operations(state)
        summary = ops["summary"]
        self.assertEqual(
            summary["cluster"],
            {
                "online": 5,
                "workers_up": 5,
                "total_machines": 5,
                "physical_machine_count": 5,
                "physical_machines": 5,
                "rpc_slot_count": 4,
                "rpc_slots": 4,
            },
        )
        expected_ids = [
            "cluster-server",
            "cluster-pc",
            "galaxy-s10",
            "galaxy-s23",
            "iphone-15",
        ]
        self.assertEqual([card["id"] for card in summary["workers"]], expected_ids)
        self.assertEqual(summary["machines"], summary["workers"])
        self.assertEqual(len(summary["allocations"]), 5)
        self.assertEqual([row["id"] for row in summary["allocations"]], expected_ids)
        allocations = {row["id"]: row for row in summary["allocations"]}
        self.assertEqual(allocations["cluster-server"]["planned_layers"], 31)
        self.assertEqual(allocations["cluster-pc"]["planned_layers"], 9)
        self.assertEqual(
            allocations["cluster-server"]["planned_backends"],
            [
                {"kind": "gpu", "accelerator": "GTX 960M", "layers": 4},
                {"kind": "cpu", "accelerator": "CPU", "layers": 27},
            ],
        )
        self.assertEqual(
            allocations["cluster-pc"]["planned_backends"],
            [
                {"kind": "gpu", "accelerator": "GTX 1050", "layers": 2},
                {"kind": "cpu", "accelerator": "CPU", "layers": 7},
            ],
        )
        for machine_id in ("cluster-server", "cluster-pc"):
            allocation = allocations[machine_id]
            self.assertIsNone(allocation["actual_layers"])
            self.assertEqual(allocation["actual_backends"], [])
            self.assertFalse(allocation["excluded"])
            detail = ops["details"]["workers"][machine_id]
            self.assertEqual(len(detail["rpc_slots"]), 2)
            self.assertFalse(detail["allocation"]["actual_verified"])
        self.assertEqual(
            [slot["endpoint"] for slot in ops["details"]["workers"]["cluster-server"]["rpc_slots"]],
            ["127.0.0.1:50053", "127.0.0.1:50053"],
        )
        self.assertEqual(
            [slot["endpoint"] for slot in ops["details"]["workers"]["cluster-pc"]["rpc_slots"]],
            ["192.168.250.3:50052", "192.168.250.3:50052"],
        )
        self.assertEqual(
            [slot["planned_layers"] for slot in ops["details"]["workers"]["cluster-server"]["rpc_slots"]],
            [4, 27],
        )
        self.assertEqual(
            [slot["planned_layers"] for slot in ops["details"]["workers"]["cluster-pc"]["rpc_slots"]],
            [2, 7],
        )
        for card in summary["workers"][:2]:
            self.assertFalse(card["excluded"])
            self.assertIsNone(card["exclusion_category"])
            self.assertIsNone(card["exclusion_reason"])
        for card in summary["workers"][2:]:
            self.assertTrue(card["mobile"])
            self.assertEqual(card["state"], "excluded")
            self.assertEqual(card["state_label"], "Excluded")
            self.assertTrue(card["excluded"])
            self.assertEqual(card["exclusion_category"], "mobile_placement_disabled")
            self.assertIsNone(card["allocation"]["planned_layers"])
            self.assertEqual(card["allocation"]["planned_backends"], [])
            self.assertIsNone(card["assigned_layers"])
            self.assertNotIn("0 layers", json.dumps(card, sort_keys=True))

    def test_endpoint_alias_and_persistent_id_duplicates_dedupe(self):
        state = _qwen35_preview_state()
        # Duplicate physical rows expressed via endpoint alias, host alias and name.
        state["machines"].append(
            {
                "name": "127.0.0.1:50053",
                "endpoint": "127.0.0.1:50053",
                "os": "linux",
            }
        )
        state["machines"].append(
            {
                "name": "desktop-alias",
                "hostname": "cluster-pc",
                "ip": "192.168.250.3",
                "os": "windows",
            }
        )
        # Duplicate RPC row with the same persistent device identity.
        duplicate_rpc = copy.deepcopy(state["rpc"][2])
        duplicate_rpc["name"] = "GTX 960M duplicate"
        state["rpc"].append(duplicate_rpc)
        ops = dp.build_operations(state)
        self.assertEqual(len(ops["summary"]["workers"]), 2)
        self.assertEqual(len(ops["summary"]["allocations"]), 2)
        self.assertEqual(ops["summary"]["cluster"]["physical_machine_count"], 2)
        self.assertEqual(ops["summary"]["cluster"]["rpc_slot_count"], 4)
        self.assertEqual(
            len(ops["details"]["workers"]["cluster-server"]["rpc_slots"]), 2
        )
        self.assertEqual(
            len(ops["details"]["workers"]["cluster-pc"]["rpc_slots"]), 2
        )
        self.assertEqual(
            ops["summary"]["workers"][0]["allocation"]["planned_layers"], 31
        )

    def test_canonical_single_accelerator_no_vendor_duplicates(self):
        state = _qwen35_preview_state()
        state["machines"][1]["gpus"] = [
            {"name": "NVIDIA GeForce GTX 1050", "total": int(2.05 * 1024**3), "free": int(1.5 * 1024**3)},
            {"name": "GeForce GTX 1050", "total": int(2.05 * 1024**3), "free": int(1.5 * 1024**3)},
            {"name": "NVIDIA Corporation GeForce GTX 1050", "total": int(2.05 * 1024**3), "free": int(1.5 * 1024**3)},
        ]
        ops = dp.build_operations(state)
        card = next(
            row for row in ops["summary"]["workers"] if row["id"] == "cluster-pc"
        )
        self.assertEqual(card["accelerator"]["name"], "GTX 1050")
        summary_json = json.dumps(ops["summary"], sort_keys=True)
        self.assertNotIn("GeForce", summary_json)
        self.assertNotIn("NVIDIA", summary_json)
        detail = ops["details"]["workers"]["cluster-pc"]
        self.assertEqual(len(detail["hardware"]["gpus"]), 3)
        self.assertEqual(detail["hardware"]["accelerators"][0]["name"], "GTX 1050")
        self.assertEqual(len(detail["rpc_slots"]), 2)
        self.assertEqual(
            [slot["accelerator"] for slot in detail["rpc_slots"]],
            ["GTX 1050", "CPU"],
        )

    def test_planned_and_actual_are_separate_and_actual_never_copies_planned(self):
        planned_only = _qwen35_preview_state()
        ops = dp.build_operations(planned_only)
        card = next(
            row for row in ops["summary"]["workers"] if row["id"] == "cluster-server"
        )
        self.assertEqual(card["allocation"]["planned_layers"], 31)
        self.assertIsNone(card["allocation"]["actual_layers"])
        self.assertFalse(card["allocation"]["actual_verified"])
        self.assertFalse(card["allocation"]["planned_verified"])
        self.assertEqual(card["allocation"]["actual_backends"], [])
        self.assertEqual(card["assigned_layers"], 31)
        detail = ops["details"]["workers"]["cluster-server"]
        self.assertIsNone(detail["actual_layers"])
        self.assertEqual(detail["actual_backends"], [])
        self.assertFalse(detail["allocation"]["actual_verified"])
        self.assertTrue(all(slot["actual_layers"] is None for slot in detail["rpc_slots"]))
        allocation_row = next(
            row for row in ops["summary"]["allocations"] if row["id"] == "cluster-server"
        )
        self.assertIsNone(allocation_row["actual_layers"])
        self.assertEqual(allocation_row["actual_backends"], [])
        self.assertNotIn("actual", json.dumps(allocation_row["actual_backends"]))

        with_actual = _qwen35_preview_state()
        machine = with_actual["machines"][0]
        machine["actual_layers"] = 29
        machine["layer_actual_parts"] = [
            {
                "name": "GTX 960M",
                "kind": "server-gpu",
                "endpoint": "127.0.0.1:50053",
                "id": "RPC2",
                "device_key": "127.0.0.1:50053|RPC2",
                "layers": 3,
                "actual_layers": 3,
            },
            {
                "name": "CPU",
                "kind": "server-cpu",
                "endpoint": "127.0.0.1:50053",
                "id": "RPC3",
                "device_key": "127.0.0.1:50053|RPC3",
                "layers": 26,
                "actual_layers": 26,
            },
        ]
        actual_ops = dp.build_operations(with_actual)
        actual_card = next(
            row for row in actual_ops["summary"]["workers"] if row["id"] == "cluster-server"
        )
        allocation = actual_card["allocation"]
        self.assertEqual(allocation["planned_layers"], 31)
        self.assertEqual(
            allocation["planned_backends"],
            [
                {"kind": "gpu", "accelerator": "GTX 960M", "layers": 4},
                {"kind": "cpu", "accelerator": "CPU", "layers": 27},
            ],
        )
        self.assertEqual(allocation["actual_layers"], 29)
        self.assertTrue(allocation["actual_verified"])
        self.assertFalse(allocation["planned_verified"])
        self.assertEqual(
            allocation["actual_backends"],
            [
                {"kind": "gpu", "accelerator": "GTX 960M", "layers": 3},
                {"kind": "cpu", "accelerator": "CPU", "layers": 26},
            ],
        )
        self.assertEqual(actual_card["assigned_layers"], 29)
        actual_detail = actual_ops["details"]["workers"]["cluster-server"]
        self.assertEqual(actual_detail["planned_layers"], 31)
        self.assertEqual(actual_detail["actual_layers"], 29)
        self.assertEqual(
            [slot["actual_layers"] for slot in actual_detail["rpc_slots"]], [3, 26]
        )
        self.assertEqual(
            [slot["planned_layers"] for slot in actual_detail["rpc_slots"]], [4, 27]
        )

    def test_excluded_phone_categories_and_no_zero_placeholder(self):
        cases = [
            (
                "global_mobile_disabled",
                {
                    "mobile_policy": {
                        "settings": {"allow_mobile_placement": False},
                    },
                    "placement_preview": {
                        "mobile_rpc_policy": {
                            "enabled": False,
                            "disabled_code": "mobile_rpc_disabled_worker_overhead",
                            "disabled_reason": "Mobile RPC placement paused until fix",
                        }
                    },
                },
                "mobile_placement_disabled",
                None,
            ),
            (
                "global_kill_switch",
                {"mobile_rpc_policy": {"enabled": False, "global_kill_switch": True}},
                "mobile_placement_disabled",
                None,
            ),
            (
                "memory_limited",
                {
                    "excluded_devices": [
                        {
                            "endpoint": "192.168.250.16:50052",
                            "mobile": True,
                            "kind": "phone",
                            "code": "insufficient_allocatable_memory",
                            "reason": "insufficient allocatable memory: allocatable 100 MiB, reserves 4000 MiB",
                        }
                    ]
                },
                "memory_limited",
                "insufficient_allocatable_memory",
            ),
            (
                "min_reserve",
                {
                    "memory_accounting": {
                        "excluded": [
                            {
                                "endpoint": "192.168.250.16:50052",
                                "kind": "phone",
                                "mobile": True,
                                "exclusion_code": "min_reserve",
                                "excluded_reason": "min reserve infeasible: reserve 2048 MiB exceeds allocatable",
                            }
                        ]
                    }
                },
                "min_reserve",
                "min_reserve",
            ),
            (
                "stale_telemetry",
                {
                    "placement_preview": {
                        "excluded": [
                            {
                                "endpoint": "192.168.250.16:50052",
                                "kind": "phone",
                                "mobile": True,
                                "code": "stale_telemetry",
                                "reason": "stale telemetry: age 300s exceeds ttl",
                            }
                        ]
                    }
                },
                "stale_telemetry",
                "stale_telemetry",
            ),
            (
                "unavailable_telemetry",
                {
                    "schedule_plan": {
                        "excluded": [
                            {
                                "endpoint": "192.168.250.16:50052",
                                "kind": "phone",
                                "mobile": True,
                                "code": "unavailable_telemetry",
                                "reason": "unavailable telemetry: allocatable mobile memory missing",
                            }
                        ]
                    }
                },
                "unavailable_telemetry",
                "unavailable_telemetry",
            ),
            (
                "not_qualified",
                {
                    "placement_preview": {
                        "plan": {
                            "excluded": [
                                {
                                    "endpoint": "192.168.250.16:50052",
                                    "kind": "phone",
                                    "mobile": True,
                                    "code": "phone_awaiting_qualification",
                                    "reason": "Phone awaiting qualification",
                                }
                            ]
                        }
                    }
                },
                "not_qualified",
                "phone_awaiting_qualification",
            ),
            (
                "protocol_mismatch",
                {
                    "excluded_devices": [
                        {
                            "endpoint": "192.168.250.16:50052",
                            "mobile": True,
                            "kind": "phone",
                            "code": "rpc_protocol_mismatch",
                            "reason": "RPC 7 detected · RPC 12 required",
                        }
                    ]
                },
                "protocol_mismatch",
                "rpc_protocol_mismatch",
            ),
            (
                "handshake_failed",
                {
                    "memory_accounting": {
                        "excluded": [
                            {
                                "endpoint": "192.168.250.16:50052",
                                "kind": "phone",
                                "exclusion": "handshake_failed",
                                "exclusion_code": "handshake_failed",
                                "excluded_reason": "HANDSHAKE_FAILED",
                            }
                        ]
                    }
                },
                "handshake_failed",
                "handshake_failed",
            ),
            (
                "max_share",
                {
                    "excluded_devices": [
                        {
                            "endpoint": "192.168.250.16:50052",
                            "mobile": True,
                            "kind": "phone",
                            "code": "max_share",
                            "reason": "mobile layer share exceeds max share",
                        }
                    ]
                },
                "max_share",
                "max_share",
            ),
            (
                "offline",
                {
                    "excluded_devices": [
                        {
                            "endpoint": "192.168.250.16:50052",
                            "mobile": True,
                            "kind": "phone",
                            "code": "offline",
                            "reason": "phone offline",
                        }
                    ]
                },
                "offline",
                "offline",
            ),
            (
                "not_selected",
                {"mobile_policy": {"settings": {"allow_mobile_placement": True}}},
                "not_selected",
                "not_selected",
            ),
        ]
        for name, extra, expected_category, expected_code in cases:
            with self.subTest(name=name):
                state = _phone_state()
                state.update(extra)
                ops = dp.build_operations(state)
                summary = ops["summary"]
                card = summary["workers"][0]
                allocation_row = summary["allocations"][0]
                detail = ops["details"]["workers"][card["id"]]
                self.assertEqual(card["state"], "excluded")
                self.assertEqual(card["state_label"], "Excluded")
                self.assertTrue(card["excluded"])
                self.assertEqual(card["exclusion_category"], expected_category)
                self.assertTrue(card["exclusion_label"])
                self.assertTrue(card["exclusion_reason"])
                self.assertEqual(card["allocation"]["planned_layers"], None)
                self.assertEqual(card["allocation"]["actual_layers"], None)
                self.assertEqual(card["allocation"]["planned_backends"], [])
                self.assertEqual(card["allocation"]["actual_backends"], [])
                self.assertIsNone(card["assigned_layers"])
                self.assertIsNone(card["accelerator"])
                self.assertEqual(card["allocation"]["planned_verified"], False)
                self.assertEqual(card["allocation"]["actual_verified"], False)
                self.assertTrue(all(backend["layers"] is None for backend in allocation_row["backends"]))
                self.assertTrue(allocation_row["excluded"])
                self.assertEqual(allocation_row["exclusion_category"], expected_category)
                self.assertIsNone(allocation_row["layers"])
                self.assertIsNone(allocation_row["planned_layers"])
                self.assertIsNone(allocation_row["actual_layers"])
                self.assertEqual(allocation_row["planned_backends"], [])
                self.assertEqual(allocation_row["actual_backends"], [])
                self.assertNotIn("0 L", json.dumps(card, sort_keys=True))
                self.assertNotIn('"layers": 0', json.dumps(card, sort_keys=True))
                self.assertEqual(detail["exclusion_category"], expected_category)
                self.assertEqual(detail["excluded"], True)
                self.assertEqual(detail["state"], "excluded")
                self.assertIsNone(detail["planned_layers"])
                self.assertIsNone(detail["actual_layers"])
                self.assertTrue(detail["exclusion_reason"])
                self.assertTrue(detail["exclusion_code"])
                if expected_code:
                    self.assertEqual(detail["exclusion_code"], expected_code)
                summary_json = json.dumps(summary, sort_keys=True)
                self.assertNotIn("mobile_rpc_disabled_worker_overhead", summary_json)
                self.assertNotIn("insufficient_allocatable_memory", summary_json)
                self.assertNotIn("phone_awaiting_qualification", summary_json)

    def test_excluded_phone_preserves_genuine_planned_layers(self):
        state = _phone_state()
        state["machines"][0]["devices"][0]["planned_layers"] = 3
        state["machines"][0]["devices"][0]["layers"] = 3
        state["machines"][0]["planned_layers"] = 3
        ops = dp.build_operations(state)
        card = ops["summary"]["workers"][0]
        self.assertEqual(card["state"], "excluded")
        self.assertEqual(card["exclusion_category"], "not_selected")
        self.assertEqual(card["allocation"]["planned_layers"], 3)
        self.assertEqual(
            card["allocation"]["planned_backends"],
            [{"kind": "unified", "accelerator": None, "layers": 3}],
        )
        self.assertEqual(card["assigned_layers"], 3)
        detail = ops["details"]["workers"][card["id"]]
        self.assertEqual(detail["planned_layers"], 3)

    def test_details_include_slots_aliases_telemetry_qualification_and_exclusion(self):
        state = _qwen35_preview_state()
        machine = state["machines"][0]
        machine["freshness"]["age_s"] = 12.5
        machine["exclusion_code"] = "rpc_protocol_mismatch"
        machine["exclusion_reason"] = "RPC 7 detected · RPC 12 required"
        machine["excluded"] = True
        machine["qualified"] = False
        ops = dp.build_operations(state)
        detail = ops["details"]["workers"]["cluster-server"]
        self.assertTrue(detail["excluded"])
        self.assertEqual(detail["exclusion_category"], "protocol_mismatch")
        self.assertEqual(detail["exclusion_code"], "rpc_protocol_mismatch")
        self.assertEqual(detail["exclusion_reason"], "RPC 7 detected · RPC 12 required")
        self.assertIn("127.0.0.1:50053", detail["endpoints"])
        self.assertIn("192.168.250.14", detail["endpoint_aliases"])
        self.assertIn("100.120.220.60", detail["endpoint_aliases"])
        self.assertEqual(detail["addresses"]["lan"], ["192.168.250.14"])
        self.assertEqual(detail["addresses"]["tailscale"], ["100.120.220.60"])
        self.assertEqual(detail["addresses"]["rpc"], ["127.0.0.1:50053"])
        self.assertEqual(detail["rpc_endpoints"], ["127.0.0.1:50053"])
        self.assertEqual(detail["allocatable_mib"], 12000)
        self.assertEqual(detail["telemetry_age_s"], 12.5)
        self.assertEqual(detail["age_s"], 12.5)
        self.assertEqual(detail["qualification_gates"], {"canary": {"passed": True}})
        self.assertEqual(detail["gates"], {"canary": {"passed": True}})
        self.assertEqual(detail["hardware"]["gpus"][0]["name"], "NVIDIA GeForce GTX 960M")
        self.assertTrue(detail["events"])
        self.assertEqual(len(detail["rpc_slots"]), 2)
        required_slot_keys = {
            "id",
            "runtime_device_id",
            "device_key",
            "endpoint",
            "kind",
            "accelerator",
            "planned_layers",
            "actual_layers",
            "layer_range",
            "split",
            "selected",
            "excluded",
            "status",
            "state",
        }
        for slot in detail["rpc_slots"]:
            self.assertTrue(required_slot_keys <= set(slot))
            self.assertIsInstance(slot["selected"], bool)
            self.assertIsInstance(slot["excluded"], bool)
            self.assertIsNone(slot["actual_layers"])
        self.assertEqual(detail["rpc_slots"][0]["id"], "RPC2")
        self.assertEqual(detail["rpc_slots"][0]["runtime_device_id"], "RPC2")
        self.assertEqual(detail["rpc_slots"][0]["device_key"], "127.0.0.1:50053|RPC2")
        self.assertEqual(detail["rpc_slots"][0]["layer_range"], [0, 4])
        self.assertEqual(detail["rpc_slots"][0]["split"], 4)
        self.assertEqual(detail["rpc_slots"][1]["planned_layers"], 27)
        self.assertEqual(detail["rpc_slots"][1]["layer_range"], [4, 31])
        self.assertEqual(detail["backend_breakdown"][0]["layer_range"], [0, 4])
        self.assertEqual(detail["backend_breakdown"][0]["runtime_device_id"], "RPC2")
        self.assertEqual(detail["planned_backends"][0]["layers"], 4)
        self.assertEqual(detail["allocation"]["planned_layers"], 31)
        diagnostics = ops["diagnostics"]
        worker_diag = diagnostics["workers"]["cluster-server"]
        self.assertIn("machine", worker_diag["raw"])
        self.assertIn("protocol_evidence", worker_diag)
        self.assertTrue(worker_diag["timestamps"])
        self.assertIn("rpc_protocol_mismatch", worker_diag["exclusion_codes"])
        self.assertTrue(worker_diag["exclusion_evidence"])
        self.assertEqual(worker_diag["exclusion"]["category"], "protocol_mismatch")
        self.assertIn("machines", diagnostics["raw"])
        self.assertIn("placement_preview", diagnostics)
        self.assertIn("schedule_plan", diagnostics)
        self.assertIn("exclusions", diagnostics)
        self.assertEqual(diagnostics["exclusions"]["cluster-server"]["category"], "protocol_mismatch")

    def test_summary_excludes_raw_diagnostics_timestamps_versions_and_failure_codes(self):
        state = _copy_state(_qwen35_preview_state())
        machine = state["machines"][0]
        machine.update(
            {
                "qualified": False,
                "excluded": True,
                "exclusion_code": "mobile_rpc_disabled_worker_overhead",
                "exclusion_reason": "Mobile RPC placement paused until worker memory-overhead fix is verified",
                "protocol_status": "mismatch",
                "protocol_mismatch": True,
                "protocol_reason": "RPC 7 detected · RPC 12 required",
                "protocol": {
                    "detected": "7.0.0",
                    "required": "12.0.0",
                    "status": "mismatch",
                    "reason": "RPC 7 detected · RPC 12 required",
                    "observed_at": "2026-12-20T12:00:00Z",
                },
                "serving": False,
                "device_state": {"state": "excluded", "serving": False, "qualified": False},
            }
        )
        state["machines"][0]["layer_parts"] = []
        state["machines"][0]["layer_actual_parts"] = []
        state["rpc"][2]["probe_failure"] = {
            "reason": "verbose RPC probe failure evidence",
            "observed_at": "2026-12-20T11:59:00Z",
            "worker_protocol": "7.0.0",
        }
        ops = dp.build_operations(state)
        summary_json = json.dumps(ops["summary"], sort_keys=True)
        for forbidden in (
            "127.0.0.1:50053",
            "192.168.250.3:50052",
            "2026-12-20T12:00:00Z",
            "2026-12-20T11:59:00Z",
            "probe_output",
            "7.0.0",
            "12.0.0",
            "mobile_rpc_disabled_worker_overhead",
            "rpc_protocol_mismatch",
            "NVIDIA GeForce GTX 960M",
            "verbose RPC probe failure evidence",
        ):
            self.assertNotIn(forbidden, summary_json, forbidden)
        for card in ops["summary"]["workers"]:
            for key in (
                "endpoint",
                "endpoints",
                "exclusion_code",
                "freshness",
                "protocol",
                "protocol_status",
                "qualification_gates",
                "gates",
                "raw",
            ):
                self.assertNotIn(key, card)
        for row in ops["summary"]["allocations"]:
            for key in ("endpoint", "endpoints", "exclusion_code", "freshness", "protocol"):
                self.assertNotIn(key, row)
        self.assertTrue(ops["details"]["workers"]["cluster-server"]["exclusion_code"])
        self.assertEqual(
            ops["diagnostics"]["workers"]["cluster-server"]["raw"]["machine"]["exclusion_code"],
            "mobile_rpc_disabled_worker_overhead",
        )


def _copy_state(state):
    return copy.deepcopy(state)


def _history_failed_record():
    long_text = "x" * 400 + "\nsecond line"
    return {
        "request_id": "dep-qwen35b-fail",
        "model": "Qwen3.5-35B",
        "mode": "balanced",
        "ctx": 8192,
        "status": "failed",
        "stage": "FAILED",
        "message": "m" * 400 + "\nsecond line",
        "error": "out of memory " + "e" * 400,
        "started_at": "2026-12-20T12:00:00Z",
        "finished_at": "2026-12-20T12:03:00Z",
        "extra": {
            "stall_diagnostics": {
                "failed_phase": "TRANSFERRING_WEIGHTS",
                "last_progress": {
                    "phase": "TRANSFERRING_WEIGHTS",
                    "bytes_done": 123,
                    "message": long_text,
                },
                "failed_endpoint": "192.168.250.3:50052",
                "failure_category": "weight_transfer_stall",
                "retry_result": {
                    "attempted": True,
                    "ok": False,
                    "reason": long_text,
                },
                "final_placement": {
                    "devices": [
                        {
                            "endpoint": "192.168.250.3:50052",
                            "layers": 7,
                            "note": long_text,
                        }
                    ],
                    "remaining": "r" * 300,
                },
            },
            "load_diagnostics": {"phase": "TRANSFERRING_WEIGHTS", "trace": ["a"] * 30},
            "attempts": [
                {
                    "attempt": 1,
                    "cancelled": False,
                    "failed_phase": "CONNECTING_WORKERS",
                    "failure_category": "handshake_timeout",
                    "failed_endpoint": "10.0.0.1:50052",
                    "duration_s": 2.0,
                    "stall_diagnostics": {
                        "last_progress": {
                            "phase": "CONNECTING_WORKERS",
                            "message": long_text,
                        }
                    },
                    "retry": {
                        "attempted": True,
                        "ok": False,
                        "reason": "handshake",
                    },
                    "final_placement": {"devices": []},
                    "cleanup": {"reason": "no_process"},
                }
            ],
        },
    }


class HistoryFailureFieldsTests(unittest.TestCase):
    def test_failed_35b_summary_and_detail_fields_and_truncation(self):
        record = _history_failed_record()
        summary = dp.history_summary(record)
        self.assertEqual(summary["id"], "dep-qwen35b-fail")
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["duration"], 180.0)
        self.assertEqual(summary["elapsed_s"], 180.0)
        self.assertEqual(summary["failed_phase"], "TRANSFERRING_WEIGHTS")
        self.assertEqual(summary["failed_endpoint"], "192.168.250.3:50052")
        self.assertEqual(summary["failure_category"], "weight_transfer_stall")
        self.assertIsInstance(summary["last_progress"], dict)
        self.assertEqual(summary["last_progress"]["bytes_done"], 123)
        self.assertLessEqual(len(summary["last_progress"]["message"]), 180)
        self.assertTrue(summary["last_progress"]["message"].endswith("..."))
        self.assertNotIn("\n", summary["last_progress"]["message"])
        self.assertEqual(summary["retry_result"]["attempted"], True)
        self.assertEqual(summary["retry_result"]["ok"], False)
        self.assertLessEqual(len(summary["retry_result"]["reason"]), 180)
        self.assertEqual(len(summary["final_placement"]["devices"]), 1)
        self.assertEqual(summary["final_placement"]["devices"][0]["layers"], 7)
        self.assertLessEqual(
            len(summary["final_placement"]["devices"][0]["note"]), 180
        )
        self.assertLessEqual(len(summary["final_placement"]["remaining"]), 180)
        for key in ("message_summary", "error_summary"):
            self.assertLessEqual(len(summary[key]), 180)
            self.assertNotIn("\n", summary[key])
        self.assertTrue(summary["error_summary"].endswith("..."))
        self.assertNotIn("extra", summary)
        self.assertNotIn("logs", summary)
        for key in (
            "id",
            "request_id",
            "model",
            "mode",
            "ctx",
            "status",
            "stage",
            "started_at",
            "finished_at",
            "duration",
            "message_summary",
            "error_summary",
            "has_details",
            "failed_phase",
            "elapsed_s",
            "last_progress",
            "failed_endpoint",
            "failure_category",
            "retry_result",
            "final_placement",
        ):
            self.assertIn(key, summary)

        detail = dp.history_detail(record)
        for key in (
            "failed_phase",
            "elapsed_s",
            "last_progress",
            "failed_endpoint",
            "failure_category",
            "retry_result",
            "final_placement",
            "stall_diagnostics",
            "load_diagnostics",
        ):
            self.assertIn(key, detail)
        self.assertEqual(detail["failed_phase"], "TRANSFERRING_WEIGHTS")
        self.assertEqual(detail["elapsed_s"], 180.0)
        self.assertEqual(detail["failed_endpoint"], "192.168.250.3:50052")
        self.assertEqual(detail["failure_category"], "weight_transfer_stall")
        self.assertEqual(detail["retry_result"]["attempted"], True)
        self.assertEqual(detail["final_placement"]["devices"][0]["layers"], 7)
        self.assertGreater(len(detail["last_progress"]["message"]), 400)
        self.assertIn("\n", detail["last_progress"]["message"])
        self.assertEqual(
            detail["extra"]["stall_diagnostics"]["failed_phase"],
            "TRANSFERRING_WEIGHTS",
        )
        self.assertEqual(detail["evidence"]["attempts"][0]["cleanup"]["reason"], "no_process")
        self.assertEqual(detail["stall_diagnostics"]["failure_category"], "weight_transfer_stall")
        self.assertEqual(detail["load_diagnostics"]["phase"], "TRANSFERRING_WEIGHTS")
        self.assertEqual(detail["duration"], 180.0)
        self.assertEqual(detail["has_details"], True)

    def test_attempt_level_fallback_fields_and_excluded_endpoint(self):
        record = {
            "request_id": "dep-qwen35b-attempt",
            "model": "Qwen3.5-35B",
            "status": "failed",
            "stage": "FAILED",
            "started_at": "2026-12-20T12:00:00Z",
            "finished_at": "2026-12-20T12:00:30Z",
            "extra": {
                "attempts": [
                    {
                        "attempt": 1,
                        "failed_phase": "CONNECTING_WORKERS",
                        "failure_category": "handshake_timeout",
                        "excluded_endpoint": "192.168.250.16:50052",
                        "duration_s": 30.0,
                        "stall_diagnostics": {
                            "last_progress": {
                                "phase": "CONNECTING_WORKERS",
                                "message": "waiting for RPC worker",
                            }
                        },
                        "retry": {"attempted": True, "ok": False},
                        "final_placement": {
                            "devices": [{"endpoint": "192.168.250.3:50052", "layers": 2}],
                            "remaining": "unplaced",
                        },
                        "cleanup": {"reason": "no_process"},
                    }
                ]
            },
        }
        summary = dp.history_summary(record)
        self.assertEqual(summary["failed_phase"], "CONNECTING_WORKERS")
        self.assertEqual(summary["failure_category"], "handshake_timeout")
        self.assertEqual(summary["failed_endpoint"], "192.168.250.16:50052")
        self.assertEqual(summary["elapsed_s"], 30.0)
        self.assertEqual(
            summary["last_progress"],
            {"phase": "CONNECTING_WORKERS", "message": "waiting for RPC worker"},
        )
        self.assertEqual(summary["retry_result"], {"attempted": True, "ok": False})
        self.assertEqual(summary["final_placement"]["devices"][0]["layers"], 2)
        detail = dp.history_detail(record)
        self.assertEqual(detail["failed_phase"], "CONNECTING_WORKERS")
        self.assertEqual(detail["failed_endpoint"], "192.168.250.16:50052")
        self.assertEqual(detail["evidence"]["attempts"][0]["excluded_endpoint"], "192.168.250.16:50052")
        self.assertEqual(detail["stall_diagnostics"]["last_progress"]["phase"], "CONNECTING_WORKERS")

        retry_false = {
            "request_id": "dep-retry-false",
            "status": "failed",
            "stage": "FAILED",
            "extra": {"attempts": [{"attempt": 1, "retry": False}]},
        }
        self.assertIsNone(dp.history_summary(retry_false)["retry_result"])

    def test_cancelled_live_like_record_without_stall_diagnostics(self):
        cancelled = {
            "request_id": "dep-qwen35b-cancelled",
            "model": "Qwen3.5-35B",
            "status": "cancelled",
            "stage": "CANCELLED",
            "message": None,
            "error": None,
            "started_at": "2026-12-20T12:00:00Z",
            "finished_at": "2026-12-20T12:02:00Z",
        }
        summary = dp.history_summary(cancelled)
        self.assertEqual(summary["failed_phase"], "CANCELLED")
        self.assertEqual(summary["duration"], 120.0)
        self.assertEqual(summary["elapsed_s"], 120.0)
        self.assertEqual(summary["failure_category"], "cancelled")
        self.assertIsNone(summary["failed_endpoint"])
        self.assertIsNone(summary["retry_result"])
        self.assertIsNone(summary["final_placement"])
        self.assertIsNone(summary["last_progress"])
        for key in (
            "id",
            "request_id",
            "model",
            "mode",
            "ctx",
            "status",
            "stage",
            "started_at",
            "finished_at",
            "duration",
            "message_summary",
            "error_summary",
            "has_details",
        ):
            self.assertIn(key, summary)
        detail = dp.history_detail(cancelled)
        self.assertEqual(detail["failed_phase"], "CANCELLED")
        self.assertEqual(detail["elapsed_s"], 120.0)
        self.assertEqual(detail["failure_category"], "cancelled")
        for key in (
            "failed_endpoint",
            "retry_result",
            "final_placement",
            "last_progress",
            "stall_diagnostics",
            "load_diagnostics",
        ):
            self.assertIsNone(detail[key])
        self.assertEqual(detail["evidence"], {})
        self.assertEqual(detail["duration"], 120.0)
        self.assertEqual(detail["logs"], [])

        # Cancelled attempt stage is used when it is known.
        cancelled_with_attempt = {
            **cancelled,
            "extra": {
                "attempts": [
                    {
                        "attempt": 1,
                        "cancelled": True,
                        "stage": "TRANSFERRING_WEIGHTS",
                        "duration_s": 120.0,
                    }
                ]
            },
        }
        attempt_summary = dp.history_summary(cancelled_with_attempt)
        self.assertEqual(attempt_summary["failed_phase"], "TRANSFERRING_WEIGHTS")
        self.assertEqual(attempt_summary["failure_category"], "cancelled")
        self.assertIsNone(attempt_summary["failed_endpoint"])
        self.assertIsNone(attempt_summary["retry_result"])
        self.assertIsNone(attempt_summary["final_placement"])

    def test_missing_evidence_nulls_and_legacy_record_compatibility(self):
        legacy_failed = {
            "request_id": "dep-legacy-failed",
            "id": "dep-legacy-failed",
            "model": "old",
            "mode": "fastest",
            "ctx": 2048,
            "status": "failed",
            "stage": "FAILED",
            "message": "old message",
            "error": "old error",
            "started_at": "2026-12-20T12:00:00Z",
            "finished_at": "2026-12-20T12:00:05Z",
        }
        summary = dp.history_summary(legacy_failed)
        self.assertEqual(summary["id"], "dep-legacy-failed")
        self.assertEqual(summary["model"], "old")
        self.assertEqual(summary["mode"], "fastest")
        self.assertEqual(summary["ctx"], 2048)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["stage"], "FAILED")
        self.assertEqual(summary["duration"], 5.0)
        self.assertEqual(summary["elapsed_s"], 5.0)
        self.assertEqual(summary["message_summary"], "old message")
        self.assertEqual(summary["error_summary"], "old error")
        self.assertIsNone(summary["failed_phase"])
        self.assertIsNone(summary["last_progress"])
        self.assertIsNone(summary["failed_endpoint"])
        self.assertIsNone(summary["failure_category"])
        self.assertIsNone(summary["retry_result"])
        self.assertIsNone(summary["final_placement"])
        detail = dp.history_detail(legacy_failed)
        self.assertIsNone(detail["failed_phase"])
        self.assertIsNone(detail["last_progress"])
        self.assertIsNone(detail["failed_endpoint"])
        self.assertIsNone(detail["failure_category"])
        self.assertIsNone(detail["retry_result"])
        self.assertIsNone(detail["final_placement"])
        self.assertIsNone(detail["stall_diagnostics"])
        self.assertIsNone(detail["load_diagnostics"])
        self.assertEqual(detail["evidence"], {})
        self.assertEqual(detail["logs"], [])

        legacy_with_logs = {
            **legacy_failed,
            "extra": {
                "log_tail": ["line one", "line two"],
                "attempts": [{"attempt": 1}],
            },
        }
        detail_logs = dp.history_detail(legacy_with_logs)
        self.assertEqual(detail_logs["logs"], ["line one", "line two"])
        self.assertEqual(detail_logs["evidence"]["attempts"], [{"attempt": 1}])
        self.assertIsNone(dp.history_summary(legacy_with_logs)["failure_category"])

    def test_deployment_history_roundtrip_persists_stall_diagnostics_and_attempts(self):
        record = _history_failed_record()
        with tempfile.TemporaryDirectory() as tmp:
            history = deployment_history.DeploymentHistory(Path(tmp) / "history.sqlite3")
            history.start(
                record["request_id"],
                model=record["model"],
                mode=record["mode"],
                ctx=record["ctx"],
                started_at=record["started_at"],
            )
            history.finish(
                record["request_id"],
                "failed",
                message=record["message"],
                error=record["error"],
                finished_at=record["finished_at"],
                extra=record["extra"],
            )
            stored = history.get(record["request_id"])
            self.assertIsNotNone(stored)
            summary = dp.history_summary(stored)
            self.assertEqual(summary["failed_phase"], "TRANSFERRING_WEIGHTS")
            self.assertEqual(summary["failed_endpoint"], "192.168.250.3:50052")
            self.assertEqual(summary["failure_category"], "weight_transfer_stall")
            self.assertEqual(summary["elapsed_s"], 180.0)
            self.assertEqual(summary["retry_result"]["attempted"], True)
            self.assertIn("devices", summary["final_placement"])
            detail = dp.history_detail(stored)
            self.assertEqual(
                detail["extra"]["stall_diagnostics"]["failed_phase"],
                "TRANSFERRING_WEIGHTS",
            )
            self.assertEqual(
                detail["evidence"]["attempts"][0]["cleanup"]["reason"],
                "no_process",
            )
            self.assertEqual(detail["load_diagnostics"]["phase"], "TRANSFERRING_WEIGHTS")
            history.close()


class IdleExclusionRegressionTests(unittest.TestCase):
    def test_idle_legacy_watchdog_and_qualification_prose_do_not_exclude_machines(self):
        state = _add_phone_machines(_qwen35_preview_state())
        # No active preview/plan/accounting exclusion rows while idle.
        state["placement_preview"] = None
        state["schedule_plan"] = None
        state["excluded_devices"] = []
        state.setdefault("memory_accounting", {})
        state["memory_accounting"].update(
            excluded=[], endpoints=[], mobile_candidates=[]
        )
        state["workers_status"] = [
            {
                "name": "cluster-server",
                "endpoint": "127.0.0.1:50053",
                "state": "READY",
                "lifecycle_stage": "Memory verified",
                "participation": "Excluded",
                "qualified": False,
                "excluded": True,
                "exclusion_code": None,
                "exclusion_reason": "Memory not verified",
            },
            {
                "name": "cluster-pc",
                "endpoint": "192.168.250.3:50052",
                "state": "READY",
                "lifecycle_stage": "Memory verified",
                "participation": "Excluded",
                "qualified": False,
                "excluded": True,
                "exclusion_code": None,
                "exclusion_reason": "Memory not verified",
            },
            {
                "name": "galaxy-s10",
                "endpoint": "192.168.250.17:50052",
                "state": "READY",
                "lifecycle_stage": "Standby",
                "participation": "Standby",
                "qualified": True,
                "excluded": False,
                "exclusion_code": None,
                "exclusion_reason": "",
                "mobile": True,
            },
        ]
        for machine in state["machines"]:
            machine["excluded"] = False
            machine["exclusion_code"] = None
            machine["exclusion_reason"] = ""
            machine["serving"] = False
            machine["planned_layers"] = 0
            machine["actual_layers"] = None
            machine["layer_parts"] = []
            machine["layer_actual_parts"] = []
            if "device_state" in machine:
                machine["device_state"].update(
                    {
                        "excluded": None,
                        "exclusion_code": "",
                        "exclusion_reason": "",
                        "serving": False,
                        "state": "standby" if not machine.get("mobile") else "candidate",
                    }
                )
            if machine.get("name") == "cluster-server":
                machine["qualified"] = True
                machine["standby"] = True
                machine["candidate"] = False
                machine["qualification"] = {
                    "state": "unqualified",
                    "reason": "qualification required",
                }
            elif machine.get("name") == "cluster-pc":
                machine["qualified"] = True
                machine["standby"] = True
                machine["candidate"] = False
            else:
                machine["qualified"] = True
                machine["candidate"] = True
                machine["standby"] = False
                machine["qualification"] = {
                    "state": "InferenceQualified",
                    "reason": "explicit operator RPC qualification",
                    "qualified": True,
                }
            if isinstance(machine.get("lifecycle"), dict):
                machine["lifecycle"].update(
                    {
                        "qualified": True,
                        "participation": "Standby",
                        "excluded": False,
                        "exclusion_code": "",
                        "exclusion_reason": "",
                        "reason": "",
                    }
                )
            for device in machine.get("devices") or []:
                if isinstance(device, dict):
                    device["excluded"] = False
                    device["excluded_reason"] = ""
                    device["exclusion_code"] = ""
                    device["exclusion_reason"] = ""
                    device["not_selected"] = False
                    device["selected"] = False
                    device["selection_state"] = ""
                    device["planned_layers"] = 0
                    device["layers"] = 0
        for row in state.get("rpc") or []:
            if isinstance(row, dict):
                row.update(
                    {
                        "planned_layers": 0,
                        "layers": 0,
                        "actual_layers": None,
                        "selected": False,
                        "excluded": False,
                        "not_selected": False,
                        "selection_state": "",
                        "exclusion_code": "",
                        "exclusion_reason": "",
                        "layer_range": None,
                    }
                )
        state["llama"] = {"running": False, "ready": False, "healthy": False}
        ops = dp.build_operations(state)
        summary = ops["summary"]
        self.assertEqual(summary["cluster"]["physical_machine_count"], 5)
        rows = {row["id"]: row for row in summary["workers"]}
        for machine_id in ("cluster-server", "cluster-pc"):
            row = rows[machine_id]
            self.assertFalse(row["excluded"], row)
            self.assertNotEqual(row["state"], "excluded")
            self.assertIsNone(row["allocation"]["planned_layers"])
            self.assertEqual(row["allocation"]["planned_backends"], [])
        for mobile_id in ("galaxy-s10", "galaxy-s23"):
            row = rows[mobile_id]
            self.assertFalse(row["excluded"], row)
            self.assertNotEqual(row["state"], "excluded")
            self.assertIsNone(row["allocation"]["planned_layers"])
        # With global mobile policy disabled, only phones become excluded with
        # the explicit mobile-placement-disabled reason.
        state["mobile_policy"] = {"settings": {"allow_mobile_placement": False}}
        ops_disabled = dp.build_operations(state)
        disabled_rows = {row["id"]: row for row in ops_disabled["summary"]["workers"]}
        for mobile_id in ("galaxy-s10", "galaxy-s23", "iphone-15"):
            row = disabled_rows[mobile_id]
            self.assertTrue(row["excluded"])
            self.assertEqual(row["state"], "excluded")
            self.assertEqual(row["exclusion_category"], "mobile_placement_disabled")
            self.assertIsNone(row["allocation"]["planned_layers"])
        self.assertFalse(disabled_rows["cluster-server"]["excluded"])
        self.assertFalse(disabled_rows["cluster-pc"]["excluded"])

    def test_measured_mobile_memory_deficit_prefers_memory_limited_over_stale_quarantine(self):
        state = _add_phone_machines(_qwen35_preview_state())
        state["placement_preview"] = None
        state["schedule_plan"] = None
        state["excluded_devices"] = []
        state["memory_accounting"] = {
            "mobile_rpc_policy": {
                "enabled": True,
                "worker_overhead_mib": 4403.0,
                "mobile_worker_overhead_mib": 4403.0,
                "mobile_min_reserve_mib": 0.0,
            }
        }
        state["workers_status"] = []
        state["mobile_runtime_monitor"] = {
            "devices": [
                {
                    "endpoint": "192.168.250.17:50052",
                    "state": "quarantined",
                    "excluded": True,
                    "unavailable": True,
                    "exclusion_code": "unavailable_telemetry",
                    "exclusion_reason": "unavailable telemetry for phone: allocatable mobile memory telemetry unavailable",
                    "code": "unavailable_telemetry",
                    "reason": "unavailable telemetry for phone: allocatable mobile memory telemetry unavailable",
                }
            ]
        }
        for machine in state["machines"]:
            if machine.get("name") == "galaxy-s10":
                machine.update(
                    {
                        "allocatable_mib": 3451.0,
                        "telemetry_quality": "measured",
                        "excluded": False,
                        "serving": False,
                        "qualified": True,
                        "candidate": True,
                        "standby": False,
                        "planned_layers": 0,
                        "actual_layers": None,
                        "layer_parts": [],
                        "layer_actual_parts": [],
                    }
                )
                for device in machine.get("devices") or []:
                    if isinstance(device, dict):
                        device.update(
                            {
                                "excluded": False,
                                "not_selected": False,
                                "selected": False,
                                "selection_state": "",
                                "planned_layers": 0,
                                "layers": 0,
                                "allocatable_mib": 3451.0,
                                "telemetry_quality": "measured",
                            }
                        )
        state["llama"] = {"running": False, "ready": False, "healthy": False}
        ops = dp.build_operations(state)
        row = next(w for w in ops["summary"]["workers"] if w["name"] == "galaxy-s10")
        self.assertTrue(row["excluded"])
        self.assertEqual(row["exclusion_category"], "memory_limited")
        self.assertIn("memory", row["exclusion_reason"].lower())
        self.assertIsNone(row["allocation"]["planned_layers"])
        detail = ops["details"]["workers"][row["id"]]
        self.assertEqual(detail["exclusion_code"], "insufficient_allocatable_memory")
        self.assertIn("3451", detail["exclusion_reason"])
        self.assertIn("4403", detail["exclusion_reason"])
        self.assertEqual(detail.get("allocatable_mib"), 3451.0)

    def test_completed_history_omits_stale_failed_phase_and_last_progress(self):
        record = {
            "request_id": "dep-ok",
            "model": "stories15M-q4_0",
            "status": "completed",
            "stage": "READY",
            "started_at": "2026-12-20T12:00:00Z",
            "finished_at": "2026-12-20T12:00:05Z",
            "extra": {
                "attempts": [
                    {
                        "attempt": 1,
                        "stage": "CONNECTING_WORKERS",
                        "finished_at": 10.0,
                    }
                ]
            },
        }
        summary = dp.history_summary(record)
        self.assertEqual(summary["status"], "completed")
        self.assertIsNone(summary["failed_phase"])
        self.assertIsNone(summary["last_progress"])
        self.assertIsNone(summary["failure_category"])
        self.assertIsNone(summary["failed_endpoint"])
        self.assertIsNone(summary["retry_result"])
        detail = dp.history_detail(record)
        self.assertIsNone(detail["failed_phase"])
        self.assertIsNone(detail["last_progress"])



if __name__ == "__main__":
    unittest.main()
