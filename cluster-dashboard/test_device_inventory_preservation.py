"""Regression tests for complete device inventory during active placement.

Covers unselected sibling hardware preservation (e.g. Windows GPU when only
PC CPU is selected), mobile unified telemetry/device rows, phone kind
normalization, multi-device actual allocation mapping, and cached snapshot
reconciliation.
"""

from __future__ import annotations

import copy
import os
import unittest
from contextlib import ExitStack
from unittest import mock

import layer_split
import memory_accounting
import server
import watchdog
import worker_states


PC_ENDPOINT = "192.168.250.3:50052"
SERVER_ENDPOINT = "127.0.0.1:50053"
PHONE_ENDPOINT = "192.168.250.17:50052"
IPHONE_ENDPOINT = "192.168.250.16:50052"
OBSERVED_AT = "2026-12-19T10:00:00+00:00"
MIB = 1024 * 1024


def _pc_peer():
    return {
        "name": "desktop",
        "ip": "192.168.250.3",
        "lan_ip": "192.168.250.3",
        "tailscale_ip": "100.120.221.9",
        "os": "windows",
        "online": True,
        "lan_online": True,
        "tailscale_online": True,
        "mobile": False,
    }


def _server_peer():
    return {
        "name": "cluster-server",
        "ip": "192.168.250.14",
        "lan_ip": "192.168.250.14",
        "tailscale_ip": "100.120.220.60",
        "os": "linux",
        "online": True,
        "lan_online": True,
        "tailscale_online": True,
        "mobile": False,
    }


def _phone_peer(name="galaxy-s10", ip="192.168.250.17", os_name="android"):
    return {
        "name": name,
        "ip": ip,
        "lan_ip": ip,
        "tailscale_ip": "",
        "os": os_name,
        "online": True,
        "lan_online": True,
        "tailscale_online": False,
        "mobile": True,
    }


def _active_llama(*, predicted, enumeration=None, excluded=None, observed_at=OBSERVED_AT, pid=4242):
    placement = {
        "predicted_devices": copy.deepcopy(predicted),
        "devices": copy.deepcopy(predicted),
        "observed_at": observed_at,
        "source": "runtime_log",
        "excluded": copy.deepcopy(excluded or []),
    }
    if enumeration is not None:
        placement["device_enumeration"] = copy.deepcopy(enumeration)
    return {
        "running": True,
        "ready": True,
        "healthy": True,
        "orphan": False,
        "pid": pid,
        "model": "Stories15M",
        "deployment_id": "deploy-1",
        "rpc": ",".join(sorted({row["endpoint"] for row in predicted})),
        "placement_match": True,
        "placement_verification": "runtime_verified",
        "placement": placement,
        "actual_allocation": {
            "devices": [],
            "source": "runtime_log",
            "observed_at": observed_at,
        },
        "membership": {
            "endpoints": sorted({row["endpoint"] for row in predicted}),
            "devices": copy.deepcopy(enumeration if enumeration is not None else predicted),
            "profile": "collective",
        },
        "deployment": {"state": "HEALTHY"},
    }


def _pc_gpu_row(**overrides):
    row = {
        "id": "RPC2",
        "probe_id": "RPC2",
        "device_key": "pc|gpu",
        "backend_id": "pc|gpu",
        "endpoint": PC_ENDPOINT,
        "kind": "gpu",
        "total_mib": 2047,
        "free_mib": 1605,
        "selected": False,
    }
    row.update(overrides)
    return row


def _pc_cpu_row(**overrides):
    row = {
        "id": "RPC3",
        "probe_id": "RPC3",
        "device_key": "pc|cpu",
        "backend_id": "pc|cpu",
        "endpoint": PC_ENDPOINT,
        "kind": "pc-cpu",
        "total_mib": 16269,
        "free_mib": 6009,
        "selected": True,
        "layers": 2,
        "planned_layers": 2,
        "layer_range": [0, 2],
        "split": 2,
    }
    row.update(overrides)
    return row


class StatePatchStack:
    def __init__(
        self,
        *,
        peers,
        rpc=None,
        llama=None,
        mdns=None,
        registry=None,
        server_stats=None,
        memory=(0, 0),
        configured=None,
        pc_name="desktop",
        pc_endpoint=PC_ENDPOINT,
        server_name="cluster-server",
        server_endpoint=SERVER_ENDPOINT,
        phone_name="",
        phone_endpoint="",
    ):
        self.peers = peers
        self.rpc = rpc or []
        self.llama = llama or {"running": False}
        self.mdns = mdns or []
        self.registry = registry or []
        self.server_stats = server_stats or {"ok": False}
        self.memory = memory
        self.configured = configured if configured is not None else [
            ep for ep in (pc_endpoint, server_endpoint, phone_endpoint) if ep
        ]
        self.pc_name = pc_name
        self.pc_endpoint = pc_endpoint
        self.server_name = server_name
        self.server_endpoint = server_endpoint
        self.phone_name = phone_name
        self.phone_endpoint = phone_endpoint
        self.stack = ExitStack()

    def __enter__(self):
        s = self.stack
        s.enter_context(mock.patch.object(server, "PC_NAME", self.pc_name))
        s.enter_context(mock.patch.object(server, "PC_ENDPOINT", self.pc_endpoint))
        s.enter_context(mock.patch.object(server, "SERVER_NAME", self.server_name))
        s.enter_context(mock.patch.object(server, "SERVER_ENDPOINT", self.server_endpoint))
        s.enter_context(mock.patch.object(server, "PHONE_NAME", self.phone_name))
        s.enter_context(mock.patch.object(server, "PHONE_ENDPOINT", self.phone_endpoint))
        s.enter_context(mock.patch.object(server, "cluster_peers", return_value=self.peers))
        s.enter_context(mock.patch.object(server, "discover_live_workers", return_value=[]))
        s.enter_context(mock.patch.object(server, "mdns_services", return_value=self.mdns))
        s.enter_context(mock.patch.object(server, "_registry_rows", return_value=self.registry))
        s.enter_context(mock.patch.object(server, "memory_status", return_value=self.memory))
        s.enter_context(mock.patch.object(server, "server_stats", return_value=self.server_stats))
        s.enter_context(mock.patch.object(server, "refresh_rpc", return_value=self.rpc))
        s.enter_context(mock.patch.object(server, "configured_rpc_endpoints", return_value=self.configured))
        s.enter_context(mock.patch.object(server, "port_open", return_value=False))
        s.enter_context(
            mock.patch.object(
                server,
                "ollama_state",
                return_value={"running": False, "models": [], "loaded": []},
            )
        )
        s.enter_context(mock.patch.object(server, "nvidia_gpus", return_value=[]))
        s.enter_context(mock.patch.object(server, "llama_status", return_value=self.llama))
        s.enter_context(mock.patch.object(server, "adaptive_scheduler_state", return_value={}))
        s.enter_context(mock.patch.object(server, "inference_active_count", return_value=0))
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)


class InventoryPreservationBase(unittest.TestCase):
    cache_keys = (
        "rpc",
        "rpc_at",
        "rpc_observed_at",
        "schedule_plan",
        "schedule_model",
        "schedule_mode",
        "schedule_ctx",
        "auto_distribute",
        "live",
        "live_at",
        "phone_hosts",
        "endpoints",
        "rpc_probe_failures",
    )

    def setUp(self):
        watchdog.reset_watchdog_for_tests()
        self.cache_backup = {
            key: copy.deepcopy(server._cache.get(key))
            for key in self.cache_keys
        }
        with server._lock:
            server._cache["rpc"] = []
            server._cache["rpc_at"] = 0.0
            server._cache["rpc_observed_at"] = 0.0
            server._cache["schedule_plan"] = None
            server._cache["schedule_model"] = ""
            server._cache["schedule_mode"] = "fastest"
            server._cache["schedule_ctx"] = 2048
            server._cache["auto_distribute"] = True
            server._cache["live"] = []
            server._cache["live_at"] = 0.0
            server._cache["phone_hosts"] = set()
            server._cache["endpoints"] = ""
            server._cache["rpc_probe_failures"] = {}

    def tearDown(self):
        watchdog.reset_watchdog_for_tests()
        with server._lock:
            for key, value in self.cache_backup.items():
                if value is None:
                    server._cache.pop(key, None)
                else:
                    server._cache[key] = value


class ActiveSubsetInventoryTests(InventoryPreservationBase):
    def test_build_state_preserves_unselected_pc_gpu_in_inventory(self):
        cpu = _pc_cpu_row()
        gpu = _pc_gpu_row()
        llama = _active_llama(
            predicted=[cpu],
            enumeration=[gpu, cpu],
            excluded=[{
                "device_key": "pc|gpu",
                "id": "RPC2",
                "endpoint": PC_ENDPOINT,
                "kind": "gpu",
                "code": "not_selected",
                "reason": "Not selected by scheduler for this mode",
            }],
        )
        with StatePatchStack(peers=[_pc_peer()], rpc=[copy.deepcopy(cpu)], llama=llama):
            state = server.build_state()

        rpc_rows = [row for row in state["rpc"] if row["endpoint"] == PC_ENDPOINT]
        self.assertEqual(len(rpc_rows), 2)
        by_key = {row.get("device_key"): row for row in rpc_rows}
        self.assertEqual(set(by_key), {"pc|gpu", "pc|cpu"})

        gpu_rpc = by_key["pc|gpu"]
        self.assertEqual(gpu_rpc["kind"], "gpu")
        self.assertEqual(gpu_rpc["total_mib"], 2047)
        self.assertEqual(gpu_rpc["free_mib"], 1605)
        self.assertFalse(gpu_rpc["selected"])
        self.assertFalse(gpu_rpc["active_placement"])
        self.assertFalse(gpu_rpc["serving"])
        self.assertTrue(gpu_rpc["standby"])
        self.assertTrue(gpu_rpc["not_selected"])
        self.assertEqual(gpu_rpc["planned_layers"], 0)
        self.assertIsNone(gpu_rpc["actual_layers"])

        cpu_rpc = by_key["pc|cpu"]
        self.assertTrue(cpu_rpc["selected"])
        self.assertTrue(cpu_rpc["active_placement"])
        self.assertTrue(cpu_rpc["serving"])
        self.assertFalse(cpu_rpc["standby"])
        self.assertEqual(cpu_rpc["planned_layers"], 2)

        machine = next(m for m in state["machines"] if m["name"] == "desktop")
        self.assertIsInstance(machine["gpus"], list)
        self.assertEqual(len(machine["gpus"]), 1)
        self.assertEqual(machine["gpus"][0]["total"], 2047 * MIB)
        self.assertEqual(machine["gpus"][0]["free"], 1605 * MIB)

        self.assertEqual(len(machine["devices"]), 2)
        devices_by_key = {row.get("device_key"): row for row in machine["devices"]}
        m_gpu = devices_by_key["pc|gpu"]
        m_cpu = devices_by_key["pc|cpu"]
        self.assertEqual(m_gpu["kind"], "gpu")
        self.assertEqual(m_gpu["total"], 2047 * MIB)
        self.assertEqual(m_gpu["free"], 1605 * MIB)
        self.assertFalse(m_gpu["selected"])
        self.assertTrue(m_gpu["standby"])
        self.assertTrue(m_gpu["not_selected"])
        self.assertEqual(m_gpu["planned_layers"], 0)
        self.assertIsNone(m_gpu["actual_layers"])
        self.assertEqual(m_cpu["kind"], "pc-cpu")
        self.assertTrue(m_cpu["selected"])
        self.assertTrue(m_cpu["serving"])
        self.assertEqual(m_cpu["planned_layers"], 2)

        # layer_parts contains selected planned parts only (CPU), no GPU entry.
        self.assertEqual(len(machine["layer_parts"]), 1)
        part = machine["layer_parts"][0]
        self.assertEqual(part["kind"], "pc-cpu")
        self.assertTrue(part["selected"])
        self.assertTrue(part["serving"])
        self.assertEqual(part["planned_layers"], 2)
        self.assertIsNone(part["actual_layers"])
        self.assertIsNone(machine["layer_actual"])
        self.assertIsNone(machine["actual_layers"])

        excluded = [
            row for row in state["excluded_devices"]
            if row.get("device_key") == "pc|gpu"
        ]
        self.assertTrue(excluded)
        self.assertEqual(excluded[0]["code"], "not_selected")
        self.assertEqual(excluded[0]["total_mib"], 2047)
        self.assertEqual(excluded[0]["free_mib"], 1605)
        self.assertFalse(excluded[0]["selected"])
        self.assertTrue(excluded[0]["standby"])
        self.assertEqual(excluded[0]["planned_layers"], 0)
        self.assertIsNone(excluded[0]["actual_layers"])

        machine_state = machine["device_state"]
        self.assertIsNone(machine_state["actual_layers"])
        state_devices = {row.get("device_key"): row for row in machine_state["devices"]}
        self.assertEqual(set(state_devices), {"pc|gpu", "pc|cpu"})
        self.assertFalse(state_devices["pc|gpu"]["selected"])
        self.assertTrue(state_devices["pc|gpu"]["standby"])
        self.assertIsNone(state_devices["pc|gpu"]["actual_layers"])
        self.assertEqual(state_devices["pc|cpu"]["planned_layers"], 2)
        top_devices = {
            row.get("device_key"): row for row in state["device_state"]["devices"]
        }
        self.assertIn("pc|gpu", top_devices)
        self.assertFalse(top_devices["pc|gpu"]["selected"])

    def test_refresh_rpc_keeps_cached_sibling_when_active_placement_selects_subset(self):
        cpu = _pc_cpu_row()
        del cpu["selected"]
        old_observed = "2026-12-19T09:00:00+00:00"
        cached = [
            {
                "id": "RPC0",
                "endpoint": PC_ENDPOINT,
                "device_key": "pc|gpu",
                "backend_id": "pc|gpu",
                "kind": "gpu",
                "total_mib": 2047,
                "free_mib": 1605,
                "observation_source": "rpc_probe",
                "provenance": "rpc_probe",
                "observed_at": old_observed,
                "memory_source": "rpc_free",
            },
            {
                "id": "RPC1",
                "endpoint": PC_ENDPOINT,
                "device_key": "pc|cpu",
                "backend_id": "pc|cpu",
                "kind": "pc-cpu",
                "total_mib": 16269,
                "free_mib": 6100,
                "observation_source": "rpc_probe",
                "provenance": "rpc_probe",
                "observed_at": old_observed,
            },
        ]
        llama = _active_llama(predicted=[cpu])
        with server._lock:
            server._cache["rpc"] = cached
        with (
            mock.patch.object(server, "rpc_targets", return_value=PC_ENDPOINT),
            mock.patch.object(
                server,
                "_list_rpc_devices_resilient",
                side_effect=AssertionError("active covered endpoint must not be probed"),
            ),
        ):
            rows = server.refresh_rpc(force=True, scope="core", llama=llama)

        self.assertEqual(len(rows), 2)
        by_key = {row["device_key"]: row for row in rows}
        gpu = by_key["pc|gpu"]
        self.assertEqual(gpu["total_mib"], 2047)
        self.assertEqual(gpu["free_mib"], 1605)
        self.assertEqual(gpu["observation_source"], "rpc_probe")
        self.assertEqual(gpu["provenance"], "rpc_probe")
        self.assertEqual(gpu["observed_at"], old_observed)
        self.assertFalse(gpu["active_placement"])
        self.assertFalse(gpu["selected"])
        self.assertTrue(gpu["standby"])
        self.assertTrue(gpu["not_selected"])
        self.assertEqual(gpu["planned_layers"], 0)
        self.assertIsNone(gpu["actual_layers"])
        cpu_row = by_key["pc|cpu"]
        self.assertTrue(cpu_row["selected"])
        self.assertTrue(cpu_row["active_placement"])
        self.assertEqual(cpu_row["observation_source"], "verified_placement")
        self.assertEqual(cpu_row["observed_at"], OBSERVED_AT)

    def test_placement_excluded_rows_merge_into_preview_and_excluded_devices(self):
        cpu = _pc_cpu_row()
        gpu = _pc_gpu_row()
        llama = _active_llama(
            predicted=[cpu],
            enumeration=[gpu, cpu],
            excluded=[{
                "device_key": "pc|gpu",
                "endpoint": PC_ENDPOINT,
                "kind": "gpu",
                "code": "not_selected",
                "reason": "Not selected by scheduler for this mode",
            }],
        )
        preview = {
            "ok": True,
            "available": True,
            "error": None,
            "warnings": [],
            "model": {"model_id": "fixture", "n_layers": 6},
            "ctx": 2048,
            "mode": "fastest",
            "auto_distribute": True,
            "plan": {"ok": True, "n_layers": 6, "devices": [], "excluded": []},
            "devices": [],
            "excluded": [],
            "capacity": {"sufficient": True, "deficit_mib": 0},
            "fingerprint": "fp",
            "computed_at": 1.0,
        }
        with (
            StatePatchStack(peers=[_pc_peer()], rpc=[copy.deepcopy(cpu)], llama=llama),
            mock.patch.object(server, "build_placement_preview", return_value=copy.deepcopy(preview)),
        ):
            with server._lock:
                server._cache["schedule_model"] = "fixture"
            state = server.build_state()
        preview_excluded = state["placement_preview"]["excluded"]
        self.assertTrue(any(row.get("device_key") == "pc|gpu" for row in preview_excluded))
        plan_excluded = state["placement_preview"]["plan"]["excluded"]
        self.assertTrue(any(row.get("device_key") == "pc|gpu" for row in plan_excluded))
        self.assertTrue(any(row.get("device_key") == "pc|gpu" for row in state["excluded_devices"]))

    def test_server_endpoint_subset_preserves_both_devices(self):
        cpu = {
            "id": "RPC1",
            "device_key": "server|cpu",
            "endpoint": SERVER_ENDPOINT,
            "kind": "server-cpu",
            "total_mib": 16000,
            "free_mib": 8000,
            "layers": 2,
            "selected": True,
        }
        gpu = {
            "id": "RPC0",
            "device_key": "server|gpu",
            "endpoint": SERVER_ENDPOINT,
            "kind": "server-gpu",
            "total_mib": 2047,
            "free_mib": 1600,
            "selected": False,
        }
        llama = _active_llama(predicted=[cpu], enumeration=[gpu, cpu])
        with StatePatchStack(
            peers=[_server_peer()],
            rpc=[copy.deepcopy(cpu)],
            llama=llama,
            pc_name="",
            pc_endpoint="",
            configured=[SERVER_ENDPOINT],
        ):
            state = server.build_state()
        server_rpc = [row for row in state["rpc"] if row["endpoint"] == SERVER_ENDPOINT]
        self.assertEqual({row["device_key"] for row in server_rpc}, {"server|gpu", "server|cpu"})
        machine = next(m for m in state["machines"] if m["name"] == "cluster-server")
        self.assertEqual({row["device_key"] for row in machine["devices"]}, {"server|gpu", "server|cpu"})
        self.assertTrue(machine["gpus"])
        self.assertEqual(machine["gpus"][0]["total"], 2047 * MIB)
        self.assertEqual([p["kind"] for p in machine["layer_parts"]], ["server-cpu"])


class MobileInventoryTests(InventoryPreservationBase):
    def test_android_active_placement_populates_gpus_devices_and_phone_kind(self):
        phone_row = {
            "id": "RPC4",
            "probe_id": "RPC4",
            "device_key": "phone|s10",
            "backend_id": "phone|s10",
            "endpoint": PHONE_ENDPOINT,
            "kind": "extra-gpu",
            "total_mib": 7424,
            "free_mib": 3500,
            "layers": 1,
            "selected": True,
        }
        llama = _active_llama(predicted=[phone_row], enumeration=[phone_row])
        with StatePatchStack(
            peers=[_phone_peer()],
            rpc=[],
            llama=llama,
            configured=[PHONE_ENDPOINT],
            pc_name="",
            pc_endpoint="",
            server_name="",
            server_endpoint="",
        ):
            state = server.build_state()

        phone_rpc = next(row for row in state["rpc"] if row["endpoint"] == PHONE_ENDPOINT)
        self.assertEqual(phone_rpc["kind"], "phone")
        self.assertTrue(phone_rpc["mobile"])
        self.assertTrue(phone_rpc["selected"])

        machine = next(m for m in state["machines"] if m["name"] == "galaxy-s10")
        self.assertTrue(machine["online"])
        self.assertEqual(machine["worker"], "up")
        self.assertEqual(machine["ram_total"], 7424 * MIB)
        self.assertEqual(machine["ram_free"], 3500 * MIB)
        self.assertIsInstance(machine["gpus"], list)
        self.assertEqual(len(machine["gpus"]), 1)
        self.assertEqual(machine["gpus"][0]["name"], "GPU (Vulkan)")
        self.assertEqual(machine["gpus"][0]["total"], 7424 * MIB)
        self.assertEqual(machine["gpus"][0]["free"], 3500 * MIB)

        self.assertIsInstance(machine["devices"], list)
        self.assertEqual(len(machine["devices"]), 1)
        device = machine["devices"][0]
        self.assertEqual(device["kind"], "phone")
        self.assertTrue(device.get("unified"))
        self.assertEqual(device["total"], 7424 * MIB)
        self.assertEqual(device["free"], 3500 * MIB)
        self.assertTrue(device["selected"])
        self.assertTrue(device["serving"])
        self.assertEqual(device["planned_layers"], 1)
        self.assertIsNone(device["actual_layers"])

        self.assertEqual(len(machine["layer_parts"]), 1)
        part = machine["layer_parts"][0]
        self.assertEqual(part["kind"], "phone")
        self.assertIn("Phone", part["name"])
        self.assertTrue(part["selected"])
        self.assertTrue(part["serving"])
        self.assertIsNone(machine["layer_actual"])

        accounting = next(
            row for row in state["memory_accounting"]["endpoints"]
            if row["endpoint"] == PHONE_ENDPOINT
        )
        self.assertEqual(accounting["kind"], "phone")

        # Active phone workers must not contradict themselves in workers_status.
        worker = next(
            row for row in state["workers_status"]
            if row["endpoint"] == PHONE_ENDPOINT
        )
        self.assertTrue(worker["active_placement"])
        self.assertTrue(worker["serving"])
        self.assertTrue(worker["qualified"])
        self.assertEqual(worker["participation"], "Serving")
        self.assertFalse(worker["excluded"])
        self.assertEqual(worker["lifecycle_stage"], "Serving")

    def test_iphone_keeps_metal_gpu_label_and_emits_unified_device(self):
        iphone_row = {
            "id": "RPC5",
            "probe_id": "RPC5",
            "device_key": "phone|iphone",
            "backend_id": "phone|iphone",
            "endpoint": IPHONE_ENDPOINT,
            "kind": "gpu",
            "total_mib": 7000,
            "free_mib": 5000,
            "layers": 1,
            "selected": True,
        }
        llama = _active_llama(predicted=[iphone_row], enumeration=[iphone_row])
        with StatePatchStack(
            peers=[_phone_peer("iphone", "192.168.250.16", "ios")],
            rpc=[],
            llama=llama,
            configured=[IPHONE_ENDPOINT],
            pc_name="",
            pc_endpoint="",
            server_name="",
            server_endpoint="",
        ):
            state = server.build_state()
        machine = next(m for m in state["machines"] if m["name"] == "iphone")
        self.assertEqual(machine["gpus"][0]["name"], "Apple GPU (Metal)")
        self.assertEqual(machine["gpus"][0]["total"], 7000 * MIB)
        self.assertEqual(len(machine["devices"]), 1)
        self.assertEqual(machine["devices"][0]["kind"], "phone")
        self.assertEqual(machine["devices"][0]["total"], 7000 * MIB)
        self.assertEqual(machine["devices"][0]["free"], 5000 * MIB)
        self.assertEqual(state["rpc"][0]["kind"], "phone")

    def test_android_unified_memory_not_double_counted(self):
        phone_rows = [
            {
                "id": "RPC0",
                "endpoint": PHONE_ENDPOINT,
                "kind": "extra-gpu",
                "total_mib": 8000,
                "free_mib": 4000,
                "device_key": "phone|a",
            },
            {
                "id": "RPC1",
                "endpoint": PHONE_ENDPOINT,
                "kind": "extra-gpu",
                "total_mib": 8000,
                "free_mib": 4000,
                "device_key": "phone|b",
            },
        ]
        with mock.patch.dict(
            os.environ,
            {
                "COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "1",
                "COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB": "0",
            },
        ):
            budgets, _excluded = layer_split.build_budgets(
                phone_rows,
                phone_hosts={"192.168.250.17"},
                online_endpoints={PHONE_ENDPOINT},
            )
            self.assertEqual({budget.kind for budget in budgets}, {"phone"})
            self.assertEqual(
                {budget.shared_group for budget in budgets},
                {"unified:192.168.250.17"},
            )
            accounts = memory_accounting.account_endpoints(
                phone_rows,
                phone_hosts={"192.168.250.17"},
                online_endpoints={PHONE_ENDPOINT},
            )
            self.assertEqual({account.kind for account in accounts}, {"phone"})
            self.assertEqual({account.shared_group for account in accounts}, {"unified:192.168.250.17"})
            self.assertEqual(memory_accounting.unified_reported_free_mib(accounts), 4000)
            for account in accounts:
                self.assertEqual(account.reserves.safety_reserve_mib, 768)

    def test_android_placement_machine_memory_summary_counts_unified_pool_once(self):
        phone_row = {
            "id": "RPC4",
            "device_key": "phone|s10",
            "endpoint": PHONE_ENDPOINT,
            "kind": "extra-gpu",
            "total_mib": 7424,
            "free_mib": 3500,
            "layers": 1,
            "selected": True,
        }
        llama = _active_llama(predicted=[phone_row], enumeration=[phone_row])
        with StatePatchStack(
            peers=[_phone_peer()],
            rpc=[],
            llama=llama,
            configured=[PHONE_ENDPOINT],
            pc_name="",
            pc_endpoint="",
            server_name="",
            server_endpoint="",
        ):
            state = server.build_state()
        machine = next(m for m in state["machines"] if m["name"] == "galaxy-s10")
        self.assertEqual(
            server.machine_free_bytes(machine),
            3500 * MIB,
        )
        self.assertEqual(state["ram_free"], 3500 * MIB)


class PhoneKindNormalizationTests(unittest.TestCase):
    def test_annotate_rpc_device_qualification_normalizes_phone_kind(self):
        rows = server._annotate_rpc_device_qualification(
            [{
                "endpoint": "10.0.1.10:50052",
                "kind": "extra-gpu",
                "total_mib": 8000,
                "free_mib": 6000,
            }],
            phone_hosts={"10.0.1.10"},
            mdns_by_ip={},
            registry_rows=[],
            failures={},
        )
        self.assertEqual(rows[0]["kind"], "phone")
        self.assertTrue(rows[0]["mobile"])
        self.assertTrue(rows[0]["phone"])

    def test_phone_safety_reserve_768_and_shared_unified_group(self):
        with mock.patch.dict(
            os.environ,
            {
                "COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "1",
                "COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB": "0",
            },
        ):
            budgets, _excluded = layer_split.build_budgets(
                [{
                    "id": "RPC0",
                    "endpoint": "10.0.1.10:50052",
                    "kind": "extra-gpu",
                    "total_mib": 8000,
                    "free_mib": 6000,
                    "mobile": True,
                }],
                phone_hosts={"10.0.1.10"},
                online_endpoints={"10.0.1.10:50052"},
            )
            self.assertEqual(len(budgets), 1)
            self.assertEqual(budgets[0].kind, "phone")
            self.assertEqual(budgets[0].shared_group, "unified:10.0.1.10")
            self.assertEqual(layer_split.safety_margin_mib(budgets[0].kind), 768)


class ActualAllocationMappingTests(unittest.TestCase):
    def test_multi_device_endpoint_actual_mapping_uses_persistent_identity(self):
        gpu = _pc_gpu_row(selected=True, placement_index=0)
        cpu = _pc_cpu_row(placement_index=1)
        llama = {
            "running": True,
            "placement": {
                "predicted_devices": [gpu, cpu],
                "devices": [gpu, cpu],
            },
            "actual_allocation": {
                "devices": [
                    {"placement_index": 0, "id": "RPC0", "layers": 12},
                    {"placement_index": 1, "id": "RPC1", "layers": 29},
                ],
                "source": "runtime_log",
            },
        }
        mapping = server._actual_shares_by_endpoint(llama)
        self.assertIn("pc|gpu", mapping)
        self.assertIn("pc|cpu", mapping)
        self.assertIn("placement:0", mapping)
        self.assertIn("placement:1", mapping)
        self.assertNotIn(PC_ENDPOINT, mapping)
        self.assertEqual(mapping["pc|gpu"]["layers"], 12)
        self.assertEqual(mapping["pc|cpu"]["layers"], 29)
        self.assertAlmostEqual(mapping["pc|gpu"]["share"], 12 / 41)
        self.assertAlmostEqual(mapping["pc|cpu"]["share"], 29 / 41)

        item = {"worker": "up", "name": "desktop", "ip": "192.168.250.3"}
        parts = [dict(gpu), dict(cpu)]
        server.attach_layer_allocation(item, parts, actual_by_endpoint=mapping)
        self.assertEqual(len(item["layer_parts"]), 2)
        self.assertEqual(len(item["layer_actual_parts"]), 2)
        by_key = {
            part.get("device_key"): part for part in item["layer_actual_parts"]
        }
        self.assertEqual(set(by_key), {"pc|gpu", "pc|cpu"})
        self.assertEqual(by_key["pc|gpu"]["layers"], 12)
        self.assertEqual(by_key["pc|cpu"]["layers"], 29)
        self.assertAlmostEqual(item["layer_actual"], 1.0)


class CachedSnapshotReconciliationTests(InventoryPreservationBase):
    def _cached_snapshot(self):
        cpu = _pc_cpu_row(selected=True)
        gpu = _pc_gpu_row()
        return {
            "llama": {
                "running": True,
                "ready": True,
                "healthy": True,
                "model": "old-model",
                "deployment_id": "old-deploy",
                "pid": 1111,
                "placement_verification": "runtime_verified",
                "placement": {
                    "predicted_devices": [gpu, cpu],
                    "devices": [gpu, cpu],
                },
            },
            "rpc": [
                {
                    "id": "RPC3",
                    "endpoint": PC_ENDPOINT,
                    "device_key": "pc|cpu",
                    "kind": "pc-cpu",
                    "total_mib": 16269,
                    "free_mib": 6009,
                    "selected": True,
                    "active_placement": True,
                    "serving": True,
                    "standby": False,
                    "not_selected": False,
                    "selection_state": "selected",
                    "planned_layers": 2,
                    "layers": 2,
                    "actual_layers": 2,
                },
                {
                    "id": "RPC2",
                    "endpoint": PC_ENDPOINT,
                    "device_key": "pc|gpu",
                    "kind": "gpu",
                    "total_mib": 2047,
                    "free_mib": 1605,
                    "selected": False,
                    "active_placement": False,
                    "serving": False,
                    "standby": True,
                    "not_selected": True,
                    "selection_state": "not_selected",
                    "planned_layers": 0,
                    "layers": 0,
                    "actual_layers": None,
                },
            ],
            "machines": [{
                "name": "desktop",
                "ip": "192.168.250.3",
                "online": True,
                "worker": "up",
                "active_member": True,
                "inference_member": True,
                "serving": True,
                "layer_actual": 1.0,
                "layer_actual_parts": [{"share": 1.0, "actual_layers": 41}],
                "layer_predicted": 1.0,
                "layer_share": 1.0,
                "planned_layers": 2,
                "gpus": [{"name": "GPU", "total": 2047 * MIB, "free": 1605 * MIB}],
                "devices": [
                    {
                        "endpoint": PC_ENDPOINT,
                        "device_key": "pc|cpu",
                        "kind": "pc-cpu",
                        "total": 16269 * MIB,
                        "free": 6009 * MIB,
                        "selected": True,
                        "active_placement": True,
                        "serving": True,
                        "standby": False,
                        "not_selected": False,
                        "selection_state": "selected",
                        "planned_layers": 2,
                        "layers": 2,
                        "actual_layers": 2,
                    },
                    {
                        "endpoint": PC_ENDPOINT,
                        "device_key": "pc|gpu",
                        "kind": "gpu",
                        "total": 2047 * MIB,
                        "free": 1605 * MIB,
                        "selected": False,
                        "active_placement": False,
                        "serving": False,
                        "standby": True,
                        "not_selected": True,
                        "selection_state": "not_selected",
                        "planned_layers": 0,
                        "layers": 0,
                        "actual_layers": None,
                    },
                ],
                "layer_parts": [{
                    "name": "CPU",
                    "kind": "pc-cpu",
                    "endpoint": PC_ENDPOINT,
                    "device_key": "pc|cpu",
                    "share": 1.0,
                    "layers": 2,
                    "planned_layers": 2,
                    "actual_layers": 2,
                    "selected": True,
                    "active_placement": True,
                    "serving": True,
                    "standby": False,
                    "not_selected": False,
                    "selection_state": "selected",
                }],
                "device_state": {
                    "state": "serving",
                    "online": True,
                    "worker": "up",
                    "active_member": True,
                    "inference_member": True,
                    "serving": True,
                    "planned_layers": 2,
                    "actual_layers": 2,
                    "devices": [],
                    "freshness": {
                        "active_member": True,
                        "inference_member": True,
                        "serving": True,
                        "placement_observed_at": OBSERVED_AT,
                    },
                },
            }],
            "device_state": {
                "placement": {
                    "active": True,
                    "verification": "runtime_verified",
                    "source": "runtime_log",
                    "observed_at": OBSERVED_AT,
                    "active_endpoints": [PC_ENDPOINT],
                },
                "active_members": [PC_ENDPOINT],
                "machines": [],
                "devices": [],
            },
            "workers_status": [],
            "worker_ladder": [],
            "inference_members": [PC_ENDPOINT],
        }

    def test_cached_snapshot_clears_stale_active_selection_and_planned_metadata(self):
        snapshot = self._cached_snapshot()
        live = {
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
        reconciled = server._reconcile_cached_snapshot_with_live_llama(snapshot, live)
        # Original cached object is untouched.
        self.assertTrue(snapshot["machines"][0]["devices"][0]["active_placement"])
        machine = reconciled["machines"][0]
        self.assertFalse(machine["active_member"])
        self.assertFalse(machine["serving"])
        self.assertIsNone(machine["layer_actual"])
        self.assertEqual(machine["layer_actual_parts"], [])
        part = machine["layer_parts"][0]
        self.assertFalse(part["selected"])
        self.assertFalse(part["serving"])
        self.assertFalse(part["active_placement"])
        self.assertFalse(part["standby"])
        self.assertEqual(part["selection_state"], "")
        self.assertEqual(part["planned_layers"], 0)
        self.assertEqual(part["layers"], 0)
        self.assertEqual(part["share"], 0.0)
        self.assertIsNone(part["actual_layers"])
        self.assertIsNone(machine["layer_predicted"])
        self.assertIsNone(machine["layer_share"])
        for device in machine["devices"]:
            self.assertFalse(device.get("active_placement"))
            self.assertFalse(device.get("selected"))
            self.assertFalse(device.get("serving"))
            self.assertEqual(device.get("planned_layers"), 0)
            self.assertIsNone(device.get("actual_layers"))
        for row in reconciled["rpc"]:
            self.assertFalse(row.get("active_placement"))
            self.assertFalse(row.get("selected"))
            self.assertFalse(row.get("serving"))
            self.assertEqual(row.get("planned_layers"), 0)
            self.assertIsNone(row.get("actual_layers"))
        self.assertFalse(reconciled["device_state"]["placement"]["active"])
        self.assertEqual(reconciled["device_state"]["active_members"], [])

    def test_cached_snapshot_updates_selection_on_new_deployment_identity(self):
        snapshot = self._cached_snapshot()
        cpu = _pc_cpu_row()
        gpu = _pc_gpu_row()
        live = _active_llama(
            predicted=[cpu],
            enumeration=[gpu, cpu],
            pid=2222,
        )
        live["model"] = "new-model"
        live["deployment_id"] = "new-deploy"
        reconciled = server._reconcile_cached_snapshot_with_live_llama(snapshot, live)
        machine = reconciled["machines"][0]
        self.assertTrue(machine["serving"])
        self.assertIsNone(machine["layer_actual"])
        self.assertEqual(machine["layer_actual_parts"], [])
        parts = machine["layer_parts"]
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0]["device_key"], "pc|cpu")
        self.assertTrue(parts[0]["selected"])
        self.assertTrue(parts[0]["serving"])
        self.assertIsNone(parts[0]["actual_layers"])
        self.assertEqual(parts[0]["planned_layers"], 2)
        self.assertEqual(parts[0]["layers"], 2)
        devices = {row["device_key"]: row for row in machine["devices"]}
        self.assertTrue(devices["pc|cpu"]["selected"])
        self.assertTrue(devices["pc|cpu"]["serving"])
        self.assertFalse(devices["pc|gpu"]["selected"])
        self.assertTrue(devices["pc|gpu"]["standby"])
        self.assertTrue(devices["pc|gpu"]["not_selected"])
        self.assertEqual(devices["pc|gpu"]["planned_layers"], 0)
        self.assertIsNone(devices["pc|gpu"]["actual_layers"])
        # New active placement has no actual layer observation -> null, not old.
        self.assertIsNone(machine["device_state"]["actual_layers"])


if __name__ == "__main__":
    unittest.main()
