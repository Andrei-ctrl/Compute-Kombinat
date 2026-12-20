#!/usr/bin/env python3
"""Regression matrix for dynamic per-device mobile backend placement."""

from __future__ import annotations

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest import mock

import distributed
import launch_plan as lp
from layer_split import build_budgets, schedule_layers
import mdns_discovery
import memory_accounting
import memory_admission
import mobile_canary
import mobile_policy
import mobile_qualification
import mobile_rpc_policy
import mobile_runtime
import mobile_telemetry
import mobile_worker_profiles
import server
import worker_registry
import worker_states

MIB = 1024 * 1024
ENV_KEYS = (
    "COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED",
    "MOBILE_RPC_ENABLED",
    "COMPUTE_KOMBINAT_MOBILE_ALLOW_PLACEMENT",
    "MOBILE_ALLOW_PLACEMENT",
    "COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB",
    "MOBILE_WORKER_OVERHEAD_MIB",
    "COMPUTE_KOMBINAT_MOBILE_MIN_LAYER_SHARE",
    "MOBILE_MIN_LAYER_SHARE",
    "COMPUTE_KOMBINAT_MOBILE_MIN_RESERVE_MIB",
    "MOBILE_MIN_RESERVE_MIB",
    "COMPUTE_KOMBINAT_MOBILE_MAX_LAYER_SHARE",
    "MOBILE_MAX_LAYER_SHARE",
    "COMPUTE_KOMBINAT_MOBILE_MAX_LAYER_SHARE_QUALIFIED",
    "MOBILE_MAX_LAYER_SHARE_QUALIFIED",
    "COMPUTE_KOMBINAT_MOBILE_OVERHEAD_MARGIN_MIB",
    "MOBILE_OVERHEAD_MARGIN_MIB",
    "COMPUTE_KOMBINAT_MOBILE_TELEMETRY_TTL_S",
    "MOBILE_TELEMETRY_TTL_S",
    "COMPUTE_KOMBINAT_MOBILE_AUTOMATIC_FALLBACK",
    "MOBILE_AUTOMATIC_FALLBACK",
    "COMPUTE_KOMBINAT_MOBILE_POLICY_PATH",
    "MOBILE_POLICY_PATH",
    "COMPUTE_KOMBINAT_MOBILE_WORKER_PROFILES_PATH",
    "MOBILE_WORKER_PROFILES_PATH",
    "COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH",
    "MOBILE_QUALIFICATION_PATH",
    "COMPUTE_KOMBINAT_MOBILE_CANARY_EVIDENCE_TTL_S",
    "MOBILE_CANARY_EVIDENCE_TTL_S",
)


def _clean_env(**values):
    base = {key: "" for key in ENV_KEYS}
    base.update({key: str(value) for key, value in values.items()})
    return mock.patch.dict(os.environ, base)


@contextmanager
def _tmp_env(tmp: str, **extra):
    values = {
        "COMPUTE_KOMBINAT_MOBILE_POLICY_PATH": str(Path(tmp) / "mobile_policy.json"),
        "COMPUTE_KOMBINAT_MOBILE_WORKER_PROFILES_PATH": str(
            Path(tmp) / "mobile_worker_profiles.json"
        ),
        "COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH": str(
            Path(tmp) / "mobile_qualification.json"
        ),
    }
    values.update(extra)
    with _clean_env(**values):
        yield


def _phone(endpoint="10.0.1.1:50052", ident="P1", *, allocatable=12000.0, free=4000.0,
           total=16000.0, observed_at=None, **extra):
    row = {
        "id": ident,
        "endpoint": endpoint,
        "total_mib": total,
        "free_mib": free,
        "allocatable_mib": allocatable,
        "kind": "phone",
        "platform": "android",
        "device_key": f"phone|{ident}",
        "qualified": True,
        "rpc_compatible": True,
        "observed_at": observed_at or time.time(),
    }
    if allocatable is None:
        row.pop("allocatable_mib", None)
    row.update(extra)
    return row


def _desktop(endpoint="10.0.0.1:50052", ident="PC", **extra):
    row = {
        "id": ident,
        "endpoint": endpoint,
        "total_mib": 32000,
        "free_mib": 24000,
        "kind": "server-cpu",
        "device_key": f"desktop|{ident}",
    }
    row.update(extra)
    return row


def _argv(rpc, device, split):
    return ["llama-server", "--rpc", rpc, "--device", device, "--tensor-split", split]


class FakeHandler:
    def __init__(self, path, body=b"{}", client_ip="127.0.0.1"):
        self.path = path
        self.headers = {"Content-Length": str(len(body)), "Host": "127.0.0.1:8787"}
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


class TelemetryContractTests(unittest.TestCase):
    def test_explicit_mdns_alloc_is_post_overhead_model_budget(self):
        phone = _phone(
            allocatable=3451.0,
            allocatable_mib_source="mdns_txt_alloc",
        )
        budget = mobile_rpc_policy.mobile_admission_budget(phone)
        self.assertTrue(budget["allocatable_includes_worker_overhead"])
        self.assertEqual(budget["mobile_worker_overhead_mib"], 0.0)
        self.assertEqual(budget["reported_mobile_worker_overhead_mib"], 4403.0)
        self.assertAlmostEqual(budget["usable_mib"], 3451.0, places=2)

    def test_ios_usable_ram_txt_is_post_overhead_capacity(self):
        txt = {
            "id": "worker-iphone",
            "ram": "2917",
            "total": "5688",
            "bw": "28.8",
            "model": "iPhone",
            "backends": "cpu,metal,rpc",
            "proto": "12.0.0",
        }
        records = [
            {"name": "_privatelm._tcp.local", "type": mdns_discovery._TYPE_PTR, "target": "PrivateLM iPhone._privatelm._tcp.local"},
            {"name": "PrivateLM iPhone._privatelm._tcp.local", "type": mdns_discovery._TYPE_SRV, "target": "iPhone.local", "port": 50052},
            {"name": "PrivateLM iPhone._privatelm._tcp.local", "type": mdns_discovery._TYPE_TXT, "txt": txt},
            {"name": "iPhone.local", "type": mdns_discovery._TYPE_A, "address": "192.168.250.8"},
        ]
        service = mdns_discovery.records_to_services(records)[0]
        self.assertEqual(service["allocatable_mib"], 2917.0)
        self.assertEqual(service["allocatable_mib_source"], "mdns_txt_ios_usable_ram")
        self.assertTrue(service["allocatable_includes_worker_overhead"])
        self.assertEqual(service["telemetry_quality"], "estimated")
        contract = mobile_telemetry.memory_contract(service)
        self.assertEqual(contract["allocatable_memory"], 2917.0)
        self.assertEqual(contract["allocatable_basis_source"], "mdns_txt_ios_usable_ram")
        self.assertTrue(contract["allocatable_includes_worker_overhead"])
        budget = mobile_rpc_policy.mobile_admission_budget(
            service,
            kv_mib=0.0,
            compute_buffers_mib=192.0,
            rpc_overhead_mib=128.0,
            safety_margin_mib=768.0,
            now=time.time(),
        )
        self.assertEqual(budget["excluded_code"], "", budget["excluded_reason"])
        self.assertTrue(budget["allocatable_includes_worker_overhead"])
        self.assertEqual(budget["mobile_worker_overhead_mib"], 0.0)
        self.assertEqual(budget["reported_mobile_worker_overhead_mib"], 4403.0)
        self.assertAlmostEqual(budget["usable_mib"], 2917.0 - 768.0 - 192.0 - 128.0, places=2)

        # Android raw ``ram`` without an explicit ``alloc`` remains raw
        # available memory (not post-overhead capacity).
        android_txt = dict(txt, model="SM-G973F", backends="cpu,rpc")
        android_records = [
            {
                **record,
                "target": str(record.get("target") or "").replace("iPhone", "SM-G973F"),
                "txt": android_txt if record["type"] == mdns_discovery._TYPE_TXT else record.get("txt"),
            }
            for record in records
        ]
        android_records[0]["target"] = "PrivateLM SM-G973F._privatelm._tcp.local"
        android_records[1]["name"] = "PrivateLM SM-G973F._privatelm._tcp.local"
        android_records[1]["target"] = "Android.local"
        android_records[2]["name"] = "PrivateLM SM-G973F._privatelm._tcp.local"
        android_records[3]["name"] = "Android.local"
        android_service = mdns_discovery.records_to_services(android_records)[0]
        self.assertIsNone(android_service["allocatable_mib"])
        self.assertFalse(android_service["allocatable_includes_worker_overhead"])

    def test_persistent_min_layer_share_override_and_env_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            with _tmp_env(tmp):
                settings, ok = mobile_policy.update_policy_settings(
                    {"mobile_min_layer_share": 0.05}
                )
                self.assertTrue(ok)
                self.assertEqual(settings["mobile_min_layer_share"], 0.05)
                self.assertEqual(mobile_rpc_policy.mobile_min_layer_share(3), 0.05)
                self.assertEqual(
                    mobile_rpc_policy.mobile_min_layer_share_source(3),
                    "mobile_policy:mobile_min_layer_share",
                )
                self.assertEqual(
                    mobile_rpc_policy.mobile_min_layer_share_layers(3, 40), 2
                )
                with mock.patch.dict(
                    os.environ, {"MOBILE_MIN_LAYER_SHARE": "25%"}
                ):
                    self.assertEqual(
                        mobile_rpc_policy.mobile_min_layer_share(3), 0.25
                    )
                    self.assertEqual(
                        mobile_rpc_policy.mobile_min_layer_share_source(3),
                        "MOBILE_MIN_LAYER_SHARE",
                    )

    def test_mdns_txt_parses_alloc_reserve_rss_native_and_cache(self):
        txt = {
            "id": "worker-s10",
            "ram": "4400",
            "total": "7400",
            "alloc": "3451",
            "reserve": "1024",
            "rss": "820",
            "native": "1430",
            "cache": "96",
            "proto": "12.0.0",
        }
        records = [
            {"name": "_privatelm._tcp.local", "type": mdns_discovery._TYPE_PTR, "target": "PrivateLM S10._privatelm._tcp.local"},
            {"name": "PrivateLM S10._privatelm._tcp.local", "type": mdns_discovery._TYPE_SRV, "target": "S10.local", "port": 50052},
            {"name": "PrivateLM S10._privatelm._tcp.local", "type": mdns_discovery._TYPE_TXT, "txt": txt},
            {"name": "S10.local", "type": mdns_discovery._TYPE_A, "address": "192.168.250.17"},
        ]
        service = mdns_discovery.records_to_services(records)[0]
        self.assertEqual(service["allocatable_mib"], 3451.0)
        self.assertEqual(service["reserve_mib"], 1024.0)
        self.assertEqual(service["rss_mib"], 820.0)
        self.assertEqual(service["native_allocations_mib"], 1430.0)
        self.assertEqual(service["backend_cache_mib"], 96.0)
        self.assertEqual(service["telemetry_quality"], "measured")
        contract = mobile_telemetry.memory_contract(service)
        self.assertEqual(contract["allocatable_memory"], 3451.0)
        self.assertEqual(contract["physical_memory"], 7400.0)
        self.assertEqual(contract["system_available_memory"], 4400.0)
        self.assertEqual(contract["worker_rss"], 820.0)
        self.assertEqual(contract["worker_native_allocations"], 1430.0)
        self.assertEqual(contract["worker_backend_cache"], 96.0)
        self.assertEqual(contract["telemetry_quality"], "measured")

    def test_fresh_estimated_stale_and_missing_quality_never_invent_values(self):
        now = time.time()
        fresh = mobile_telemetry.memory_contract(_phone(observed_at=now), now=now)
        self.assertEqual(fresh["telemetry_quality"], "measured")
        self.assertEqual(fresh["allocatable_memory"], 12000.0)
        raw_ram = mobile_telemetry.memory_contract(
            {"free_mib": 4300, "total_mib": 7000, "observed_at": now}, now=now
        )
        self.assertEqual(raw_ram["telemetry_quality"], "estimated")
        self.assertEqual(raw_ram["allocatable_memory"], 4300.0)
        self.assertEqual(raw_ram["allocatable_basis"], "raw_available")
        stale = mobile_telemetry.memory_contract(
            {"allocatable_mib": 3451, "observed_at": now - 600}, now=now
        )
        self.assertEqual(stale["telemetry_quality"], "stale")
        self.assertEqual(stale["scheduling_capacity_mib"], 0.0)
        marked = mobile_telemetry.memory_contract(
            {"allocatable_mib": 3451, "stale": True, "observed_at": now}, now=now
        )
        self.assertEqual(marked["telemetry_quality"], "stale")
        missing = mobile_telemetry.memory_contract({"endpoint": "10.9.9.9:50052"}, now=now)
        self.assertEqual(missing["telemetry_quality"], "unavailable")
        self.assertIsNone(missing["allocatable_memory"])
        self.assertIsNone(missing["physical_memory"])
        self.assertIsNone(missing["worker_rss"])
        self.assertEqual(missing["scheduling_capacity_mib"], 0.0)

    def test_worker_registry_contract_propagation_and_stale_zero(self):
        now = time.time()
        reg = worker_registry.WorkerRegistry(path=None, heartbeat_ttl_s=100.0)
        with mock.patch.object(worker_registry, "_now", return_value=now):
            created = reg.register(
                {
                    "device_id": "worker-s10",
                    "platform": "android",
                    "endpoints": {"lan": "192.168.250.17:50052"},
                    "allocatable_mib": 3451,
                    "memory_total_mib": 7400,
                    "memory_available_mib": 4400,
                    "reserve_mib": 1024,
                    "worker_rss_mib": 820,
                    "worker_native_allocations_mib": 1430,
                    "worker_backend_cache_mib": 96,
                }
            )
            rows = reg.snapshot(now=now)
        self.assertEqual(created["reserve_mib"], 1024)
        contract = rows[0]["memory_contract"]
        self.assertEqual(contract["allocatable_memory"], 3451.0)
        self.assertEqual(contract["worker_native_allocations"], 1430.0)
        self.assertEqual(rows[0]["telemetry_quality"], "measured")
        stale_row = dict(rows[0])
        stale_row["metrics"] = {"allocatable_mib": 3451}
        stale_row["metrics_observed_at"] = now - 3600
        stale_row["metrics_received_at"] = now - 3600
        stale_row.pop("memory_contract", None)
        stale_contract = mobile_telemetry.memory_contract(stale_row, now=now)
        self.assertEqual(stale_contract["telemetry_quality"], "stale")
        self.assertEqual(stale_contract["scheduling_capacity_mib"], 0.0)


class ProfilePolicyApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = _tmp_env(self.tmp.name)
        self.env.__enter__()
        self.addCleanup(self.env.__exit__, None, None, None)
        mobile_runtime.reset_runtime_monitor_for_tests()
        self.addCleanup(mobile_runtime.reset_runtime_monitor_for_tests)

    def test_profile_store_validation_margin_and_scheduler_formula(self):
        default = mobile_worker_profiles.effective_worker_overhead({"endpoint": "10.0.1.1:50052"})
        self.assertEqual(default["worker_overhead_mib"], 4403.0)
        self.assertFalse(default["profile_measured"])
        self.assertEqual(default["overhead_source"], mobile_worker_profiles.DEFAULT_OVERHEAD_SOURCE)
        with self.assertRaises(ValueError):
            mobile_worker_profiles.upsert_profile(
                {"device_id": "s10", "worker_overhead_mib": 1200, "peak_overhead_mib": 1300}
            )
        with self.assertRaises(ValueError):
            mobile_worker_profiles.upsert_profile(
                {
                    "device_id": "s10",
                    "worker_overhead_mib": 1200,
                    "peak_overhead_mib": 1100,
                    "sample_count": 2,
                    "evidence": {"cycles": 2},
                }
            )
        profile, ok = mobile_worker_profiles.upsert_profile(
            {
                "device_id": "s10",
                "endpoint": "10.0.1.1:50052",
                "worker_overhead_mib": 1150,
                "peak_overhead_mib": 1300,
                "confidence": 0.9,
                "sample_count": 3,
                "evidence": {"cycles": [1200, 1300, 1150], "method": "lmkd stress"},
            }
        )
        self.assertTrue(ok)
        self.assertTrue(profile["measured"])
        self.assertEqual(mobile_policy.update_policy_settings({"mobile_overhead_margin_mib": 100})[1], True)
        effective = mobile_worker_profiles.effective_worker_overhead(
            {"endpoint": "10.0.1.1:50052"},
            overhead_margin_mib=100,
        )
        self.assertEqual(effective["worker_overhead_mib"], 1400.0)
        self.assertEqual(effective["peak_overhead_mib"], 1300.0)
        self.assertEqual(effective["overhead_margin_mib"], 100.0)
        self.assertTrue(effective["profile_measured"])
        self.assertTrue(effective["overhead_source"].startswith("profile:s10"))

        phone = _phone(allocatable=12000, sustained_qualification=True)
        plan = schedule_layers([phone], model_mib=1000.0, n_layers=10, mode="fastest", kv_mib=0, min_devices=1)
        self.assertTrue(plan.ok, plan.error)
        expected = 12000.0 - 1300.0 - 100.0 - 768.0 - 192.0 - 128.0
        row = plan.devices[0]
        self.assertAlmostEqual(row["usable_mib"], expected, places=2)
        self.assertEqual(row["peak_worker_overhead_mib"], 1300.0)
        self.assertEqual(row["overhead_margin_mib"], 100.0)
        self.assertEqual(row["mobile_worker_overhead_mib"], 1400.0)
        self.assertTrue(row["overhead_profile_measured"])
        self.assertEqual(row["memory_basis_source"], "allocatable_mib")

        admit_row = dict(plan.devices[0], id="RPC0", layers=1, split=1, layer_range=[0, 1])
        admitted = memory_admission.validate_launch_admission(
            argv=_argv("10.0.1.1:50052", "RPC0", "1"),
            devices=[admit_row],
            placement={"tensor_split": "1", "predicted_devices": [admit_row]},
            layer_sizes_mib=[1000.0],
            kv_mib=0,
        )
        evidence = admitted["devices"][0]
        self.assertAlmostEqual(evidence["usable_mib"], expected, places=2)
        self.assertEqual(evidence["reserves_mib"]["peak_worker_overhead_mib"], 1300.0)
        self.assertEqual(evidence["reserves_mib"]["overhead_margin_mib"], 100.0)
        self.assertTrue(evidence["profile_measured"])

    def test_policy_and_profiles_http_routes_validate_and_persist(self):
        body = json.dumps(
            {
                "settings": {
                    "mobile_min_reserve_mib": 250,
                    "mobile_max_layer_share": 0.2,
                    "automatic_fallback": False,
                }
            }
        ).encode()
        handler = FakeHandler("/api/mobile/policy", body)
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
        ):
            server.Handler.do_POST(handler)
        code, payload, _content, _headers = handler.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["settings"]["mobile_min_reserve_mib"], 250.0)
        self.assertEqual(payload["settings"]["mobile_max_layer_share"], 0.2)
        self.assertFalse(payload["settings"]["automatic_fallback"])
        stored = mobile_policy.load_store()["settings"]
        self.assertEqual(stored["mobile_min_reserve_mib"], 250.0)
        self.assertNotEqual(mobile_policy.policy_fingerprint(), "")

        bad = FakeHandler("/api/mobile/policy", json.dumps({"settings": {"mobile_max_layer_share": 7}}).encode())
        with mock.patch.object(server, "HOST", "127.0.0.1"), mock.patch.object(server, "AUTH_TOKEN", ""):
            server.Handler.do_POST(bad)
        self.assertEqual(bad.responses[0][0], 400)

        get_handler = FakeHandler("/api/mobile/policy")
        with mock.patch.object(server, "HOST", "127.0.0.1"), mock.patch.object(server, "AUTH_TOKEN", ""):
            server.Handler.do_GET(get_handler)
        self.assertEqual(get_handler.responses[0][0], 200)
        self.assertIn("runtime_monitor", get_handler.responses[0][1])

        profile_body = json.dumps(
            {
                "device_id": "s23",
                "endpoint": "10.0.1.2:50052",
                "worker_overhead_mib": 900,
                "peak_overhead_mib": 1000,
                "confidence": 0.8,
                "sample_count": 2,
                "evidence": {"cycles": [900, 1000]},
            }
        ).encode()
        ph = FakeHandler("/api/workers/mobile-profiles", profile_body)
        with mock.patch.object(server, "HOST", "127.0.0.1"), mock.patch.object(server, "AUTH_TOKEN", ""):
            server.Handler.do_POST(ph)
        self.assertEqual(ph.responses[0][0], 200)
        self.assertEqual(ph.responses[0][1]["profile"]["peak_overhead_mib"], 1000.0)
        bad_ph = FakeHandler(
            "/api/workers/mobile-profiles",
            json.dumps({"device_id": "s23", "peak_overhead_mib": 1000}).encode(),
        )
        with mock.patch.object(server, "HOST", "127.0.0.1"), mock.patch.object(server, "AUTH_TOKEN", ""):
            server.Handler.do_POST(bad_ph)
        self.assertEqual(bad_ph.responses[0][0], 400)
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(server, "_worker_registry_view", return_value=[]),
        ):
            pg = FakeHandler("/api/workers/mobile-profiles")
            server.Handler.do_GET(pg)
        self.assertEqual(pg.responses[0][0], 200)
        self.assertEqual(pg.responses[0][1]["count"], 1)

    def test_dashboard_policy_payload_aliases_roundtrip(self):
        body = json.dumps(
            {
                "allow_mobile_placement": True,
                "mobile_min_reserve_mib": 128,
                "mobile_max_share_pct": 25,
                "automatic_fallback": False,
                "canary_unit": "tokens",
                "canary_size": 256,
                "canary_tokens": 256,
            }
        ).encode()
        handler = FakeHandler("/api/mobile/policy", body)
        with mock.patch.object(server, "HOST", "127.0.0.1"), mock.patch.object(server, "AUTH_TOKEN", ""):
            server.Handler.do_POST(handler)
        code, payload, _content, _headers = handler.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["settings"]["mobile_max_layer_share"], 0.25)
        self.assertEqual(payload["settings"]["mobile_canary_unit"], "tokens")
        self.assertEqual(payload["settings"]["mobile_canary_size"], 256)
        self.assertFalse(payload["settings"]["automatic_fallback"])
        self.assertEqual(payload["mobile_max_share_pct"], 25.0)
        self.assertEqual(payload["canary_unit"], "tokens")
        self.assertEqual(payload["canary_tokens"], 256)
        self.assertEqual(payload["canary_layers"], None)
        stored = mobile_policy.load_store()["settings"]
        self.assertEqual(stored["mobile_max_layer_share"], 0.25)
        self.assertEqual(stored["mobile_canary_unit"], "tokens")
        get_handler = FakeHandler("/api/mobile/policy")
        with mock.patch.object(server, "HOST", "127.0.0.1"), mock.patch.object(server, "AUTH_TOKEN", ""):
            server.Handler.do_GET(get_handler)
        self.assertEqual(get_handler.responses[0][0], 200)
        loaded = get_handler.responses[0][1]
        self.assertEqual(loaded["allow_mobile_placement"], True)
        self.assertEqual(loaded["mobile_min_reserve_mib"], 128.0)
        self.assertEqual(loaded["mobile_max_share_pct"], 25.0)
        self.assertEqual(loaded["canary_unit"], "tokens")
        self.assertEqual(loaded["canary_size"], 256)
        bad_unit = FakeHandler(
            "/api/mobile/policy",
            json.dumps({"canary_unit": "gigabytes", "canary_size": 2}).encode(),
        )
        with mock.patch.object(server, "HOST", "127.0.0.1"), mock.patch.object(server, "AUTH_TOKEN", ""):
            server.Handler.do_POST(bad_unit)
        self.assertEqual(bad_unit.responses[0][0], 400)
        bad_mix = FakeHandler(
            "/api/mobile/policy",
            json.dumps({"canary_unit": "layers", "canary_layers": 1, "canary_tokens": 2}).encode(),
        )
        with mock.patch.object(server, "HOST", "127.0.0.1"), mock.patch.object(server, "AUTH_TOKEN", ""):
            server.Handler.do_POST(bad_mix)
        self.assertEqual(bad_mix.responses[0][0], 400)

    def test_min_reserve_and_kill_switch_controls(self):
        mobile_policy.update_policy_settings({"mobile_min_reserve_mib": 500})
        phone = _phone(allocatable=9000, sustained_qualification=True)
        plan = schedule_layers([phone], model_mib=1000.0, n_layers=10, mode="fastest", kv_mib=0, min_devices=1)
        self.assertTrue(plan.ok, plan.error)
        expected = 9000.0 - 4403.0 - 500.0 - 768.0 - 192.0 - 128.0
        self.assertAlmostEqual(plan.devices[0]["usable_mib"], expected, places=2)
        self.assertEqual(plan.devices[0]["mobile_min_reserve_mib"], 500.0)
        mobile_policy.update_policy_settings({"allow_mobile_placement": False})
        with mock.patch.dict(
            os.environ,
            {"COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "", "MOBILE_RPC_ENABLED": ""},
        ):
            plan2 = schedule_layers(
                [_desktop(), phone], model_mib=1000.0, n_layers=10, mode="collective", kv_mib=0, min_devices=1
            )
            self.assertTrue(plan2.ok, plan2.error)
            self.assertEqual([row["endpoint"] for row in plan2.devices], [_desktop()["endpoint"]])
            excluded = next(row for row in plan2.excluded if row["mobile"])
            self.assertEqual(excluded["code"], mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE)


class PerDeviceAdmissionAndSchedulingTests(unittest.TestCase):
    def test_stale_and_missing_telemetry_zero_capacity_exclude_only_device(self):
        now = time.time()
        stale = _phone(endpoint="10.0.1.1:50052", ident="STALE", observed_at=now - 600)
        missing = _phone(endpoint="10.0.1.2:50052", ident="MISSING", allocatable=None, free=None, total=None)
        missing.pop("free_mib", None)
        missing.pop("total_mib", None)
        plan = schedule_layers(
            [_desktop(), stale, missing],
            model_mib=1000.0,
            n_layers=10,
            mode="collective",
            kv_mib=0,
            min_devices=1,
        )
        self.assertTrue(plan.ok, plan.error)
        self.assertEqual([row["endpoint"] for row in plan.devices], ["10.0.0.1:50052"])
        by_id = {row["id"]: row for row in plan.excluded}
        self.assertEqual(by_id["STALE"]["code"], "stale_telemetry")
        self.assertIn("stale telemetry", by_id["STALE"]["reason"])
        self.assertEqual(by_id["STALE"]["telemetry_quality"], "stale")
        self.assertEqual(by_id["STALE"]["usable_mib"], 0.0)
        self.assertGreater(by_id["STALE"]["deficit_mib"], 0.0)
        self.assertEqual(by_id["MISSING"]["code"], "unavailable_telemetry")
        self.assertIn("unavailable telemetry", by_id["MISSING"]["reason"])
        self.assertIsNone(by_id["MISSING"]["allocatable_memory"])

    def test_multiple_phones_independent_budget_and_allocatable_basis(self):
        now = time.time()
        fresh = _phone(endpoint="10.0.1.1:50052", ident="S10", allocatable=12000, observed_at=now)
        low = _phone(endpoint="10.0.1.2:50052", ident="S23LOW", allocatable=2500, observed_at=now)
        plan = schedule_layers(
            [_desktop(), fresh, low],
            model_mib=2000.0,
            n_layers=40,
            mode="collective",
            kv_mib=64,
            min_devices=1,
        )
        self.assertTrue(plan.ok, plan.error)
        by_id_ex = {row["id"]: row for row in plan.excluded}
        self.assertEqual(by_id_ex["S23LOW"]["code"], "insufficient_allocatable_memory")
        self.assertIn("insufficient allocatable memory", by_id_ex["S23LOW"]["reason"])
        self.assertEqual(by_id_ex["S23LOW"]["allocatable_memory_mib"], 2500.0)
        self.assertGreater(by_id_ex["S23LOW"]["deficit_mib"], 0.0)
        phone_rows = [row for row in plan.devices if row["mobile"]]
        self.assertEqual([row["id"] for row in phone_rows], ["S10"])
        row = phone_rows[0]
        # kv share: 2 eligible devices *? build uses online count 3 for initial
        # per-device budget; verify exposed reserve breakdown matches formula.
        reserves = row["mobile_reserves"]
        expected = (
            row["allocatable_memory_mib"]
            - reserves["peak_worker_overhead_mib"]
            - reserves["overhead_margin_mib"]
            - reserves["kv_reserve_mib"]
            - reserves["compute_buffers_mib"]
            - reserves["rpc_overhead_mib"]
            - reserves["safety_reserve_mib"]
            - reserves["mobile_min_reserve_mib"]
        )
        self.assertAlmostEqual(row["usable_mib"], expected, places=2)
        self.assertEqual(row["memory_basis_source"], "allocatable_mib")
        self.assertEqual(row["telemetry_quality"], "measured")
        self.assertLessEqual(row["layers"], max(row["phone_min_layers"], int(40 * 0.15 + 1e-9)))

    def test_max_layer_share_cap_and_sustained_expansion_and_infeasible(self):
        with _clean_env():
            phone = _phone(allocatable=20000, observed_at=time.time())
            base = schedule_layers(
                [_desktop(), phone],
                model_mib=4000.0,
                n_layers=40,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(base.ok, base.error)
            phone_row = next(row for row in base.devices if row["mobile"])
            self.assertLessEqual(phone_row["layers"], 6)
            self.assertEqual(phone_row["mobile_max_layers_share"], 6)

            sustained = _phone(
                allocatable=20000, observed_at=time.time(), sustained_qualification=True
            )
            expanded = schedule_layers(
                [_desktop(), sustained],
                model_mib=4000.0,
                n_layers=40,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertTrue(expanded.ok, expanded.error)
            phone_exp = next(row for row in expanded.devices if row["mobile"])
            self.assertGreater(phone_exp["layers"], 6)
            self.assertLessEqual(phone_exp["layers"], 39)
            self.assertTrue(phone_exp["sustained_qualified"])

        with _clean_env(COMPUTE_KOMBINAT_MOBILE_MAX_LAYER_SHARE="0.05"):
            infeasible = schedule_layers(
                [_desktop(), _phone(allocatable=20000, observed_at=time.time())],
                model_mib=4000.0,
                n_layers=40,
                mode="collective",
                kv_mib=0,
                min_devices=1,
            )
            self.assertFalse(infeasible.ok)
            self.assertIn("max layer share infeasible", infeasible.error.lower())

    def test_mixed_planner_canonical_invariance_and_complete_layers(self):
        now = time.time()
        devices = [
            _desktop("10.0.0.1:50052", "PC"),
            _desktop("10.0.0.2:50052", "LINUX", kind="extra-cpu"),
            _phone("10.0.1.1:50052", "S10", allocatable=6000, observed_at=now),
        ]
        layer_sizes = [120.0] * 10  # each complete layer 120 MiB
        outcomes = []
        for order in (devices, list(reversed(devices)), [devices[1], devices[0], devices[2]]):
            with _clean_env():
                plan = schedule_layers(
                    [dict(row) for row in order],
                    model_mib=sum(layer_sizes),
                    n_layers=10,
                    layer_sizes_mib=layer_sizes,
                    mode="collective",
                    kv_mib=0,
                    min_devices=1,
                )
            self.assertTrue(plan.ok, plan.error)
            self.assertEqual(sum(row["layers"] for row in plan.devices), 10)
            outcomes.append(
                [(row["device_key"], row["layers"], row["layer_range"]) for row in plan.devices]
            )
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[0], outcomes[2])
        phone_row = next(row for row in plan.devices if row["mobile"])
        # 15% of 10 layers: mandatory minimum rounds UP to 2 whole layers.
        self.assertLessEqual(phone_row["layers"], 2)
        self.assertGreaterEqual(phone_row["layers"], 2)

    def test_memory_accounting_capacity_and_admission_stale_code(self):
        now = time.time()
        stale = _phone(endpoint="10.0.1.1:50052", ident="STALE", observed_at=now - 1000)
        summary = memory_accounting.cluster_capacity(
            [stale],
            phone_hosts={"10.0.1.1"},
            online_endpoints={"10.0.1.1:50052"},
        )
        state = summary.as_dict()
        self.assertEqual(state["allocatable_mib"], 0.0)
        account = summary.endpoints[0]
        self.assertFalse(account.deployable)
        self.assertIn("stale telemetry", account.excluded_reason)
        self.assertEqual(account.telemetry_quality, "stale")
        row = dict(stale, id="RPC0", layers=1, split=1, layer_range=[0, 1])
        with self.assertRaises(memory_admission.AdmissionError) as raised:
            memory_admission.validate_launch_admission(
                argv=_argv("10.0.1.1:50052", "RPC0", "1"),
                devices=[row],
                placement={"tensor_split": "1", "predicted_devices": [row]},
                layer_sizes_mib=[100.0],
                kv_mib=0,
            )
        self.assertEqual(raised.exception.code, "stale_telemetry")


class CanaryMonitorAndFallbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = _tmp_env(self.tmp.name)
        self.env.__enter__()
        self.addCleanup(self.env.__exit__, None, None, None)
        mobile_runtime.reset_runtime_monitor_for_tests()
        self.addCleanup(mobile_runtime.reset_runtime_monitor_for_tests)
        worker_states.reset_worker_states_for_tests()
        self.addCleanup(worker_states.reset_worker_states_for_tests)

    def _record(self, endpoint="10.0.1.1:50052", *, canary=True, latency=True, observed_at=None):
        now_iso = observed_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        gates = [
            {
                "id": gate_id,
                "required": True,
                "passed": True,
                "status": "passed",
                "detail": f"{gate_id} passed",
                "evidence": {"ok": True},
                "observed_at": now_iso,
            }
            for gate_id in (
                mobile_qualification.GATE_DIRECT_LIST_DEVICES,
                mobile_qualification.GATE_RPC_PROTOCOL,
                mobile_qualification.GATE_MEMORY_ADMISSION,
            )
        ]
        if canary:
            gates.append(
                {
                    "id": mobile_qualification.GATE_SMALL_MODEL_CANARY,
                    "required": True,
                    "passed": True,
                    "status": "passed",
                    "detail": "small canary passed",
                    "evidence": {"ok": True, "model": "stories15M"},
                    "observed_at": now_iso,
                }
            )
        if latency:
            gates.append(
                {
                    "id": mobile_qualification.GATE_LATENCY_BANDWIDTH,
                    "required": True,
                    "passed": True,
                    "status": "passed",
                    "detail": "latency passed",
                    "evidence": {"latency_ms": 18.0, "bandwidth_gbps": 20.0},
                    "observed_at": now_iso,
                }
            )
        return {
            "endpoint": endpoint,
            "name": "S10",
            "platform": "android",
            "mobile": True,
            "qualified": True,
            "state": worker_states.INFERENCE_QUALIFIED,
            "protocol": {"detected": "12.0.0", "required": "12.0.0", "compatible": True, "mismatch": False, "status": "compatible"},
            "gates": gates,
            "qualified_at": now_iso,
        }

    def test_preflight_ignores_excluded_phone_rows(self):
        endpoint = "10.0.1.9:50052"
        excluded_phone = {
            "endpoint": endpoint,
            "kind": "phone",
            "mobile": True,
            "reason": "insufficient_allocatable_memory",
        }
        desktop = _desktop()
        placement = {
            "predicted_devices": [desktop],
            "devices": [desktop],
            "excluded": [excluded_phone],
        }
        self.assertEqual(mobile_runtime.placement_mobile_endpoints(placement), [])
        result = mobile_canary.preflight_mobile_placement(
            placement,
            live_endpoints={endpoint},
            now=time.time(),
        )
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["required"])
        self.assertEqual(result["endpoints"], [])

        selected = _phone(endpoint=endpoint, allocatable=3451, observed_at=time.time())
        planned = {
            "predicted_devices": [selected],
            "devices": [selected],
            "excluded": [selected],
        }
        self.assertEqual(
            [row["endpoint"] for row in mobile_runtime.placement_mobile_endpoints(planned)],
            [endpoint],
        )
        checked = mobile_canary.preflight_mobile_placement(
            planned,
            live_endpoints={endpoint},
            now=time.time(),
        )
        self.assertFalse(checked["ok"])
        self.assertTrue(checked["required"])

    def test_canary_preflight_fresh_gates_and_fail_closed_reasons(self):
        endpoint = "10.0.1.1:50052"
        now = time.time()
        row = _phone(endpoint=endpoint, allocatable=3451, observed_at=now)
        placement = {"predicted_devices": [row], "devices": [row]}
        record = self._record(endpoint, observed_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)))
        passed = mobile_canary.preflight_mobile_placement(
            placement,
            live_endpoints={endpoint},
            qualification_lookup=lambda _ep: record,
            now=now,
        )
        self.assertTrue(passed["ok"], passed)
        self.assertEqual(passed["mode"], "evidence_preflight")

        missing_canary = mobile_canary.preflight_mobile_placement(
            placement,
            live_endpoints={endpoint},
            qualification_lookup=lambda _ep: self._record(endpoint, canary=False),
            now=now,
        )
        self.assertFalse(missing_canary["ok"])
        self.assertIn(missing_canary["failure_code"], {"canary_evidence_missing", "canary_failed"})

        old_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 40 * 86400))
        stale_gate = mobile_canary.preflight_mobile_placement(
            placement,
            live_endpoints={endpoint},
            qualification_lookup=lambda _ep: self._record(endpoint, observed_at=old_iso),
            now=now,
        )
        self.assertFalse(stale_gate["ok"])
        self.assertEqual(stale_gate["failure_code"], "canary_evidence_stale")

        stale_telemetry_row = _phone(endpoint=endpoint, allocatable=3451, observed_at=now - 600)
        stale_placement = {"predicted_devices": [stale_telemetry_row], "devices": [stale_telemetry_row]}
        stale_tel = mobile_canary.preflight_mobile_placement(
            stale_placement,
            live_endpoints={endpoint},
            qualification_lookup=lambda _ep: record,
            now=now,
        )
        self.assertFalse(stale_tel["ok"])
        self.assertEqual(stale_tel["failure_code"], "stale_telemetry")

        no_live = mobile_canary.preflight_mobile_placement(
            placement,
            live_endpoints=set(),
            qualification_lookup=lambda _ep: record,
            now=now,
        )
        self.assertFalse(no_live["ok"])
        self.assertIn(no_live["failure_code"], {"worker_handshake_failed", "live_rpc_evidence_missing"})

        runner_fail = mobile_canary.preflight_mobile_placement(
            placement,
            live_endpoints={endpoint},
            qualification_lookup=lambda _ep: record,
            canary_runner=lambda _ep, _cfg: {"ok": False, "error": "boom"},
            now=now,
        )
        self.assertFalse(runner_fail["ok"])
        self.assertEqual(runner_fail["failure_code"], "mobile_canary_failed")
        self.assertIn("boom", runner_fail["failure_reason"])

    def test_qualification_evidence_route_persists_without_qualifying(self):
        endpoint = "10.0.1.20:50052"
        body = json.dumps(
            {
                "endpoint": endpoint,
                "evidence": {
                    "canary": {"ok": True, "model": "stories15M", "latency_ms": 120},
                    "latency": {"latency_ms": 18.5, "bandwidth_gbps": 20.0},
                },
            }
        ).encode()
        handler = FakeHandler("/api/workers/qualification-evidence", body)
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
        ):
            server.Handler.do_POST(handler)
        code, payload, _content, _headers = handler.responses[0]
        self.assertEqual(code, 200)
        self.assertTrue(payload["persisted"])
        self.assertIn("canary", payload["pending_gate_evidence"])
        record = mobile_qualification.get_qualification(endpoint)
        self.assertIsNotNone(record)
        self.assertFalse(mobile_qualification.record_is_qualified(record))
        # Qualification still fails closed without the live probe/gates.
        with self.assertRaises(server.MobileQualificationError):
            server.qualify_mobile_endpoint(endpoint, timeout=0.1)

    def test_pending_evidence_merges_into_qualification_probe(self):
        endpoint = "10.0.1.21:50052"
        cache_backup = {
            key: server._cache.get(key)
            for key in ("live", "phone_hosts", "rpc_probe_failures", "state")
        }
        with server._lock:
            server._cache.update(
                {
                    "live": [
                        {
                            "endpoint": endpoint,
                            "name": "Galaxy Pending",
                            "os": "android",
                            "mobile": True,
                            "ip": "10.0.1.21",
                        }
                    ],
                    "phone_hosts": {"10.0.1.21"},
                    "rpc_probe_failures": {},
                    "state": None,
                }
            )
        self.addCleanup(
            lambda: (
                server._lock.acquire(),
                server._cache.update(cache_backup),
                server._lock.release(),
            )
        )
        evidence_resp = FakeHandler(
            "/api/workers/qualification-evidence",
            json.dumps(
                {
                    "endpoint": endpoint,
                    "evidence": {
                        "canary": {"ok": True, "model": "stories15M", "latency_ms": 80},
                        "latency": {"latency_ms": 12.0, "bandwidth_gbps": 20.0},
                    },
                }
            ).encode(),
        )
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
        ):
            server.Handler.do_POST(evidence_resp)
        self.assertEqual(evidence_resp.responses[0][0], 200)

        proc = types.SimpleNamespace(
            stdout="RPC protocol version: 12.0.0\nRPC0: 10.0.1.21:50052 (8000 MiB, 6100 MiB free)\n",
            stderr="",
            returncode=0,
        )
        qualify_resp = FakeHandler(
            "/api/workers/qualify",
            json.dumps({"endpoint": endpoint, "allocatable_mib": 6500}).encode(),
        )
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=proc),
            mock.patch.object(server, "mdns_services", return_value=[]),
            mock.patch.object(server, "_registry_rows", return_value=[]),
        ):
            server.Handler.do_POST(qualify_resp)
        code, payload, _content, _headers = qualify_resp.responses[0]
        self.assertEqual(code, 200, payload)
        self.assertTrue(payload["qualified"])
        self.assertTrue(payload["qualification"]["gates_passed"])
        gates = payload["gate_breakdown"]
        self.assertTrue(gates["small_model_canary"]["passed"])
        self.assertTrue(gates["latency_bandwidth"]["passed"])
        self.assertIn("memory_contract", payload["qualification"]["device_memory"])

    def test_auto_recovery_requires_fresh_gates_then_requalifies(self):
        endpoint = "10.0.1.22:50052"
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record = self._record(endpoint, observed_at=now_iso)
        ok, persisted = mobile_qualification.upsert_qualification(endpoint, record)
        self.assertTrue(persisted)
        worker_states.quarantine(endpoint, reason="mobile canary failed", name="S10")
        mobile_runtime.mark_failed(
            endpoint, reason="canary failed", code="mobile_canary_failed", quarantine=True
        )
        fresh_row = _phone(endpoint=endpoint, allocatable=3451, observed_at=time.time() + 5)
        mobile_runtime.evaluate_rows([fresh_row], now=time.time() + 5)
        server._auto_recover_quarantined_mobile_workers([fresh_row])
        self.assertFalse(worker_states.is_quarantined(endpoint))
        self.assertEqual(worker_states.get_state(endpoint), worker_states.INFERENCE_QUALIFIED)

    def test_unified_phone_pool_peak_and_margin_counted_once(self):
        mobile_policy.update_policy_settings({"mobile_overhead_margin_mib": 50})
        mobile_worker_profiles.upsert_profile(
            {
                "device_id": "s10",
                "endpoint": "100.1.1.1:50052",
                "worker_overhead_mib": 1000,
                "peak_overhead_mib": 1100,
                "confidence": 0.9,
                "sample_count": 2,
                "evidence": {"cycles": [1000, 1100]},
            }
        )
        rows = [
            _phone("100.1.1.1:50052", "P1", allocatable=9000, observed_at=time.time(), sustained_qualification=True),
            _phone("100.1.1.1:50053", "P2", allocatable=9000, observed_at=time.time(), sustained_qualification=True),
        ]
        plan = schedule_layers(rows, model_mib=2000.0, n_layers=20, mode="fastest", kv_mib=0, min_devices=1, phone_hosts={"100.1.1.1"})
        if plan.ok:
            # Same physical pool must never sum above allocatable minus one
            # peak overhead+margin pass.
            self.assertLessEqual(
                sum(row["usable_mib"] for row in plan.devices),
                9000.0 - 1100.0 - 50.0 - 768.0 - 192.0 * 2 - 128.0 * 2,
            )

    def test_runtime_monitor_drain_disconnect_pressure_and_recovery(self):
        monitor = mobile_runtime.MobileRuntimeMonitor()
        endpoint = "10.0.1.1:50052"
        row = _phone(endpoint=endpoint, allocatable=3451, observed_at=time.time())
        monitor.note_planned({"predicted_devices": [row]})
        monitor.note_serving({"predicted_devices": [row]})
        snap = monitor.evaluate_rows(
            [], active_endpoints={endpoint}, active_placement=False, phase="serving"
        )
        self.assertIn(endpoint, snap["excluded_endpoints"])
        self.assertEqual(snap["active_exclusions"][endpoint]["code"], "worker_disconnected")
        # Drained endpoint excluded from scheduling via global monitor.
        old_monitor = mobile_runtime._GLOBAL_MONITOR
        mobile_runtime._GLOBAL_MONITOR = monitor
        try:
            plan = schedule_layers(
                [_desktop(), row], model_mib=1000.0, n_layers=10, mode="collective", kv_mib=0, min_devices=1
            )
            self.assertTrue(plan.ok, plan.error)
            excluded = next(r for r in plan.excluded if r["mobile"])
            self.assertEqual(excluded["code"], "worker_disconnected")
        finally:
            mobile_runtime._GLOBAL_MONITOR = old_monitor
        # Fresh evidence after failure recovers.
        fresh = _phone(endpoint=endpoint, allocatable=3451, observed_at=time.time() + 5)
        snap2 = monitor.evaluate_rows([fresh], now=time.time() + 5)
        self.assertNotIn(endpoint, snap2["excluded_endpoints"])
        self.assertIn("recovered", [e["type"] for e in snap2["events"]])

        # Stale telemetry active drains.
        stale = _phone(endpoint="10.0.2.1:50052", allocatable=3451, observed_at=time.time() - 1000)
        monitor.note_serving({"predicted_devices": [stale]})
        snap_stale = monitor.evaluate_rows(
            [stale], active_endpoints={"10.0.2.1:50052"}, active_placement=True
        )
        self.assertEqual(
            snap_stale["active_exclusions"]["10.0.2.1:50052"]["code"],
            "stale_telemetry",
        )
        # Low allocatable pressure drains.
        low = _phone(endpoint="10.0.3.1:50052", allocatable=100, observed_at=time.time())
        monitor.note_serving({"predicted_devices": [low]})
        snap_pressure = monitor.evaluate_rows(
            [low], active_endpoints={"10.0.3.1:50052"}, active_placement=True
        )
        self.assertEqual(
            snap_pressure["active_exclusions"]["10.0.3.1:50052"]["code"],
            "mobile_memory_pressure",
        )
        # Recovery without fresh evidence is rejected.
        failed = monitor.mark_failed("10.0.9.9:50052", reason="canary failed", quarantine=True)
        rejected = monitor.recover("10.0.9.9:50052", fresh=False)
        self.assertTrue(rejected["unavailable"])
        recovered = monitor.recover(
            "10.0.9.9:50052", fresh=True, evidence={"telemetry_quality": "measured"}
        )
        self.assertFalse(recovered["unavailable"])

    def test_duplicate_discovery_hydration_and_contract_fields(self):
        now = time.time()
        row = {
            "service_name": "PrivateLM S10._privatelm._tcp.local",
            "name": "PrivateLM S10",
            "host": "S10.local",
            "ip": "192.168.250.17",
            "port": 50052,
            "worker_id": "worker-s10",
            "model": "SM-G973F",
            "allocatable_mib": 3451,
            "reserve_mib": 1024,
            "ram_mb": 4400,
            "total_ram_mb": 7400,
            "rss_mib": 820,
            "native_allocations_mib": 1430,
            "backend_cache_mib": 96,
            "last_seen": now,
            "age_s": 0.0,
            "stale": False,
        }
        with (
            mock.patch.object(server, "mdns_services", return_value=[dict(row), dict(row, port=50052)]),
            mock.patch.object(server, "_registry_rows", return_value=[]),
        ):
            rows = server._worker_registry_view(now=now)
        self.assertEqual(len(rows), 1)
        item = rows[0]
        self.assertTrue(item["hydrated"])
        self.assertEqual(item["physical_memory"], 7400.0)
        self.assertEqual(item["system_available_memory"], 4400.0)
        self.assertEqual(item["allocatable_memory"], 3451.0)
        self.assertEqual(item["worker_rss"], 820.0)
        self.assertEqual(item["worker_native_allocations"], 1430.0)
        self.assertEqual(item["worker_backend_cache"], 96.0)
        self.assertEqual(item["telemetry_quality"], "measured")
        self.assertIsNotNone(item["observed_at"])

    def test_worker_failure_during_load_marks_history_and_replans_on_fallback(self):
        endpoint = "10.0.1.1:50052"
        desktop = _desktop()

        def make_plan(rows, tensor_split="1"):
            return {
                "candidate": {
                    "id": "fake", "name": "fake", "path": "fake.gguf", "ctx": 2048,
                    "schedule_mode": "fastest", "endpoints": [], "rpc": "127.0.0.1:50052",
                    "tensor_split": tensor_split, "runtime_flags": {},
                },
                "membership": {
                    "profile": "core", "endpoints": ["127.0.0.1:50052", endpoint],
                    "devices": [
                        {"id": "RPC0", "endpoint": "127.0.0.1:50052"},
                        {"id": "RPC1", "endpoint": endpoint},
                    ],
                    "device_ids": ["RPC0", "RPC1"], "rpc": "127.0.0.1:50052",
                },
                "placement": {
                    "ok": True, "mode": "collective", "tensor_split": tensor_split,
                    "predicted_devices": [dict(row) for row in rows],
                    "devices": [dict(row) for row in rows],
                },
                "tensor_split": tensor_split,
                "rpc": "127.0.0.1:50052",
                "devices": [dict(row) for row in rows],
                "meta": {"id": "fake", "name": "fake"},
                "path": Path("fake.gguf"), "mode": "collective", "ctx": 2048,
            }

        plans = iter(
            [
                make_plan(
                    [
                        {"id": "RPC0", "endpoint": "127.0.0.1:50052", "kind": "server-cpu", "layers": 8},
                        {"id": "RPC1", "endpoint": endpoint, "kind": "phone", "mobile": True, "layers": 2},
                    ],
                    "10,2",
                ),
                make_plan(
                    [
                        {"id": "RPC0", "endpoint": "127.0.0.1:50052", "kind": "server-cpu", "layers": 10},
                    ],
                    "10",
                ),
            ]
        )
        preflight_results = iter(
            [
                {
                    "ok": False,
                    "required": True,
                    "mode": "failed",
                    "endpoints": [endpoint],
                    "failed_endpoints": [endpoint],
                    "failure_code": "mobile_canary_failed",
                    "failure_reason": "canary failed for test",
                    "results": [],
                    "failures": [],
                },
                {
                    "ok": True,
                    "required": False,
                    "mode": "none",
                    "endpoints": [],
                    "failed_endpoints": [],
                    "failure_code": "",
                    "failure_reason": "",
                    "results": [],
                    "failures": [],
                },
            ]
        )

        class RunningProcess:
            pid = 4321

            def poll(self):
                return None

        def start_process(*_args, **_kwargs):
            distributed._proc = RunningProcess()
            distributed._loaded = {"id": "fake", "name": "fake", "path": "fake.gguf", "ctx": 2048, "endpoints": []}

        actual = {
            "tensor_split": "10",
            "devices": [{"id": "RPC0", "endpoint": "127.0.0.1:50052", "layers": 10, "layer_range": [0, 10]}],
            "source": "runtime_log",
            "verification": "runtime_verified",
            "device_observed": True,
        }
        with (
            mock.patch.object(distributed, "_capture_last_known_good", return_value=None),
            mock.patch.object(
                distributed,
                "resolve_model_path",
                return_value=(Path("fake.gguf"), {"id": "fake", "name": "fake"}),
            ),
            mock.patch.object(distributed, "prepare_launch_plan", side_effect=lambda *_a, **_k: next(plans)) as prep,
            mock.patch.object(distributed, "_admit_mobile_preflight", side_effect=lambda *_a, **_k: next(preflight_results)),
            mock.patch.object(distributed, "_start_server_process", side_effect=start_process),
            mock.patch.object(distributed, "_poll_health", return_value=True),
            mock.patch.object(distributed, "refresh_actual_allocation"),
            mock.patch.object(distributed, "_qualify_loaded_workers") as qualify,
            mock.patch.object(distributed, "runtime_process_allocation", return_value=actual),
            mock.patch.object(distributed, "_persist_coordinator_state"),
            mock.patch.object(distributed, "_record_run", None),
            mock.patch.object(distributed, "_cleanup_incomplete_process"),
            mock.patch.object(distributed, "_loaded", None),
            mock.patch.object(distributed, "_proc", None),
            mock.patch.object(distributed, "_ready", False),
            mock.patch.object(distributed, "_actual_allocation", None),
            mock.patch.object(distributed, "_placement", None),
            mock.patch.object(distributed, "_launch_membership", None),
            mock.patch.object(distributed, "server_healthy", return_value=False),
        ):
            message = distributed.load_model(
                "fake",
                2048,
                rpc_targets=lambda: "",
                refresh_rpc=lambda force=False: [],
                phone_hosts={endpoint},
                profile={"name": "core", "endpoints": ["127.0.0.1:50052", endpoint]},
                max_retries=0,
                joint_list_devices=lambda _rpc: [],
            )
        self.assertIn("is served", message)
        self.assertEqual(prep.call_count, 2)
        diag = distributed.load_diagnostics()
        self.assertEqual(len(diag["attempts"]), 2)
        self.assertEqual(diag["attempts"][0]["reason"], "mobile_preflight_failed")
        self.assertIn("canary failed for test", diag["attempts"][0]["error"])
        self.assertEqual(diag["attempts"][1]["status"], "succeeded")
        monitor_state = mobile_runtime.runtime_snapshot()
        self.assertIn(endpoint, monitor_state["endpoints"])
        self.assertTrue(monitor_state["endpoints"][endpoint]["last_failure_history"])
        self.assertTrue(worker_states.is_quarantined(endpoint))
        qualify.assert_called_once()


if __name__ == "__main__":
    unittest.main()
