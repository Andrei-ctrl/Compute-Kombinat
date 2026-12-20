"""Regression tests for dashboard Operations presentation and history APIs."""

from __future__ import annotations

import copy
import io
import json
import math
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import dashboard_presentation as dp
import deployment_history
import security
import server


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


def _sample_state():
    return {
        "online": 1,
        "workers_up": 1,
        "total_machines": 1,
        "updated": "12:00:00",
        "telemetry_observed_at": "2026-12-20T12:00:00Z",
        "memory_observed_at": "2026-12-20T12:00:00Z",
        "llama": {
            "running": True,
            "ready": True,
            "healthy": True,
            "model": "Qwen2.5 14B",
            "protocol": {"detected": "12.0.0"},
        },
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
                "unit_title": "Central Plant",
                "role": "Ubuntu server · llama.cpp",
                "ram_total": int(15.5 * 1024 * 1024 * 1024),
                "ram_free": int(1.9 * 1024 * 1024 * 1024),
                "memory_source": "rpc_probe",
                "resource_observed_at": "2026-12-20T12:00:00Z",
                "serving": True,
                "gpus": [
                    {
                        "name": "NVIDIA GeForce GTX 960M",
                        "total": int(2.24 * 1024 * 1024 * 1024),
                        "free": int(0.07 * 1024 * 1024 * 1024),
                    },
                    {
                        "name": "GeForce GTX 960M",
                        "total": int(2.24 * 1024 * 1024 * 1024),
                        "free": int(0.07 * 1024 * 1024 * 1024),
                    },
                ],
                "devices": [
                    {
                        "endpoint": "127.0.0.1:50053",
                        "kind": "server-gpu",
                        "id": "RPC0",
                        "device_key": "srv|gpu",
                        "total_mib": 2294,
                        "free_mib": 72,
                        "allocatable_mib": 72,
                        "name": "NVIDIA GeForce GTX 960M",
                    },
                    {
                        "endpoint": "127.0.0.1:50053",
                        "kind": "server-cpu",
                        "id": "RPC1",
                        "device_key": "srv|cpu",
                        "total_mib": 15872,
                        "free_mib": 1946,
                    },
                ],
                "planned_layers": 33,
                "actual_layers": 33,
                "layer_parts": [
                    {
                        "name": "GTX 960M",
                        "kind": "server-gpu",
                        "endpoint": "127.0.0.1:50053",
                        "id": "RPC0",
                        "device_key": "srv|gpu",
                        "layers": 4,
                        "planned_layers": 4,
                    },
                    {
                        "name": "CPU",
                        "kind": "server-cpu",
                        "endpoint": "127.0.0.1:50053",
                        "id": "RPC1",
                        "device_key": "srv|cpu",
                        "layers": 29,
                        "planned_layers": 29,
                    },
                ],
                "layer_actual_parts": [
                    {
                        "name": "GTX 960M",
                        "kind": "server-gpu",
                        "endpoint": "127.0.0.1:50053",
                        "id": "RPC0",
                        "device_key": "srv|gpu",
                        "layers": 4,
                    },
                    {
                        "name": "CPU",
                        "kind": "server-cpu",
                        "endpoint": "127.0.0.1:50053",
                        "id": "RPC1",
                        "device_key": "srv|cpu",
                        "layers": 29,
                    },
                ],
                "qualification_gates": {"canary": {"passed": True}},
                "protocol": {
                    "detected": "12.0.0",
                    "required": "12.0.0",
                    "status": "compatible",
                    "source": "probe_output",
                    "fresh": True,
                    "observed_at": "2026-12-20T12:00:00Z",
                },
                "rpc_protocol": "12.0.0",
                "expected_protocol": "12.0.0",
                "protocol_status": "compatible",
                "protocol_source": "probe_output",
                "protocol_fresh": True,
                "exclusion_reason": "",
                "exclusion_code": "",
                "freshness": {
                    "telemetry_observed_at": "2026-12-20T12:00:00Z",
                    "memory_observed_at": "2026-12-20T12:00:00Z",
                },
                "device_state": {
                    "state": "serving",
                    "serving": True,
                    "qualified": True,
                    "lifecycle_stage": "SERVING",
                },
            }
        ],
        "workers_status": [
            {
                "endpoint": "127.0.0.1:50053",
                "name": "cluster-server",
                "state": "READY",
                "worker": "up",
                "serving": True,
                "updated_at": "2026-12-20T12:00:00Z",
                "last_ok_at": "2026-12-20T12:00:00Z",
                "protocol_status": "compatible",
                "protocol_source": "probe_output",
                "protocol_fresh": True,
                "protocol": {
                    "detected": "12.0.0",
                    "required": "12.0.0",
                    "status": "compatible",
                    "fresh": True,
                    "observed_at": "2026-12-20T12:00:00Z",
                },
                "qualification": {"gates": {"canary": {"passed": True}}},
            }
        ],
        "rpc": [
            {
                "endpoint": "127.0.0.1:50053",
                "kind": "server-gpu",
                "id": "RPC0",
                "device_key": "srv|gpu",
                "total_mib": 2294,
                "free_mib": 72,
                "name": "NVIDIA GeForce GTX 960M",
                "observed_at": "2026-12-20T12:00:00Z",
                "memory_source": "rpc_probe",
                "probe_failure": {
                    "reason": "verbose rpc evidence",
                    "observed_at": "2026-12-20T11:59:00Z",
                },
            },
            {
                "endpoint": "127.0.0.1:50053",
                "kind": "server-cpu",
                "id": "RPC1",
                "device_key": "srv|cpu",
                "total_mib": 15872,
                "free_mib": 1946,
            },
        ],
        "worker_ladder": [],
        "deployment_history": [],
    }


class CanonicalAcceleratorTests(unittest.TestCase):
    def test_nvidia_amd_intel_apple_and_unknown_normalization(self):
        cases = {
            "NVIDIA GeForce GTX 960M": "GTX 960M",
            "nvidia geforce gtx 960m": "GTX 960M",
            "GeForce GTX 1050": "GTX 1050",
            "NVIDIA GeForce RTX 4090": "RTX 4090",
            "NVIDIA Quadro RTX 5000": "RTX 5000",
            "AMD Radeon RX 6800 XT": "RX 6800 XT",
            "AMD Radeon(TM) RX 580": "RX 580",
            "Radeon RX 7900 XTX": "RX 7900 XTX",
            "AMD Radeon Graphics": "Radeon Graphics",
            "Intel(R) UHD Graphics 620": "UHD Graphics 620",
            "intel(r) hd graphics 630": "HD Graphics 630",
            "Intel Iris Xe Graphics": "Iris Xe Graphics",
            "Intel Arc A770": "Arc A770",
            "Apple M1 Pro": "M1 Pro",
            "Apple M2 Max GPU": "M2 Max",
            "Apple M1": "M1",
            "Custom Accelerator 9000": "Custom Accelerator 9000",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(dp.canonical_accelerator_name(raw), expected)

    def test_unknown_or_generic_returns_none_not_fabricated(self):
        for raw in (None, "", "  ", "NVIDIA", "GPU", "GPU (Vulkan)", "Apple GPU", "Phone GPU"):
            with self.subTest(raw=raw):
                self.assertIsNone(dp.canonical_accelerator_name(raw))

    def test_duplicate_vendor_prefixed_names_produce_one_card_accelerator(self):
        state = _sample_state()
        self.assertEqual(len(state["machines"][0]["gpus"]), 2)
        ops = dp.build_operations(state)
        card = ops["summary"]["workers"][0]
        self.assertEqual(card["accelerator"]["name"], "GTX 960M")
        self.assertIn("total_mib", card["accelerator"])
        self.assertIn("used_mib", card["accelerator"])
        summary_text = json.dumps(ops["summary"], sort_keys=True)
        self.assertNotIn("NVIDIA GeForce GTX 960M", summary_text)
        self.assertNotIn("geforce", summary_text.lower())
        self.assertEqual(card["allocation"]["planned_backends"][0]["accelerator"], "GTX 960M")
        self.assertEqual(card["allocation"]["actual_backends"][0]["accelerator"], "GTX 960M")
        self.assertGreaterEqual(summary_text.lower().count("gtx 960m"), 2)


class OperationsPresentationTests(unittest.TestCase):
    def setUp(self):
        self.state = _sample_state()
        self.ops = dp.build_operations(self.state)

    def test_summary_compact_worker_card_contract(self):
        summary = self.ops["summary"]
        self.assertEqual(
            summary["cluster"],
            {
                "online": 1,
                "workers_up": 1,
                "total_machines": 1,
                "physical_machine_count": 1,
                "physical_machines": 1,
                "rpc_slot_count": 2,
                "rpc_slots": 2,
            },
        )
        self.assertEqual(summary["machines"], summary["workers"])
        self.assertEqual(summary["active_model"]["name"], "Qwen2.5 14B")
        self.assertEqual(summary["active_model"]["status"], "serving")
        self.assertTrue(summary["active_model"]["serving"])
        self.assertEqual(len(summary["workers"]), 1)
        card = summary["workers"][0]
        self.assertEqual(
            set(card),
            {
                "id",
                "name",
                "os",
                "device_type",
                "unit_title",
                "role",
                "subtitle",
                "detail",
                "mobile",
                "state",
                "state_label",
                "serving",
                "excluded",
                "exclusion_category",
                "exclusion_label",
                "exclusion_reason",
                "assigned_layers",
                "allocation",
                "accelerator",
                "ram",
                "badges",
                "network",
                "has_details",
            },
        )
        self.assertEqual(card["os"], "linux")
        self.assertFalse(card["mobile"])
        self.assertEqual(card["state_label"], "Ready")
        self.assertFalse(card["excluded"])
        self.assertIsNone(card["exclusion_category"])
        self.assertIsNone(card["exclusion_reason"])
        self.assertIn("Linux", card["subtitle"])
        self.assertIn("RPC worker", card["subtitle"])
        self.assertEqual(card["detail"], card["subtitle"])
        self.assertEqual(
            card["network"]["lan"]["label"],
            "LAN offline",
        )
        self.assertTrue(card["network"]["tailscale"]["online"])
        self.assertTrue(card["network"]["rpc"]["ready"])
        self.assertEqual(card["id"], "cluster-server")
        self.assertEqual(card["name"], "cluster-server")
        self.assertEqual(card["device_type"], "Linux")
        self.assertEqual(card["unit_title"], "Central Plant")
        self.assertEqual(card["role"], "RPC worker")
        self.assertEqual(card["state"], "ready")
        self.assertTrue(card["serving"])
        self.assertEqual(card["assigned_layers"], 33)
        self.assertTrue(card["has_details"])
        self.assertAlmostEqual(card["accelerator"]["used_mib"], 2222.1, places=1)
        self.assertAlmostEqual(card["accelerator"]["total_mib"], 2293.8, places=1)
        self.assertAlmostEqual(card["ram"]["total_mib"], 15872, places=1)
        self.assertLess(card["ram"]["used_mib"], card["ram"]["total_mib"])
        self.assertEqual(
            [badge["id"] for badge in card["badges"]], ["lan", "tailscale", "rpc"]
        )

    def test_one_card_and_one_allocation_per_physical_device_with_merged_backends(self):
        # Duplicate machine row with same stable identity should not create a
        # second card/allocation row.
        duplicate = copy.deepcopy(self.state["machines"][0])
        duplicate["gpus"] = []
        self.state["machines"].append(duplicate)
        # Duplicate RPC row for the same persistent device must dedupe.
        duplicate_rpc = dict(self.state["rpc"][0])
        duplicate_rpc["name"] = "NVIDIA GeForce GTX 960M"
        self.state["rpc"].append(duplicate_rpc)
        ops = dp.build_operations(self.state)
        self.assertEqual(len(ops["summary"]["workers"]), 1)
        self.assertEqual(len(ops["summary"]["allocations"]), 1)
        allocation = ops["summary"]["allocations"][0]
        self.assertEqual(allocation["id"], "cluster-server")
        self.assertEqual(allocation["layers"], 33)
        self.assertEqual(
            allocation["backends"],
            [
                {"kind": "gpu", "accelerator": "GTX 960M", "layers": 4},
                {"kind": "cpu", "accelerator": "CPU", "layers": 29},
            ],
        )
        detail = ops["details"]["workers"]["cluster-server"]
        self.assertEqual(len(detail["backend_breakdown"]), 2)
        self.assertEqual(detail["backend_breakdown"][0]["kind"], "gpu")
        self.assertEqual(detail["backend_breakdown"][0]["accelerator"], "GTX 960M")
        self.assertEqual(detail["backend_breakdown"][1]["kind"], "cpu")
        self.assertEqual(detail["backend_breakdown"][1]["accelerator"], "CPU")

    def test_actual_layer_evidence_preferred_and_unknown_layers_are_null(self):
        state = _sample_state()
        machine = state["machines"][0]
        machine["planned_layers"] = 33
        machine["actual_layers"] = 35
        machine["layer_actual_parts"] = [
            {
                "name": "GTX 960M",
                "kind": "server-gpu",
                "endpoint": "127.0.0.1:50053",
                "id": "RPC0",
                "device_key": "srv|gpu",
                "layers": 5,
            },
            {
                "name": "CPU",
                "kind": "server-cpu",
                "endpoint": "127.0.0.1:50053",
                "id": "RPC1",
                "device_key": "srv|cpu",
                "layers": 30,
            },
        ]
        ops = dp.build_operations(state)
        allocation = ops["summary"]["allocations"][0]
        self.assertEqual(allocation["layers"], 35)
        self.assertEqual(allocation["backends"][0]["layers"], 5)
        self.assertEqual(allocation["backends"][1]["layers"], 30)
        self.assertEqual(ops["summary"]["workers"][0]["assigned_layers"], 35)

        # Minimal worker with no accelerator and no layer evidence must stay null.
        minimal = {
            "machines": [
                {
                    "name": "idle-box",
                    "os": "linux",
                    "online": True,
                    "worker": None,
                    "gpus": [],
                    "devices": [{"endpoint": "10.0.0.5:50052", "kind": "cpu", "id": "RPC0"}],
                }
            ]
        }
        ops_min = dp.build_operations(minimal)
        card = ops_min["summary"]["workers"][0]
        self.assertIsNone(card["accelerator"])
        self.assertIsNone(card["assigned_layers"])
        self.assertEqual(card["ram"], {"used_mib": None, "total_mib": None})
        allocation_min = ops_min["summary"]["allocations"][0]
        self.assertIsNone(allocation_min["layers"])
        self.assertEqual(
            allocation_min["backends"],
            [{"kind": "cpu", "accelerator": "CPU", "layers": None}],
        )

    def test_summary_details_diagnostics_separation(self):
        state = _sample_state()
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
                    "source": "probe_output",
                    "fresh": True,
                    "observed_at": "2026-12-20T12:00:00Z",
                },
                "rpc_protocol": "7.0.0",
                "expected_protocol": "12.0.0",
                "memory_source": "rpc_probe",
                "resource_provenance": "rpc_probe",
                "qualification_gates": {"canary": {"passed": False, "detail": "canary failed"}},
            }
        )
        state["workers_status"][0].update(
            {
                "state": "HANDSHAKE_FAILED",
                "serving": False,
                "detail": "verbose RPC probe failure detail",
                "protocol_status": "mismatch",
                "qualified": False,
                "exclusion_code": "rpc_protocol_mismatch",
                "exclusion_reason": "RPC 7 detected · RPC 12 required",
                "qualification": {"gates": {"canary": {"passed": False}}},
            }
        )
        state["rpc"][0]["probe_failure"] = {
            "reason": "verbose RPC probe failure evidence",
            "observed_at": "2026-12-20T11:59:00Z",
            "worker_protocol": "7.0.0",
            "expected_protocol": "12.0.0",
        }
        ops = dp.build_operations(state)
        summary = ops["summary"]
        summary_json = json.dumps(summary, sort_keys=True)
        for forbidden in (
            "127.0.0.1:50053",
            "2026-12-20T12:00:00Z",
            "2026-12-20T11:59:00Z",
            "rpc_probe",
            "7.0.0",
            "12.0.0",
            "mobile_rpc_disabled_worker_overhead",
            "rpc_protocol_mismatch",
            "canary",
            "NVIDIA GeForce GTX 960M",
            "verbose RPC probe failure evidence",
        ):
            self.assertNotIn(forbidden, summary_json, forbidden)
        for card in summary["workers"]:
            for key in (
                "endpoint",
                "endpoints",
                "memory_source",
                "observed_at",
                "resource_observed_at",
                "protocol",
                "protocol_status",
                "qualification_gates",
                "gates",
                "exclusion_code",
                "freshness",
                "raw",
            ):
                self.assertNotIn(key, card)
        for alert in summary["alerts"]:
            self.assertNotIn("timestamp", alert)
            self.assertNotIn("observed_at", alert)

        detail = ops["details"]["workers"]["cluster-server"]
        self.assertIn("127.0.0.1:50053", detail["endpoints"])
        self.assertEqual(detail["addresses"]["tailscale"], ["100.120.220.60"])
        self.assertEqual(detail["protocol"]["detected"], "7.0.0")
        self.assertEqual(detail["protocol"]["required"], "12.0.0")
        self.assertEqual(detail["protocol"]["raw"]["reason"], "RPC 7 detected · RPC 12 required")
        self.assertEqual(detail["telemetry"]["memory_source"], "rpc_probe")
        self.assertEqual(detail["telemetry"]["allocatable_mib"], 72)
        self.assertEqual(detail["allocatable_mib"], 72)
        self.assertEqual(detail["exclusion_code"], "mobile_rpc_disabled_worker_overhead")
        self.assertIn("canary", detail["qualification"]["gates"])
        self.assertEqual(
            detail["qualification"]["exclusion_code"],
            "mobile_rpc_disabled_worker_overhead",
        )
        self.assertEqual(detail["hardware"]["gpus"][0]["name"], "NVIDIA GeForce GTX 960M")
        self.assertEqual(detail["backend_breakdown"][0]["raw_accelerator_names"][0], "GTX 960M")
        self.assertTrue(detail["events"])
        self.assertEqual(detail["events"][0]["source"], "worker")
        self.assertIn("state", detail["events"][0]["event"])

        diag = ops["diagnostics"]["workers"]["cluster-server"]
        raw_machine = diag["raw"]["machine"]
        self.assertEqual(raw_machine["protocol"]["detected"], "7.0.0")
        self.assertEqual(raw_machine["memory_source"], "rpc_probe")
        self.assertEqual(raw_machine["qualification_gates"]["canary"]["passed"], False)
        self.assertIn("mobile_rpc_disabled_worker_overhead", diag["exclusion_codes"])
        self.assertEqual(diag["protocol_evidence"]["detected"], "7.0.0")
        self.assertEqual(diag["protocol_evidence"]["required"], "12.0.0")
        self.assertTrue(diag["protocol_evidence"]["probe_failures"])
        self.assertIn("canary", diag["qualification_evidence"]["gates"])
        self.assertIn("machine.resource_observed_at", diag["timestamps"])
        self.assertTrue(diag["errors"])
        self.assertEqual(diag["raw"]["rpc"][0]["probe_failure"]["worker_protocol"], "7.0.0")
        self.assertEqual(
            ops["diagnostics"]["raw"]["rpc"][0]["probe_failure"]["reason"],
            "verbose RPC probe failure evidence",
        )
        self.assertEqual(ops["diagnostics"]["timestamps"]["telemetry_observed_at"], "2026-12-20T12:00:00Z")

    def test_compact_transport_badges_inactive_once_with_reason(self):
        card = self.ops["summary"]["workers"][0]
        badges = {badge["id"]: badge for badge in card["badges"]}
        self.assertEqual(len(card["badges"]), 3)
        self.assertEqual(badges["lan"]["label"], "LAN offline")
        self.assertFalse(badges["lan"]["ok"])
        self.assertTrue(badges["lan"]["reason"])
        self.assertEqual(badges["tailscale"]["label"], "Tailscale online")
        self.assertTrue(badges["tailscale"]["ok"])
        self.assertEqual(badges["rpc"]["label"], "RPC ready")
        self.assertTrue(badges["rpc"]["ok"])
        self.assertEqual(sum(1 for badge in card["badges"] if badge["id"] == "lan"), 1)
        self.assertNotIn("lan_online", card)
        self.assertNotIn("tailscale_online", card)
        # Protocol mismatch badge never leaks raw version details.
        state = _sample_state()
        state["machines"][0]["protocol_status"] = "mismatch"
        state["machines"][0]["protocol"] = {
            "detected": "7.0.0",
            "required": "12.0.0",
            "status": "mismatch",
            "reason": "RPC 7 detected · RPC 12 required",
        }
        badges2 = {
            badge["id"]: badge
            for badge in dp.build_operations(state)["summary"]["workers"][0]["badges"]
        }
        self.assertEqual(badges2["rpc"]["label"], "RPC incompatible")
        self.assertFalse(badges2["rpc"]["ok"])
        self.assertNotIn("7.0.0", json.dumps(badges2))

    def test_operational_alerts_only_from_real_state_and_classified(self):
        clean = {
            "machines": [
                {
                    "name": "quiet",
                    "os": "linux",
                    "online": False,
                    "lan_online": False,
                    "tailscale_online": False,
                    "worker": "down",
                    "gpus": [],
                }
            ]
        }
        self.assertEqual(dp.build_operations(clean)["summary"]["alerts"], [])

        failed = _sample_state()
        failed["deployment_history"] = [
            {
                "request_id": "dep-fail",
                "model": "Qwen",
                "status": "failed",
                "stage": "FAILED",
                "error": "out of memory <script>alert(1)</script>",
                "finished_at": "2026-12-20T12:05:00Z",
            }
        ]
        alerts = dp.build_operations(failed)["summary"]["alerts"]
        self.assertEqual(alerts[0]["severity"], "error")
        self.assertIn("Deployment failed", alerts[0]["message"])
        self.assertNotIn("dep-fail", json.dumps(alerts[0]))
        self.assertNotIn("timestamp", alerts[0])

        cancelled = _sample_state()
        cancelled["deployment_history"] = [
            {"request_id": "dep-cancel", "model": "Qwen", "status": "cancelled", "stage": "CANCELLED"}
        ]
        cancel_alerts = dp.build_operations(cancelled)["summary"]["alerts"]
        self.assertEqual(cancel_alerts[0]["severity"], "warning")

        running = _sample_state()
        running["deployment_history"] = [
            {"request_id": "dep-run", "model": "Qwen", "status": "running", "stage": "TRANSFERRING_WEIGHTS"}
        ]
        run_alerts = dp.build_operations(running)["summary"]["alerts"]
        self.assertEqual(run_alerts[0]["severity"], "info")

        ready = _sample_state()
        ready["deployment_history"] = [
            {"request_id": "dep-ok", "model": "Qwen", "status": "completed", "stage": "READY"}
        ]
        self.assertEqual(dp.build_operations(ready)["summary"]["alerts"], [])

        stale = _sample_state()
        stale["machines"][0]["telemetry_stale"] = True
        stale_alerts = dp.build_operations(stale)["summary"]["alerts"]
        self.assertTrue(
            any("stale" in alert["message"] and alert["severity"] == "warning" for alert in stale_alerts)
        )

        # Protocol freshness is tracked in details/diagnostics; it must not
        # raise a misleading telemetry-stale alert while a worker is serving.
        protocol_stale = _sample_state()
        protocol_stale["machines"][0]["protocol_stale"] = True
        protocol_alerts = dp.build_operations(protocol_stale)["summary"]["alerts"]
        self.assertFalse(any("telemetry is stale" in alert["message"] for alert in protocol_alerts))
        details_stale = dp.build_operations(protocol_stale)["details"]["workers"]["cluster-server"]
        self.assertIsNone(details_stale.get("stale"))

        excluded = _sample_state()
        excluded["machines"][0].update(
            {
                "excluded": True,
                "qualified": False,
                "exclusion_code": "rpc_protocol_mismatch",
                "exclusion_reason": "RPC protocol incompatible",
            }
        )
        excluded["deployment_history"] = []
        excluded_alerts = dp.build_operations(excluded)["summary"]["alerts"]
        self.assertTrue(
            any(
                alert["severity"] == "warning"
                and "incompatible" in alert["message"].lower()
                for alert in excluded_alerts
            )
        )

        mobile = _sample_state()
        mobile["machines"][0].update({"name": "galaxy-s23", "os": "android", "mobile": True, "serving": False})
        mobile["machines"][0]["gpus"] = [{"name": "GPU (Vulkan)", "total": None, "free": None}]
        mobile["excluded_devices"] = [
            {
                "endpoint": "192.168.250.16:50052",
                "name": "galaxy-s23",
                "mobile": True,
                "kind": "phone",
                "code": "mobile_rpc_disabled_worker_overhead",
                "reason": "Mobile RPC placement paused until phone worker memory-overhead fix is verified",
            }
        ]
        mobile["llama"] = {"running": False}
        mobile["machines"][0].update({"online": True, "lan_online": True, "tailscale_online": False, "worker": "up"})
        mobile_ops = dp.build_operations(mobile)
        mobile_alerts = mobile_ops["summary"]["alerts"]
        self.assertTrue(
            any(
                alert["severity"] == "warning"
                and alert["source"] == "mobile_policy"
                and "Mobile RPC placement" in alert["message"]
                for alert in mobile_alerts
            )
        )
        self.assertNotIn(
            "mobile_rpc_disabled_worker_overhead",
            json.dumps(mobile_ops["summary"], sort_keys=True),
        )

    def test_operations_serialization_is_finite_and_safe(self):
        state = _sample_state()
        state["machines"][0]["ram_total"] = float("nan")
        state["machines"][0]["custom"] = {"nested": float("inf"), "value": "x"}
        ops = dp.build_operations(state)
        encoded = json.dumps(ops, allow_nan=False, sort_keys=True)
        decoded = json.loads(encoded)
        self.assertIn("operations", {"operations": decoded})
        self.assertEqual(set(decoded), {"schema_version", "summary", "details", "diagnostics"})


class HistoryStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "history.sqlite3"
        self.history = deployment_history.DeploymentHistory(self.db)

    def _seed(self, count=30):
        for index in range(count):
            rid = f"req-{index:02d}"
            model = "alpha" if index % 2 == 0 else "beta"
            status = "completed" if index % 3 == 0 else ("failed" if index % 3 == 1 else "cancelled")
            day = 1 + (index // 10)
            hour = index % 10
            self.history.start(
                rid,
                model=model,
                mode="balanced",
                ctx=4096,
                started_at=f"2026-12-{day:02d}T{hour:02d}:00:00Z",
            )
            if status == "failed":
                self.history.finish(
                    rid,
                    status,
                    message="x" * 400 + "\nsecond line",
                    error="e" * 400,
                    finished_at=f"2026-12-{day:02d}T{hour:02d}:01:30Z",
                    extra={"log_tail": ["line one", "line two"], "attempts": [{"attempt": 1}]},
                )
            else:
                self.history.finish(
                    rid,
                    status,
                    message="completed ok",
                    finished_at=f"2026-12-{day:02d}T{hour:02d}:01:30Z",
                    extra={"logs": ["ok log"]},
                )

    def test_query_pagination_filters_and_validation(self):
        self._seed(30)
        page = self.history.query()
        self.assertEqual(page["total"], 30)
        self.assertEqual(page["limit"], 25)
        self.assertEqual(page["offset"], 0)
        self.assertTrue(page["has_more"])
        self.assertEqual(len(page["items"]), 25)
        self.assertEqual(page["items"][0]["request_id"], "req-29")
        self.assertEqual(page["items"][-1]["request_id"], "req-05")
        second = self.history.query(limit=25, offset=25)
        self.assertEqual(len(second["items"]), 5)
        self.assertFalse(second["has_more"])
        self.assertEqual(second["items"][-1]["request_id"], "req-00")
        capped = self.history.query(limit=999)
        self.assertEqual(capped["limit"], 100)
        self.assertEqual(len(capped["items"]), 30)

        by_model = self.history.query(model="ALPHA", limit=100)
        self.assertEqual(by_model["total"], 15)
        self.assertTrue(all(row["model"] == "alpha" for row in by_model["items"]))
        by_status = self.history.query(status="failed", limit=100)
        self.assertEqual(by_status["total"], 10)
        self.assertTrue(all(row["status"] == "failed" for row in by_status["items"]))
        by_date = self.history.query(date_from="2026-12-03", date_to="2026-12-03", limit=100)
        self.assertEqual(by_date["total"], 10)
        on_date = self.history.query(date_from="2026-12-03", limit=100)
        self.assertEqual(on_date["total"], 10)
        combined = self.history.query(model="beta", status="completed", date_to="2026-12-02", limit=100)
        self.assertTrue(all(row["model"] == "beta" and row["status"] == "completed" for row in combined["items"]))

        with self.assertRaises(ValueError):
            self.history.query(limit=0)
        with self.assertRaises(ValueError):
            self.history.query(offset=-1)
        with self.assertRaises(ValueError):
            self.history.query(date_from="not-a-date")
        with self.assertRaises(ValueError):
            self.history.query(date_from="2026-12-05", date_to="2026-12-01")
        self.assertEqual(self.history.query(date_from="2026-12-01")["limit"], 25)

    def test_export_records_full_and_clear_idempotent_and_lazy(self):
        self._seed(4)
        exported = self.history.export_records(status="failed")
        self.assertTrue(exported)
        self.assertTrue(all(row["status"] == "failed" for row in exported))
        self.assertIn("extra", exported[0])
        cleared = self.history.clear()
        self.assertEqual(cleared["cleared"], 4)
        self.assertEqual(cleared["remaining"], 0)
        self.assertEqual(self.history.query()["total"], 0)
        self.assertEqual(self.history.clear()["cleared"], 0)

        missing = deployment_history.DeploymentHistory(Path(self._tmp.name) / "missing.sqlite3")
        self.assertEqual(missing.clear(), {"cleared": 0, "remaining": 0})
        self.assertFalse((Path(self._tmp.name) / "missing.sqlite3").exists())


class HistoryApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.original_history = server.DEPLOYMENT_HISTORY
        self.history = deployment_history.DeploymentHistory(
            Path(self._tmp.name) / "history.sqlite3"
        )
        server.DEPLOYMENT_HISTORY = self.history
        self._seed()

    def tearDown(self):
        server.DEPLOYMENT_HISTORY = self.original_history
        self.history.close()

    def _seed(self):
        for index in range(30):
            rid = f"dep-{index:02d}"
            model = "alpha" if index % 2 == 0 else "beta"
            status = "completed" if index % 3 == 0 else ("failed" if index % 3 == 1 else "cancelled")
            day = 1 + (index // 10)
            hour = index % 10
            self.history.start(
                rid,
                model=model,
                mode="fastest",
                ctx=2048,
                started_at=f"2026-12-{day:02d}T{hour:02d}:00:00Z",
            )
            if status == "failed":
                self.history.finish(
                    rid,
                    status,
                    message="m" * 500 + "\nsecond",
                    error="boom <script>alert(1)</script> " + "e" * 500,
                    hint="retry hint",
                    finished_at=f"2026-12-{day:02d}T{hour:02d}:01:30Z",
                    extra={"log_tail": ["load_tensor line", "failure line"], "attempts": [{"attempt": 1}]},
                )
            else:
                self.history.finish(
                    rid,
                    status,
                    message="completed ok",
                    finished_at=f"2026-12-{day:02d}T{hour:02d}:01:30Z",
                    extra={"logs": ["success log"]},
                )

    def _get(self, path, *, client_ip="127.0.0.1", headers=None):
        fake = FakeHandler(path, client_ip=client_ip, headers=headers)
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
        ):
            server.Handler.do_GET(fake)
        return fake.responses[0]

    def _post(self, path, body=b"{}", *, client_ip="127.0.0.1", host="127.0.0.1", token="", trusted="", allow_admin=False):
        fake = FakeHandler(path, body=body, client_ip=client_ip)
        with (
            mock.patch.object(server, "HOST", host),
            mock.patch.object(server, "AUTH_TOKEN", token),
            mock.patch.object(server, "TRUSTED_NETWORKS", trusted),
            mock.patch.object(server, "ALLOW_TRUSTED_LAN_ADMIN", allow_admin),
        ):
            server.Handler.do_POST(fake)
        return fake.responses[0]

    def test_list_defaults_pagination_filters_and_lightweight_summaries(self):
        code, payload, _ctype, _headers = self._get("/api/deployment-history")
        self.assertEqual(code, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["limit"], 25)
        self.assertEqual(payload["offset"], 0)
        self.assertEqual(payload["total"], 30)
        self.assertTrue(payload["has_more"])
        self.assertEqual(len(payload["items"]), 25)
        self.assertEqual(payload["items"][0]["id"], "dep-29")
        self.assertEqual(payload["items"][-1]["id"], "dep-05")
        for item in payload["items"]:
            self.assertNotIn("extra", item)
            self.assertNotIn("logs", item)
            self.assertNotIn("log_tail", item)
            for key in (
                "id",
                "model",
                "status",
                "stage",
                "started_at",
                "finished_at",
                "duration",
                "message_summary",
                "error_summary",
                "has_details",
            ):
                self.assertIn(key, item)
            if item["message_summary"]:
                self.assertLessEqual(len(item["message_summary"]), 180)
                self.assertNotIn("\n", item["message_summary"])
            if item["error_summary"]:
                self.assertLessEqual(len(item["error_summary"]), 180)
        failed_item = next(item for item in payload["items"] if item["status"] == "failed")
        self.assertTrue(failed_item["error_summary"].endswith("..."))
        self.assertAlmostEqual(failed_item["duration"], 90.0, places=3)

        code2, payload2, _ctype, _headers = self._get("/api/deployment-history?limit=10&offset=25")
        self.assertEqual(code2, 200)
        self.assertEqual(len(payload2["items"]), 5)
        self.assertFalse(payload2["has_more"])
        self.assertEqual(payload2["offset"], 25)

        code3, capped, _ctype, _headers = self._get("/api/deployment-history?limit=999")
        self.assertEqual(code3, 200)
        self.assertEqual(capped["limit"], 100)
        self.assertEqual(len(capped["items"]), 30)

        code4, filtered, _ctype, _headers = self._get(
            "/api/deployment-history?model=beta&status=failed&date_from=2026-12-01&date_to=2026-12-01"
        )
        self.assertEqual(code4, 200)
        self.assertTrue(filtered["items"])
        self.assertTrue(
            all(
                item["model"] == "beta"
                and item["status"] == "failed"
                and item["started_at"].startswith("2026-12-01")
                for item in filtered["items"]
            )
        )
        self.assertEqual(filtered["total"], len(filtered["items"]))

        for bad in (
            "/api/deployment-history?limit=abc",
            "/api/deployment-history?limit=0",
            "/api/deployment-history?offset=-2",
            "/api/deployment-history?date_from=bad-date",
            "/api/deployment-history?date_from=2026-12-05&date_to=2026-12-01",
        ):
            code_bad, body_bad, _ctype, _headers = self._get(bad)
            self.assertEqual(code_bad, 400, bad)
            self.assertFalse(body_bad["ok"])

    def test_detail_full_logs_evidence_and_path_validation(self):
        code, payload, _ctype, _headers = self._get("/api/deployment-history/dep-01")
        self.assertEqual(code, 200)
        self.assertTrue(payload["ok"])
        detail = payload["item"]
        self.assertEqual(detail["id"], "dep-01")
        self.assertEqual(detail["status"], "failed")
        self.assertIn("load_tensor line", detail["logs"])
        self.assertIn("failure line", detail["extra"]["log_tail"])
        self.assertEqual(detail["evidence"]["attempts"], [{"attempt": 1}])
        self.assertGreater(len(detail["message"]), 400)
        self.assertIn("<script>", detail["error"])
        self.assertEqual(payload["message"], detail["message"])
        self.assertEqual(payload["id"], "dep-01")

        code_missing, missing, _ctype, _headers = self._get("/api/deployment-history/does-not-exist")
        self.assertEqual(code_missing, 404)
        self.assertFalse(missing["ok"])

        for bad_path in (
            "/api/deployment-history/..%2F..%2Fetc%2Fpasswd",
            "/api/deployment-history/%2e%2e",
            "/api/deployment-history/bad%5Cid",
            "/api/deployment-history/" + "x" * 201,
        ):
            code_bad, body_bad, _ctype, _headers = self._get(bad_path)
            self.assertEqual(code_bad, 400, bad_path)
            self.assertFalse(body_bad["ok"])

    def test_clear_requires_admin_auth_validated_body_and_reports_result(self):
        self.assertTrue(security.is_admin_route("/api/deployment-history/clear", "POST"))
        for path in (
            "/api/deployment-history",
            "/api/deployment-history?limit=25",
            "/api/deployment-history/dep-01",
            "/api/deployment-history/export?model=alpha",
        ):
            self.assertFalse(security.is_admin_route(path, "GET"), path)
        self.assertIn("/api/deployment-history", security.READ_ONLY_API_PATHS)

        # Trusted LAN viewer (read-only) cannot clear without an admin token.
        code, payload, _ctype, _headers = self._post(
            "/api/deployment-history/clear",
            client_ip="192.168.250.42",
            host="0.0.0.0",
            token="secret",
            trusted="192.168.250.0/24",
        )
        self.assertEqual(code, 401)
        self.assertTrue(payload["admin_required"])
        self.assertEqual(self.history.query()["total"], 30)

        # Malformed JSON body is rejected before mutating history.
        code_bad, body_bad, _ctype, _headers = self._post(
            "/api/deployment-history/clear", body=b"{not-json"
        )
        self.assertEqual(code_bad, 400)
        self.assertEqual(self.history.query()["total"], 30)

        # Loopback/local admin clears safely and reports counts.
        code_ok, body_ok, _ctype, _headers = self._post("/api/deployment-history/clear")
        self.assertEqual(code_ok, 200)
        self.assertTrue(body_ok["ok"])
        self.assertEqual(body_ok["cleared"], 30)
        self.assertEqual(body_ok["remaining"], 0)
        self.assertEqual(self.history.query()["total"], 0)
        self.assertEqual(self._get("/api/deployment-history")[1]["total"], 0)

    def test_export_full_diagnostics_filters_and_safe_download_headers(self):
        code, payload, ctype, headers = self._get(
            "/api/deployment-history/export?model=alpha&status=failed"
        )
        self.assertEqual(code, 200)
        self.assertIn("application/json", ctype)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["count"], len(payload["items"]))
        self.assertTrue(payload["count"] > 0)
        self.assertEqual(payload["filters"]["model"], "alpha")
        self.assertEqual(payload["filters"]["status"], "failed")
        self.assertTrue(payload["exported_at"].endswith("Z"))
        for item in payload["items"]:
            self.assertEqual(item["model"], "alpha")
            self.assertEqual(item["status"], "failed")
            self.assertIn("logs", item)
            self.assertIn("evidence", item)
            self.assertIn("extra", item)

        disposition = headers["Content-Disposition"]
        self.assertRegex(
            disposition,
            r'^attachment; filename="deployment-history-\d{8}T\d{6}Z\.json"$',
        )
        # Injection/traversal-looking filters remain data-only and do not alter
        # download headers or access files.
        injection = '%22%0d%0aX-Evil:%20yes'
        code2, payload2, _ctype, headers2 = self._get(
            f"/api/deployment-history/export?model={injection}&date_from=bad"
        )
        self.assertEqual(code2, 400)
        code3, payload3, _ctype, headers3 = self._get(
            f"/api/deployment-history/export?model={injection}"
        )
        self.assertEqual(code3, 200)
        self.assertEqual(payload3["count"], 0)
        self.assertEqual(headers3["Content-Disposition"], disposition)

        code_bad, body_bad, _ctype, _headers = self._get(
            "/api/deployment-history/export?date_from=2026-12-05&date_to=2026-12-01"
        )
        self.assertEqual(code_bad, 400)
        self.assertFalse(body_bad["ok"])


class StateEndpointCompatibilityTests(unittest.TestCase):
    def test_state_endpoint_keeps_raw_fields_and_adds_operations(self):
        raw_state = _sample_state()
        raw_state["deployment_history"] = []
        raw_state["device_state"] = {}
        raw_state["llama"] = {"running": False}
        fake = FakeHandler("/api/state", client_ip="127.0.0.1")
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(server, "current_state", return_value=dict(raw_state)),
            mock.patch.object(
                server,
                "backend_info_payload",
                return_value={"api_schema_version": 2, "schema_version": 2},
            ),
        ):
            server.Handler.do_GET(fake)
        code, payload, _ctype, _headers = fake.responses[0]
        self.assertEqual(code, 200)
        # Existing raw state keys remain present and unchanged.
        for key in (
            "online",
            "workers_up",
            "total_machines",
            "machines",
            "workers_status",
            "rpc",
            "worker_ladder",
            "device_state",
            "llama",
            "deployment_history",
            "backend_info",
            "auth",
        ):
            self.assertIn(key, payload)
        self.assertEqual(payload["machines"][0]["name"], "cluster-server")
        self.assertEqual(payload["machines"][0]["memory_source"], "rpc_probe")
        self.assertEqual(payload["rpc"][0]["endpoint"], "127.0.0.1:50053")
        self.assertIn("operations", payload)
        operations = payload["operations"]
        self.assertEqual(set(operations), {"schema_version", "summary", "details", "diagnostics"})
        self.assertEqual(operations["summary"]["workers"][0]["id"], "cluster-server")
        self.assertIn("cluster-server", operations["details"]["workers"])
        self.assertIn("cluster-server", operations["diagnostics"]["workers"])
        self.assertNotIn(
            "127.0.0.1:50053",
            json.dumps(operations["summary"], sort_keys=True),
        )
        # Full raw payload still serializes cleanly.
        json.dumps(payload, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
