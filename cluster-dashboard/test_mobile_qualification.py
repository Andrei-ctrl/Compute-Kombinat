import io
import json
import os
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import core_profile
import distributed
import mobile_qualification
import security
import server
import worker_states


class FakeHandler:
    def __init__(self, path, body=b"{}", client_ip="127.0.0.1"):
        self.path = path
        self.headers = {
            "Content-Length": str(len(body)),
            "Host": "127.0.0.1:8787",
        }
        self.client_address = (client_ip, 1234)
        self.rfile = io.BytesIO(body)
        self.responses = []
        self._send = (
            lambda code, payload, content_type, extra_headers=None: self.responses.append(
                (code, payload, content_type, extra_headers)
            )
        )
        self.send_response = mock.Mock()
        self.send_header = mock.Mock()
        self.end_headers = mock.Mock()
        self.wfile = io.BytesIO()


def _record(endpoint="10.0.1.20:50052", *, name="Galaxy", protocol="12.0.0"):
    protocol_record = {
        "detected": protocol,
        "required": protocol,
        "worker_protocol": protocol,
        "expected_protocol": protocol,
        "compatible": True,
        "mismatch": False,
        "status": "compatible",
        "detail": f"RPC {protocol} compatible with RPC {protocol}",
        "reason": "",
        "code": "",
        "source": "probe_output",
    }
    return {
        "endpoint": endpoint,
        "name": name,
        "platform": "android",
        "mobile": True,
        "qualified": True,
        "state": "InferenceQualified",
        "detected_protocol": protocol,
        "required_protocol": protocol,
        "rpc_protocol": protocol,
        "protocol": protocol_record,
        "protocol_status": "compatible",
        "rpc_compatible": True,
        "network": {
            "reachable": True,
            "endpoint": endpoint,
            "transport": "rpc",
        },
        "device_memory": {
            "total_mib": 8000,
            "free_mib": 6100,
            "devices": [
                {
                    "id": "RPC0",
                    "endpoint": endpoint,
                    "total_mib": 8000,
                    "free_mib": 6100,
                }
            ],
        },
        "evidence": {
            "source": "operator_probe",
            "probe_ok": True,
            "handler": "local",
            "command": f"llama-cli --rpc {endpoint} --list-devices --verbose",
            "devices": [],
            "raw_output": "",
        },
        "qualified_at": "2026-12-20T00:00:00Z",
    }


def _gate_evidence():
    return {
        "canary": {
            "ok": True,
            "model": "stories15M",
            "latency_ms": 120.0,
            "completion_tokens": 2,
        },
        "latency": {
            "latency_ms": 18.5,
            "bandwidth_gbps": 20.0,
        },
    }


class MobileQualificationStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tempdir.name) / "nested" / "mobile_qualification.json"
        self.env_backup = {
            key: os.environ.get(key) for key in mobile_qualification.ENV_PATH_KEYS
        }

    def tearDown(self):
        for key, value in self.env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tempdir.cleanup()

    def test_save_load_upsert_atomic_and_env_override(self):
        os.environ["COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH"] = str(self.path)
        endpoint = "10.0.1.20:50052"
        record = _record(endpoint)
        self.assertTrue(mobile_qualification.save_qualifications({endpoint: record}, self.path))
        self.assertTrue(self.path.is_file())
        # No temporary artifact is left next to the atomic target.
        self.assertEqual([p.name for p in self.path.parent.iterdir()], [self.path.name])
        loaded = mobile_qualification.load_store(self.path)
        self.assertEqual(loaded["schema_version"], mobile_qualification.SCHEMA_VERSION)
        self.assertEqual(loaded["endpoints"][endpoint]["qualified"], True)
        self.assertEqual(mobile_qualification.load_qualifications() [endpoint]["name"], "Galaxy")
        stored, persisted = mobile_qualification.upsert_qualification(
            "LOCALHOST:50052", _record("127.0.0.1:50052", name="Local")
        )
        self.assertTrue(persisted)
        self.assertEqual(stored["endpoint"], "127.0.0.1:50052")
        self.assertIn("127.0.0.1:50052", mobile_qualification.load_qualifications())

    def test_bad_json_and_write_errors_are_guarded(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("{not valid json", encoding="utf-8")
        self.assertEqual(mobile_qualification.load_qualifications(self.path), {})
        self.assertEqual(mobile_qualification.load_store(self.path)["endpoints"], {})
        self.path.write_text('["not", "a", "store"]', encoding="utf-8")
        self.assertEqual(mobile_qualification.load_qualifications(self.path), {})
        # Writing over a directory fails cleanly without leaving a temp file.
        blocked = Path(self.tempdir.name) / "blocked.json"
        blocked.mkdir()
        self.assertFalse(
            mobile_qualification.save_qualifications(
                {"10.0.1.20:50052": _record()}, blocked
            )
        )
        leftovers = [
            path.name
            for path in Path(self.tempdir.name).iterdir()
            if path.name.startswith(".blocked.json.")
        ]
        self.assertEqual(leftovers, [])

    def test_startup_application_replays_ladder_and_quarantine_rules(self):
        endpoint = "10.0.1.20:50052"
        os.environ["COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH"] = str(self.path)
        self.assertTrue(
            mobile_qualification.save_qualifications(
                {endpoint: _record(endpoint)}, self.path
            )
        )
        worker_states.reset_worker_states_for_tests()
        try:
            applied = server.apply_persisted_mobile_qualifications()
            self.assertEqual(len(applied), 1)
            row = worker_states.get_worker(endpoint)
            self.assertIsNotNone(row)
            self.assertEqual(row["state"], worker_states.INFERENCE_QUALIFIED)
            self.assertFalse(worker_states.is_serving(row["state"]))
            self.assertTrue(row["mobile"])
            self.assertTrue(row["capabilities"]["rpc"])
            self.assertEqual(row["resources"]["memory_total_mib"], 8000)
            self.assertEqual(row["resources"]["memory_available_mib"], 6100)
            self.assertEqual(row["qualification"]["protocol"]["detected"], "12.0.0")
            self.assertIn(endpoint, worker_states.inference_membership())

            # A probe failure can still quarantine the worker; replaying the
            # persisted record does not clear it unless requalify is explicit.
            quarantined = worker_states.sync_from_probe(
                endpoint, tcp_ok=False, list_devices_ok=False
            )
            self.assertEqual(quarantined["state"], worker_states.QUARANTINED)
            server.apply_persisted_mobile_qualifications()
            self.assertEqual(
                worker_states.get_state(endpoint), worker_states.QUARANTINED
            )
            server.apply_persisted_mobile_qualifications(requalify=True)
            self.assertEqual(
                worker_states.get_state(endpoint), worker_states.INFERENCE_QUALIFIED
            )
            self.assertFalse(worker_states.is_quarantined(endpoint))
        finally:
            worker_states.reset_worker_states_for_tests()


class MobileQualificationRouteTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tempdir.name) / "mobile_qualification.json"
        self.env_backup = {
            key: os.environ.get(key) for key in mobile_qualification.ENV_PATH_KEYS
        }
        os.environ["COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH"] = str(self.path)
        self.cache_backup = {
            key: server._cache.get(key)
            for key in (
                "live",
                "live_at",
                "endpoints",
                "phone_hosts",
                "rpc_probe_failures",
                "state",
                "rpc",
                "rpc_at",
            )
        }
        with server._lock:
            server._cache.update(
                {
                    "live": [
                        {
                            "endpoint": "10.0.1.20:50052",
                            "name": "Galaxy",
                            "os": "android",
                            "mobile": True,
                            "ip": "10.0.1.20",
                        },
                        {
                            "endpoint": "10.0.2.1:50052",
                            "name": "desktop",
                            "os": "windows",
                            "mobile": False,
                            "ip": "10.0.2.1",
                        },
                    ],
                    "phone_hosts": {"10.0.1.20"},
                    "rpc_probe_failures": {},
                    "state": None,
                    "rpc": [],
                }
            )
        worker_states.reset_worker_states_for_tests()

    def tearDown(self):
        worker_states.reset_worker_states_for_tests()
        with server._lock:
            server._cache.update(self.cache_backup)
        for key, value in self.env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tempdir.cleanup()

    def _post(self, body, *, client_ip="127.0.0.1", mdns_rows=None):
        raw = json.dumps(body).encode()
        handler = FakeHandler("/api/workers/qualify", raw, client_ip=client_ip)
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(server, "mdns_services", return_value=list(mdns_rows or [])),
            mock.patch.object(server, "_registry_rows", return_value=[]),
        ):
            server.Handler.do_POST(handler)
        return handler.responses[0][0], handler.responses[0][1]

    def test_route_is_admin_classified_and_requires_admin_auth(self):
        self.assertTrue(security.is_admin_route("/api/workers/qualify", "POST"))
        self.assertTrue(
            security.is_admin_route("/api/workers/qualifications", "GET")
        )
        raw = json.dumps({"endpoint": "10.0.1.20:50052"}).encode()
        handler = FakeHandler("/api/workers/qualify", raw, client_ip="10.9.0.5")
        with (
            mock.patch.object(server, "HOST", "0.0.0.0"),
            mock.patch.object(server, "AUTH_TOKEN", "secret"),
            mock.patch.object(server, "TRUSTED_NETWORKS", ""),
            mock.patch.object(server, "ALLOW_TRUSTED_LAN_ADMIN", False),
        ):
            server.Handler.do_POST(handler)
        code, payload = handler.responses[0][0], handler.responses[0][1]
        self.assertEqual(code, 401)
        self.assertTrue(payload.get("admin_required"))
        self.assertNotIn("10.0.1.20:50052", mobile_qualification.load_qualifications())

    def test_successful_probe_qualifies_clears_failure_and_persists(self):
        endpoint = "10.0.1.20:50052"
        server._cache["rpc_probe_failures"] = {
            endpoint: {"reason": "old failure", "mismatch": True}
        }
        proc = types.SimpleNamespace(
            stdout=(
                "RPC protocol version: 12.0.0\n"
                "RPC0: 10.0.1.20:50052 (8000 MiB, 6100 MiB free)\n"
            ),
            stderr="",
            returncode=0,
        )
        with (
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=proc) as run_probe,
        ):
            code, payload = self._post(
                {"endpoint": endpoint, "name": "Galaxy S23", "evidence": _gate_evidence()}
            )
        self.assertEqual(code, 200)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["qualified"])
        self.assertTrue(payload["persisted"])
        self.assertEqual(payload["state"], worker_states.INFERENCE_QUALIFIED)
        self.assertEqual(payload["worker"]["state"], worker_states.INFERENCE_QUALIFIED)
        self.assertFalse(worker_states.is_serving(payload["state"]))
        self.assertEqual(payload["detected_protocol"], "12.0.0")
        self.assertEqual(payload["required_protocol"], "12.0.0")
        self.assertEqual(payload["protocol"]["status"], "compatible")
        self.assertEqual(payload["device_memory"]["total_mib"], 8000)
        self.assertEqual(payload["device_memory"]["free_mib"], 6100)
        self.assertTrue(payload["network"]["reachable"])
        self.assertIn("evidence", payload["qualification"])
        self.assertIn("qualified_at", payload["qualification"])
        self.assertEqual(
            run_probe.call_args.args[0][:4],
            ["/bin/llama-cli", "--rpc", endpoint, "--list-devices"],
        )
        self.assertLessEqual(run_probe.call_args.kwargs["timeout"], 15.0)
        self.assertEqual(server._rpc_probe_failures_snapshot(), {})
        stored = mobile_qualification.load_qualifications()
        self.assertIn(endpoint, stored)
        self.assertEqual(stored[endpoint]["name"], "Galaxy S23")
        row = worker_states.get_worker(endpoint)
        self.assertTrue(row["mobile"])
        self.assertEqual(row["resources"]["memory_available_mib"], 6100)
        self.assertEqual(row["capabilities"]["rpc"], True)
        self.assertEqual(row["qualification"]["state"], "InferenceQualified")

    def test_success_uses_fresh_mdns_protocol_metadata_without_fabrication(self):
        endpoint = "10.0.1.30:50052"
        with server._lock:
            server._cache["phone_hosts"] = {"10.0.1.20", "10.0.1.30"}
            server._cache["live"] = []
        proc = types.SimpleNamespace(
            stdout="RPC0: 10.0.1.30:50052 (8000 MiB, 5000 MiB free)\n",
            stderr="",
        )
        mdns_rows = [
            {
                "ip": "10.0.1.30",
                "port": 50052,
                "name": "Pixel 9",
                "version": "rpc12",
                "txt": {"v": "rpc12", "ram": "5000"},
                "stale": False,
            }
        ]
        with (
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=proc),
        ):
            code, payload = self._post(
                {"endpoint": endpoint, "allocatable_mib": 6500, "evidence": _gate_evidence()},
                mdns_rows=mdns_rows,
            )
        self.assertEqual(code, 200)
        self.assertEqual(payload["detected_protocol"], "12.0.0")
        self.assertEqual(payload["protocol"]["status"], "compatible")

    def test_validation_unknown_and_non_phone_endpoints_are_rejected(self):
        for endpoint, expected in (
            ("", 400),
            ("not-an-endpoint", 400),
            ("10.0.1.20:0", 400),
            ("10.9.9.9:50052", 400),
            ("10.0.2.1:50052", 400),
        ):
            with self.subTest(endpoint=endpoint):
                code, payload = self._post({"endpoint": endpoint})
                self.assertEqual(code, expected)
                self.assertFalse(payload["ok"])
                self.assertFalse(payload.get("qualified", False))
        self.assertEqual(mobile_qualification.load_qualifications(), {})

    def test_mismatch_output_returns_422_and_does_not_qualify(self):
        endpoint = "10.0.1.20:50052"
        proc = types.SimpleNamespace(
            stdout="",
            stderr="failed to list devices\nRPC server version mismatch: 7.0.0\n",
        )
        with (
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=proc),
        ):
            code, payload = self._post({"endpoint": endpoint})
        self.assertEqual(code, 422)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["code"], "rpc_protocol_mismatch")
        self.assertEqual(payload["reason"], "RPC 7 detected · RPC 12 required")
        self.assertEqual(payload["detected_protocol"], "7.0.0")
        self.assertNotIn(endpoint, worker_states.inference_membership())
        self.assertEqual(mobile_qualification.load_qualifications(), {})
        self.assertEqual(
            server._rpc_probe_failures_snapshot()[endpoint]["reason"],
            "RPC 7 detected · RPC 12 required",
        )

    def test_timeout_and_no_device_return_422(self):
        endpoint = "10.0.1.20:50052"
        with (
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(
                server,
                "run",
                side_effect=subprocess.TimeoutExpired(["llama-cli"], 15),
            ),
        ):
            code, payload = self._post({"endpoint": endpoint})
        self.assertEqual(code, 422)
        self.assertEqual(payload["code"], "rpc_probe_timeout")
        self.assertTrue(payload.get("timed_out"))
        self.assertNotIn(endpoint, worker_states.inference_membership())

        proc = types.SimpleNamespace(stdout="Available devices:\n", stderr="")
        with (
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=proc),
        ):
            code, payload = self._post({"endpoint": endpoint})
        self.assertEqual(code, 422)
        self.assertEqual(payload["code"], "rpc_no_device")
        self.assertFalse(payload.get("qualified", False))
        self.assertNotIn(endpoint, worker_states.inference_membership())
        self.assertEqual(mobile_qualification.load_qualifications(), {})

    def test_requalify_from_quarantine_and_restart_survival(self):
        endpoint = "10.0.1.20:50052"
        proc = types.SimpleNamespace(
            stdout="RPC0: 10.0.1.20:50052 (8000 MiB, 6100 MiB free)\n",
            stderr="",
        )
        with (
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=proc),
        ):
            code, payload = self._post({"endpoint": endpoint, "evidence": _gate_evidence()})
        self.assertEqual(code, 200)
        worker_states.quarantine(endpoint, reason="phone offline")
        with (
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=proc),
        ):
            code, payload = self._post({"endpoint": endpoint})
        self.assertEqual(code, 409)
        self.assertEqual(payload["code"], "worker_quarantined")
        self.assertTrue(worker_states.is_quarantined(endpoint))
        with (
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=proc),
        ):
            code, payload = self._post(
                {"endpoint": endpoint, "requalify": True, "evidence": _gate_evidence()}
            )
        self.assertEqual(code, 200)
        self.assertTrue(payload["requalified"])
        self.assertEqual(worker_states.get_state(endpoint), worker_states.INFERENCE_QUALIFIED)
        self.assertIsNone(worker_states.get_worker(endpoint)["quarantine_reason"])

        # Simulate dashboard restart: in-memory ladder is cleared, persisted
        # file still restores InferenceQualified.
        worker_states.reset_worker_states_for_tests()
        applied = server.apply_persisted_mobile_qualifications()
        self.assertEqual(len(applied), 1)
        self.assertEqual(worker_states.get_state(endpoint), worker_states.INFERENCE_QUALIFIED)
        self.assertIn(endpoint, worker_states.inference_membership())

    def test_qualifications_get_route_lists_persisted_records(self):
        endpoint = "10.0.1.20:50052"
        self.assertTrue(
            mobile_qualification.save_qualifications(
                {endpoint: _record(endpoint)}, self.path
            )
        )
        handler = FakeHandler("/api/workers/qualifications")
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
        ):
            server.Handler.do_GET(handler)
        code, payload = handler.responses[0][0], handler.responses[0][1]
        self.assertEqual(code, 200)
        self.assertTrue(payload["ok"])
        self.assertIn(endpoint, payload["qualifications"])
        self.assertEqual(payload["qualifications"][endpoint]["qualified"], True)
        self.assertEqual(payload["count"], 1)


class CollectiveLaunchQualificationTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.env_backup = {
            key: os.environ.get(key) for key in mobile_qualification.ENV_PATH_KEYS
        }
        os.environ["COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH"] = str(
            Path(self.tempdir.name) / "q.json"
        )
        self.cache_backup = {
            key: server._cache.get(key)
            for key in ("live", "live_at", "endpoints", "phone_hosts", "rpc_probe_failures", "state", "rpc", "rpc_at")
        }
        worker_states.reset_worker_states_for_tests()

    def tearDown(self):
        worker_states.reset_worker_states_for_tests()
        with server._lock:
            server._cache.update(self.cache_backup)
        for key, value in self.env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tempdir.cleanup()

    def _qualified_phone(self, endpoint, *, name="Qualified"):
        record = _record(endpoint, name=name)
        stored, persisted = mobile_qualification.upsert_qualification(endpoint, record)
        self.assertTrue(persisted)
        row = mobile_qualification.apply_record_to_worker_states(
            stored, worker_states_module=worker_states
        )
        self.assertIsNotNone(row)
        return record

    def test_rpc_targets_include_qualified_phone_for_all_and_collective_scopes(self):
        desktop = "10.0.2.1:50053"
        qualified = "10.0.1.10:50052"
        unqualified = "10.0.1.11:50052"
        self._qualified_phone(qualified)
        with server._lock:
            server._cache["live"] = [
                {"endpoint": desktop, "name": "desktop", "mobile": False},
                {"endpoint": qualified, "name": "Qualified", "mobile": True},
                {"endpoint": unqualified, "name": "Candidate", "mobile": True},
            ]
            server._cache["endpoints"] = f"{desktop},{qualified},{unqualified}"
            server._cache["rpc_probe_failures"] = {}
        targets_all = server.rpc_targets(scope="all")
        targets_collective = server.rpc_targets(scope="collective")
        self.assertIn(desktop, targets_all)
        self.assertIn(qualified, targets_all)
        self.assertNotIn(unqualified, targets_all)
        self.assertEqual(targets_all, targets_collective)
        # Core scope resolution is preserved (not affected by mobile targets).
        self.assertEqual(
            server.rpc_targets(scope="core"),
            server.get_core_profile().rpc_csv(),
        )

    def test_launch_reconcile_preserves_qualified_phone_and_excludes_candidate(self):
        desktop = "10.0.2.1:50053"
        qualified = "10.0.1.10:50052"
        unqualified = "10.0.1.11:50052"
        self._qualified_phone(qualified)
        rows = [
            {
                "id": "RPC0",
                "endpoint": desktop,
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "server-cpu",
            },
            {
                "id": "RPC1",
                "endpoint": qualified,
                "total_mib": 8000,
                "free_mib": 6000,
                "kind": "phone",
            },
            {
                "id": "RPC2",
                "endpoint": unqualified,
                "total_mib": 8000,
                "free_mib": 6000,
                "kind": "phone",
            },
        ]
        with (
            mock.patch.object(server, "_current_host_memory_samples", return_value={}),
            mock.patch.object(server, "_mdns_rows_snapshot", return_value=[]),
            mock.patch.object(server, "_registry_rows", return_value=[]),
        ):
            annotated = server._reconcile_launch_devices(
                rows, {"10.0.1.10", "10.0.1.11"}
            )
        by_endpoint = {row["endpoint"]: row for row in annotated}
        self.assertTrue(by_endpoint[qualified]["mobile"])
        self.assertTrue(by_endpoint[qualified]["qualified"])
        self.assertEqual(
            by_endpoint[qualified]["qualification_state"],
            worker_states.INFERENCE_QUALIFIED,
        )
        self.assertEqual(by_endpoint[qualified]["rpc_protocol"], "12.0.0")
        self.assertTrue(by_endpoint[qualified]["rpc_compatible"])
        self.assertTrue(by_endpoint[unqualified]["mobile"])
        self.assertFalse(by_endpoint[unqualified]["qualified"])

        # Dynamic per-device admission includes qualified phones by default;
        # unqualified candidates remain excluded without any global switch.
        kept = core_profile.filter_to_collective_devices(annotated)
        kept_endpoints = {row["endpoint"] for row in kept}
        self.assertIn(desktop, kept_endpoints)
        self.assertIn(qualified, kept_endpoints)
        self.assertNotIn(unqualified, kept_endpoints)
        membership = distributed.freeze_launch_membership(
            annotated,
            profile=core_profile.get_collective_profile(),
            joint_ok=True,
            require_all=False,
        )
        self.assertIn(qualified, membership["endpoints"])
        self.assertIn(desktop, membership["endpoints"])
        self.assertNotIn(unqualified, membership["endpoints"])

        # Explicit operator kill-switch still excludes even qualified phones.
        with mock.patch.dict(
            os.environ, {"COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "0"}
        ):
            disabled_kept = core_profile.filter_to_collective_devices(annotated)
            self.assertEqual(
                {row["endpoint"] for row in disabled_kept},
                {desktop},
            )


class PreviewExcludedReasonTests(unittest.TestCase):
    def _preview(self, state, *, excluded=None):
        preview = {
            "ok": True,
            "available": True,
            "error": None,
            "warnings": [],
            "model": {"model_id": "fixture", "n_layers": 10},
            "ctx": 2048,
            "mode": "collective",
            "auto_distribute": True,
            "plan": {
                "ok": True,
                "n_layers": 10,
                "devices": [],
                "excluded": list(excluded or []),
            },
            "devices": [],
            "excluded": list(excluded or []),
            "capacity": {"sufficient": True, "deficit_mib": 0},
            "fingerprint": "fp",
            "computed_at": 1.0,
        }
        with mock.patch.object(
            server, "build_placement_preview", return_value=preview
        ):
            return server._preview_for_state(state, "fixture")

    def test_mismatch_and_compatible_unqualified_and_unknown_propagation(self):
        mismatch_ep = "10.0.1.1:50052"
        compatible_ep = "10.0.1.2:50052"
        unknown_ep = "10.0.1.3:50052"
        state = {
            "rpc": [
                {"endpoint": mismatch_ep, "kind": "phone", "total_mib": 8000, "free_mib": 6000},
                {"endpoint": compatible_ep, "kind": "phone", "total_mib": 8000, "free_mib": 6000},
                {"endpoint": unknown_ep, "kind": "phone", "total_mib": 8000, "free_mib": 6000},
            ],
            "online_worker_endpoints": [mismatch_ep, compatible_ep, unknown_ep],
            "phone_hosts": ["10.0.1.1", "10.0.1.2", "10.0.1.3"],
            "machines": [
                {
                    "name": "mismatch",
                    "ip": "10.0.1.1",
                    "mobile": True,
                    "os": "android",
                    "qualified": False,
                    "protocol": {
                        "detected": "7.0.0",
                        "required": "12.0.0",
                        "compatible": False,
                        "status": "mismatch",
                        "reason": "RPC 7 detected · RPC 12 required",
                    },
                },
                {
                    "name": "compatible",
                    "ip": "10.0.1.2",
                    "mobile": True,
                    "os": "android",
                    "qualified": False,
                    "rpc_compatible": True,
                },
                {
                    "name": "unknown",
                    "ip": "10.0.1.3",
                    "mobile": True,
                    "os": "android",
                    "qualified": False,
                },
            ],
            "memory_accounting": {
                "mobile_candidates": [
                    {
                        "endpoint": compatible_ep,
                        "kind": "phone",
                        "physical_total_mib": 8000,
                        "reported_free_mib": 6000,
                        "deployable": False,
                    },
                    {
                        "endpoint": unknown_ep,
                        "kind": "phone",
                        "physical_total_mib": 8000,
                        "reported_free_mib": 6000,
                        "deployable": False,
                    },
                ]
            },
        }
        preview = self._preview(
            state,
            excluded=[
                {
                    "endpoint": mismatch_ep,
                    "kind": "phone",
                    "mobile": True,
                    "qualified": False,
                    "code": "phone_awaiting_qualification",
                    "reason": "RPC qualification required",
                    "excluded_reason": "RPC qualification required",
                    "protocol": {},
                    "protocol_status": "unknown",
                }
            ],
        )
        by_endpoint = {row["endpoint"]: row for row in preview["excluded"]}
        mismatch = by_endpoint[mismatch_ep]
        self.assertEqual(mismatch["code"], "rpc_protocol_mismatch")
        self.assertEqual(mismatch["reason"], "RPC 7 detected · RPC 12 required")
        self.assertEqual(mismatch["protocol"]["detected"], "7.0.0")
        self.assertEqual(mismatch["protocol"]["required"], "12.0.0")
        self.assertEqual(mismatch["protocol_status"], "mismatch")

        compatible = by_endpoint[compatible_ep]
        self.assertEqual(compatible["code"], "phone_awaiting_qualification")
        self.assertEqual(compatible["reason"], "Phone awaiting qualification")
        self.assertEqual(compatible["protocol_status"], "compatible")
        self.assertIsNone(compatible["protocol"].get("detected"))

        unknown = by_endpoint[unknown_ep]
        self.assertEqual(unknown["code"], "phone_awaiting_qualification")
        self.assertEqual(unknown["protocol_status"], "unknown")
        self.assertIsNone(unknown["protocol"].get("detected"))
        self.assertNotIn("RPC 7", unknown["reason"])

    def test_probe_error_mismatch_reason_is_propagated(self):
        endpoint = "10.0.1.4:50052"
        state = {
            "rpc": [
                {"endpoint": endpoint, "kind": "phone", "total_mib": 8000, "free_mib": 6000}
            ],
            "online_worker_endpoints": [endpoint],
            "phone_hosts": ["10.0.1.4"],
            "machines": [
                {
                    "name": "mismatch",
                    "ip": "10.0.1.4",
                    "mobile": True,
                    "os": "android",
                    "qualified": False,
                    "probe_error": "RPC server version mismatch: 9.0.0",
                }
            ],
            "memory_accounting": {"mobile_candidates": []},
        }
        preview = self._preview(
            state,
            excluded=[
                {
                    "endpoint": endpoint,
                    "kind": "phone",
                    "mobile": True,
                    "qualified": False,
                    "code": "phone_awaiting_qualification",
                    "reason": "Phone awaiting qualification",
                    "protocol": {},
                    "protocol_status": "unknown",
                }
            ],
        )
        row = preview["excluded"][0]
        self.assertEqual(row["code"], "rpc_protocol_mismatch")
        self.assertEqual(row["reason"], "RPC 9 detected · RPC 12 required")
        self.assertEqual(row["protocol"]["detected"], "9.0.0")

    def test_qualified_phone_not_falsely_added_by_mobile_candidates(self):
        with mock.patch.dict(os.environ, {"COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED": "1"}):
            endpoint = "10.0.1.5:50052"
            state = {
                "rpc": [
                    {"endpoint": endpoint, "kind": "phone", "total_mib": 8000, "free_mib": 6000}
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
                            "physical_total_mib": 8000,
                            "reported_free_mib": 6000,
                            "deployable": False,
                        }
                    ]
                },
            }
            preview = self._preview(state)
            self.assertEqual(preview["excluded"], [])


if __name__ == "__main__":
    unittest.main()
