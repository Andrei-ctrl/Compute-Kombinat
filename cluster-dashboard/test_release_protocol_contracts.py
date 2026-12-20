"""Focused P0 release/protocol/registry/qualification/cleanup regressions."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import mobile_qualification
import security
import server
import worker_registry
import worker_states


class FakeHandler:
    def __init__(self, path, body=b"{}"):
        self.path = path
        self.headers = {
            "Content-Length": str(len(body)),
            "Host": "127.0.0.1:8787",
        }
        self.client_address = ("127.0.0.1", 1234)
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


def _iso_epoch(epoch):
    from datetime import datetime, timezone

    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def _mdns_row(ip="192.168.250.16", *, proto="12.0.0", stale=False, now=None):
    stamp = time.time() if now is None else now
    return {
        "service_name": "PrivateLM Galaxy S23._privatelm._tcp.local",
        "name": "PrivateLM Galaxy S23",
        "ip": ip,
        "port": 50052,
        "worker_id": "galaxy-s23",
        "model": "SM-S911B",
        "version": "rpc12",
        "proto": proto,
        "engine": "llama.cpp b13501-76559a2ae",
        "txt": {
            "proto": proto,
            "v": "rpc12",
            "engine": "llama.cpp b13501-76559a2ae",
            "ram": "6100",
            "id": "galaxy-s23",
        },
        "ram_mb": 6100,
        "total_ram_mb": None,
        "bandwidth_gbps": 20.0,
        "last_seen": stamp,
        "age_s": 0.5 if not stale else 120.0,
        "stale": stale,
    }


def _build_state_with(peers, *, mdns_rows=None, registry_rows=None):
    with (
        mock.patch.object(server, "cluster_peers", return_value=list(peers)),
        mock.patch.object(server, "discover_live_workers", return_value=[]),
        mock.patch.object(server, "mdns_services", return_value=list(mdns_rows or [])),
        mock.patch.object(server, "_registry_rows", return_value=list(registry_rows or [])),
        mock.patch.object(server, "memory_status", return_value=(0, 0)),
        mock.patch.object(server, "server_stats", return_value={"ok": False}),
        mock.patch.object(server, "refresh_rpc", return_value=[]),
        mock.patch.object(server, "port_open", return_value=False),
        mock.patch.object(
            server,
            "ollama_state",
            return_value={"running": False, "models": [], "loaded": []},
        ),
        mock.patch.object(server, "nvidia_gpus", return_value=[]),
        mock.patch.object(server, "llama_status", return_value={"running": False}),
        mock.patch.object(server, "build_workers_status", return_value=[]),
        mock.patch.object(server, "adaptive_scheduler_state", return_value={}),
    ):
        return server.build_state()


class BackendInfoSchemaTests(unittest.TestCase):
    def test_backend_info_payload_reports_honest_release_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "release_metadata.json"
            manifest.write_text(
                json.dumps(
                    {
                        "release_id": "20261220T000000Z-deadbeef",
                        "release_version": "0.3.1",
                        "git_commit": "abc1234",
                        "build_timestamp": "2026-12-20T00:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"COMPUTE_KOMBINAT_RELEASE_METADATA_PATH": str(manifest)},
                clear=False,
            ):
                payload = server.backend_info_payload()
        self.assertEqual(payload["api_schema_version"], 2)
        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(payload["release_id"], "20261220T000000Z-deadbeef")
        self.assertEqual(payload["release_version"], "0.3.1")
        self.assertEqual(payload["git_commit"], "abc1234")
        self.assertEqual(payload["git_revision"], "abc1234")
        self.assertEqual(payload["rpc_protocol"], "12.0.0")
        self.assertEqual(payload["expected_rpc_protocol"], "12.0.0")
        self.assertEqual(payload["build_timestamp"], "2026-12-20T00:00:00Z")
        self.assertEqual(payload["source_build_timestamp"], "2026-12-20T00:00:00Z")
        self.assertIn("runtime_version", payload)
        self.assertIn("llama_runtime_version", payload)
        self.assertIn("started_at", payload)
        self.assertIn("source_stale", payload)
        self.assertIn("transport_mode", payload)
        self.assertIn("release_metadata_file", payload["release_metadata_source"])

    def test_missing_commit_is_null_not_fabricated(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in (
                "COMPUTE_KOMBINAT_RELEASE_ID",
                "COMPUTE_KOMBINAT_RELEASE_VERSION",
                "COMPUTE_KOMBINAT_GIT_COMMIT",
                "COMPUTE_KOMBINAT_GIT_REVISION",
                "COMPUTE_KOMBINAT_BUILD_TIMESTAMP",
                "COMPUTE_KOMBINAT_RELEASE_METADATA_PATH",
                "RELEASE_METADATA_PATH",
            ):
                os.environ.pop(key, None)
            with (
                mock.patch.object(server, "release_metadata_path", return_value=None),
                mock.patch.object(server, "_GIT_REVISION", None),
                mock.patch.object(server, "_RELEASE_VERSION", "0.3.0"),
            ):
                payload = server.backend_info_payload()
        self.assertIsNone(payload["git_commit"])
        self.assertIsNone(payload["git_revision"])
        self.assertIsNone(payload["release_id"])
        self.assertEqual(payload["release_version"], "0.3.0")

    def test_backend_info_route_and_state_share_schema_v2_payload(self):
        self.assertFalse(security.is_admin_route("/api/backend_info", "GET"))
        payload = {
            "schema_version": 2,
            "api_schema_version": 2,
            "release_id": "release-test",
            "rpc_protocol": "12.0.0",
        }
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(server, "backend_info_payload", return_value=dict(payload)),
        ):
            info = FakeHandler("/api/backend_info")
            server.Handler.do_GET(info)
            state_handler = FakeHandler("/api/state")
            with (
                mock.patch.object(server, "current_state", return_value={"machines": []}),
                mock.patch.object(server, "_auth_status", return_value={}),
                mock.patch.object(server, "_history_recent", return_value=[]),
            ):
                server.Handler.do_GET(state_handler)
        code, body, _ctype, _headers = info.responses[0]
        self.assertEqual(code, 200)
        self.assertEqual(body, payload)
        code, state_body, _ctype, _headers = state_handler.responses[0]
        self.assertEqual(code, 200)
        self.assertEqual(state_body["backend_info"], payload)


class ProtocolSourcePriorityTests(unittest.TestCase):
    def setUp(self):
        self.cache_backup = {
            key: server._cache.get(key)
            for key in (
                "rpc_probe_failures",
                "live",
                "live_at",
                "endpoints",
                "phone_hosts",
                "state",
                "rpc",
                "rpc_at",
            )
        }
        with server._lock:
            server._cache["rpc_probe_failures"] = {}
            server._cache["phone_hosts"] = set()
            server._cache["state"] = None
            server._cache["rpc"] = []
            server._cache["live"] = []
        worker_states.reset_worker_states_for_tests()

    def tearDown(self):
        worker_states.reset_worker_states_for_tests()
        with server._lock:
            for key, value in self.cache_backup.items():
                if value is None:
                    server._cache.pop(key, None)
                else:
                    server._cache[key] = value

    def test_fresh_mdns_rpc12_overrides_cached_rpc7_and_clears_failure(self):
        now = time.time()
        endpoint = "192.168.250.16:50052"
        with server._lock:
            server._cache["rpc_probe_failures"] = {
                endpoint: {
                    "code": "rpc_protocol_mismatch",
                    "reason": "RPC 7 detected · RPC 12 required",
                    "detail": "RPC server version mismatch: 7.0.0",
                    "worker_protocol": "7.0.0",
                    "detected_protocol": "7.0.0",
                    "expected_protocol": "12.0.0",
                    "required_protocol": "12.0.0",
                    "compatible": False,
                    "mismatch": True,
                    "status": "mismatch",
                    "observed_at": now - 5.0,
                }
            }
        peers = [
            {
                "name": "galaxy-s23",
                "ip": "192.168.250.16",
                "os": "android",
                "online": True,
                "mobile": True,
            }
        ]
        state = _build_state_with(peers, mdns_rows=[_mdns_row(proto="12.0.0", now=now)])
        machine = state["machines"][0]
        self.assertEqual(machine["protocol_source"], "mdns")
        self.assertTrue(machine["protocol_fresh"])
        self.assertEqual(machine["rpc_protocol"], "12.0.0")
        self.assertEqual(machine["expected_protocol"], "12.0.0")
        self.assertTrue(machine["rpc_compatible"])
        self.assertEqual(machine["protocol_status"], "compatible")
        self.assertFalse(machine["protocol_mismatch"])
        self.assertEqual(machine["protocol_reason"], "")
        self.assertNotIn("RPC 7", str(machine["exclusion_reason"] or ""))
        self.assertNotEqual(machine["protocol"]["status"], "mismatch")
        self.assertIsNotNone(machine["protocol_observed_at"])
        self.assertEqual(server._rpc_probe_failures_snapshot(include_stale=True), {})

    def test_fresh_mdns_overrides_old_persisted_qualification_mismatch(self):
        now = time.time()
        endpoint = "192.168.250.16:50052"
        worker_states.reset_worker_states_for_tests()
        worker_states.update_device_metadata(
            endpoint,
            platform="android",
            mobile=True,
            qualification={
                "state": "InferenceQualified",
                "qualified": True,
                "explicit": True,
                "protocol": {
                    "detected": "7.0.0",
                    "required": "12.0.0",
                    "compatible": False,
                    "mismatch": True,
                    "status": "mismatch",
                    "reason": "RPC 7 detected · RPC 12 required",
                },
            },
        )
        peer = {
            "name": "galaxy-s23",
            "ip": "192.168.250.16",
            "os": "android",
            "online": True,
            "mobile": True,
        }
        state = _build_state_with(
            [peer], mdns_rows=[_mdns_row(proto="12.0.0", now=now)], registry_rows=[]
        )
        machine = state["machines"][0]
        self.assertEqual(machine["protocol_source"], "mdns")
        self.assertTrue(machine["rpc_compatible"])
        self.assertEqual(machine["protocol_status"], "compatible")
        self.assertFalse(machine["protocol_mismatch"])
        self.assertNotEqual(machine["lifecycle"]["exclusion_code"], "rpc_protocol_mismatch")

    def test_stale_probe_failure_never_overrides_fresh_registry_telemetry(self):
        now = time.time()
        endpoint = "192.168.250.17:50052"
        with server._lock:
            server._cache["rpc_probe_failures"] = {
                endpoint: {
                    "code": "rpc_protocol_mismatch",
                    "reason": "RPC 7 detected · RPC 12 required",
                    "worker_protocol": "7.0.0",
                    "expected_protocol": "12.0.0",
                    "compatible": False,
                    "mismatch": True,
                    "status": "mismatch",
                    "observed_at": now - 1000.0,
                }
            }
        peers = [
            {
                "name": "galaxy-s10",
                "ip": "192.168.250.17",
                "os": "android",
                "online": True,
                "mobile": True,
            }
        ]
        registry_rows = [
            {
                "device_id": "galaxy-s10",
                "name": "galaxy-s10",
                "platform": "android",
                "agent_state": "ready",
                "stale": False,
                "metrics_stale": False,
                "last_heartbeat_at": now,
                "endpoints": {"lan": "192.168.250.17:50052", "rpc": "192.168.250.17:50052"},
                "rpc_protocol": "12.0.0",
                "runtime_version": "b13501-76559a2ae",
                "metrics": {"memory_total_mib": 8000, "memory_available_mib": 6100},
            }
        ]
        state = _build_state_with(peers, mdns_rows=[], registry_rows=registry_rows)
        machine = state["machines"][0]
        self.assertEqual(machine["protocol_source"], "worker_registry")
        self.assertTrue(machine["protocol_fresh"])
        self.assertEqual(machine["protocol_status"], "compatible")
        self.assertTrue(machine["rpc_compatible"])
        self.assertFalse(machine["protocol_mismatch"])
        self.assertEqual(machine["rpc_protocol"], "12.0.0")
        self.assertNotIn("RPC 7", str(machine["exclusion_reason"] or ""))
        self.assertEqual(server._rpc_probe_failures_snapshot(include_stale=True), {})

    def test_genuine_fresh_rpc7_mismatch_remains_excluded(self):
        now = time.time()
        endpoint = "192.168.250.16:50052"
        row = {
            "id": "RPC0",
            "endpoint": endpoint,
            "kind": "phone",
            "online": True,
            "worker": "up",
            "total_mib": 8000,
            "free_mib": 6100,
        }
        annotated = server._annotate_rpc_device_qualification(
            [dict(row)],
            phone_hosts={"192.168.250.16"},
            mdns_by_ip={"192.168.250.16": _mdns_row(proto="7.0.0", now=now)},
            registry_rows=[],
            failures={},
        )
        item = annotated[0]
        self.assertEqual(item["protocol_source"], "mdns")
        self.assertEqual(item["rpc_protocol"], "7.0.0")
        self.assertEqual(item["expected_protocol"], "12.0.0")
        self.assertFalse(item["rpc_compatible"])
        self.assertTrue(item["protocol_mismatch"])
        self.assertEqual(item["protocol_status"], "mismatch")
        lifecycle = server.describe_machine_lifecycle(item)
        self.assertEqual(lifecycle["exclusion_code"], "rpc_protocol_mismatch")
        self.assertEqual(lifecycle["exclusion_reason"], "RPC 7 detected · RPC 12 required")

        # A genuinely fresh direct probe failure (no higher fresh source) also
        # remains a mismatch.
        with mock.patch.object(server, "_now_for_tests", return_value=now, create=True):
            server._cache["rpc_probe_failures"] = {}
        server._record_rpc_probe_failure(endpoint, "RPC server version mismatch: 7.0.0")
        failure = server._rpc_probe_failures_snapshot()[endpoint]
        fresh = server._annotate_rpc_device_qualification(
            [dict(row)],
            phone_hosts={"192.168.250.16"},
            mdns_by_ip={},
            registry_rows=[],
            failures={endpoint: failure},
        )
        self.assertEqual(fresh[0]["protocol_source"], "probe_output")
        self.assertTrue(fresh[0]["protocol_mismatch"])
        self.assertFalse(fresh[0]["rpc_compatible"])

    def test_equal_12_12_is_compatible_with_empty_reason(self):
        now = time.time()
        annotated = server._annotate_rpc_device_qualification(
            [
                {
                    "id": "RPC0",
                    "endpoint": "192.168.250.16:50052",
                    "kind": "phone",
                    "total_mib": 8000,
                    "free_mib": 6100,
                }
            ],
            phone_hosts={"192.168.250.16"},
            mdns_by_ip={"192.168.250.16": _mdns_row(proto="12.0.0", now=now)},
            registry_rows=[],
            failures={},
        )
        item = annotated[0]
        self.assertEqual(item["protocol"]["detected"], "12.0.0")
        self.assertEqual(item["protocol"]["required"], "12.0.0")
        self.assertTrue(item["protocol"]["compatible"])
        self.assertFalse(item["protocol"]["mismatch"])
        self.assertEqual(item["protocol"]["status"], "compatible")
        self.assertEqual(item["protocol"]["reason"], "")
        self.assertTrue(item["rpc_compatible"])
        self.assertFalse(item["protocol_mismatch"])

    def test_preview_uses_fresh_mdns_and_ignores_stale_probe_error(self):
        endpoint = "192.168.250.16:50052"
        now = time.time()
        state = {
            "rpc": [
                {
                    "endpoint": endpoint,
                    "kind": "phone",
                    "total_mib": 8000,
                    "free_mib": 6100,
                    "qualified": False,
                    "protocol": {
                        "detected": "7.0.0",
                        "required": "12.0.0",
                        "compatible": False,
                        "mismatch": True,
                        "status": "mismatch",
                        "source": "probe_output",
                        "protocol_source": "probe_output",
                        "fresh": False,
                        "stale": True,
                        "observed_at": _iso_epoch(now - 1000.0),
                    },
                    "probe_error": "RPC server version mismatch: 7.0.0",
                }
            ],
            "online_worker_endpoints": [endpoint],
            "phone_hosts": ["192.168.250.16"],
            "machines": [
                {
                    "name": "galaxy-s23",
                    "ip": "192.168.250.16",
                    "endpoint": endpoint,
                    "mobile": True,
                    "os": "android",
                    "qualified": False,
                    "protocol": {
                        "detected": "12.0.0",
                        "required": "12.0.0",
                        "compatible": True,
                        "mismatch": False,
                        "status": "compatible",
                        "reason": "",
                        "source": "mdns",
                        "protocol_source": "mdns",
                        "fresh": True,
                        "observed_at": _iso_epoch(now),
                    },
                    "protocol_source": "mdns",
                    "protocol_fresh": True,
                    "protocol_observed_at": _iso_epoch(now),
                    "rpc_protocol": "12.0.0",
                    "expected_protocol": "12.0.0",
                    "rpc_compatible": True,
                }
            ],
            "memory_accounting": {"mobile_candidates": []},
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
        with mock.patch.object(
            server, "build_placement_preview", return_value=preview
        ):
            result = server._preview_for_state(state, "fixture")
        # No phone should be reported as RPC protocol mismatch; if excluded for
        # qualification/policy it must carry the fresh mDNS compatible result.
        for row in result.get("excluded") or []:
            self.assertNotEqual(row.get("code"), "rpc_protocol_mismatch")
            if row.get("endpoint") == endpoint:
                self.assertEqual(row["protocol_status"], "compatible")
                self.assertEqual(row["protocol_source"], "mdns")
                self.assertTrue(row["protocol"]["compatible"])
                self.assertEqual(row["protocol"]["reason"], "")

    def test_direct_probe_success_protocol_is_probe_output_evidence(self):
        server._cache["rpc_probe_failures"] = {}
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
            mock.patch.object(server, "run", return_value=proc),
        ):
            devices = server._probe_rpc_devices_cli("10.0.1.20:50052")
        self.assertEqual(len(devices), 1)
        row = devices[0]
        self.assertEqual(row["rpc_protocol"], "12.0.0")
        self.assertEqual(row["protocol_source"], "probe_output")
        self.assertTrue(row["protocol_fresh"])
        self.assertTrue(row["rpc_compatible"])
        self.assertEqual(row["protocol"]["status"], "compatible")
        self.assertEqual(row["protocol"]["reason"], "")
        self.assertIsNotNone(row["observed_at"])

    def test_worker_status_row_uses_fresh_mdns_over_cached_failure(self):
        now = time.time()
        endpoint = "192.168.250.16:50052"
        with server._lock:
            server._cache["rpc_probe_failures"] = {
                endpoint: {
                    "code": "rpc_protocol_mismatch",
                    "worker_protocol": "7.0.0",
                    "expected_protocol": "12.0.0",
                    "compatible": False,
                    "mismatch": True,
                    "status": "mismatch",
                    "reason": "RPC 7 detected · RPC 12 required",
                    "observed_at": now - 1.0,
                }
            }
        peer = {
            "name": "galaxy-s23",
            "ip": "192.168.250.16",
            "os": "android",
            "online": True,
            "mobile": True,
        }
        worker_row = {
            "name": "galaxy-s23",
            "endpoint": endpoint,
            "state": "HANDSHAKE_FAILED",
            "platform": "android",
            "mobile": True,
            "membership": "Reachable",
        }
        with (
            mock.patch.object(server, "cluster_peers", return_value=[peer]),
            mock.patch.object(server, "discover_live_workers", return_value=[]),
            mock.patch.object(
                server,
                "mdns_services",
                return_value=[_mdns_row(proto="12.0.0", now=now)],
            ),
            mock.patch.object(server, "_registry_rows", return_value=[]),
            mock.patch.object(server, "memory_status", return_value=(0, 0)),
            mock.patch.object(server, "server_stats", return_value={"ok": False}),
            mock.patch.object(server, "refresh_rpc", return_value=[]),
            mock.patch.object(server, "port_open", return_value=False),
            mock.patch.object(
                server,
                "ollama_state",
                return_value={"running": False, "models": [], "loaded": []},
            ),
            mock.patch.object(server, "nvidia_gpus", return_value=[]),
            mock.patch.object(server, "llama_status", return_value={"running": False}),
            mock.patch.object(server, "build_workers_status", return_value=[dict(worker_row)]),
            mock.patch.object(server, "adaptive_scheduler_state", return_value={}),
        ):
            state = server.build_state()
        row = state["workers_status"][0]
        self.assertEqual(row["protocol_source"], "mdns")
        self.assertEqual(row["rpc_protocol"], "12.0.0")
        self.assertTrue(row["rpc_compatible"])
        self.assertFalse(row["protocol_mismatch"])
        self.assertEqual(row["protocol_status"], "compatible")
        self.assertNotIn("RPC 7", str(row.get("exclusion_reason") or ""))

    def test_stale_cache_only_is_stale_evidence_not_current_mismatch(self):
        old = time.time() - 1000.0
        annotated = server._annotate_rpc_device_qualification(
            [
                {
                    "id": "RPC0",
                    "endpoint": "192.168.250.16:50052",
                    "kind": "phone",
                    "total_mib": 8000,
                    "free_mib": 6100,
                }
            ],
            phone_hosts={"192.168.250.16"},
            mdns_by_ip={},
            registry_rows=[],
            failures={
                "192.168.250.16:50052": {
                    "worker_protocol": "7.0.0",
                    "expected_protocol": "12.0.0",
                    "compatible": False,
                    "mismatch": True,
                    "status": "mismatch",
                    "reason": "RPC 7 detected · RPC 12 required",
                    "observed_at": old,
                }
            },
        )
        item = annotated[0]
        self.assertFalse(item["protocol_fresh"])
        self.assertTrue(item["protocol_stale"])
        self.assertEqual(item["protocol_status"], "unknown")
        self.assertFalse(item["protocol_mismatch"])
        self.assertIsNone(item.get("rpc_compatible"))
        self.assertEqual(item["protocol"]["stale_evidence"]["detected"], "7.0.0")


class WorkerRegistryContractTests(unittest.TestCase):
    def test_env_path_override_and_default(self):
        resolved = worker_registry.registry_store_path(
            environ={"COMPUTE_KOMBINAT_WORKER_REGISTRY_PATH": "/tmp/custom.json"}
        )
        self.assertEqual(str(resolved), "/tmp/custom.json")
        default = worker_registry.registry_store_path(environ={})
        self.assertEqual(str(default), worker_registry.DEFAULT_REGISTRY_PATH)
        self.assertEqual(
            str(worker_registry.DEFAULT_REGISTRY_PATH),
            "/var/lib/compute-kombinat/worker_registry.json",
        )

    def test_register_preserves_mobile_fields_and_never_exposes_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "worker_registry.json"
            registry = worker_registry.WorkerRegistry(path)
            now = time.time()
            row = registry.register(
                {
                    "device_id": "galaxy-s23",
                    "name": "Galaxy S23",
                    "platform": "android",
                    "endpoints": {
                        "lan": "192.168.250.16:50052",
                        "tailscale": "100.120.223.74:50052",
                    },
                    "rpc_endpoint": "192.168.250.16:50052",
                    "rpc_protocol": "12.0.0",
                    "expected_rpc_protocol": "12.0.0",
                    "runtime_version": "llama.cpp b13501-76559a2ae",
                    "allocatable_mib": 6500,
                    "memory_total_mib": 8000,
                    "memory_available_mib": 6100,
                    "transport": "lan",
                    "observed_at": now,
                }
            )
            token = row["registration_token"]
            self.assertNotIn("token_hash", row)
            self.assertEqual(row["endpoints"]["lan"], "192.168.250.16:50052")
            self.assertEqual(row["endpoints"]["tailscale"], "100.120.223.74:50052")
            self.assertEqual(row["endpoints"]["rpc"], "192.168.250.16:50052")
            self.assertEqual(row["endpoint_transports"]["rpc"], "lan")
            self.assertEqual(row["transport"], "lan")
            self.assertEqual(row["rpc_protocol"], "12.0.0")
            self.assertEqual(row["runtime_version"], "llama.cpp b13501-76559a2ae")
            self.assertEqual(row["allocatable_mib"], 6500.0)
            self.assertEqual(row["memory_total_mib"], 8000.0)
            self.assertEqual(row["memory_available_mib"], 6100.0)
            self.assertEqual(row["metrics"]["memory_available_mib"], 6100.0)
            self.assertTrue(row["fresh"])
            self.assertIsNotNone(row["token_expires_at"])
            snapshot = registry.snapshot(now=now)[0]
            self.assertNotIn("registration_token", snapshot)
            self.assertNotIn("token_hash", snapshot)
            self.assertTrue(snapshot["authenticated"])
            self.assertEqual(snapshot["binding"], "registration_token")
            reloaded = worker_registry.WorkerRegistry(path)
            self.assertTrue(reloaded.authenticate("galaxy-s23", token))
            self.assertEqual(reloaded.snapshot(now=now)[0]["allocatable_mib"], 6500.0)

    def test_invalid_numeric_fields_are_rejected_honestly(self):
        registry = worker_registry.WorkerRegistry()
        for value in (-1, "6500", True, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    registry.register(
                        {
                            "device_id": "galaxy-s23",
                            "platform": "android",
                            "endpoints": {"lan": "192.168.250.16:50052"},
                            "allocatable_mib": value,
                        }
                    )
        self.assertEqual(registry.snapshot(), [])

    def test_token_ttl_expiry_and_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "workers.json"
            with mock.patch("worker_registry._now", return_value=100.0):
                registry = worker_registry.WorkerRegistry(
                    path, heartbeat_ttl_s=60, token_ttl_s=10
                )
                first = registry.register(
                    {
                        "device_id": "galaxy-s23",
                        "platform": "android",
                        "endpoints": {"lan": "192.168.250.16:50052"},
                    }
                )
                token = first["registration_token"]
                self.assertEqual(first["token_expires_at"], 110.0)
                self.assertTrue(registry.authenticate("galaxy-s23", token))
            with mock.patch("worker_registry._now", return_value=111.0):
                self.assertFalse(registry.authenticate("galaxy-s23", token))
                self.assertTrue(registry.snapshot(now=111.0)[0]["token_expired"])
                with self.assertRaises(PermissionError) as expired:
                    registry.heartbeat("galaxy-s23", token=token)
                self.assertIn("expired", str(expired.exception))
                rotated = registry.register(
                    {
                        "device_id": "galaxy-s23",
                        "platform": "android",
                        "endpoints": {"lan": "192.168.250.16:50052"},
                        "registration_token": token,
                    }
                )
                new_token = rotated["registration_token"]
                self.assertNotEqual(new_token, token)
                self.assertEqual(rotated["token_rotation_count"], 1)
                self.assertEqual(rotated["token_expires_at"], 121.0)
                with self.assertRaises(PermissionError):
                    registry.heartbeat("galaxy-s23", token=token)
                heartbeat = registry.heartbeat("galaxy-s23", token=new_token)
                self.assertEqual(heartbeat["agent_state"], "ready")
            reloaded = worker_registry.WorkerRegistry(
                path, heartbeat_ttl_s=60, token_ttl_s=10
            )
            with mock.patch("worker_registry._now", return_value=115.0):
                self.assertTrue(reloaded.authenticate("galaxy-s23", new_token))

    def test_mdns_registry_view_hydration_is_explicit_and_tokenless(self):
        registry = worker_registry.WorkerRegistry()
        original = server.WORKER_REGISTRY
        server.WORKER_REGISTRY = registry
        try:
            now = time.time()
            with mock.patch.object(
                server,
                "mdns_services",
                return_value=[
                    _mdns_row(proto="12.0.0", now=now),
                    _mdns_row(ip="192.168.250.17", proto="12.0.0", stale=True, now=now),
                ],
            ):
                rows = server._worker_registry_view(now=now)
        finally:
            server.WORKER_REGISTRY = original
        self.assertEqual(len(rows), 1)
        hydrated = rows[0]
        self.assertTrue(hydrated["hydrated"])
        self.assertEqual(hydrated["source"], "mdns")
        self.assertEqual(hydrated["registration_source"], "mdns")
        self.assertFalse(hydrated["authenticated"])
        self.assertIsNone(hydrated["binding"])
        self.assertNotIn("registration_token", hydrated)
        self.assertNotIn("token_hash", hydrated)
        self.assertEqual(hydrated["rpc_protocol"], "12.0.0")
        self.assertEqual(hydrated["endpoints"]["lan"], "192.168.250.16:50052")
        self.assertIn("age_s", hydrated)
        self.assertIsNotNone(hydrated["observed_at"])
        self.assertEqual(hydrated["memory_available_mib"], 6100)

    def test_unregister_route_clears_cached_protocol_failure(self):
        registry = worker_registry.WorkerRegistry()
        original = server.WORKER_REGISTRY
        server.WORKER_REGISTRY = registry
        try:
            register = object.__new__(server.Handler)
            register.path = "/api/v1/workers/register"
            register.responses = []
            register._send = lambda code, payload, content_type: register.responses.append((code, payload, content_type))
            register._worker_route(
                {
                    "device_id": "galaxy-s23",
                    "platform": "android",
                    "endpoints": {"lan": "192.168.250.16:50052"},
                }
            )
            token = register.responses[0][1]["registration_token"]
            with server._lock:
                server._cache["rpc_probe_failures"] = {
                    "192.168.250.16:50052": {
                        "code": "rpc_protocol_mismatch",
                        "mismatch": True,
                        "reason": "RPC 7 detected · RPC 12 required",
                        "observed_at": time.time(),
                    }
                }
            with server._lock:
                server._cache["state"] = {
                    "llama": {"running": True, "placement": {"devices": []}},
                    "machines": [
                        {
                            "name": "galaxy-s23",
                            "endpoint": "192.168.250.16:50052",
                            "active_member": True,
                            "serving": True,
                            "layer_actual": 4,
                            "actual_layers": 4,
                            "protocol_mismatch": True,
                            "protocol_status": "mismatch",
                            "rpc_compatible": False,
                            "protocol": {
                                "compatible": False,
                                "mismatch": True,
                                "status": "mismatch",
                            },
                        }
                    ],
                    "workers_status": [
                        {
                            "endpoint": "192.168.250.16:50052",
                            "active_placement": True,
                            "serving": True,
                        }
                    ],
                    "rpc": [
                        {
                            "endpoint": "192.168.250.16:50052",
                            "active_placement": True,
                            "serving": True,
                            "actual_layers": 4,
                        }
                    ],
                }
            unregister = object.__new__(server.Handler)
            unregister.path = "/api/v1/workers/galaxy-s23/unregister"
            unregister.responses = []
            unregister._send = lambda code, payload, content_type: unregister.responses.append((code, payload, content_type))
            unregister._worker_route({"registration_token": token})
            self.assertEqual(unregister.responses[0][0], 200)
            self.assertEqual(unregister.responses[0][1]["agent_state"], "offline")
            self.assertEqual(server._rpc_probe_failures_snapshot(include_stale=True), {})
            cached = server._cache["state"]
            machine = cached["machines"][0]
            self.assertFalse(machine["active_member"])
            self.assertFalse(machine["serving"])
            self.assertIsNone(machine["layer_actual"])
            self.assertIsNone(machine["actual_layers"])
            self.assertFalse(machine["protocol_mismatch"])
            self.assertFalse(cached["workers_status"][0]["active_placement"])
            self.assertFalse(cached["rpc"][0]["active_placement"])
        finally:
            server.WORKER_REGISTRY = original
            with server._lock:
                server._cache["rpc_probe_failures"] = {}
                server._cache["state"] = None


class QualificationGateContractTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.qual_path = Path(self.tempdir.name) / "qualification.json"
        self.env_backup = {
            key: os.environ.get(key) for key in mobile_qualification.ENV_PATH_KEYS
        }
        os.environ["COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH"] = str(self.qual_path)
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
                        }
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
            for key, value in self.cache_backup.items():
                if value is None:
                    server._cache.pop(key, None)
                else:
                    server._cache[key] = value
        for key, value in self.env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tempdir.cleanup()

    def _probe(self, *, free_mib=6100, total_mib=8000):
        return types.SimpleNamespace(
            stdout=(
                "RPC protocol version: 12.0.0\n"
                f"RPC0: 10.0.1.20:50052 ({total_mib} MiB, {free_mib} MiB free)\n"
            ),
            stderr="",
            returncode=0,
        )

    def _post(self, body, *, probe=None):
        raw = json.dumps(body).encode()
        handler = FakeHandler("/api/workers/qualify", raw)
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
            mock.patch.object(server, "mdns_services", return_value=[]),
            mock.patch.object(server, "_registry_rows", return_value=[]),
            mock.patch.object(server, "local_llama_cli", return_value="/bin/llama-cli"),
            mock.patch.object(server, "run", return_value=probe or self._probe()),
        ):
            server.Handler.do_POST(handler)
        return handler.responses[0][0], handler.responses[0][1]

    def test_missing_canary_and_latency_fail_closed_with_not_run_gates(self):
        code, payload = self._post({"endpoint": "10.0.1.20:50052"})
        self.assertEqual(code, 422)
        self.assertFalse(payload["ok"])
        self.assertFalse(payload["qualified"])
        self.assertEqual(payload["code"], "qualification_gates_incomplete")
        gates = {gate["id"]: gate for gate in payload["gates"]}
        self.assertEqual(
            set(gates),
            set(mobile_qualification.REQUIRED_GATE_IDS),
        )
        self.assertTrue(gates["direct_list_devices"]["passed"])
        self.assertTrue(gates["rpc_protocol"]["passed"])
        self.assertTrue(gates["memory_admission"]["passed"])
        for missing in ("small_model_canary", "latency_bandwidth"):
            self.assertEqual(gates[missing]["status"], "not_run")
            self.assertFalse(gates[missing]["passed"])
            self.assertIsNone(gates[missing]["evidence"])
            self.assertIsNone(gates[missing]["observed_at"])
            self.assertIsNone(gates[missing]["timestamp"])
        self.assertEqual(
            set(payload["not_run_gates"]),
            {"small_model_canary", "latency_bandwidth"},
        )
        self.assertNotIn("10.0.1.20:50052", mobile_qualification.load_qualifications())
        self.assertNotIn(
            "10.0.1.20:50052", worker_states.inference_membership()
        )

    def test_complete_gate_evidence_qualifies_and_exposes_breakdown(self):
        code, payload = self._post(
            {
                "endpoint": "10.0.1.20:50052",
                "name": "Galaxy S23",
                "allocatable_mib": 6500,
                "evidence": _gate_evidence(),
            }
        )
        self.assertEqual(code, 200)
        self.assertTrue(payload["qualified"])
        self.assertTrue(payload["gates_passed"])
        self.assertEqual(len(payload["gates"]), 5)
        self.assertEqual(
            set(payload["gate_breakdown"]),
            set(mobile_qualification.REQUIRED_GATE_IDS),
        )
        memory_gate = payload["gate_breakdown"]["memory_admission"]
        self.assertEqual(memory_gate["evidence"]["memory_basis_source"], "allocatable_mib")
        self.assertEqual(memory_gate["evidence"]["allocatable_mib"], 6500.0)
        self.assertEqual(memory_gate["evidence"]["mobile_worker_overhead_mib"], 4403.0)
        self.assertEqual(memory_gate["evidence"]["safety_reserve_mib"], 768.0)
        self.assertEqual(payload["qualification"]["gates_passed"], True)
        stored = mobile_qualification.load_qualifications()["10.0.1.20:50052"]
        self.assertEqual(len(stored["gates"]), 5)
        self.assertTrue(mobile_qualification.record_is_qualified(stored))
        metadata = mobile_qualification.qualification_metadata(stored)
        self.assertTrue(metadata["gates_passed"])
        self.assertIn("small_model_canary", metadata["gate_breakdown"])

        handler = FakeHandler("/api/workers/qualifications")
        with (
            mock.patch.object(server, "HOST", "127.0.0.1"),
            mock.patch.object(server, "AUTH_TOKEN", ""),
        ):
            server.Handler.do_GET(handler)
        code, listing, _ctype, _headers = handler.responses[0]
        self.assertEqual(code, 200)
        record = listing["qualifications"]["10.0.1.20:50052"]
        self.assertIn("gate_breakdown", record)
        self.assertTrue(record["gates_passed"])
        self.assertEqual(len(record["gates"]), 5)

    def test_memory_admission_fails_closed_when_overhead_exceeds_budget(self):
        code, payload = self._post(
            {
                "endpoint": "10.0.1.20:50052",
                "evidence": _gate_evidence(),
            },
            probe=self._probe(free_mib=4000, total_mib=8000),
        )
        self.assertEqual(code, 422)
        self.assertFalse(payload["qualified"])
        self.assertIn("memory_admission", payload["failed_gates"])
        gate = payload["gate_breakdown"]["memory_admission"]
        self.assertEqual(gate["status"], "failed")
        self.assertEqual(gate["evidence"]["usable_weight_budget_mib"], 0.0)
        self.assertEqual(gate["evidence"]["mobile_worker_overhead_mib"], 4403.0)
        self.assertNotIn("10.0.1.20:50052", mobile_qualification.load_qualifications())

    def test_invalid_canary_and_latency_values_fail_closed(self):
        code, payload = self._post(
            {
                "endpoint": "10.0.1.20:50052",
                "evidence": {
                    "canary": {"ok": False, "model": "stories15M"},
                    "latency": {"latency_ms": -1, "bandwidth_gbps": 20.0},
                },
            }
        )
        self.assertEqual(code, 422)
        gates = payload["gate_breakdown"]
        self.assertEqual(gates["small_model_canary"]["status"], "failed")
        self.assertFalse(gates["small_model_canary"]["passed"])
        self.assertEqual(gates["latency_bandwidth"]["status"], "failed")
        self.assertFalse(gates["latency_bandwidth"]["passed"])


class CleanupAndRestartTests(unittest.TestCase):
    def tearDown(self):
        worker_states.reset_worker_states_for_tests()
        with server._lock:
            server._cache["rpc_probe_failures"] = {}
            server._cache["state"] = None
            server._cache["state_at"] = 0.0

    def test_runtime_cleanup_clears_active_placement_layers_protocol_and_failures(self):
        now = time.time()
        with server._lock:
            server._cache["rpc_probe_failures"] = {
                "10.0.1.20:50052": {
                    "code": "rpc_protocol_mismatch",
                    "mismatch": True,
                    "reason": "RPC 7 detected · RPC 12 required",
                    "observed_at": now,
                }
            }
            server._cache["state"] = {
                "llama": {
                    "running": True,
                    "ready": True,
                    "healthy": True,
                    "model": "old",
                    "placement": {"predicted_devices": [{"endpoint": "10.0.1.20:50052"}]},
                    "actual_allocation": {"devices": [{"layers": 8}]},
                    "placement_verification": "runtime_verified",
                },
                "device_state": {
                    "placement": {
                        "active": True,
                        "active_endpoints": ["10.0.1.20:50052"],
                        "verification": "runtime_verified",
                    },
                    "active_members": ["10.0.1.20:50052"],
                },
                "machines": [
                    {
                        "name": "galaxy-s23",
                        "endpoint": "10.0.1.20:50052",
                        "ip": "10.0.1.20",
                        "active_member": True,
                        "serving": True,
                        "inference_member": True,
                        "layer_actual": 8,
                        "layer_actual_parts": [{"layers": 8}],
                        "actual_layers": 8,
                        "protocol_mismatch": True,
                        "rpc_compatible": False,
                        "protocol_status": "mismatch",
                        "protocol_reason": "RPC 7 detected · RPC 12 required",
                        "protocol": {
                            "compatible": False,
                            "mismatch": True,
                            "status": "mismatch",
                            "reason": "RPC 7 detected · RPC 12 required",
                        },
                        "rpc_protocol": "7.0.0",
                        "device_state": {
                            "state": "serving",
                            "active_member": True,
                            "serving": True,
                            "protocol": {"status": "mismatch"},
                        },
                    }
                ],
                "workers_status": [
                    {
                        "endpoint": "10.0.1.20:50052",
                        "active_placement": True,
                        "serving": True,
                        "inference_member": True,
                        "probe_failure": {"mismatch": True},
                    }
                ],
                "rpc": [
                    {
                        "endpoint": "10.0.1.20:50052",
                        "active_placement": True,
                        "serving": True,
                        "selected": True,
                        "actual_layers": 8,
                        "planned_layers": 8,
                        "layers": 8,
                    }
                ],
                "inference_members": ["10.0.1.20:50052"],
            }
        server._clear_runtime_failure_evidence(clear_placement=True)
        self.assertEqual(server._rpc_probe_failures_snapshot(include_stale=True), {})
        cached = server._cache["state"]
        self.assertFalse(cached["llama"]["running"])
        self.assertIsNone(cached["llama"]["placement"])
        self.assertIsNone(cached["llama"]["actual_allocation"])
        self.assertFalse(cached["device_state"]["placement"]["active"])
        self.assertEqual(cached["device_state"]["active_members"], [])
        machine = cached["machines"][0]
        self.assertFalse(machine["active_member"])
        self.assertFalse(machine["serving"])
        self.assertIsNone(machine["layer_actual"])
        self.assertIsNone(machine["actual_layers"])
        self.assertFalse(machine["protocol_mismatch"])
        self.assertEqual(machine["protocol_status"], "unknown")
        self.assertNotIn("probe_failure", cached["workers_status"][0])
        self.assertFalse(cached["workers_status"][0]["active_placement"])
        self.assertFalse(cached["rpc"][0]["active_placement"])
        self.assertIsNone(cached["rpc"][0]["actual_layers"])

    def test_restart_restores_registry_and_qualifications_without_stale_placement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_path = root / "worker_registry.json"
            qual_path = root / "mobile_qualification.json"
            registry = worker_registry.WorkerRegistry(registry_path)
            registered = registry.register(
                {
                    "device_id": "galaxy-s23",
                    "platform": "android",
                    "endpoints": {"lan": "10.0.1.20:50052"},
                    "rpc_protocol": "12.0.0",
                }
            )
            token = registered["registration_token"]
            record = {
                "endpoint": "10.0.1.20:50052",
                "name": "Galaxy",
                "platform": "android",
                "mobile": True,
                "qualified": True,
                "state": worker_states.INFERENCE_QUALIFIED,
                "detected_protocol": "12.0.0",
                "required_protocol": "12.0.0",
                "rpc_protocol": "12.0.0",
                "protocol": {
                    "detected": "12.0.0",
                    "required": "12.0.0",
                    "compatible": True,
                    "mismatch": False,
                    "status": "compatible",
                    "reason": "",
                },
                "gates": [
                    {
                        "id": gate_id,
                        "required": True,
                        "passed": True,
                        "status": "passed",
                        "evidence": {"ok": True},
                        "observed_at": "2026-12-20T00:00:00Z",
                    }
                    for gate_id in mobile_qualification.REQUIRED_GATE_IDS
                ],
                "gates_passed": True,
                "qualified_at": "2026-12-20T00:00:00Z",
            }
            self.assertTrue(
                mobile_qualification.save_qualifications(
                    {"10.0.1.20:50052": record}, path=qual_path
                )
            )
            os.environ["COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH"] = str(qual_path)
            self.addCleanup(
                lambda: os.environ.pop("COMPUTE_KOMBINAT_MOBILE_QUALIFICATION_PATH", None)
            )
            reloaded_registry = worker_registry.WorkerRegistry(registry_path)
            original_registry = server.WORKER_REGISTRY
            server.WORKER_REGISTRY = reloaded_registry
            server.WORKER_REGISTRY_PATH = str(registry_path)
            try:
                worker_states.reset_worker_states_for_tests()
                with server._lock:
                    server._cache["rpc_probe_failures"] = {
                        "10.0.1.20:50052": {
                            "mismatch": True,
                            "observed_at": time.time(),
                        }
                    }
                    server._cache["state"] = {
                        "llama": {"running": True, "placement": {"devices": []}},
                        "machines": [
                            {
                                "name": "galaxy-s23",
                                "ip": "10.0.1.20",
                                "active_member": True,
                                "serving": True,
                            }
                        ],
                    }
                with (
                    mock.patch.object(server, "llama_status", return_value={"running": False}),
                    mock.patch.object(
                        server.distributed,
                        "_clear_persisted_coordinator_state",
                        create=True,
                    ) as clear_persisted,
                ):
                    result = server.restore_coordinator_state_on_startup()
                self.assertTrue(reloaded_registry.authenticate("galaxy-s23", token))
                self.assertEqual(
                    worker_states.get_state("10.0.1.20:50052"),
                    worker_states.INFERENCE_QUALIFIED,
                )
                self.assertIn("10.0.1.20:50052", worker_states.inference_membership())
                self.assertEqual(
                    result["qualification_path"],
                    str(qual_path),
                )
                self.assertEqual(server._rpc_probe_failures_snapshot(include_stale=True), {})
                self.assertFalse(server._cache["state"]["llama"]["running"])
                self.assertFalse(server._cache["state"]["machines"][0]["active_member"])
                clear_persisted.assert_called_once()
            finally:
                server.WORKER_REGISTRY = original_registry


if __name__ == "__main__":
    unittest.main()
