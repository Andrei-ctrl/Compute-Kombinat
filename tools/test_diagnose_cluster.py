"""Mocked tests for the read-only cluster diagnostic."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import diagnose_cluster as dc  # noqa: E402


RPC = ["127.0.0.1:50052", "100.120.220.60:50053"]


def healthy_snapshot() -> dict:
    return {
        "llama": {
            "pid": 4821,
            "running": True,
            "ready": True,
            "healthy": True,
            "orphan": False,
            "rpc": ",".join(RPC),
            "placement": {
                "predicted_devices": [{"id": f"RPC{i}"} for i in range(4)],
            },
            "actual_allocation": {
                "devices": [
                    {"id": f"RPC{i}", "layers": layers}
                    for i, layers in enumerate((4, 10, 4, 31))
                ]
            },
            "placement_match": True,
        },
        "workers_status": [
            {"endpoint": endpoint, "state": "READY", "membership": "IndividuallyVerified"}
            for endpoint in RPC
        ],
    }


def tcp_rows(*, reachable: bool = True) -> list[dict]:
    return [
        {
            "endpoint": endpoint,
            "listener": reachable,
            "evidence": "TCP connection succeeded",
        }
        for endpoint in RPC
    ]


class DiagnoseClusterTests(unittest.TestCase):
    def test_dashboard_fetch_uses_api_state_and_timeout(self) -> None:
        body = json.dumps(healthy_snapshot()).encode()

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def read(self, _limit):
                return body

        with patch.object(dc.urllib.request, "urlopen", return_value=Response()) as open_url:
            state = dc.fetch_dashboard_state("http://dashboard.test:8787/", 1.25)

        self.assertIn("llama", state)
        self.assertEqual(open_url.call_args.args[0], "http://dashboard.test:8787/api/state")
        self.assertEqual(open_url.call_args.kwargs["timeout"], 1.25)

    def test_tcp_success_is_listener_evidence_not_rpc_handshake(self) -> None:
        with patch.object(dc.socket, "create_connection") as connect:
            result = dc.probe_tcp(RPC[0], 0.75)
        connect.assert_called_once_with(("127.0.0.1", 50052), timeout=0.75)
        self.assertIs(result["listener"], True)
        self.assertIn("not proven", result["evidence"])

    def test_healthy_dashboard_requires_successful_handshake_and_actual_placement(self) -> None:
        report = dc.build_report(
            dashboard_url="http://127.0.0.1:8787",
            expected_endpoints=RPC,
            tcp_results=tcp_rows(),
            state=healthy_snapshot(),
            generated_at="2026-12-16T00:00:00Z",
        )

        self.assertEqual(report["verdict"], "healthy")
        self.assertEqual(report["coordinator"]["pid"], 4821)
        self.assertEqual(report["placement"]["status"], "verified")
        self.assertTrue(
            all(row["rpc_device_handshake"]["status"] == "succeeded" for row in report["rpc_endpoints"])
        )

    def test_listener_without_dashboard_handshake_stays_distinct(self) -> None:
        state = healthy_snapshot()
        state["workers_status"][0]["state"] = "HANDSHAKE_FAILED"
        report = dc.build_report(
            dashboard_url="http://127.0.0.1:8787",
            expected_endpoints=RPC,
            tcp_results=tcp_rows(),
            state=state,
        )

        first = report["rpc_endpoints"][0]
        self.assertIs(first["listener"], True)
        self.assertEqual(first["rpc_device_handshake"]["status"], "failed")
        self.assertIn("handshake is failed", report["findings"][0] if len(report["findings"]) else "")
        self.assertEqual(report["verdict"], "needs_attention")

    def test_orphan_or_missing_pid_and_actual_placement_are_reported(self) -> None:
        state = healthy_snapshot()
        state["llama"]["pid"] = None
        state["llama"]["orphan"] = True
        state["llama"]["actual_allocation"] = None
        state["llama"]["placement_match"] = None
        report = dc.build_report(
            dashboard_url="http://127.0.0.1:8787",
            expected_endpoints=RPC,
            tcp_results=tcp_rows(),
            state=state,
        )

        self.assertEqual(report["coordinator"]["ownership"], "orphan")
        self.assertEqual(report["coordinator"]["pid_status"], "missing")
        self.assertEqual(report["placement"]["status"], "missing")
        self.assertTrue(any("orphan" in finding for finding in report["findings"]))
        self.assertTrue(any("placement" in finding for finding in report["findings"]))

    def test_active_rpc_mismatch_is_reported(self) -> None:
        state = healthy_snapshot()
        state["llama"]["rpc"] = "127.0.0.1:50052"
        report = dc.build_report(
            dashboard_url="http://127.0.0.1:8787",
            expected_endpoints=RPC,
            tcp_results=tcp_rows(),
            state=state,
        )

        self.assertEqual(report["coordinator"]["rpc_config_match"], False)
        self.assertEqual(report["coordinator"]["active_rpc_endpoints"], RPC[:1])
        self.assertTrue(any("endpoint list" in finding for finding in report["findings"]))

    def test_missing_dashboard_snapshot_is_unknown_not_process_failure(self) -> None:
        report = dc.build_report(
            dashboard_url="http://127.0.0.1:8787",
            expected_endpoints=RPC,
            tcp_results=tcp_rows(reachable=False),
            state=None,
            dashboard_error="dashboard state unavailable (TimeoutError)",
        )

        self.assertEqual(report["verdict"], "unknown")
        self.assertEqual(report["placement"]["status"], "unavailable")
        self.assertTrue(any("unknown" in finding.lower() for finding in report["findings"]))

    def test_report_redacts_command_credentials_and_url_secrets(self) -> None:
        state = healthy_snapshot()
        state["llama"]["command_line"] = "server --api-key visible-secret"
        state["workers_status"][0]["detail"] = "--token hidden-secret"
        report = dc.build_report(
            dashboard_url="https://user:pass@dashboard.test:8787/api?token=url-secret",
            expected_endpoints=RPC,
            tcp_results=tcp_rows(),
            state=state,
            dashboard_error="bad --password error-secret",
        )
        serialized = json.dumps(report)
        markdown = dc.render_markdown(report)

        for secret in ("visible-secret", "hidden-secret", "url-secret", "error-secret", "user:pass"):
            self.assertNotIn(secret, serialized)
            self.assertNotIn(secret, markdown)
        self.assertIn("[REDACTED]", serialized)
        self.assertIn("https://dashboard.test:8787/api", report["dashboard"]["url"])

    def test_endpoint_validation_and_ipv6_parsing(self) -> None:
        self.assertEqual(dc.parse_host_port("[::1]:50052"), ("::1", 50052))
        with self.assertRaisesRegex(ValueError, "without credentials"):
            dc.parse_endpoints("user:password@host:50052")
        with self.assertRaisesRegex(ValueError, "invalid endpoint format"):
            dc.parse_host_port("user:password@host:50052")
        with self.assertRaisesRegex(ValueError, "unique"):
            dc.parse_endpoints("host:50052,host:50052")

    def test_redact_report_hosts_preserves_ports(self) -> None:
        report = dc.build_report(
            dashboard_url="http://127.0.0.1:8787",
            expected_endpoints=RPC,
            tcp_results=tcp_rows(),
            state=healthy_snapshot(),
        )
        redacted = dc.redact_report_hosts(report)
        serialized = json.dumps(redacted)
        self.assertNotIn("100.120.220.60", serialized)
        self.assertIn("[REDACTED]:50053", serialized)
        self.assertEqual(redacted["rpc_endpoints"][0]["endpoint"], "[REDACTED]:50052")

    def test_write_reports_emits_json_and_markdown(self) -> None:
        report = dc.build_report(
            dashboard_url="http://127.0.0.1:8787",
            expected_endpoints=RPC,
            tcp_results=tcp_rows(),
            state=healthy_snapshot(),
        )
        writes: list[tuple[Path, str]] = []

        with (
            patch.object(Path, "mkdir") as mkdir,
            patch.object(Path, "exists", return_value=False),
            patch.object(Path, "write_text", side_effect=lambda path, **_kwargs: writes.append((Path("report"), path))),
        ):
            json_path, markdown_path = dc.write_reports(report, Path("diagnostics"))

        mkdir.assert_called_once_with(parents=True, exist_ok=True)
        self.assertEqual(json_path.suffix, ".json")
        self.assertEqual(markdown_path.suffix, ".md")
        self.assertEqual(len(writes), 2)
        self.assertIn('"verdict": "healthy"', writes[0][1])
        self.assertIn("# Cluster diagnostic", writes[1][1])


if __name__ == "__main__":
    unittest.main()
