"""Focused tests for the read-only Stage E dashboard snapshot exporter."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parent
DASHBOARD = TOOLS.parent / "cluster-dashboard"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(DASHBOARD))

import stage_e_memory_snapshot as snapshot  # noqa: E402
import stage_e_preflight  # noqa: E402


NOW = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)


def _dashboard_state(*, observed_at: datetime | None = None) -> dict:
    observed_at = observed_at or NOW
    rpc = [
        {
            "id": "RPC0",
            "endpoint": "127.0.0.1:50052",
            "total_mib": 16000,
            "free_mib": 9000,
            "memory_source": "rpc_free",
        },
        {
            "id": "RPC1",
            "endpoint": "100.120.220.60:50053",
            "total_mib": 12000,
            "free_mib": 7000,
            "memory_source": "rpc_free",
        },
    ]
    endpoints = [
        {
            "endpoint": row["endpoint"],
            "kind": "pc-cpu" if index == 0 else "server-cpu",
            "deployable": True,
            "physical_total_mib": row["total_mib"],
            "reported_free_mib": row["free_mib"],
            "shared_group": "",
            "excluded_reason": "",
        }
        for index, row in enumerate(rpc)
    ]
    return {
        "memory_observed_at": observed_at.isoformat(),
        "memory_accounting": {"endpoints": endpoints},
        "rpc": rpc,
    }


class StageEMemorySnapshotTests(unittest.TestCase):
    def test_snapshot_matches_preflight_schema_and_retains_provenance(self):
        state = _dashboard_state()
        result = snapshot.build_snapshot(
            state,
            now=NOW + timedelta(seconds=5),
        )

        self.assertEqual(result["source"]["type"], "local_dashboard_api")
        self.assertEqual(result["observed_at"], NOW.isoformat())
        self.assertEqual(result["freshness"]["status"], "fresh")
        self.assertEqual(len(result["pools"]), 2)
        first = result["pools"][0]
        self.assertEqual(
            {key: first[key] for key in stage_e_preflight.POOL_FIELDS},
            {
                "name": "127.0.0.1-RPC0",
                "kind": "cpu_ram",
                "total_mib": 16000.0,
                "free_mib": 9000.0,
                "host": "127.0.0.1",
                "device_id": "RPC0",
                "shared_group": "",
            },
        )
        self.assertEqual(first["endpoint"], "127.0.0.1:50052")
        self.assertEqual(first["source_kind"], "pc-cpu")
        self.assertEqual(first["source"], "dashboard.rpc.rpc_free")
        self.assertEqual(first["observed_at"], NOW.isoformat())
        self.assertEqual(first["freshness"]["age_seconds"], 5)

        with tempfile.TemporaryDirectory() as temporary:
            pools_path = Path(temporary) / "pools.json"
            pools_path.write_text(json.dumps(result), encoding="utf-8")
            loaded, metadata = stage_e_preflight.load_pool_snapshot(
                pools_path,
                now=NOW + timedelta(seconds=5),
            )
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[1].device_id, "RPC1")
        self.assertEqual(metadata["status"], "fresh")

    def test_preflight_revalidates_exported_snapshot_provenance_and_freshness(self):
        exported = snapshot.build_snapshot(
            _dashboard_state(),
            now=NOW,
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pools.json"
            path.write_text(json.dumps(exported), encoding="utf-8")
            pools, metadata = stage_e_preflight.load_pool_snapshot(path, now=NOW)
            self.assertEqual(len(pools), 2)
            self.assertEqual(metadata["status"], "fresh")
            self.assertEqual(metadata["source"], "http://127.0.0.1:8787/api/state")
            self.assertEqual(metadata["observed_at"], NOW.isoformat())
            self.assertEqual(metadata["age_seconds"], 0)

            with self.assertRaisesRegex(ValueError, "stale"):
                stage_e_preflight.load_pool_snapshot(
                    path,
                    now=NOW + timedelta(seconds=121),
                )

            tampered = dict(exported)
            tampered["source"] = {
                "type": "local_dashboard_api",
                "url": "http://192.0.2.1:8787/api/state",
            }
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "loopback"):
                stage_e_preflight.load_pool_snapshot(path, now=NOW)

    def test_stale_missing_and_future_observations_fail_closed(self):
        for observed_at, now, expected in (
            (NOW - timedelta(seconds=121), NOW, "stale"),
            (NOW + timedelta(seconds=1), NOW, "future"),
            (None, NOW, "missing memory_observed_at"),
        ):
            state = _dashboard_state(observed_at=observed_at)
            if observed_at is None:
                state.pop("memory_observed_at")
            with self.subTest(expected=expected), self.assertRaisesRegex(
                snapshot.SnapshotError, expected
            ):
                snapshot.build_snapshot(state, now=now)

    def test_estimated_free_requires_explicit_opt_in(self):
        state = _dashboard_state()
        state["rpc"][0]["memory_source"] = "estimated_available"
        with self.assertRaisesRegex(snapshot.SnapshotError, "estimated memory"):
            snapshot.build_snapshot(state, now=NOW)

        result = snapshot.build_snapshot(state, now=NOW, allow_estimated=True)
        self.assertEqual(result["pools"][0]["source"], "dashboard.rpc.estimated_available")

        state["rpc"][0]["memory_source"] = "unknown"
        with self.assertRaisesRegex(snapshot.SnapshotError, "unsupported memory source"):
            snapshot.build_snapshot(state, now=NOW, allow_estimated=True)

    def test_mobile_and_unexpected_pools_require_endpoint_selection(self):
        state = _dashboard_state()
        extra_rpc = {
            "id": "RPC2",
            "endpoint": "100.120.220.70:50054",
            "total_mib": 8000,
            "free_mib": 4000,
            "memory_source": "rpc_free",
        }
        state["rpc"].append(extra_rpc)
        state["memory_accounting"]["endpoints"].append({
            "endpoint": extra_rpc["endpoint"],
            "kind": "phone",
            "deployable": True,
            "physical_total_mib": 8000,
            "reported_free_mib": 4000,
            "shared_group": "unified:100.120.220.70",
            "excluded_reason": "",
        })

        with self.assertRaisesRegex(snapshot.SnapshotError, "select it explicitly"):
            snapshot.build_snapshot(state, now=NOW)
        result = snapshot.build_snapshot(
            state,
            now=NOW,
            selected_endpoints=[extra_rpc["endpoint"]],
        )
        self.assertEqual(len(result["pools"]), 1)
        self.assertEqual(result["pools"][0]["kind"], "unified")
        self.assertEqual(result["pools"][0]["source_kind"], "phone")
        self.assertTrue(result["pools"][0]["explicitly_selected"])

    def test_missing_source_and_non_deployable_pool_are_rejected(self):
        state = _dashboard_state()
        state["rpc"][0].pop("memory_source")
        with self.assertRaisesRegex(snapshot.SnapshotError, "missing its memory source"):
            snapshot.build_snapshot(state, now=NOW)

        state = _dashboard_state()
        state["memory_accounting"]["endpoints"][0]["deployable"] = False
        with self.assertRaisesRegex(snapshot.SnapshotError, "not deployable"):
            snapshot.build_snapshot(state, now=NOW)

    def test_remote_dashboard_url_is_rejected_without_http_request(self):
        with patch.object(snapshot.urllib.request, "urlopen") as open_url:
            with self.assertRaisesRegex(snapshot.SnapshotError, "loopback"):
                snapshot.fetch_dashboard_state("http://192.0.2.1:8787")
        open_url.assert_not_called()

    def test_cli_mocks_local_http_and_writes_export(self):
        state_bytes = json.dumps(
            _dashboard_state(observed_at=datetime.now(timezone.utc))
        ).encode("utf-8")

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return state_bytes

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "snapshot.json"
            stdout = io.StringIO()
            with patch.object(
                snapshot.urllib.request, "urlopen", return_value=Response()
            ) as open_url, patch("sys.stdout", stdout):
                code = snapshot.main([
                    "--dashboard-url",
                    "http://127.0.0.1:8787",
                    "--output",
                    str(output),
                ])
            self.assertEqual(code, 0)
            open_url.assert_called_once_with(
                "http://127.0.0.1:8787/api/state", timeout=5.0
            )
            exported = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(exported["pools"]), 2)
            self.assertTrue(json.loads(stdout.getvalue())["ok"])

    def test_cli_fails_closed_when_api_omits_memory_observed_at(self):
        state = _dashboard_state()
        state.pop("memory_observed_at")
        state_bytes = json.dumps(state).encode("utf-8")

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return state_bytes

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "snapshot.json"
            stdout = io.StringIO()
            with patch.object(
                snapshot.urllib.request, "urlopen", return_value=Response()
            ), patch("sys.stdout", stdout):
                code = snapshot.main(["--output", str(output)])
            result = json.loads(stdout.getvalue())
            self.assertEqual(code, 2)
            self.assertEqual(
                result["error"],
                "dashboard state is missing memory_observed_at",
            )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
