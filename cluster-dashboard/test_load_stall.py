#!/usr/bin/env python3
"""Focused tests for pure stall telemetry/config/parsing/classification."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import load_progress as lp
import load_stall as ls


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class ConfigParsingTests(unittest.TestCase):
    def test_defaults_when_env_empty(self):
        self.assertEqual(ls.load_inactivity_timeout_s({}), 180.0)
        self.assertEqual(ls.stall_replan_retries({}), 1)
        self.assertIs(ls.stall_recovery_enabled({}), True)
        self.assertEqual(
            ls.load_stall_config({}),
            {
                "schema_version": ls.SCHEMA_VERSION,
                "load_inactivity_timeout_s": 180.0,
                "stall_replan_retries": 1,
                "stall_recovery_enabled": True,
            },
        )

    def test_prefixed_and_alias_keys_and_positive_finite_validation(self):
        self.assertEqual(
            ls.load_inactivity_timeout_s(
                {"COMPUTE_KOMBINAT_LOAD_INACTIVITY_TIMEOUT_S": "42.5"}
            ),
            42.5,
        )
        self.assertEqual(
            ls.load_inactivity_timeout_s({"LOAD_INACTIVITY_TIMEOUT_S": "12"}),
            12.0,
        )
        # Invalid first value is ignored and alias is consulted.
        self.assertEqual(
            ls.load_inactivity_timeout_s(
                {
                    "COMPUTE_KOMBINAT_LOAD_INACTIVITY_TIMEOUT_S": "not-a-number",
                    "LOAD_INACTIVITY_TIMEOUT_S": "30",
                }
            ),
            30.0,
        )
        for invalid in ("0", "-5", "nan", "inf", "-inf", "abc", "", True):
            with self.subTest(invalid=invalid):
                self.assertEqual(
                    ls.load_inactivity_timeout_s({"LOAD_INACTIVITY_TIMEOUT_S": invalid}),
                    180.0,
                )
        self.assertEqual(
            ls.stall_replan_retries({"COMPUTE_KOMBINAT_STALL_REPLAN_RETRIES": "3"}),
            3,
        )
        self.assertEqual(ls.stall_replan_retries({"STALL_REPLAN_RETRIES": "0"}), 0)
        for invalid in ("-1", "1.5", "many", "", True):
            with self.subTest(retries_invalid=invalid):
                self.assertEqual(
                    ls.stall_replan_retries({"STALL_REPLAN_RETRIES": invalid}), 1
                )
        for raw, expected in (
            ("0", False),
            ("false", False),
            ("no", False),
            ("off", False),
            ("1", True),
            ("true", True),
            ("yes", True),
            ("enabled", True),
        ):
            with self.subTest(flag=raw):
                self.assertIs(
                    ls.stall_recovery_enabled({"STALL_RECOVERY_ENABLED": raw}),
                    expected,
                )
        self.assertIs(
            ls.stall_recovery_enabled({"STALL_RECOVERY_ENABLED": "maybe"}), True
        )


class ProcNetSocketTests(unittest.TestCase):
    def test_parses_ipv4_row_with_state_queues_and_port(self):
        text = (
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
            "  12: 0100007F:1F90 0100000A:C350 08 00000100:00000200 01:00000000 00000000 1000 0 4242 1 0 0 0 0 0\n"
        )
        rows = ls.parse_proc_net_tcp(text)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["local_address"], "127.0.0.1")
        self.assertEqual(row["local_port"], 8080)
        self.assertEqual(row["remote_address"], "10.0.0.1")
        self.assertEqual(row["remote_port"], 50000)
        self.assertEqual(row["state_code"], "08")
        self.assertEqual(row["state"], "CLOSE_WAIT")
        self.assertEqual(row["tx_queue_bytes"], 256)
        self.assertEqual(row["rx_queue_bytes"], 512)
        self.assertEqual(row["send_queue_bytes"], 256)
        self.assertEqual(row["recv_queue_bytes"], 512)
        self.assertEqual(row["uid"], 1000)
        self.assertEqual(row["inode"], 4242)
        json.dumps(rows)

    def test_parses_ipv6_and_ipv4_mapped_rows_and_matches_loopback_aliases(self):
        # ::1 -> ::1, local :8080, remote :50000, ESTABLISHED
        tcp6 = (
            "0: 00000000000000000000000001000000:1F90 "
            "00000000000000000000000001000000:C350 01 00000000:00000000 "
            "00:00000000 00000000 0 0 22 1\n"
        )
        rows = ls.parse_proc_net_tcp6(tcp6)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["local_address"], "::1")
        self.assertEqual(rows[0]["remote_address"], "::1")
        self.assertEqual(rows[0]["remote_port"], 50000)
        self.assertEqual(rows[0]["state"], "ESTABLISHED")
        self.assertIsNotNone(ls.match_endpoint_socket("[::1]:50000", rows))
        self.assertIsNotNone(ls.match_endpoint_socket("localhost:50000", rows))
        self.assertIsNotNone(ls.match_endpoint_socket("127.0.0.1:50000", rows))
        self.assertIsNone(ls.match_endpoint_socket("[::1]:50001", rows))

        mapped_text = (
            "0: 00000000000000000000000001000000:1F90 0000000000000000FFFF00000100007F:C350 01 "
            "00000000:00000000 00:00000000 00000000 0 0 23 1\n"
        )
        mapped = ls.parse_proc_net_tcp6(mapped_text)
        self.assertEqual(len(mapped), 1)
        self.assertEqual(mapped[0]["remote_address"], "::ffff:127.0.0.1")
        self.assertIsNotNone(ls.match_endpoint_socket("127.0.0.1:50000", mapped))
        self.assertIsNotNone(ls.match_endpoint_socket("localhost:50000", mapped))

    def test_skips_header_and_malformed_rows(self):
        text = "\n".join(
            [
                "sl local_address rem_address st tx_queue rx_queue",
                "",
                "0: nothex:1F90 0100007F:C350 01 0:0 00:0 0 0 1 1",
                "1: 0100007F:ZZZZ 0100007F:C350 01 0:0 00:0 0 0 1 1",
                "2: 0100007F:1F90 0100007F:C350 01 nothex 00:0 0 0 1 1",
                "garbage",
            ]
        )
        self.assertEqual(ls.parse_proc_net_tcp(text), [])
        self.assertEqual(ls.parse_proc_net_tcp(None), [])
        self.assertEqual(ls.parse_proc_net_tcp6("0: x:1 y:2 01 0:0\n"), [])

    def test_sampler_temp_proc_and_unsupported_platform_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "net").mkdir()
            (root / "net" / "tcp").write_text(
                "0: 0100007F:1F90 0100007F:C350 01 00000010:00000020 00:0 0 0 7 1\n",
                encoding="utf-8",
            )
            sample = ls.sample_proc_net_sockets(root, platform="linux")
            self.assertTrue(sample["available"])
            self.assertEqual(len(sample["sockets"]), 1)
            self.assertTrue(sample["sources"]["tcp4"]["available"])
            self.assertFalse(sample["sources"]["tcp6"]["available"])
            self.assertEqual(sample["sockets"][0]["send_queue_bytes"], 16)

        with tempfile.TemporaryDirectory() as tmp:
            sample = ls.sample_proc_net_sockets(Path(tmp), platform="linux")
            self.assertFalse(sample["available"])
            self.assertEqual(sample["sockets"], [])
            self.assertIsNotNone(sample["error"])

        unsupported = ls.sample_proc_net_sockets("/proc", platform="darwin")
        self.assertFalse(unsupported["available"])
        self.assertEqual(unsupported["sockets"], [])
        self.assertEqual(unsupported["error"], "unsupported_platform")

    def test_endpoint_socket_unavailable_and_absent_keep_nulls(self):
        unavailable = ls.observe_endpoint_socket(
            "10.0.0.1:50052", {"available": False, "sockets": [], "error": "denied"}
        )
        self.assertEqual(unavailable["connection_state"], "unavailable")
        self.assertFalse(unavailable["socket_observation_available"])
        self.assertIsNone(unavailable["send_queue_bytes"])
        self.assertIsNone(unavailable["recv_queue_bytes"])
        self.assertEqual(unavailable["socket_error"], "denied")

        absent = ls.observe_endpoint_socket(
            "10.0.0.1:50052", {"available": True, "sockets": []}
        )
        self.assertEqual(absent["connection_state"], "absent")
        self.assertTrue(absent["socket_observation_available"])
        self.assertIsNone(absent["send_queue_bytes"])
        self.assertIsNone(absent["recv_queue_bytes"])

    def test_endpoint_tracker_send_queue_stuck_drain_and_unavailable_null(self):
        tracker = ls.EndpointSocketTracker(clock=FakeClock(100.0))
        endpoint = "10.0.0.2:50052"
        first = tracker.observe(
            endpoint,
            {"available": True, "sockets": [{"remote_address": "10.0.0.2", "remote_port": 50052, "local_address": "10.0.0.1", "local_port": 40000, "state": "ESTABLISHED", "send_queue_bytes": 4096, "recv_queue_bytes": 0, "inode": 1}]},
            now=100.0,
        )
        self.assertIs(first["send_queue_stuck"], False)
        self.assertEqual(first["send_queue_bytes"], 4096)
        second = tracker.observe(
            endpoint,
            {"available": True, "sockets": [{"remote_address": "10.0.0.2", "remote_port": 50052, "local_address": "10.0.0.1", "local_port": 40000, "state": "ESTABLISHED", "send_queue_bytes": 4096, "recv_queue_bytes": 0, "inode": 1}]},
            now=101.0,
        )
        self.assertIs(second["send_queue_stuck"], True)
        self.assertIn("non-draining", second["send_queue_stuck_reason"])
        self.assertLessEqual(len(second["send_queue_history"]), 8)

        draining = tracker.observe(
            endpoint,
            {"available": True, "sockets": [{"remote_address": "10.0.0.2", "remote_port": 50052, "local_address": "10.0.0.1", "local_port": 40000, "state": "ESTABLISHED", "send_queue_bytes": 128, "recv_queue_bytes": 32, "inode": 1}]},
            now=102.0,
        )
        self.assertIs(draining["send_queue_stuck"], False)
        self.assertEqual(draining["send_queue_trend"], "draining")
        self.assertEqual(draining["last_queue_activity_at"], 102.0)

        empty = tracker.observe(
            endpoint,
            {"available": True, "sockets": [{"remote_address": "10.0.0.2", "remote_port": 50052, "local_address": "10.0.0.1", "local_port": 40000, "state": "ESTABLISHED", "send_queue_bytes": 0, "recv_queue_bytes": 0, "inode": 1}]},
            now=103.0,
        )
        self.assertIs(empty["send_queue_stuck"], False)
        self.assertEqual(empty["send_queue_trend"], "empty")

        gone = tracker.observe(
            endpoint, {"available": False, "sockets": [], "error": "denied"}, now=104.0
        )
        self.assertEqual(gone["connection_state"], "unavailable")
        self.assertIsNone(gone["send_queue_stuck"])
        self.assertIsNone(gone["send_queue_bytes"])
        self.assertIsNone(gone["recv_queue_bytes"])
        self.assertIsNone(gone["last_queue_activity_at"])

    def test_pure_send_queue_assessment_min_duration_and_trend(self):
        history = [
            {"at": 10.0, "socket_observed": True, "send_queue_bytes": 100},
            {"at": 10.5, "socket_observed": True, "send_queue_bytes": 100},
        ]
        not_yet = ls.evaluate_send_queue_stuck(
            history, min_samples=2, min_duration_s=1.0
        )
        self.assertIs(not_yet["stuck"], False)
        self.assertIn("threshold", not_yet["reason"])
        stuck = ls.evaluate_send_queue_stuck(
            [
                {"at": 10.0, "socket_observed": True, "send_queue_bytes": 100},
                {"at": 11.0, "socket_observed": True, "send_queue_bytes": 100},
            ],
            min_samples=2,
            min_duration_s=1.0,
        )
        self.assertIs(stuck["stuck"], True)
        self.assertEqual(stuck["trend"], "flat")
        increasing = ls.evaluate_send_queue_stuck(
            [
                {"at": 10.0, "socket_observed": True, "send_queue_bytes": 100},
                {"at": 11.0, "socket_observed": True, "send_queue_bytes": 200},
            ]
        )
        self.assertIs(increasing["stuck"], True)
        self.assertEqual(increasing["trend"], "increasing")
        unavailable = ls.evaluate_send_queue_stuck(
            [{"at": 10.0, "socket_observed": False, "socket_observation_available": False}]
        )
        self.assertIsNone(unavailable["stuck"])


class ClassifierTests(unittest.TestCase):
    NOW = 1000.0

    def classify(self, evidence, **kwargs):
        return ls.classify_load_stall(
            evidence,
            now=kwargs.pop("now", self.NOW),
            inactivity_timeout_s=kwargs.pop("timeout", 180.0),
            **kwargs,
        )

    def test_active_slow_transfer_uses_recent_activity_and_is_not_recovery_trigger(self):
        for evidence in (
            {"started_at": 900.0, "last_progress_at": 990.0},
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "last_log_at": 995.0,
            },
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "activity": {"process_io": 998.0},
            },
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "endpoints": [
                    {
                        "endpoint": "10.0.0.2:50052",
                        "connection_state": "ESTABLISHED",
                        "send_queue_bytes": 10,
                        "send_queue_trend": "draining",
                    }
                ],
            },
        ):
            with self.subTest(evidence=evidence):
                result = self.classify(evidence)
                self.assertEqual(result["category"], ls.CATEGORY_ACTIVE_SLOW_TRANSFER)
                self.assertIsNone(result["stalled_endpoint"])
                self.assertFalse(ls.is_stall_recovery_trigger(result))
                self.assertEqual(
                    set(result),
                    {"category", "label", "reason", "stalled_endpoint", "evidence", "at"},
                )
                json.dumps(result)

    def test_stale_dashboard_progress_is_non_destructive(self):
        stale = self.classify(
            {
                "started_at": 900.0,
                "last_progress_at": 990.0,
                "last_log_at": 995.0,
                "dashboard": {"stale": True, "snapshot_age_s": 40.0},
            }
        )
        self.assertEqual(stale["category"], ls.CATEGORY_STALE_DASHBOARD_PROGRESS)
        self.assertIsNone(stale["stalled_endpoint"])
        self.assertFalse(ls.is_stall_recovery_trigger(stale))

        # A real underlying stall is not masked by a stale dashboard flag.
        real = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "dashboard": {"stale": True},
                "endpoints": [
                    {
                        "endpoint": "10.0.0.2:50052",
                        "send_queue_stuck": True,
                        "send_queue_bytes": 1024,
                    }
                ],
            }
        )
        self.assertEqual(real["category"], ls.CATEGORY_STALLED_RPC_ENDPOINT)
        self.assertEqual(real["stalled_endpoint"], "10.0.0.2:50052")

    def test_stalled_rpc_endpoint_identifies_exact_endpoint_by_evidence_ranking(self):
        endpoints = [
            {
                "endpoint": "10.0.0.1:50052",
                "connection_state": "ESTABLISHED",
                "send_queue_bytes": 0,
                "recv_queue_bytes": 0,
                "send_queue_stuck": False,
            },
            {
                "endpoint": "10.0.0.2:50052",
                "connection_state": "ESTABLISHED",
                "send_queue_bytes": 4096,
                "recv_queue_bytes": 0,
                "send_queue_stuck": True,
            },
        ]
        for ordered in (endpoints, list(reversed(endpoints))):
            with self.subTest(ordered=ordered):
                result = self.classify(
                    {
                        "started_at": 700.0,
                        "last_progress_at": 750.0,
                        "endpoints": ordered,
                    }
                )
                self.assertEqual(result["category"], ls.CATEGORY_STALLED_RPC_ENDPOINT)
                self.assertEqual(result["stalled_endpoint"], "10.0.0.2:50052")
                self.assertTrue(ls.is_stall_recovery_trigger(result))
                ranking = result["evidence"]["endpoint_ranking"]
                self.assertEqual(ranking[0]["endpoint"], "10.0.0.2:50052")
                self.assertGreater(ranking[0]["score"], ranking[1]["score"])

        # Abnormal connection state and unreachable probe also attribute.
        abnormal = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "endpoints": [
                    {"endpoint": "a:1", "connection_state": "ESTABLISHED"},
                    {"endpoint": "b:1", "connection_state": "CLOSE_WAIT"},
                ],
            }
        )
        self.assertEqual(abnormal["stalled_endpoint"], "b:1")
        unreachable = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "endpoints": [
                    {"endpoint": "a:1", "connection_state": "ESTABLISHED"},
                    {"endpoint": "b:1", "connection_state": "ESTABLISHED", "reachable": False},
                ],
            }
        )
        self.assertEqual(unreachable["stalled_endpoint"], "b:1")

    def test_unattributed_stall_never_fabricates_endpoint(self):
        no_evidence = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "endpoints": [
                    {"endpoint": "a:1", "connection_state": "ESTABLISHED"},
                    {"endpoint": "b:1", "connection_state": "ESTABLISHED"},
                ],
            }
        )
        self.assertEqual(no_evidence["category"], ls.CATEGORY_STALLED_UNATTRIBUTED)
        self.assertIsNone(no_evidence["stalled_endpoint"])
        tied = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "endpoints": [
                    {"endpoint": "a:1", "send_queue_stuck": True, "send_queue_bytes": 10},
                    {"endpoint": "b:1", "send_queue_stuck": True, "send_queue_bytes": 10},
                ],
            }
        )
        self.assertEqual(tied["category"], ls.CATEGORY_STALLED_UNATTRIBUTED)
        self.assertIsNone(tied["stalled_endpoint"])
        self.assertTrue(tied["evidence"]["ambiguous_endpoint_candidates"])

    def test_memory_pressure_detects_worker_threshold_oom_lmkd_and_allocation_error(self):
        explicit = self.classify(
            {
                "started_at": 950.0,
                "last_progress_at": 990.0,
                "memory_pressure": {
                    "observed": True,
                    "triggered": True,
                    "allocatable_memory_mib": 120,
                    "threshold_mib": 256,
                    "endpoint": "10.0.0.2:50052",
                },
            }
        )
        self.assertEqual(explicit["category"], ls.CATEGORY_MEMORY_PRESSURE)
        self.assertEqual(explicit["stalled_endpoint"], "10.0.0.2:50052")

        worker = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "endpoints": [
                    {
                        "endpoint": "10.0.0.7:50052",
                        "connection_state": "ESTABLISHED",
                        "memory_pressure": {
                            "observed": True,
                            "triggered": True,
                            "allocatable_memory_mib": 50,
                            "threshold_mib": 256,
                        },
                    }
                ],
            }
        )
        self.assertEqual(worker["category"], ls.CATEGORY_MEMORY_PRESSURE)
        self.assertEqual(worker["stalled_endpoint"], "10.0.0.7:50052")

        allocation = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "error": "ggml_backend_rpc_buffer_type_alloc_buffer: failed to allocate RPC0[10.0.0.4:50052] buffer of size 1035938048",
                "error_kind": "allocation",
                "endpoints": [{"endpoint": "10.0.0.4:50052"}],
            }
        )
        self.assertEqual(allocation["category"], ls.CATEGORY_MEMORY_PRESSURE)
        self.assertEqual(allocation["stalled_endpoint"], "10.0.0.4:50052")

        lmkd = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "recent_logs": ["lmkd: Kill 'llama-server' (1234), uid 10123, oom_score_adj 0"],
                "error_kind": "allocation",
            }
        )
        self.assertEqual(lmkd["category"], ls.CATEGORY_MEMORY_PRESSURE)

    def test_disk_io_bottleneck_requires_explicit_observed_evidence(self):
        stalled = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 750.0,
                "coordinator": {"alive": True, "process_state": "D"},
                "disk_io": {"process_state": "D", "endpoint": "10.0.0.3:50052"},
            }
        )
        self.assertEqual(stalled["category"], ls.CATEGORY_DISK_IO_BOTTLENECK)
        self.assertEqual(stalled["stalled_endpoint"], "10.0.0.3:50052")

        # Observed process state R/S without explicit IO stall is not disk bottleneck.
        not_disk = self.classify(
            {
                "started_at": 700.0,
                "last_progress_at": 990.0,
                "coordinator": {"alive": True, "process_state": "S", "read_bytes": 10},
                "disk_io": {"observed": True, "stalled": False, "process_state": "S"},
            }
        )
        self.assertEqual(not_disk["category"], ls.CATEGORY_ACTIVE_SLOW_TRANSFER)

    def test_coordinator_failure_from_process_exit_or_health_failure(self):
        exited = self.classify(
            {"coordinator": {"alive": False, "state": "exited", "exit_code": -9}}
        )
        self.assertEqual(exited["category"], ls.CATEGORY_COORDINATOR_FAILURE)
        self.assertIsNone(exited["stalled_endpoint"])
        missing = self.classify({"coordinator": {"state": "missing", "alive": False}})
        self.assertEqual(missing["category"], ls.CATEGORY_COORDINATOR_FAILURE)
        health = self.classify({"coordinator": {"health_state": "failed"}})
        self.assertEqual(health["category"], ls.CATEGORY_COORDINATOR_FAILURE)
        # Unreachable health while the child process is alive is still a waiting load.
        waiting = self.classify(
            {
                "started_at": 990.0,
                "last_progress_at": 995.0,
                "coordinator": {"alive": True, "health_state": "unreachable"},
            }
        )
        self.assertEqual(waiting["category"], ls.CATEGORY_ACTIVE_SLOW_TRANSFER)

    def test_preserves_existing_failure_categories_when_applicable(self):
        cancelled = self.classify(
            {
                "operator_cancelled": True,
                "cancel_reason": "Load cancelled by operator.",
                "started_at": 700.0,
                "last_progress_at": 750.0,
            }
        )
        self.assertEqual(cancelled["category"], ls.CATEGORY_CANCELLED)
        self.assertFalse(ls.is_stall_recovery_trigger(cancelled))

        timeout = self.classify(
            {
                "failure_category": "timeout",
                "final_failure": True,
                "failure_reason": "Timed out waiting for readiness",
                "started_at": 700.0,
                "last_progress_at": 750.0,
            }
        )
        self.assertEqual(timeout["category"], ls.CATEGORY_TIMEOUT)
        self.assertIsNone(timeout["stalled_endpoint"])

        worker = self.classify(
            {
                "existing_category": "worker_connection",
                "final_failure": True,
                "started_at": 700.0,
                "last_progress_at": 750.0,
            }
        )
        self.assertEqual(worker["category"], "worker_connection")


class LoadProgressMonitorTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock(1000.0)

    def test_snapshot_progress_is_stage_estimate_unless_bytes_buffers_observed(self):
        monitor = lp.LoadProgressMonitor(
            clock=self.clock, process_sampler=lambda pid: None, socket_sampler=lambda: {"available": False, "sockets": [], "error": "unsupported"}
        )
        monitor.begin_load(
            deployment_id="dep-1",
            model="qwen",
            started_at=1000.0,
            stage=lp._load_lifecycle.STAGE_TRANSFERRING_WEIGHTS,
            config={"inactivity_timeout_s": 30.0, "stall_replan_retries": 1, "stall_recovery_enabled": True},
        )
        snapshot = monitor.diagnostic_snapshot(now=1000.0)
        self.assertEqual(snapshot["schema_version"], 1)
        self.assertTrue(snapshot["active"])
        self.assertEqual(snapshot["progress_source"], "stage_estimate")
        self.assertIsNotNone(snapshot["progress_pct"])
        self.assertIsNone(snapshot["bytes_completed"])
        self.assertIsNone(snapshot["bytes_total"])
        self.assertIsNone(snapshot["buffers_completed"])
        self.assertIsNone(snapshot["buffers_total"])
        self.assertIsNone(snapshot["last_progress_age_s"])
        self.assertIsNone(snapshot["last_log_event"])
        self.assertEqual(snapshot["recent_logs"], [])
        self.assertEqual(snapshot["endpoints"], [])
        self.assertIsNone(snapshot["memory_pressure"])
        self.assertIn("diagnostics_quality", snapshot)
        self.assertIn("evidence_sources", snapshot)
        json.dumps(snapshot)

        monitor.observe_metrics(bytes_completed=50, bytes_total=200, source="loader")
        observed = monitor.diagnostic_snapshot(now=1001.0)
        self.assertEqual(observed["progress_source"], "observed_bytes")
        self.assertEqual(observed["progress_pct"], 25.0)
        self.assertEqual(observed["bytes_completed"], 50)
        self.assertEqual(observed["bytes_total"], 200)
        self.assertIsNone(observed["buffers_completed"])
        monitor.observe_metrics(buffers_completed=1, buffers_total=4)
        buffers = monitor.diagnostic_snapshot(now=1002.0)
        self.assertEqual(buffers["progress_source"], "observed_bytes")
        self.assertEqual(buffers["buffers_completed"], 1)

    def test_live_logs_endpoints_worker_telemetry_coordinator_and_health(self):
        sockets = {
            "available": True,
            "sockets": [
                {
                    "local_address": "127.0.0.1",
                    "local_port": 40000,
                    "remote_address": "10.0.0.1",
                    "remote_port": 50052,
                    "state": "ESTABLISHED",
                    "state_code": "01",
                    "send_queue_bytes": 0,
                    "recv_queue_bytes": 0,
                    "inode": 1,
                },
                {
                    "local_address": "127.0.0.1",
                    "local_port": 40001,
                    "remote_address": "10.0.0.2",
                    "remote_port": 50052,
                    "state": "ESTABLISHED",
                    "state_code": "01",
                    "send_queue_bytes": 2048,
                    "recv_queue_bytes": 0,
                    "inode": 2,
                },
            ],
            "source": "injected_reader",
        }
        process_sample = {
            "pid": 501,
            "platform": "linux",
            "available": True,
            "memory_available": True,
            "io_available": True,
            "rss_bytes": 100 * 1024 * 1024,
            "hwm_bytes": 150 * 1024 * 1024,
            "read_bytes": 12345,
            "write_bytes": 67890,
            "error": None,
            "io_error": None,
            "process_state": "S",
            "cpu_time_s": 1.5,
        }
        monitor = lp.LoadProgressMonitor(
            clock=self.clock,
            process_sampler=lambda pid: process_sample,
            socket_sampler=lambda: sockets,
            config={"inactivity_timeout_s": 30.0, "stall_replan_retries": 1, "stall_recovery_enabled": True},
        )
        monitor.begin_load(
            deployment_id="dep-2",
            model="qwen",
            started_at=1000.0,
            stage=lp._load_lifecycle.STAGE_ALLOCATING_BUFFERS,
        )
        monitor.update_endpoints(
            ["10.0.0.1:50052", "10.0.0.2:50052"],
            [
                {
                    "endpoint": "10.0.0.1:50052",
                    "worker_rss": 512.0,
                    "allocatable_memory": 900.0,
                    "online": True,
                },
                {
                    "endpoint": "10.0.0.2:50052",
                    "worker_rss_mib": 256.0,
                    "allocatable_memory_mib": 100.0,
                    "online": True,
                },
            ],
            threshold_mib=256.0,
        )
        monitor.record_log_line(
            "0.00.608.205 I load_tensors: loading model tensors, this can take a while..."
        )
        monitor.observe_health(status_code=503, detail="loading")
        coordinator = {
            "alive": True,
            "running": True,
            "state": "running",
            "pid": 501,
            "exit_code": None,
            "source": "test",
        }
        first = monitor.sample(now=1000.0, coordinator_state=coordinator)
        self.assertEqual(first["phase"], "tensors_start")
        self.assertEqual(first["stage"], "ALLOCATING_BUFFERS")
        self.assertTrue(first["recent_logs"])
        self.assertEqual(first["last_log_event"]["phase"], "tensors_start")
        self.assertIn("recognized", first["last_log_event"])
        self.assertEqual(first["coordinator"]["alive"], True)
        self.assertEqual(first["coordinator"]["pid"], 501)
        self.assertEqual(first["coordinator"]["state"], "running")
        self.assertEqual(first["coordinator"]["rss_mib"], 100.0)
        self.assertEqual(first["coordinator"]["hwm_mib"], 150.0)
        self.assertEqual(first["coordinator"]["read_bytes"], 12345)
        self.assertEqual(first["coordinator"]["write_bytes"], 67890)
        self.assertEqual(first["coordinator"]["health_state"], "not_ready")
        self.assertEqual(first["coordinator"]["health_status"], 503)
        self.assertIsNotNone(first["coordinator"]["health_observed_at"])
        endpoints = {row["endpoint"]: row for row in first["endpoints"]}
        self.assertEqual(endpoints["10.0.0.1:50052"]["connection_state"], "ESTABLISHED")
        self.assertEqual(endpoints["10.0.0.1:50052"]["send_queue_bytes"], 0)
        self.assertEqual(endpoints["10.0.0.1:50052"]["worker_rss_mib"], 512.0)
        self.assertEqual(endpoints["10.0.0.2:50052"]["send_queue_bytes"], 2048)
        self.assertEqual(endpoints["10.0.0.2:50052"]["worker_rss_mib"], 256.0)
        pressure = endpoints["10.0.0.2:50052"]["memory_pressure"]
        self.assertIsNotNone(pressure)
        self.assertTrue(pressure["triggered"])
        self.assertEqual(pressure["threshold_mib"], 256.0)
        self.assertEqual(endpoints["10.0.0.1:50052"]["reachable"], True)
        self.assertEqual(endpoints["10.0.0.1:50052"]["probe_state"], "online")
        self.assertEqual(first["diagnostics_quality"]["worker_telemetry"]["source"], "state_telemetry")
        self.assertTrue(first["diagnostics_quality"]["tcp_sockets"]["available"])
        self.assertEqual(first["endpoints"][0]["last_progress_at"], 1000.0)

        # Second unchanged non-zero queue observation marks stuck state explicitly.
        self.clock.advance(1.0)
        monitor.sample(now=1001.0, coordinator_state=coordinator)
        second = monitor.diagnostic_snapshot(now=1001.0)
        rows = {row["endpoint"]: row for row in second["endpoints"]}
        self.assertIs(rows["10.0.0.2:50052"]["send_queue_stuck"], True)
        self.assertIs(rows["10.0.0.1:50052"]["send_queue_stuck"], False)
        json.dumps(second)

    def test_unavailable_observations_stay_null_with_quality_flags(self):
        monitor = lp.LoadProgressMonitor(
            clock=self.clock,
            process_sampler=lambda pid: {
                "pid": pid,
                "available": False,
                "memory_available": False,
                "io_available": False,
                "rss_bytes": None,
                "hwm_bytes": None,
                "read_bytes": None,
                "write_bytes": None,
                "error": "process_not_found",
                "io_error": None,
            },
            socket_sampler=lambda: {"available": False, "sockets": [], "error": "permission_denied"},
        )
        monitor.begin_load(
            deployment_id="dep-3",
            model="qwen",
            started_at=1000.0,
            stage=lp._load_lifecycle.STAGE_ALLOCATING_BUFFERS,
        )
        monitor.update_endpoints(["10.0.0.1:50052"], [{"endpoint": "10.0.0.1:50052"}])
        snapshot = monitor.sample(
            now=1000.0,
            coordinator_state={
                "alive": True,
                "running": True,
                "state": "running",
                "pid": 777,
                "exit_code": None,
            },
        )
        self.assertEqual(snapshot["progress_source"], "stage_estimate")
        row = snapshot["endpoints"][0]
        self.assertEqual(row["connection_state"], "unavailable")
        self.assertIsNone(row["send_queue_bytes"])
        self.assertIsNone(row["recv_queue_bytes"])
        self.assertIsNone(row["send_queue_stuck"])
        self.assertIsNone(row["worker_rss_mib"])
        self.assertIsNone(row["memory_pressure"])
        self.assertIsNone(row["reachable"])
        self.assertIsNone(row["probe_state"])
        self.assertEqual(snapshot["coordinator"]["alive"], True)
        self.assertIsNone(snapshot["coordinator"]["rss_mib"])
        self.assertIsNone(snapshot["coordinator"]["hwm_mib"])
        self.assertIsNone(snapshot["coordinator"]["read_bytes"])
        self.assertIsNone(snapshot["coordinator"]["write_bytes"])
        self.assertFalse(snapshot["coordinator"]["io_available"])
        self.assertEqual(snapshot["memory_pressure"], None)
        self.assertEqual(snapshot["diagnostics_quality"]["progress_source"], "stage_estimate")
        self.assertIn("bytes_completed", snapshot["diagnostics_quality"]["unavailable"])
        self.assertFalse(snapshot["evidence_sources"]["tcp_sockets"]["available"])
        self.assertEqual(snapshot["evidence_sources"]["tcp_sockets"]["error"], "permission_denied")
        self.assertFalse(snapshot["evidence_sources"]["process"]["available"])
        json.dumps(snapshot)

    def test_stale_dashboard_progress_classified_during_wait_without_stall_trigger(self):
        monitor = lp.LoadProgressMonitor(
            clock=self.clock,
            process_sampler=lambda pid: None,
            socket_sampler=lambda: {"available": False, "sockets": []},
            config={"inactivity_timeout_s": 30.0, "stall_replan_retries": 1, "stall_recovery_enabled": True},
        )
        monitor.begin_load(
            deployment_id="dep-4",
            model="qwen",
            started_at=1000.0,
            stage=lp._load_lifecycle.STAGE_ALLOCATING_BUFFERS,
        )
        monitor.record_log_line("0.01.400.943 I load_tensors: RPC0[10.0.0.1:50052] model buffer size = 0.54 MiB")
        monitor.note_dashboard_snapshot(
            {"stale": True, "snapshot_age_s": 45.0, "progress_pct": 12.0}
        )
        outcome = monitor.on_wait_tick(
            now=1002.0,
            coordinator_state={"alive": True, "running": True, "state": "running", "pid": 42},
            force_sample=True,
        )
        self.assertIsNone(outcome)
        snapshot = monitor.diagnostic_snapshot(now=1002.0)
        self.assertEqual(
            snapshot["classification"]["category"],
            ls.CATEGORY_STALE_DASHBOARD_PROGRESS,
        )
        self.assertIsNone(monitor.stop_reason)
        json.dumps(snapshot)

    def test_finish_success_classifies_completed_not_active_slow_transfer(self):
        monitor = lp.LoadProgressMonitor(
            clock=self.clock,
            process_sampler=lambda pid: None,
            socket_sampler=lambda: {"available": False, "sockets": []},
            config={"inactivity_timeout_s": 10.0, "stall_replan_retries": 1, "stall_recovery_enabled": True},
        )
        monitor.begin_load(deployment_id="dep-ok", model="stories", started_at=1000.0)
        monitor.record_log_line("0.01.000.000 I HTTP server is listening")
        snapshot = monitor.finish_success(now=1001.0)
        self.assertFalse(snapshot["active"])
        self.assertEqual(snapshot["status"], "succeeded")
        self.assertEqual(snapshot["stage"], lp._load_lifecycle.STAGE_READY)
        self.assertEqual(snapshot["classification"]["category"], ls.CATEGORY_SUCCEEDED)
        self.assertEqual(snapshot["classification"]["label"], "Load completed")
        self.assertNotEqual(snapshot["classification"]["category"], ls.CATEGORY_ACTIVE_SLOW_TRANSFER)
        self.assertIsNone(snapshot["final_failure_category"])
        json.dumps(snapshot)

    def test_finish_failure_and_cancel_finalize_classification(self):
        monitor = lp.LoadProgressMonitor(
            clock=self.clock,
            process_sampler=lambda pid: None,
            socket_sampler=lambda: {"available": False, "sockets": []},
            config={"inactivity_timeout_s": 10.0, "stall_replan_retries": 1, "stall_recovery_enabled": True},
        )
        monitor.begin_load(deployment_id="dep-5", model="qwen", started_at=1000.0)
        snapshot = monitor.finish_failure(
            now=1001.0,
            existing_category="timeout",
            failure_reason="Timed out waiting for readiness",
            failed_phase="ALLOCATING_BUFFERS",
        )
        self.assertFalse(snapshot["active"])
        self.assertEqual(snapshot["status"], "failed")
        self.assertEqual(snapshot["classification"]["category"], ls.CATEGORY_TIMEOUT)
        self.assertEqual(snapshot["final_failure_category"], ls.CATEGORY_TIMEOUT)

        cancel_monitor = lp.LoadProgressMonitor(
            clock=self.clock,
            process_sampler=lambda pid: None,
            socket_sampler=lambda: {"available": False, "sockets": []},
        )
        cancel_monitor.begin_load(deployment_id="dep-6", model="qwen", started_at=1000.0)
        cancelled = cancel_monitor.finish_cancelled(now=1001.0)
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(cancelled["classification"]["category"], ls.CATEGORY_CANCELLED)
        self.assertEqual(cancelled["failure_category"], "cancelled")
        self.assertEqual(cancelled["final_failure_category"], "cancelled")
        json.dumps(cancelled)


if __name__ == "__main__":
    unittest.main()
