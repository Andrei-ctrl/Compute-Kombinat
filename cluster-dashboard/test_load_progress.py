#!/usr/bin/env python3
"""Tests for pure load_progress phase/health/process telemetry."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import load_progress as lp


LOG_LINES = {
    "metadata": "0.00.335.759 I llama_model_loader: loaded meta data with 20 key-value pairs and 57 tensors",
    "metadata_info": "0.00.522.413 I print_info: n_layer               = 6",
    "tensors_start": "0.00.608.205 I load_tensors: loading model tensors, this can take a while... (load_mode = mmap)",
    "offload": "0.01.400.917 I load_tensors: offloaded 7/7 layers to GPU",
    "offload_output": "0.01.400.903 I load_tensors: offloading output layer to GPU",
    "rpc_buffers": "0.01.400.943 I load_tensors: RPC0[127.0.0.1:50053] model buffer size =     0.54 MiB",
    "kv_buffers": "12.38.407.826 I llama_kv_cache: RPC1[127.0.0.1:50053] KV buffer size =    32.00 MiB",
    "compute_buffers": "12.43.660.171 I sched_reserve:        CPU compute buffer size =     8.51 MiB",
    "context_init": "0.01.658.345 I llama_context: constructing llama_context",
    "model_loaded": "13.30.037.446 I srv  server_run_i: model loaded",
    "listening": "13.30.143.236 I srv  server_on_li: listening on http://localhost:8080",
    "allocation_error": (
        "0.01.751.116 E ggml_backend_rpc_buffer_type_alloc_buffer: "
        "failed to allocate RPC0[127.0.0.1:50053] buffer of size 1035938048"
    ),
    "load_error": "0.00.001.000 E srv load_model: failed to load model 'missing.gguf'",
}


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class LogPhaseParserTests(unittest.TestCase):
    def test_parses_required_phases_from_llama_log_lines(self):
        expected = {
            "metadata": lp.PHASE_METADATA,
            "metadata_info": lp.PHASE_METADATA,
            "tensors_start": lp.PHASE_TENSORS_START,
            "offload": lp.PHASE_OFFLOAD,
            "offload_output": lp.PHASE_OFFLOAD,
            "rpc_buffers": lp.PHASE_RPC_BUFFERS,
            "kv_buffers": lp.PHASE_RPC_BUFFERS,
            "compute_buffers": lp.PHASE_RPC_BUFFERS,
            "context_init": lp.PHASE_CONTEXT_INIT,
            "model_loaded": lp.PHASE_MODEL_LOADED,
            "listening": lp.PHASE_LISTENING,
        }
        for key, phase in expected.items():
            with self.subTest(key=key):
                event = lp.parse_log_line(LOG_LINES[key])
                self.assertIsNotNone(event)
                self.assertEqual(event["phase"], phase)
                self.assertFalse(event["is_error"])
                self.assertIsNone(event["error_kind"])
                self.assertEqual(event["severity"], "info")
                self.assertTrue(event["progress"])
                self.assertIsNone(event["error"])
                self.assertNotIn("layers", event)

    def test_parses_allocation_and_load_errors(self):
        allocation = lp.parse_log_line(LOG_LINES["allocation_error"])
        self.assertEqual(allocation["phase"], lp.PHASE_ERROR)
        self.assertTrue(allocation["is_error"])
        self.assertEqual(allocation["error_kind"], lp.ERROR_KIND_ALLOCATION)
        self.assertEqual(allocation["severity"], "error")
        self.assertFalse(allocation["progress"])
        self.assertIn("failed to allocate", allocation["error"])

        load = lp.parse_log_line(LOG_LINES["load_error"])
        self.assertEqual(load["phase"], lp.PHASE_ERROR)
        self.assertEqual(load["error_kind"], lp.ERROR_KIND_LOAD)
        self.assertIn("failed to load model", load["error"])

        out_of_memory = lp.parse_log_line("ggml: out of memory allocating buffer")
        self.assertEqual(out_of_memory["error_kind"], lp.ERROR_KIND_ALLOCATION)

    def test_unrelated_and_empty_lines_return_none(self):
        for line in (
            None,
            "",
            "   ",
            "0.00.327.894 W srv server_setup: security: no API key is set",
            "0.00.329.592 I srv load_model: loading model '/x.gguf'",
            "some random text",
            123,
        ):
            with self.subTest(line=line):
                self.assertIsNone(lp.parse_log_line(line))

    def test_bytes_ansi_and_multiline_helpers(self):
        raw = b"\x1b[31m" + LOG_LINES["tensors_start"].encode() + b"\x1b[0m"
        event = lp.parse_log_line(raw)
        self.assertEqual(event["phase"], lp.PHASE_TENSORS_START)
        self.assertNotIn("\x1b", event["line"])

        events = lp.parse_log_lines(
            "\n".join(
                [
                    "ignored preamble",
                    LOG_LINES["metadata"],
                    LOG_LINES["tensors_start"],
                    LOG_LINES["offload"],
                    LOG_LINES["listening"],
                ]
            )
        )
        self.assertEqual(
            [event["phase"] for event in events],
            [
                lp.PHASE_METADATA,
                lp.PHASE_TENSORS_START,
                lp.PHASE_OFFLOAD,
                lp.PHASE_LISTENING,
            ],
        )

    def test_tensor_split_line_never_fabricates_layers(self):
        for line in (
            "load_tensors: tensor_split = 4,4",
            "load_tensors: tensor_split = 1,1,1,45",
        ):
            with self.subTest(line=line):
                event = lp.parse_log_line(line)
                self.assertIsNotNone(event)
                self.assertEqual(event["phase"], lp.PHASE_TENSORS_START)
                self.assertNotIn("layers", event)
                self.assertNotIn("layer_counts", event)
                self.assertNotIn("split", event)


class LoadProgressTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(1000.0)

    def test_fresh_snapshot_is_observed_nulls_and_json_serializable(self):
        tracker = lp.LoadProgressTracker(clock=self.clock)
        snapshot = tracker.snapshot()
        self.assertIsNone(snapshot["attempt"])
        self.assertIsNone(snapshot["phase"])
        self.assertIsNone(snapshot["log_phase"])
        self.assertIsNone(snapshot["last_log_at"])
        self.assertIsNone(snapshot["last_progress_at"])
        self.assertIsNone(snapshot["last_progress_phase"])
        self.assertEqual(snapshot["phases_seen"], [])
        self.assertEqual(snapshot["phase_metadata"], {})
        self.assertEqual(snapshot["health"], lp.HEALTH_UNKNOWN)
        self.assertEqual(snapshot["health_state"], lp.HEALTH_UNKNOWN)
        self.assertEqual(snapshot["health_polls"], 0)
        self.assertEqual(snapshot["health_transitions"], [])
        self.assertIsNone(snapshot["last_health_at"])
        self.assertIsNone(snapshot["process"])
        self.assertIsNone(snapshot["pid"])
        self.assertIsNone(snapshot["rss_bytes"])
        self.assertIsNone(snapshot["hwm_bytes"])
        self.assertIsNone(snapshot["read_bytes"])
        self.assertIsNone(snapshot["write_bytes"])
        self.assertIsNone(snapshot["last_sample_at"])
        self.assertIsNone(snapshot["error"])
        self.assertIsNone(snapshot["error_kind"])
        self.assertIsNone(snapshot["error_at"])
        self.assertIsNone(snapshot["failed_during_phase"])
        self.assertIsNone(snapshot["started_at"])
        self.assertIsNone(snapshot["elapsed_s"])
        self.assertEqual(snapshot["attempts"], [])
        self.assertEqual(snapshot["schema_version"], 1)
        # No rate / ETA / progress percentage / fabricated layer fields.
        for forbidden in ("progress", "progress_pct", "eta_s", "rate", "layers"):
            self.assertNotIn(forbidden, snapshot)
        json.dumps(snapshot)

    def test_phase_sequence_progress_timestamps_and_phase_metadata(self):
        tracker = lp.LoadProgressTracker(clock=self.clock)
        self.clock.advance(1.0)
        first = tracker.record_log_line(LOG_LINES["metadata"])
        self.assertEqual(first["phase"], lp.PHASE_METADATA)
        self.assertEqual(first["at"], 1001.0)
        self.clock.advance(2.0)
        tracker.record_log_line(LOG_LINES["tensors_start"])
        self.clock.advance(3.0)
        tracker.record_log_line(LOG_LINES["offload"])
        self.clock.advance(4.0)
        tracker.record_log_line(LOG_LINES["offload_output"])
        self.clock.advance(5.0)
        tracker.record_log_line(LOG_LINES["rpc_buffers"])
        self.clock.advance(6.0)
        tracker.record_log_line(LOG_LINES["context_init"])
        self.clock.advance(7.0)
        tracker.record_log_line(LOG_LINES["model_loaded"])
        self.clock.advance(8.0)
        tracker.record_log_line(LOG_LINES["listening"])

        snapshot = tracker.snapshot()
        self.assertEqual(
            snapshot["phases_seen"],
            [
                lp.PHASE_METADATA,
                lp.PHASE_TENSORS_START,
                lp.PHASE_OFFLOAD,
                lp.PHASE_RPC_BUFFERS,
                lp.PHASE_CONTEXT_INIT,
                lp.PHASE_MODEL_LOADED,
                lp.PHASE_LISTENING,
            ],
        )
        self.assertEqual(snapshot["phase"], lp.PHASE_LISTENING)
        self.assertEqual(snapshot["log_phase"], lp.PHASE_LISTENING)
        self.assertEqual(snapshot["last_log_at"], 1036.0)
        self.assertEqual(snapshot["last_progress_at"], 1036.0)
        self.assertEqual(snapshot["last_progress_phase"], lp.PHASE_LISTENING)
        self.assertEqual(snapshot["attempt"], 1)
        self.assertEqual(snapshot["started_at"], 1001.0)
        self.assertEqual(snapshot["elapsed_s"], 35.0)
        offload_meta = snapshot["phase_metadata"][lp.PHASE_OFFLOAD]
        self.assertEqual(offload_meta["count"], 2)
        self.assertEqual(offload_meta["first_seen_at"], 1006.0)
        self.assertEqual(offload_meta["last_seen_at"], 1010.0)
        self.assertEqual(
            snapshot["phase_metadata"][lp.PHASE_TENSORS_START]["count"], 1
        )

        # Unrelated lines do not move timestamps or progress.
        self.clock.advance(10.0)
        self.assertIsNone(tracker.record_log_line("unrelated chatter"))
        after = tracker.snapshot()
        self.assertEqual(after["last_log_at"], 1036.0)
        self.assertEqual(after["last_progress_at"], 1036.0)
        self.assertEqual(after["phases_seen"], snapshot["phases_seen"])
        json.dumps(after)

    def test_health_transitions_and_repeated_503_liveness_never_reset_progress(self):
        tracker = lp.LoadProgressTracker(clock=self.clock)
        self.clock.advance(1.0)
        tracker.record_log_line(LOG_LINES["tensors_start"])
        progress_at = tracker.snapshot()["last_progress_at"]

        self.clock.advance(1.0)
        first_503 = tracker.observe_health(status_code=503, detail="loading")
        self.assertEqual(first_503["health"], lp.HEALTH_NOT_READY)
        self.assertEqual(first_503["health_state"], lp.HEALTH_NOT_READY)
        self.assertEqual(first_503["health_status_code"], 503)
        self.assertEqual(first_503["health_detail"], "loading")
        self.assertEqual(first_503["health_polls"], 1)
        self.assertEqual(first_503["last_health_at"], 1002.0)
        self.assertEqual(first_503["health_changed_at"], 1002.0)
        self.assertEqual(
            first_503["health_transitions"],
            [
                {
                    "from": lp.HEALTH_UNKNOWN,
                    "to": lp.HEALTH_NOT_READY,
                    "at": 1002.0,
                    "status_code": 503,
                    "detail": "loading",
                }
            ],
        )
        self.assertEqual(first_503["last_progress_at"], progress_at)
        self.assertEqual(first_503["phase"], lp.PHASE_TENSORS_START)
        self.assertEqual(first_503["phases_seen"], [lp.PHASE_TENSORS_START])

        # Repeated 503 polls only update health poll metadata.
        self.clock.advance(2.0)
        second_503 = tracker.observe_health(status_code=503)
        self.assertEqual(second_503["health_polls"], 2)
        self.assertEqual(second_503["last_health_at"], 1004.0)
        self.assertEqual(len(second_503["health_transitions"]), 1)
        self.assertEqual(second_503["health_changed_at"], 1002.0)
        self.assertEqual(second_503["health_detail"], "loading")
        self.assertEqual(second_503["last_progress_at"], progress_at)
        self.assertEqual(second_503["phase"], lp.PHASE_TENSORS_START)
        self.assertEqual(second_503["last_log_at"], 1001.0)

        # Liveness/TCP reachability transitions state but never resets progress.
        self.clock.advance(2.0)
        alive = tracker.note_liveness(True, detail="tcp open")
        self.assertEqual(alive["health"], lp.HEALTH_ALIVE)
        self.assertEqual(alive["health_polls"], 3)
        self.assertEqual(
            [item["to"] for item in alive["health_transitions"]],
            [lp.HEALTH_NOT_READY, lp.HEALTH_ALIVE],
        )
        self.assertEqual(alive["last_progress_at"], progress_at)
        self.assertEqual(alive["phases_seen"], [lp.PHASE_TENSORS_START])

        self.clock.advance(2.0)
        repeated_503 = tracker.observe_health(503)
        self.assertEqual(repeated_503["health"], lp.HEALTH_NOT_READY)
        self.assertEqual(repeated_503["health_polls"], 4)
        self.assertEqual(repeated_503["last_progress_at"], progress_at)
        self.assertEqual(repeated_503["phases_seen"], [lp.PHASE_TENSORS_START])
        self.assertEqual(repeated_503["phase"], lp.PHASE_TENSORS_START)
        self.assertEqual(repeated_503["last_log_at"], 1001.0)

        self.clock.advance(1.0)
        healthy = tracker.observe_health(state="healthy", detail="200 ok")
        self.assertEqual(healthy["health"], lp.HEALTH_HEALTHY)
        self.assertEqual(healthy["health_polls"], 5)
        self.assertEqual(healthy["last_progress_at"], progress_at)
        self.assertEqual(healthy["phases_seen"], [lp.PHASE_TENSORS_START])

        # Boolean/healthy and unreachable forms are supported too.
        unhealthy = tracker.observe_health(healthy=False)
        self.assertEqual(unhealthy["health"], lp.HEALTH_UNHEALTHY)
        unreachable = tracker.observe_health(reachable=False)
        self.assertEqual(unreachable["health"], lp.HEALTH_UNREACHABLE)
        with self.assertRaises(ValueError):
            tracker.observe_health()
        json.dumps(unreachable)

    def test_error_tracking_preserves_last_progress_and_survives_503(self):
        tracker = lp.LoadProgressTracker(clock=self.clock)
        tracker.begin_attempt(attempt=1, deployment_id="dep-1", model="m1", pid=42)
        self.clock.advance(1.0)
        tracker.record_log_line(LOG_LINES["tensors_start"])
        self.clock.advance(2.0)
        tracker.record_log_line(LOG_LINES["rpc_buffers"])
        self.clock.advance(3.0)
        event = tracker.record_log_line(LOG_LINES["allocation_error"])
        self.assertEqual(event["phase"], lp.PHASE_ERROR)
        snapshot = tracker.snapshot()
        self.assertEqual(snapshot["phase"], lp.PHASE_ERROR)
        self.assertEqual(snapshot["log_phase"], lp.PHASE_ERROR)
        self.assertEqual(snapshot["error_kind"], lp.ERROR_KIND_ALLOCATION)
        self.assertIn("failed to allocate", snapshot["error"])
        self.assertEqual(snapshot["error_at"], 1006.0)
        self.assertEqual(snapshot["failed_during_phase"], lp.PHASE_RPC_BUFFERS)
        self.assertEqual(snapshot["last_log_at"], 1006.0)
        self.assertEqual(snapshot["last_progress_at"], 1003.0)
        self.assertEqual(snapshot["last_progress_phase"], lp.PHASE_RPC_BUFFERS)
        self.assertEqual(
            snapshot["phases_seen"],
            [lp.PHASE_TENSORS_START, lp.PHASE_RPC_BUFFERS, lp.PHASE_ERROR],
        )
        self.assertEqual(
            snapshot["phase_metadata"][lp.PHASE_ERROR]["error_kind"],
            lp.ERROR_KIND_ALLOCATION,
        )

        # Repeated 503 / liveness after failure never clears error or progress.
        self.clock.advance(5.0)
        after_503 = tracker.observe_health(status_code=503)
        self.assertEqual(after_503["phase"], lp.PHASE_ERROR)
        self.assertEqual(after_503["error_kind"], lp.ERROR_KIND_ALLOCATION)
        self.assertEqual(after_503["error_at"], 1006.0)
        self.assertEqual(after_503["last_progress_at"], 1003.0)
        self.assertEqual(after_503["failed_during_phase"], lp.PHASE_RPC_BUFFERS)
        self.assertEqual(after_503["last_log_at"], 1006.0)

    def test_load_error_kind_is_classified(self):
        tracker = lp.LoadProgressTracker(clock=self.clock)
        tracker.record_log_line(LOG_LINES["metadata"])
        tracker.record_log_line(LOG_LINES["load_error"])
        snapshot = tracker.snapshot()
        self.assertEqual(snapshot["error_kind"], lp.ERROR_KIND_LOAD)
        self.assertEqual(snapshot["failed_during_phase"], lp.PHASE_METADATA)
        self.assertEqual(snapshot["last_progress_phase"], lp.PHASE_METADATA)
        self.assertEqual(snapshot["phase"], lp.PHASE_ERROR)

    def test_process_sampling_normalizes_observed_values_and_errors(self):
        samples = [
            {
                "pid": 501,
                "platform": "linux",
                "available": True,
                "memory_available": True,
                "io_available": True,
                "rss_bytes": 1024,
                "hwm_bytes": 2048,
                "read_bytes": 10,
                "write_bytes": 20,
                "error": None,
                "io_error": None,
            },
            PermissionError("denied"),
            (4096, 8192, 1, 2),
        ]

        def sampler(pid):
            value = samples.pop(0)
            if isinstance(value, BaseException):
                raise value
            return value

        tracker = lp.LoadProgressTracker(clock=self.clock, process_sampler=sampler)
        tracker.begin_attempt(attempt=1, pid=501, model="m1")
        tracker.record_log_line(LOG_LINES["tensors_start"])
        progress_at = tracker.snapshot()["last_progress_at"]

        self.clock.advance(2.0)
        process = tracker.sample_process()
        self.assertEqual(process["pid"], 501)
        self.assertEqual(process["rss_bytes"], 1024)
        self.assertEqual(process["hwm_bytes"], 2048)
        self.assertEqual(process["read_bytes"], 10)
        self.assertEqual(process["write_bytes"], 20)
        self.assertEqual(process["sampled_at"], 1002.0)
        snapshot = tracker.snapshot()
        self.assertEqual(snapshot["process"], process)
        self.assertEqual(snapshot["rss_bytes"], 1024)
        self.assertEqual(snapshot["hwm_bytes"], 2048)
        self.assertEqual(snapshot["read_bytes"], 10)
        self.assertEqual(snapshot["write_bytes"], 20)
        self.assertEqual(snapshot["last_sample_at"], 1002.0)
        self.assertEqual(snapshot["last_progress_at"], progress_at)
        self.assertEqual(snapshot["phase"], lp.PHASE_TENSORS_START)

        # Sampler exception becomes unavailable null data, never crashes/reset.
        self.clock.advance(1.0)
        failed = tracker.sample_process()
        self.assertFalse(failed["available"])
        self.assertIsNone(failed["rss_bytes"])
        self.assertEqual(failed["error"], "PermissionError: denied")
        snap_failed = tracker.snapshot()
        self.assertEqual(snap_failed["rss_bytes"], None)
        self.assertEqual(snap_failed["last_progress_at"], progress_at)
        self.assertEqual(snap_failed["phase"], lp.PHASE_TENSORS_START)

        # Tuple sampler outputs are normalized to observed bytes.
        self.clock.advance(1.0)
        tuple_sample = tracker.sample_process(pid=501)
        self.assertEqual(tuple_sample["rss_bytes"], 4096)
        self.assertEqual(tuple_sample["hwm_bytes"], 8192)
        self.assertEqual(tuple_sample["read_bytes"], 1)
        self.assertEqual(tuple_sample["write_bytes"], 2)
        self.assertTrue(tuple_sample["available"])
        self.assertTrue(tuple_sample["memory_available"])
        self.assertTrue(tuple_sample["io_available"])
        json.dumps(tracker.snapshot())

    def test_process_sampling_without_pid_is_unavailable_null(self):
        called = {"count": 0}

        def sampler(pid):
            called["count"] += 1
            return {"rss_bytes": 1}

        tracker = lp.LoadProgressTracker(clock=self.clock, process_sampler=sampler)
        process = tracker.sample_process()
        self.assertEqual(called["count"], 0)
        self.assertIsNone(process["pid"])
        self.assertFalse(process["available"])
        self.assertIsNone(process["rss_bytes"])
        self.assertEqual(process["error"], "pid unavailable")
        snapshot = tracker.snapshot()
        self.assertIsNone(snapshot["rss_bytes"])
        self.assertEqual(snapshot["process"]["sampled_at"], 1000.0)
        self.assertEqual(snapshot["last_sample_at"], 1000.0)

    def test_attempt_metadata_reset_and_history(self):
        tracker = lp.LoadProgressTracker(
            clock=self.clock,
            max_attempts=2,
            process_sampler=lambda pid: {
                "pid": pid,
                "available": True,
                "memory_available": True,
                "io_available": False,
                "rss_bytes": 1024,
                "hwm_bytes": 2048,
                "read_bytes": None,
                "write_bytes": None,
                "error": None,
                "io_error": "unsupported_platform",
            },
        )
        self.clock.advance(1.0)
        first = tracker.begin_attempt(
            attempt=1,
            deployment_id="dep-1",
            request_id="req-1",
            model="qwen",
            model_path="/models/qwen.gguf",
            pid=77,
            metadata={"custom": "alpha"},
        )
        self.assertEqual(first["attempt"], 1)
        self.assertEqual(first["deployment_id"], "dep-1")
        self.assertEqual(first["request_id"], "req-1")
        self.assertEqual(first["model"], "qwen")
        self.assertEqual(first["model_path"], "/models/qwen.gguf")
        self.assertEqual(first["pid"], 77)
        self.assertEqual(first["metadata"], {
            "deployment_id": "dep-1",
            "request_id": "req-1",
            "model": "qwen",
            "model_path": "/models/qwen.gguf",
            "pid": 77,
            "custom": "alpha",
        })
        self.assertEqual(first["attempt_metadata"], first["metadata"])
        self.assertEqual(first["started_at"], 1001.0)
        self.clock.advance(1.0)
        tracker.record_log_line(LOG_LINES["tensors_start"])
        self.clock.advance(1.0)
        tracker.observe_health(status_code=503)
        self.clock.advance(1.0)
        tracker.sample_process(pid=77)

        # Update metadata merges without clearing observations.
        self.clock.advance(1.0)
        updated = tracker.update_attempt_metadata({"custom": "beta", "stage": "x"})
        self.assertEqual(updated["metadata"]["custom"], "beta")
        self.assertEqual(updated["metadata"]["stage"], "x")
        self.assertEqual(updated["phase"], lp.PHASE_TENSORS_START)
        self.assertEqual(updated["health"], lp.HEALTH_NOT_READY)

        self.clock.advance(2.0)
        second = tracker.begin_attempt(
            attempt=2,
            deployment_id="dep-2",
            model="other",
            metadata={"custom": "gamma"},
        )
        self.assertEqual(second["attempt"], 2)
        self.assertEqual(second["started_at"], 1007.0)
        self.assertIsNone(second["phase"])
        self.assertIsNone(second["log_phase"])
        self.assertIsNone(second["last_log_at"])
        self.assertIsNone(second["last_progress_at"])
        self.assertEqual(second["phases_seen"], [])
        self.assertEqual(second["phase_metadata"], {})
        self.assertEqual(second["health"], lp.HEALTH_UNKNOWN)
        self.assertEqual(second["health_polls"], 0)
        self.assertEqual(second["health_transitions"], [])
        self.assertIsNone(second["process"])
        self.assertIsNone(second["rss_bytes"])
        self.assertIsNone(second["error"])
        self.assertEqual(second["metadata"]["custom"], "gamma")
        self.assertEqual(len(second["attempts"]), 2)

        archived = second["attempts"][0]
        self.assertEqual(archived["attempt"], 1)
        self.assertEqual(archived["deployment_id"], "dep-1")
        self.assertEqual(archived["model"], "qwen")
        self.assertEqual(archived["pid"], 77)
        self.assertEqual(archived["metadata"]["custom"], "beta")
        self.assertEqual(archived["phases_seen"], [lp.PHASE_TENSORS_START])
        self.assertEqual(archived["last_progress_phase"], lp.PHASE_TENSORS_START)
        self.assertEqual(archived["health"], lp.HEALTH_NOT_READY)
        self.assertEqual(archived["rss_bytes"], 1024)
        self.assertEqual(archived["started_at"], 1001.0)
        self.assertEqual(second["attempts"][1]["attempt"], 2)
        json.dumps(second)

        # max_attempts bounds history, auto attempt id increments when omitted.
        self.clock.advance(1.0)
        third = tracker.begin_attempt(model="third")
        self.assertEqual(third["attempt"], 3)
        self.assertEqual([item["attempt"] for item in third["attempts"]], [2, 3])

    def test_snapshot_sanitizes_metadata_and_never_raises_json_errors(self):
        tracker = lp.LoadProgressTracker(clock=self.clock)
        tracker.begin_attempt(
            attempt=1,
            metadata={
                "path": Path("/models/x.gguf"),
                "nan": float("nan"),
                "infinity": float("inf"),
                "nested": {"values": (1, 2), "obj": object()},
            },
        )
        tracker.record_log_line("0.00.1 E srv load_model: failed to load model")
        snapshot = tracker.snapshot()
        serialized = json.dumps(snapshot)
        self.assertIsInstance(serialized, str)
        self.assertEqual(snapshot["metadata"]["path"], "/models/x.gguf")
        self.assertIsNone(snapshot["metadata"]["nan"])
        self.assertIsNone(snapshot["metadata"]["infinity"])
        self.assertIsInstance(snapshot["metadata"]["nested"]["obj"], str)
        self.assertEqual(snapshot["attempts"][0]["metadata"], snapshot["metadata"])

    def test_public_properties_match_snapshot(self):
        tracker = lp.LoadProgressTracker(clock=self.clock)
        tracker.begin_attempt(attempt=1, metadata={"k": "v"})
        tracker.record_log_line(LOG_LINES["offload"])
        tracker.observe_health(status_code=503)
        snapshot = tracker.snapshot()
        self.assertEqual(tracker.attempt, snapshot["attempt"])
        self.assertEqual(tracker.phase, snapshot["phase"])
        self.assertEqual(tracker.log_phase, snapshot["log_phase"])
        self.assertEqual(tracker.phases_seen, snapshot["phases_seen"])
        self.assertEqual(tracker.last_log_at, snapshot["last_log_at"])
        self.assertEqual(tracker.last_progress_at, snapshot["last_progress_at"])
        self.assertEqual(tracker.health, snapshot["health"])
        self.assertEqual(tracker.health_state, snapshot["health_state"])
        self.assertEqual(tracker.metadata, snapshot["metadata"])
        self.assertEqual(tracker.process, snapshot["process"])
        self.assertIsNone(tracker.rss_bytes)
        self.assertEqual(tracker.attempts, snapshot["attempts"])


if __name__ == "__main__":
    unittest.main()
