#!/usr/bin/env python3
"""Tests for bounded process_probe sampling (no live /proc assumptions)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import process_probe


EXPECTED_KEYS = {
    "pid",
    "platform",
    "available",
    "memory_available",
    "io_available",
    "rss_bytes",
    "hwm_bytes",
    "read_bytes",
    "write_bytes",
    "error",
    "io_error",
}


def write_status(proc_root: Path, pid: int, *, rss_kb: int = 2048, hwm_kb: int = 4096) -> None:
    directory = proc_root / str(pid)
    directory.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Name:\tllama-server",
        "State:\tS (sleeping)",
        "VmPeak:\t  8192 kB",
        f"VmHWM:\t{hwm_kb:>6d} kB",
        f"VmRSS:\t{rss_kb:>6d} kB",
        "Threads:\t5",
    ]
    (directory / "status").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_io(
    proc_root: Path,
    pid: int,
    *,
    read_bytes: int = 1234,
    write_bytes: int = 5678,
) -> None:
    directory = proc_root / str(pid)
    directory.mkdir(parents=True, exist_ok=True)
    lines = [
        "rchar: 100",
        "wchar: 200",
        "syscr: 3",
        "syscw: 4",
        f"read_bytes: {read_bytes}",
        f"write_bytes: {write_bytes}",
        "cancelled_write_bytes: 0",
    ]
    (directory / "io").write_text("\n".join(lines) + "\n", encoding="utf-8")


class ProcessProbeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_linux_samples_rss_hwm_and_io_from_injected_proc_root(self):
        write_status(self.root, 4321, rss_kb=2048, hwm_kb=4096)
        write_io(self.root, 4321, read_bytes=1234, write_bytes=5678)

        sample = process_probe.sample_process(
            4321, proc_root=self.root, platform="linux"
        )

        self.assertEqual(set(sample), EXPECTED_KEYS)
        self.assertTrue(sample["available"])
        self.assertTrue(sample["memory_available"])
        self.assertTrue(sample["io_available"])
        self.assertEqual(sample["pid"], 4321)
        self.assertEqual(sample["platform"], "linux")
        self.assertEqual(sample["rss_bytes"], 2048 * 1024)
        self.assertEqual(sample["hwm_bytes"], 4096 * 1024)
        self.assertEqual(sample["read_bytes"], 1234)
        self.assertEqual(sample["write_bytes"], 5678)
        self.assertIsNone(sample["error"])
        self.assertIsNone(sample["io_error"])
        json.dumps(sample)

    def test_linux_permission_error_on_io_keeps_memory_nulls_io(self):
        write_status(self.root, 99)
        write_io(self.root, 99)
        real_read_text = Path.read_text

        def guarded_read_text(path: Path, *args, **kwargs):
            if path.name == "io":
                raise PermissionError("denied")
            return real_read_text(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", guarded_read_text):
            sample = process_probe.sample_process(
                99, proc_root=self.root, platform="linux"
            )

        self.assertTrue(sample["available"])
        self.assertTrue(sample["memory_available"])
        self.assertFalse(sample["io_available"])
        self.assertEqual(sample["rss_bytes"], 2048 * 1024)
        self.assertEqual(sample["hwm_bytes"], 4096 * 1024)
        self.assertIsNone(sample["read_bytes"])
        self.assertIsNone(sample["write_bytes"])
        self.assertEqual(sample["io_error"], "permission_denied")
        self.assertIsNone(sample["error"])

    def test_linux_missing_proc_entry_is_unavailable(self):
        sample = process_probe.sample_process(
            777, proc_root=self.root, platform="linux"
        )
        self.assertFalse(sample["available"])
        self.assertIsNone(sample["rss_bytes"])
        self.assertIsNone(sample["hwm_bytes"])
        self.assertIsNone(sample["read_bytes"])
        self.assertIsNone(sample["write_bytes"])
        self.assertEqual(sample["error"], "process_not_found")

    def test_linux_status_permission_error_is_unavailable(self):
        write_status(self.root, 88)
        with mock.patch.object(Path, "read_text", side_effect=PermissionError("no")):
            sample = process_probe.sample_process(
                88, proc_root=self.root, platform="linux"
            )
        self.assertFalse(sample["available"])
        self.assertEqual(sample["error"], "permission_denied")
        for key in ("rss_bytes", "hwm_bytes", "read_bytes", "write_bytes"):
            self.assertIsNone(sample[key])

    def test_linux_missing_memory_counters_but_io_present(self):
        directory = self.root / "55"
        directory.mkdir(parents=True)
        (directory / "status").write_text("Name:\tllama-server\nState:\tR\n", encoding="utf-8")
        write_io(self.root, 55, read_bytes=10, write_bytes=20)

        sample = process_probe.sample_process(
            55, proc_root=self.root, platform="linux"
        )
        self.assertTrue(sample["available"])
        self.assertFalse(sample["memory_available"])
        self.assertTrue(sample["io_available"])
        self.assertIsNone(sample["rss_bytes"])
        self.assertIsNone(sample["hwm_bytes"])
        self.assertEqual(sample["read_bytes"], 10)
        self.assertEqual(sample["write_bytes"], 20)
        self.assertEqual(sample["error"], "memory counters unavailable")

    def test_invalid_pids_are_guarded_without_touching_proc(self):
        for pid in (None, 0, -1, True, False, "123", 1.5, object()):
            with self.subTest(pid=pid):
                sample = process_probe.sample_process(
                    pid, proc_root=self.root, platform="linux"
                )
                self.assertFalse(sample["available"])
                self.assertIsNone(sample["pid"])
                self.assertEqual(sample["error"], "invalid pid")
                for key in ("rss_bytes", "hwm_bytes", "read_bytes", "write_bytes"):
                    self.assertIsNone(sample[key])

    def test_unsupported_platform_returns_unavailable_nulls(self):
        write_status(self.root, 123)
        for platform_name in ("darwin", "freebsd", "aix"):
            with self.subTest(platform=platform_name):
                sample = process_probe.sample_process(
                    123,
                    proc_root=self.root,
                    platform=platform_name,
                )
                self.assertFalse(sample["available"])
                self.assertFalse(sample["memory_available"])
                self.assertFalse(sample["io_available"])
                self.assertEqual(sample["platform"], platform_name)
                self.assertEqual(sample["error"], "unsupported_platform")
                for key in ("rss_bytes", "hwm_bytes", "read_bytes", "write_bytes"):
                    self.assertIsNone(sample[key])

    def test_windows_injected_memory_and_io_readers(self):
        memory = {"rss_bytes": 111, "hwm_bytes": 222, "platform": "win32"}
        io = {"read_bytes": 33, "write_bytes": 44}
        sample = process_probe.sample_process(
            900,
            platform="win32",
            windows_memory_reader=lambda pid: memory,
            windows_io_reader=lambda pid: io,
        )
        self.assertEqual(sample["platform"], "win32")
        self.assertTrue(sample["available"])
        self.assertTrue(sample["memory_available"])
        self.assertTrue(sample["io_available"])
        self.assertEqual(sample["rss_bytes"], 111)
        self.assertEqual(sample["hwm_bytes"], 222)
        self.assertEqual(sample["read_bytes"], 33)
        self.assertEqual(sample["write_bytes"], 44)
        self.assertIsNone(sample["error"])
        self.assertIsNone(sample["io_error"])

    def test_windows_without_io_reader_is_memory_only(self):
        sample = process_probe.sample_process(
            901,
            platform="win32",
            windows_memory_reader=lambda pid: (500, 900),
        )
        self.assertTrue(sample["available"])
        self.assertTrue(sample["memory_available"])
        self.assertFalse(sample["io_available"])
        self.assertEqual(sample["rss_bytes"], 500)
        self.assertEqual(sample["hwm_bytes"], 900)
        self.assertIsNone(sample["read_bytes"])
        self.assertIsNone(sample["write_bytes"])
        # Optional IO unsupported is reported without failing memory.
        self.assertEqual(sample["io_error"], "unsupported_platform")

    def test_windows_reader_exception_and_bad_payload_are_safe(self):
        def denied(pid):
            raise PermissionError("denied")

        failed = process_probe.sample_process(
            902,
            platform="win32",
            windows_memory_reader=denied,
        )
        self.assertFalse(failed["available"])
        self.assertIsNone(failed["rss_bytes"])
        self.assertEqual(failed["error"], "permission_denied")

        empty = process_probe.sample_process(
            903,
            platform="win32",
            windows_memory_reader=lambda pid: {"unexpected": True},
        )
        self.assertFalse(empty["available"])
        self.assertIsNone(empty["rss_bytes"])
        self.assertEqual(empty["error"], "memory counters unavailable")

    def test_parse_helpers_handle_malformed_and_absent_values(self):
        rss, hwm = process_probe.parse_proc_status(
            "VmRSS:\tnot-a-number kB\nVmHWM:\t-4 kB\nOther:\t5 kB\n"
        )
        self.assertIsNone(rss)
        self.assertIsNone(hwm)
        self.assertEqual(
            process_probe.parse_proc_status("VmRSS: 1 kB\nVmHWM: 2 kB\n"),
            (1024, 2048),
        )
        self.assertEqual(
            process_probe.parse_proc_io(
                "read_bytes: 9\nwrite_bytes: oops\nrchar: 100\n"
            ),
            (9, None),
        )
        self.assertEqual(process_probe.parse_proc_status(""), (None, None))
        self.assertEqual(process_probe.parse_proc_io(""), (None, None))


if __name__ == "__main__":
    unittest.main()
