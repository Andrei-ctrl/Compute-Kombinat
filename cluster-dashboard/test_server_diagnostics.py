import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import server_diagnostics


class ServerDiagnosticsTests(unittest.TestCase):
    def test_format_command_line_quotes_spaces(self):
        line = server_diagnostics.format_command_line(
            [r"C:\bin\llama-server.exe", "-m", r"D:\models\a b.gguf"]
        )
        self.assertIn('"D:\\models\\a b.gguf"', line)

    def test_collect_env_snapshot_includes_llama_keys(self):
        with mock.patch.dict(
            "os.environ",
            {"LLAMA_DEBUG": "1", "UNRELATED": "x"},
            clear=False,
        ):
            snap = server_diagnostics.collect_env_snapshot()
        self.assertEqual(snap.get("LLAMA_DEBUG"), "1")
        self.assertNotIn("UNRELATED", snap)

    def test_llama_debug_verbose_args(self):
        with mock.patch("server_diagnostics.env", return_value="1"):
            self.assertEqual(server_diagnostics.llama_debug_verbose_args(), ["-lv", "4"])
        with mock.patch("server_diagnostics.env", return_value=""):
            self.assertEqual(server_diagnostics.llama_debug_verbose_args(), [])

    def test_runtime_flags_default_to_no_extra_arguments(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(server_diagnostics.llama_runtime_args(), [])
            self.assertEqual(
                server_diagnostics.runtime_flags_snapshot(),
                {
                    "flash_attn": None,
                    "no_warmup": False,
                    "load_mode": None,
                    "safe_runtime": False,
                    "fit": None,
                    "tensor_split_override": None,
                },
            )

    def test_runtime_flags_accept_only_safe_values(self):
        with mock.patch.dict(
            "os.environ",
            {
                "LLAMA_FLASH_ATTN": "ON",
                "LLAMA_NO_WARMUP": "yes",
                "LLAMA_LOAD_MODE": " DIO ",
            },
            clear=True,
        ):
            self.assertEqual(
                server_diagnostics.llama_runtime_args(),
                ["-fa", "on", "--no-warmup", "--load-mode", "dio"],
            )
            self.assertEqual(
                server_diagnostics.runtime_flags_snapshot(),
                {
                    "flash_attn": "on",
                    "no_warmup": True,
                    "load_mode": "dio",
                    "safe_runtime": False,
                    "fit": None,
                    "tensor_split_override": None,
                },
            )

        with mock.patch.dict(
            "os.environ",
            {
                "LLAMA_FLASH_ATTN": "--rpc evil",
                "LLAMA_NO_WARMUP": "maybe",
                "LLAMA_LOAD_MODE": "mlock",
            },
            clear=True,
        ):
            self.assertEqual(server_diagnostics.llama_runtime_args(), [])
            self.assertIsNone(server_diagnostics.runtime_flags_snapshot()["load_mode"])

        for bad_mode in ("mlock", "mmap+mlock", "mmap --rpc evil", "auto --rpc evil", ""):
            with mock.patch.dict(
                "os.environ",
                {"LLAMA_LOAD_MODE": bad_mode},
                clear=True,
            ):
                self.assertEqual(server_diagnostics.llama_runtime_args(), [])
                self.assertIsNone(server_diagnostics.load_mode())
        for mode in ("auto", "none", "mmap", "dio"):
            with mock.patch.dict(
                "os.environ", {"LLAMA_LOAD_MODE": mode}, clear=True
            ):
                self.assertEqual(
                    server_diagnostics.llama_runtime_args(),
                    ["--load-mode", mode],
                )
                self.assertEqual(server_diagnostics.load_mode(), mode)

    def test_safe_runtime_overrides_unit_llama_values(self):
        with mock.patch.dict(
            "os.environ",
            {
                "COMPUTE_KOMBINAT_SAFE_RUNTIME": "1",
                "LLAMA_FLASH_ATTN": "on",
                "LLAMA_NO_WARMUP": "0",
                "LLAMA_LOAD_MODE": "mmap",
            },
            clear=True,
        ):
            self.assertEqual(
                server_diagnostics.llama_runtime_args(),
                ["-fa", "off", "--no-warmup", "--load-mode", "mmap", "--fit", "off"],
            )
            self.assertEqual(
                server_diagnostics.runtime_flags_snapshot(),
                {
                    "flash_attn": "off",
                    "no_warmup": True,
                    "load_mode": "mmap",
                    "safe_runtime": True,
                    "fit": "off",
                    "tensor_split_override": None,
                },
            )

    def test_safe_tensor_split_override_is_validated(self):
        with mock.patch.dict(
            "os.environ",
            {
                "COMPUTE_KOMBINAT_SAFE_RUNTIME": "1",
                "COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT": "4, 10, 4, 31",
            },
            clear=True,
        ):
            self.assertEqual(
                server_diagnostics.safe_tensor_split_override(), "4,10,4,31"
            )
        with mock.patch.dict(
            "os.environ",
            {
                "COMPUTE_KOMBINAT_SAFE_RUNTIME": "0",
                "COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT": "4,10,4,31",
            },
            clear=True,
        ):
            self.assertIsNone(server_diagnostics.safe_tensor_split_override())

    def test_begin_session_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            placement = {"ok": True, "tensor_split": "1,1"}
            workers = [{"endpoint": "10.0.0.1:50052", "id": "RPC0"}]
            cmd = ["llama-server.exe", "-m", "model.gguf"]
            with mock.patch.dict(
                os.environ,
                {
                    "COMPUTE_KOMBINAT_SAFE_RUNTIME": "0",
                    "LLAMA_FLASH_ATTN": "",
                    "LLAMA_NO_WARMUP": "0",
                    "LLAMA_LOAD_MODE": "",
                    "COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT": "",
                },
                clear=False,
            ):
                session = server_diagnostics.begin_session(
                    root,
                    "stories15M",
                    cmd,
                    placement,
                    workers,
                    meta={"id": "stories15M"},
                )
            self.assertTrue((session.path / "launch_command.txt").is_file())
            self.assertTrue((session.path / "env.json").is_file())
            self.assertTrue((session.path / "workers.json").is_file())
            plan = json.loads((session.path / "placement_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["placement"]["tensor_split"], "1,1")
            self.assertIn("runtime_flags", plan)
            self.assertEqual(plan["runtime_flags"]["no_warmup"], False)
            latest = (root / "diagnostics" / "latest.txt").read_text(encoding="utf-8").strip()
            self.assertEqual(latest, str(session.path))
            session.close_without_report()

    def test_finalize_exit_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "sess"
            session = server_diagnostics.DiagnosticsSession(session_dir)
            session.record_launch(
                ["a.exe"],
                {"ok": True},
                [],
            )
            for i in range(5):
                session.append_log_line(f"line {i}")
            report_path = session.finalize(
                1,
                [f"tail {i}" for i in range(250)],
                rpc_devices=[{"id": "RPC0"}],
                reason="test",
            )
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(data["exit_code"], 1)
            self.assertEqual(data["reason"], "test")
            self.assertEqual(len(data["log_tail"]), 200)
            self.assertEqual(data["rpc_devices"][0]["id"], "RPC0")
            self.assertIn("runtime_flags", data)
            report_path2 = session.finalize(2, [], reason="again")
            data2 = json.loads(report_path2.read_text(encoding="utf-8"))
            self.assertEqual(data2["exit_code"], 1)

    def test_linux_status_memory_parser_and_proc_reader(self):
        sample = (
            "Name:\tllama-server\n"
            "State:\tS (sleeping)\n"
            "VmPeak:\t 9999999 kB\n"
            "VmHWM:\t 2048 kB\n"
            "VmRSS:\t 1024 kB\n"
        )
        self.assertEqual(
            server_diagnostics._parse_linux_status_memory(sample),
            (1024 * 1024, 2048 * 1024),
        )
        rss_only = "VmRSS:\t 512 kB\n"
        self.assertEqual(
            server_diagnostics._parse_linux_status_memory(rss_only),
            (512 * 1024, 512 * 1024),
        )
        self.assertIsNone(server_diagnostics._parse_linux_status_memory("Name:\tx\n"))
        self.assertIsNone(
            server_diagnostics._parse_linux_status_memory("VmRSS: not-a-number kB\n")
        )
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            (proc / "4242").mkdir(parents=True)
            (proc / "4242" / "status").write_text(sample, encoding="utf-8")
            self.assertEqual(
                server_diagnostics._linux_process_memory_bytes(4242, proc_root=proc),
                (1024 * 1024, 2048 * 1024),
            )
            self.assertIsNone(
                server_diagnostics._linux_process_memory_bytes(9999, proc_root=proc)
            )
            self.assertIsNone(
                server_diagnostics._linux_process_memory_bytes(0, proc_root=proc)
            )

    def test_linux_memory_watch_persists_peak_working_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = server_diagnostics.DiagnosticsSession(Path(tmp) / "sess")
            with (
                mock.patch.object(server_diagnostics.sys, "platform", "linux"),
                mock.patch.object(
                    server_diagnostics,
                    "_process_memory_bytes",
                    return_value=(1024, 4096),
                ),
            ):
                session.start_memory_watch(4242)
                self.assertIsNotNone(session._mem_thread)
                report_path = session.finalize(0, [])
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(data["peak_working_set_bytes"], 4096)

    def test_unsupported_platform_memory_watch_is_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = server_diagnostics.DiagnosticsSession(Path(tmp) / "sess")
            with mock.patch.object(server_diagnostics.sys, "platform", "darwin"):
                session.start_memory_watch(4242)
                self.assertIsNone(session._mem_thread)
                session.close_without_report()

    def test_stage_durations_are_parsed_from_session_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = server_diagnostics.DiagnosticsSession(Path(tmp) / "sess")
            for line in (
                "0.00.010.000 I main: starting server",
                "0.00.060.500 I llama_model_loader: loaded meta data with 12 pairs",
                "0.00.070.000 I llama_model_loader: loading model tensors, this can take a while... (load_mode = mmap)",
                "0.02.070.000 I llama_context: constructing llama_context",
                "0.03.570.000 I llama_context:        load time =   3560.00 ms",
                "0.03.600.000 I srv  main: model loaded",
            ):
                session.append_log_line(line)
            report_path = session.finalize(0, [])
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(
                data["stage_durations_ms"],
                {
                    "metadata": 50.5,
                    "tensors": 2000.0,
                    "context": 1500.0,
                    "model_loaded": 3560.0,
                },
            )

    def test_stage_durations_handle_missing_or_legacy_markers(self):
        self.assertIsNone(server_diagnostics._summarize_stage_durations(["plain log"]))
        self.assertEqual(
            server_diagnostics._summarize_stage_durations(
                ["llama_context:        load time = 42.50 ms"]
            ),
            {
                "metadata": None,
                "tensors": None,
                "context": None,
                "model_loaded": 42.5,
            },
        )


if __name__ == "__main__":
    unittest.main()
