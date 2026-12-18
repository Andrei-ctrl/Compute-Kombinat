from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import envfile


class EnvFileTests(unittest.TestCase):
    def test_empty_process_value_is_filled_from_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "LLAMA_FLASH_ATTN=off\nLLAMA_NO_WARMUP=1\n",
                encoding="utf-8",
            )
            with mock.patch.object(envfile, "_LOADED", False), mock.patch.object(
                envfile, "Path", side_effect=lambda _path: root / "envfile.py"
            ), mock.patch.dict(
                os.environ,
                {"LLAMA_FLASH_ATTN": "", "LLAMA_NO_WARMUP": ""},
                clear=False,
            ):
                envfile.load_env()
                self.assertEqual(os.environ["LLAMA_FLASH_ATTN"], "off")
                self.assertEqual(os.environ["LLAMA_NO_WARMUP"], "1")

    def test_nonempty_process_value_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("LLAMA_FLASH_ATTN=off\n", encoding="utf-8")
            with mock.patch.object(envfile, "_LOADED", False), mock.patch.object(
                envfile, "Path", side_effect=lambda _path: root / "envfile.py"
            ), mock.patch.dict(
                os.environ, {"LLAMA_FLASH_ATTN": "auto"}, clear=False
            ):
                envfile.load_env()
                self.assertEqual(os.environ["LLAMA_FLASH_ATTN"], "auto")


if __name__ == "__main__":
    unittest.main()
