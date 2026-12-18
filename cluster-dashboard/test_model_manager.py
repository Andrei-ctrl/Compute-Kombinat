import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from model_manager import ModelManager


class _Response:
    status = 200

    def __init__(self, data: bytes):
        self.data = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, size=-1):
        return self.data.read(size)

    def getcode(self):
        return self.status


class ModelManagerTests(unittest.TestCase):
    def test_download_is_verified_and_activated_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = b"gguf-test" * 100
            catalog = lambda: [{
                "id": "demo", "filename": "demo.gguf", "url": "https://example/demo",
                "size_bytes": len(payload),
            }]
            manager = ModelManager(Path(tmp), catalog)
            with mock.patch("model_manager.urllib.request.urlopen", return_value=_Response(payload)):
                manager.start("demo")
                for _ in range(100):
                    if not manager.status()["running"]:
                        break
                    import time
                    time.sleep(0.005)
            state = manager.status()
            self.assertTrue(state["ok"])
            self.assertEqual(state["percent"], 100.0)
            self.assertEqual((Path(tmp) / "demo.gguf").read_bytes(), payload)
            self.assertFalse((Path(tmp) / "demo.gguf.part").exists())

    def test_unknown_model_is_rejected_before_thread_start(self):
        manager = ModelManager(Path(tempfile.mkdtemp()), lambda: [])
        with self.assertRaises(ValueError):
            manager.start("missing")


if __name__ == "__main__":
    unittest.main()
