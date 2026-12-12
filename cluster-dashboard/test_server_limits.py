import io
import unittest
import zipfile

import server
from server import (
    docx_text,
    ollama_bind,
    origin_allowed,
    parse_json_object,
    release_work,
    reset_work_limits_for_tests,
    try_acquire_work,
    validate_chat_messages,
)


def _docx(xml: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", xml)
    return buffer.getvalue()


class ServerLimitTests(unittest.TestCase):
    def test_ollama_defaults_to_loopback(self):
        self.assertEqual(ollama_bind({}), "127.0.0.1:11434")

    def test_ollama_refuses_every_interface(self):
        with self.assertRaises(RuntimeError):
            ollama_bind({"OLLAMA_BIND": "0.0.0.0:11434", "OLLAMA_ALLOW_REMOTE": "1"})

    def test_ollama_remote_requires_an_explicit_interface(self):
        with self.assertRaises(RuntimeError):
            ollama_bind({"OLLAMA_BIND": "192.168.250.20:11434"})
        self.assertEqual(
            ollama_bind(
                {"OLLAMA_BIND": "192.168.250.20:11434", "OLLAMA_ALLOW_REMOTE": "1"}
            ),
            "192.168.250.20:11434",
        )

    def test_origin_must_match_the_dashboard(self):
        self.assertTrue(origin_allowed(None, "127.0.0.1:8787"))
        self.assertTrue(origin_allowed("http://127.0.0.1:8787", "127.0.0.1:8787"))
        self.assertFalse(origin_allowed("http://evil.example", "127.0.0.1:8787"))

    def test_json_must_be_an_object(self):
        self.assertEqual(parse_json_object(b'{"ok": true}'), {"ok": True})
        with self.assertRaises(ValueError):
            parse_json_object(b"[1]")

    def test_chat_messages_have_a_shape_and_a_size(self):
        validate_chat_messages([{"role": "user", "content": "hi"}])
        with self.assertRaises(ValueError):
            validate_chat_messages([{"role": "tool", "content": "hi"}])
        with self.assertRaises(ValueError):
            validate_chat_messages(
                [{"role": "user", "content": "x" * (server.MAX_MESSAGE_CHARS + 1)}]
            )

    def test_docx_rejects_declared_expansion(self):
        text = docx_text(
            _docx(
                b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                b"<w:p><w:t>Hello cluster</w:t></w:p></w:document>"
            )
        )
        self.assertIn("Hello cluster", text)
        with self.assertRaises(ValueError):
            docx_text(_docx(b"A" * (server.MAX_DECOMPRESSED_BYTES + 1)))

    def test_work_slots_are_bounded(self):
        reset_work_limits_for_tests()
        self.assertTrue(try_acquire_work())
        self.assertTrue(try_acquire_work())
        self.assertFalse(try_acquire_work())
        release_work()
        release_work()


if __name__ == "__main__":
    unittest.main()
