import io
import unittest
import zipfile
from unittest import mock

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

    def test_interrupted_chat_stream_hands_partial_text_to_recovery(self):
        handler = object.__new__(server.Handler)
        handler.close_connection = False
        handler.wfile = io.BytesIO()
        handler.send_response = mock.Mock()
        handler.send_header = mock.Mock()
        handler.end_headers = mock.Mock()

        class InterruptedUpstream:
            reads = 0

            def read(self, _size):
                self.reads += 1
                if self.reads == 1:
                    return b"event"
                raise OSError("worker stream closed")

            def close(self):
                pass

        recovery_result = {
            "ok": False,
            "conversation_handoff": {
                "incomplete": True,
                "partial_assistant_text": "partial",
            },
        }
        on_error = mock.Mock(return_value=recovery_result)

        def transformed(_chunks):
            yield b'{"message":{"content":"partial"},"done":false}\n'
            for _chunk in _chunks:
                pass

        handler._stream_upstream(
            InterruptedUpstream(),
            transform=transformed,
            on_stream_error=on_error,
        )

        on_error.assert_called_once_with("worker stream closed", "partial")
        payload = handler.wfile.getvalue()
        self.assertIn(b'"partial_assistant_text": "partial"', payload)
        self.assertIn(b'"error": "generation interrupted"', payload)

    def test_chat_stream_error_calls_distributed_recovery_hook(self):
        handler = object.__new__(server.Handler)
        handler.close_connection = False
        handler.wfile = io.BytesIO()
        handler.send_response = mock.Mock()
        handler.send_header = mock.Mock()
        handler.end_headers = mock.Mock()

        class InterruptedUpstream:
            reads = 0

            def read(self, _size):
                self.reads += 1
                if self.reads == 1:
                    return (
                        b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                    )
                raise OSError("worker stream closed")

            def close(self):
                pass

        endpoint = "worker-a:50052"
        messages = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "earlier"},
        ]
        recovery_result = {
            "ok": False,
            "conversation_handoff": {
                "preserve_history": True,
                "messages": messages,
                "partial_assistant_text": "partial",
                "generation_interrupted": True,
                "incomplete": True,
                "auto_replay": False,
                "user_request_replayed": False,
                "engine_switched": False,
            },
        }
        status = {
            "ready": True,
            "healthy": True,
            "deployment": {"state": "HEALTHY"},
            "model": "fixture",
            "model_info": {},
        }

        with (
            mock.patch("server.llama_status", return_value=status),
            mock.patch("server.llama_base_url", return_value="http://llama.test"),
            mock.patch("server.quarantined_worker_endpoint", return_value=endpoint),
            mock.patch("server.recover_worker_loss", return_value=recovery_result) as recover,
            mock.patch(
                "server.urllib.request.urlopen",
                return_value=InterruptedUpstream(),
            ),
        ):
            handler._proxy_chat_llama("fixture", messages)

        recover.assert_called_once()
        kwargs = recover.call_args.kwargs
        self.assertEqual(kwargs["failed_endpoint"], endpoint)
        self.assertEqual(kwargs["loss_phase"], server.LOSS_MID_GENERATION)
        self.assertTrue(kwargs["generation_active"])
        recovered_messages = kwargs["conversation_messages"]
        self.assertEqual(recovered_messages[1:], messages[1:])
        self.assertTrue(recovered_messages[0]["content"].endswith("question"))
        self.assertEqual(kwargs["partial_assistant_text"], "partial")
        payload = handler.wfile.getvalue()
        self.assertIn(b'"auto_replay": false', payload)
        self.assertIn(b'"user_request_replayed": false', payload)
        self.assertIn(b'"partial_assistant_text": "partial"', payload)

    def test_llama_load_wires_structured_endpoint_observer(self):
        endpoints = ["127.0.0.1:50052", "cluster-server:50052"]
        rows = [
            [{"id": "RPC0", "endpoint": endpoints[0]}],
        ]
        with (
            mock.patch.object(server, "load_llama_model", return_value="loaded") as load,
            mock.patch.object(server, "port_open", side_effect=[True, False]),
            mock.patch.object(server, "_list_rpc_devices", side_effect=rows),
        ):
            server.run_job("llama_load", model="fixture", ctx=2048)
            load.assert_called_once()
            observer = load.call_args.kwargs["load_failure_observer"]
            observation = observer(endpoints)

        self.assertEqual(
            observation.source,
            server.LOAD_FAILURE_OBSERVATION_SOURCE,
        )
        self.assertEqual(observation.core_endpoints, tuple(endpoints))
        self.assertEqual(
            observation.endpoint_reachability,
            ((endpoints[0], True), (endpoints[1], False)),
        )

    def test_rpc_probe_requests_verbose_device_listing(self):
        completed = mock.Mock(returncode=0, stdout="RPC0: host (1024 MiB, 512 MiB free)\n", stderr="")
        with (
            mock.patch.object(server, "local_llama_cli", return_value=server.Path("llama-cli")),
            mock.patch.object(server, "run", return_value=completed) as run,
        ):
            rows = server._list_rpc_devices("127.0.0.1:50052")
        self.assertEqual(rows[0]["id"], "RPC0")
        args = run.call_args.args[0]
        self.assertIn("--verbose", args)
        self.assertIn("--list-devices", args)

    def test_chat_requires_ready_and_healthy_coordinator(self):
        for status in (
            {"ready": False, "healthy": True},
            {"ready": True, "healthy": False},
        ):
            with self.subTest(status=status):
                handler = object.__new__(server.Handler)
                handler._send = mock.Mock()
                with (
                    mock.patch("server.llama_status", return_value=status),
                    mock.patch(
                        "server.urllib.request.urlopen",
                        side_effect=AssertionError("unhealthy coordinator must not be used"),
                    ),
                ):
                    handler._proxy_chat_llama("model", [{"role": "user", "content": "hi"}])

                handler._send.assert_called_once()
                self.assertEqual(handler._send.call_args.args[0], 503)


class FailureClassificationTests(unittest.TestCase):
    def test_load_tensors_timeout_is_timeout_not_allocation_plan(self):
        message = (
            "llama-server did not become ready (exit None).\n"
            "load_tensors: loading model tensors, this can take a while...\n"
            "load_tensors: tensor_split = 4,4"
        )
        self.assertEqual(server._failure_category_for_error(message), "timeout")
        metadata = server.load_lifecycle.failure_metadata(
            message,
            category=server._failure_category_for_error(message),
            stage=server.load_lifecycle.STAGE_ALLOCATING_BUFFERS,
        )
        self.assertEqual(metadata["category"], "timeout")
        self.assertNotIn("placement", metadata["hint"].lower())

    def test_explicit_timeout_and_no_progress_with_load_tensors_are_timeout(self):
        for message in (
            "Load timed out after 600s.\nload_tensors: loading model tensors...",
            "no progress while loading weights\nload_tensors: loading model tensors...",
        ):
            with self.subTest(message=message):
                self.assertEqual(
                    server._failure_category_for_error(message), "timeout"
                )

    def test_load_tensors_early_termination_is_not_allocation_plan(self):
        message = (
            "llama-server did not become ready (exit 137).\n"
            "load_tensors: loading model tensors...\n"
            "load_tensors: RPC0[127.0.0.1:50052] model buffer size = 332 MiB"
        )
        category = server._failure_category_for_error(message)
        self.assertNotEqual(category, "allocation_plan")
        metadata = server.load_lifecycle.failure_metadata(message, category=category)
        self.assertNotIn("placement", metadata["hint"].lower())
        self.assertIn(metadata["hint"], server.load_lifecycle.FAILURE_HINTS.values())
        self.assertEqual(category, "load_failed")

    def test_genuine_placement_and_resource_failures_remain_classified(self):
        for message in (
            "no worker satisfies placement requirements",
            "invalid tensor_split: values do not match devices",
            "allocation plan failed validation",
            "layer split plan rejected",
        ):
            with self.subTest(message=message):
                self.assertEqual(
                    server._failure_category_for_error(message),
                    "allocation_plan",
                )
        self.assertEqual(
            server._failure_category_for_error(
                "capacity_deficit: worker memory admission failed"
            ),
            "resources",
        )
        self.assertEqual(
            server._failure_category_for_error(
                "ggml_backend_rpc_buffer_type_alloc_buffer: failed to allocate 988 MiB"
            ),
            "resources",
        )


if __name__ == "__main__":
    unittest.main()
