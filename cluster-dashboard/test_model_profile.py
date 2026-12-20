#!/usr/bin/env python3
"""Tests for model_profile.profile_gguf (synthetic tiny GGUF header)."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import model_profile


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_string(key: str, value: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", 8) + _pack_string(value)


def _pack_kv_u32(key: str, value: int) -> bytes:
    return _pack_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _pack_tensor(name: str, dims: list[int], ggml_type: int, offset: int = 0) -> bytes:
    body = _pack_string(name)
    body += struct.pack("<I", len(dims))
    for d in dims:
        body += struct.pack("<q", d)
    body += struct.pack("<I", ggml_type)
    body += struct.pack("<Q", offset)
    return body


def _write_tiny_gguf(path: Path) -> None:
    """Minimal valid GGUF v3 with 2 blocks of F32 weights + embed/output."""
    # F32 type=0, block_size=1, type_size=4
    # blk.0.attn_q.weight: 32 elems → 128 bytes
    # blk.0.ffn_down.weight: 16 elems → 64 bytes
    # blk.1.attn_q.weight: 32 elems → 128 bytes
    # token_embd.weight: 8 elems → 32 bytes
    # output.weight: 8 elems → 32 bytes
    kvs = (
        _pack_kv_string("general.architecture", "llama")
        + _pack_kv_u32("llama.block_count", 2)
        + _pack_kv_u32("llama.context_length", 2048)
        + _pack_kv_u32("llama.expert_count", 1)
        + _pack_kv_u32("general.file_type", 0)  # ALL_F32
    )
    tensors = (
        _pack_tensor("blk.0.attn_q.weight", [32], 0, 0)
        + _pack_tensor("blk.0.ffn_down.weight", [16], 0, 128)
        + _pack_tensor("blk.1.attn_q.weight", [32], 0, 192)
        + _pack_tensor("token_embd.weight", [8], 0, 320)
        + _pack_tensor("output.weight", [8], 0, 352)
    )
    header = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 5)  # tensor_count
        + struct.pack("<Q", 5)  # kv_count
        + kvs
        + tensors
    )
    # No tensor blob required for metadata-only size math.
    path.write_bytes(header)


class ModelProfileTests(unittest.TestCase):
    def test_synthetic_gguf_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            _write_tiny_gguf(path)
            profile = model_profile.profile_gguf(path)
            self.assertTrue(profile["ok"])
            self.assertIsNone(profile["error"])
            self.assertEqual(profile["architecture"], "llama")
            self.assertEqual(profile["n_layers"], 2)
            self.assertEqual(profile["ctx_train"], 2048)
            self.assertEqual(profile["moe"], False)
            self.assertEqual(profile["quant"], "F32")
            self.assertIsNotNone(profile["layer_sizes_mib"])
            self.assertEqual(len(profile["layer_sizes_mib"]), 2)
            # Embedding is coordinator CPU_Mapped memory (not layer 0); output
            # stays with the last RPC slot.
            self.assertAlmostEqual(profile["layer_sizes_mib"][0] * 1024 * 1024, 192.0, places=3)
            self.assertAlmostEqual(profile["layer_sizes_mib"][1] * 1024 * 1024, 160.0, places=3)
            self.assertAlmostEqual(profile["embed_mib"] * 1024 * 1024, 32.0, places=3)
            self.assertAlmostEqual(profile["coordinator_mapped_mib"] * 1024 * 1024, 32.0, places=3)
            self.assertAlmostEqual(profile["output_mib"] * 1024 * 1024, 32.0, places=3)
            self.assertGreater(profile["weight_mib"], 0)
            self.assertAlmostEqual(
                sum(profile["layer_sizes_mib"]) + profile["embed_mib"],
                profile["weight_mib"],
                places=9,
            )
            self.assertAlmostEqual(
                profile["rpc_weight_mib"],
                sum(profile["layer_sizes_mib"]),
                places=9,
            )
            self.assertEqual(profile["prediction_blocks"], 0)
            self.assertEqual(profile["transformer_blocks"], 2)
            self.assertIsNone(profile["kv_mib_at_2048"])
            self.assertEqual(profile["kv_source"], "unavailable")

    def test_qwen35moe_metadata_marks_moe_without_inventing_tensor_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qwen35moe.gguf"
            kvs = (
                _pack_kv_string("general.architecture", "qwen35moe")
                + _pack_kv_u32("qwen35moe.block_count", 40)
                + _pack_kv_u32("qwen35moe.context_length", 262144)
                + _pack_kv_u32("qwen35moe.expert_count", 256)
                + _pack_kv_u32("qwen35moe.expert_used_count", 8)
            )
            header = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
                      + struct.pack("<Q", 4) + kvs)
            path.write_bytes(header)
            profile = model_profile.profile_gguf(path)
            self.assertTrue(profile["ok"])
            self.assertEqual(profile["architecture"], "qwen35moe")
            self.assertEqual(profile["n_layers"], 40)
            self.assertEqual(profile["ctx_train"], 262144)
            self.assertTrue(profile["moe"])
            self.assertIsNone(profile["quant"])
            self.assertIsNone(profile["layer_sizes_mib"])
            self.assertGreater(profile["weight_mib"], 0)

    def test_missing_file(self):
        profile = model_profile.profile_gguf(Path("/nonexistent/nope.gguf"))
        self.assertFalse(profile["ok"])
        self.assertIsNone(profile["weight_mib"])
        self.assertIsNotNone(profile["error"])
        self.assertIsNone(profile["layer_sizes_mib"])

    def test_corrupt_falls_back_to_file_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.gguf"
            path.write_bytes(b"NOT_GGUF_HEADER_XXXX" + b"\x00" * 64)
            profile = model_profile.profile_gguf(path)
            self.assertTrue(profile["ok"])
            self.assertIsNotNone(profile["error"])
            self.assertIsNone(profile["architecture"])
            self.assertIsNone(profile["n_layers"])
            self.assertIsNone(profile["layer_sizes_mib"])
            self.assertIsNone(profile["quant"])
            expected = path.stat().st_size / (1024.0 * 1024.0)
            self.assertAlmostEqual(profile["weight_mib"], expected, places=6)

    def test_moe_flag_from_expert_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "moe.gguf"
            kvs = (
                _pack_kv_string("general.architecture", "qwen2moe")
                + _pack_kv_u32("qwen2moe.block_count", 1)
                + _pack_kv_u32("qwen2moe.expert_count", 8)
            )
            header = (
                b"GGUF"
                + struct.pack("<I", 3)
                + struct.pack("<Q", 0)
                + struct.pack("<Q", 3)
                + kvs
            )
            path.write_bytes(header)
            profile = model_profile.profile_gguf(path)
            self.assertTrue(profile["ok"])
            self.assertTrue(profile["moe"])
            self.assertEqual(profile["n_layers"], 1)


if __name__ == "__main__":
    unittest.main()
