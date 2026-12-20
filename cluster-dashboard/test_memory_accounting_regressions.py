#!/usr/bin/env python3
"""Focused regression tests for accurate GGUF/runtime memory accounting.

Covers coordinator CPU_Mapped embedding separation, architecture-specific KV
cache formulas, Qwen3.5 prediction/MTP block exclusion, output-layer unit
tensor-split accounting, coordinator reserve checks, and legacy fallbacks.
"""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import gguf_inspect
import memory_accounting
import memory_admission
import model_profile
from memory_admission import AdmissionError, validate_launch_admission

MIB = 1024 * 1024


def _pack_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_string(key: str, value: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", 8) + _pack_string(value)


def _kv_u32(key: str, value: int) -> bytes:
    return _pack_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _tensor(name: str, dims: list[int], ggml_type: int = 0) -> bytes:
    body = _pack_string(name) + struct.pack("<I", len(dims))
    for dim in dims:
        body += struct.pack("<Q", dim)
    body += struct.pack("<I", ggml_type) + struct.pack("<Q", 0)
    return body


def _write_gguf(
    path: Path,
    *,
    kvs: list[bytes],
    tensors: list[tuple[str, list[int], int]] | None = None,
) -> Path:
    tensors = tensors or []
    header = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", len(tensors))
        + struct.pack("<Q", len(kvs))
        + b"".join(kvs)
        + b"".join(_tensor(name, dims, ggml_type) for name, dims, ggml_type in tensors)
    )
    path.write_bytes(header)
    return path


def _device(
    device_id: str,
    endpoint: str,
    *,
    total_mib: float,
    free_mib: float,
    kind: str = "gpu",
    **extra,
) -> dict:
    row = {
        "id": device_id,
        "endpoint": endpoint,
        "kind": kind,
        "total_mib": total_mib,
        "free_mib": free_mib,
    }
    row.update(extra)
    return row


def _argv(rpc: str, devices: str, split: str) -> list[str]:
    return [
        "llama-server",
        "--rpc",
        rpc,
        "--device",
        devices,
        "--tensor-split",
        split,
    ]


QWEN2_KVS = [
    _kv_string("general.architecture", "qwen2"),
    _kv_u32("qwen2.block_count", 48),
    _kv_u32("qwen2.context_length", 32768),
    _kv_u32("qwen2.embedding_length", 5120),
    _kv_u32("qwen2.attention.head_count", 40),
    _kv_u32("qwen2.attention.head_count_kv", 8),
]


def _write_qwen14_metadata_gguf(path: Path) -> Path:
    tensors: list[tuple[str, list[int], int]] = []
    for index in range(48):
        tensors.append((f"blk.{index}.attn_q.weight", [64], 0))
    tensors.extend(
        [
            ("token_embd.weight", [32], 0),
            ("output_norm.weight", [8], 0),
            ("output.weight", [32], 0),
        ]
    )
    return _write_gguf(path, kvs=QWEN2_KVS, tensors=tensors)


QWEN35_KVS = [
    _kv_string("general.architecture", "qwen35moe"),
    _kv_u32("qwen35moe.block_count", 41),
    _kv_u32("qwen35moe.context_length", 262144),
    _kv_u32("qwen35moe.embedding_length", 2048),
    _kv_u32("qwen35moe.expert_count", 256),
    _kv_u32("qwen35moe.expert_used_count", 8),
    _kv_u32("qwen35moe.attention.head_count", 16),
    _kv_u32("qwen35moe.attention.head_count_kv", 2),
    _kv_u32("qwen35moe.attention.key_length", 256),
    _kv_u32("qwen35moe.attention.value_length", 256),
    _kv_u32("qwen35moe.full_attention_interval", 4),
    _kv_u32("qwen35moe.nextn_predict_layers", 1),
    _kv_u32("qwen35moe.ssm.conv_kernel", 4),
    _kv_u32("qwen35moe.ssm.inner_size", 4096),
    _kv_u32("qwen35moe.ssm.state_size", 128),
    _kv_u32("qwen35moe.ssm.time_step_rank", 32),
    _kv_u32("qwen35moe.ssm.group_count", 16),
]


def _write_qwen35_gguf(path: Path, *, kvs: list[bytes] | None = None) -> Path:
    tensors: list[tuple[str, list[int], int]] = []
    for index in range(40):
        tensors.append((f"blk.{index}.attn_q.weight", [64], 0))
    # Entire prediction/MTP block 40 has regular block tensors plus nextn.
    tensors.extend(
        [
            ("blk.40.attn_q.weight", [128], 0),
            ("blk.40.ffn_down_exps.weight", [64], 0),
            ("blk.40.nextn.eh_proj.weight", [64], 0),
            ("blk.40.nextn.shared_head_norm.weight", [32], 0),
            ("token_embd.weight", [32], 0),
            ("output_norm.weight", [8], 0),
            ("output.weight", [32], 0),
        ]
    )
    return _write_gguf(path, kvs=QWEN35_KVS if kvs is None else kvs, tensors=tensors)


def _qwen14_model_mapping() -> dict:
    total_bytes = 8_982_142_976
    embed_bytes = int(417.65625 * MIB)
    output_bytes = int(609.08203125 * MIB)
    norm_bytes = int(0.01953125 * MIB)
    layer_total = total_bytes - embed_bytes - output_bytes - norm_bytes
    base, remainder = divmod(layer_total, 48)
    layers = [base] * 48
    layers[-1] += remainder
    return {
        "ok": True,
        "architecture": "qwen2",
        "n_layers": 48,
        "transformer_blocks": 48,
        "prediction_blocks": 0,
        "prediction_layers": [],
        "layer_bytes": layers,
        "layer_sizes_mib": [value / MIB for value in layers],
        "embedding_bytes": embed_bytes,
        "output_bytes": output_bytes,
        "norm_bytes": norm_bytes,
        "other_bytes": 0,
        "layer_expert_bytes": [0] * 48,
        "metadata": {
            "general.architecture": "qwen2",
            "qwen2.block_count": 48,
            "qwen2.context_length": 32768,
            "qwen2.embedding_length": 5120,
            "qwen2.attention.head_count": 40,
            "qwen2.attention.head_count_kv": 8,
        },
    }


class Qwen14BAccountingTests(unittest.TestCase):
    def test_predicted_buffers_match_observed_qwen14b_totals(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=2047,
                free_mib=1605,
                kind="gpu",
                layers=1,
                split=1,
                layer_range=[0, 1],
            ),
            _device(
                "RPC1",
                "10.0.0.2:50052",
                total_mib=16269,
                free_mib=4440,
                kind="pc-cpu",
                layers=21,
                split=21,
                layer_range=[1, 22],
            ),
            _device(
                "RPC2",
                "127.0.0.1:50053",
                total_mib=2294,
                free_mib=2223,
                kind="server-gpu",
                layers=8,
                split=8,
                layer_range=[22, 30],
            ),
            _device(
                "RPC3",
                "127.0.0.1:50053",
                total_mib=15880,
                free_mib=14303,
                kind="server-cpu",
                layers=18,
                split=19,
                layer_range=[30, 48],
            ),
        ]
        # Corrected split [1,21,8,19] sums to 49 runtime units (48 repeating
        # blocks + output layer); block counts are [1,21,8,18].
        placement = {"tensor_split": "1,21,8,19", "predicted_devices": rows}
        argv = _argv(
            "10.0.0.1:50052,10.0.0.2:50052,127.0.0.1:50053",
            "RPC0,RPC1,RPC2,RPC3",
            "1,21,8,19",
        )
        result = validate_launch_admission(
            argv=argv,
            devices=rows,
            placement=placement,
            gguf_info=_qwen14_model_mapping(),
            ctx=2048,
            coordinator_available_mib=2048,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["kv_source"], "gguf_metadata")
        self.assertAlmostEqual(result["kv_mib"], 384.0, places=3)
        self.assertAlmostEqual(result["totals"]["model_mib"], 8566.039, places=3)
        self.assertAlmostEqual(
            result["totals"]["coordinator_mapped_mib"], 417.656, places=3
        )
        self.assertAlmostEqual(
            result["totals"]["rpc_requested_mib"], 8148.383, places=3
        )
        # Observed Qwen14B: CPU_Mapped 417.66 MiB, KV 384 MiB and RPC model
        # buffers summing to 8148.39 MiB.
        self.assertAlmostEqual(
            result["coordinator"]["coordinator_mapped_mib"], 417.66, delta=0.05
        )
        self.assertAlmostEqual(
            result["totals"]["rpc_requested_mib"], 8148.39, delta=0.05
        )
        self.assertEqual(result["coordinator"]["fits"], True)
        self.assertAlmostEqual(
            result["coordinator"]["required_mib"], 417.65625 + 512.0 + 192.0, places=2
        )
        # First RPC device is charged only its repeating layer(s), never the
        # 417.66 MiB embedding tensor.
        first = result["devices"][0]
        self.assertEqual(first["layer_range"], [0, 1])
        self.assertAlmostEqual(
            first["requested_mib"],
            result["model"]["sizes"]["layer_bytes"][0] / MIB,
            places=2,
        )
        self.assertLess(first["requested_mib"], 200.0)
        self.assertAlmostEqual(first["non_layer_requested_mib"], 0.0, places=3)
        self.assertFalse(result["command"]["legacy_output_unit_unadjusted"])
        self.assertEqual(
            result["command"]["runtime_split"]["total_units"], 49
        )

    def test_legacy_repeating_layer_split_is_flagged_and_corrected_help(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=4000,
                free_mib=3000,
                layers=1,
                split=1,
                layer_range=[0, 1],
            ),
            _device(
                "RPC1",
                "10.0.0.2:50052",
                total_mib=4000,
                free_mib=3000,
                layers=1,
                split=1,
                layer_range=[1, 2],
            ),
        ]
        placement = {"tensor_split": "1,1", "predicted_devices": rows}
        result = validate_launch_admission(
            argv=_argv("10.0.0.1:50052,10.0.0.2:50052", "RPC0,RPC1", "1,1"),
            devices=rows,
            placement=placement,
            layer_sizes_mib=[10, 10],
            embedding_bytes=4 * MIB,
            output_bytes=6 * MIB,
            norm_bytes=1 * MIB,
            kv_mib=0,
            coordinator_available_mib=1024,
        )
        self.assertTrue(result["ok"])
        self.assertTrue(result["command"]["legacy_output_unit_unadjusted"])
        self.assertEqual(result["command"]["expected_runtime_tensor_split"], "1,2")
        self.assertAlmostEqual(result["devices"][0]["requested_mib"], 10.0, places=2)
        self.assertAlmostEqual(result["devices"][1]["requested_mib"], 17.0, places=2)
        self.assertAlmostEqual(result["coordinator"]["coordinator_mapped_mib"], 4.0, places=2)


class Qwen35PredictionAndKVTests(unittest.TestCase):
    def test_qwen35_40_plus_prediction_block_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            info = gguf_inspect.inspect_gguf(path)
            self.assertTrue(info.ok, info.error)
            self.assertEqual(info.n_layers, 41)
            self.assertEqual(info.transformer_blocks, 40)
            self.assertEqual(info.prediction_blocks, 1)
            self.assertEqual(info.prediction_layers, (40,))
            # Entire block 40 is prediction/MTP and excluded from deployable
            # trunk layer bytes.
            self.assertEqual(info.prediction_bytes, (128 + 64 + 64 + 32) * 4)
            self.assertEqual(info.deployable_layer_count, 40)
            self.assertEqual(info.deployable_layer_bytes, info.layer_bytes[:40])
            table = info.size_table
            self.assertEqual(table.n_layers, 40)
            self.assertEqual(table.prediction_blocks, 1)
            self.assertEqual(table.prediction_bytes, info.prediction_bytes)
            self.assertEqual(table.rpc_weight_bytes, info.rpc_weight_bytes)
            self.assertEqual(table.total_bytes, info.total_bytes)
            self.assertEqual(
                sum(table.layer_bytes)
                + table.prediction_bytes
                + table.coordinator_mapped_bytes
                + table.output_bytes
                + table.norm_bytes
                + table.other_bytes,
                table.total_bytes,
            )
            kv = info.estimate_kv_cache(2048)
            self.assertTrue(kv.ok, kv.error)
            self.assertEqual(kv.attention_layers, 10)
            self.assertEqual(kv.recurrent_layers, 30)
            self.assertAlmostEqual(kv.attention_kv_mib, 40.0, places=6)
            self.assertAlmostEqual(kv.recurrent_state_mib, 62.8125, places=6)
            self.assertAlmostEqual(kv.total_mib, 102.8125, places=6)

            profile = model_profile.profile_gguf(path, ctx=2048)
            self.assertTrue(profile["ok"], profile["error"])
            self.assertEqual(profile["n_layers"], 41)
            self.assertEqual(profile["transformer_blocks"], 40)
            self.assertEqual(profile["prediction_blocks"], 1)
            self.assertEqual(len(profile["layer_sizes_mib"]), 40)
            self.assertAlmostEqual(profile["prediction_mib"], info.prediction_bytes / MIB, places=6)
            self.assertAlmostEqual(profile["kv_mib"], 102.8125, places=6)
            self.assertAlmostEqual(
                sum(profile["layer_sizes_mib"])
                + profile["embed_mib"]
                + profile["prediction_mib"],
                profile["weight_mib"],
                places=6,
            )

    def test_qwen35_three_device_candidate_admits_with_40_trunk_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            rows = [
                _device(
                    "RPC1",
                    "192.168.250.3:50052",
                    total_mib=16269,
                    free_mib=4826,
                    kind="pc-cpu",
                    layers=7,
                    split=7,
                    layer_range=[0, 7],
                ),
                _device(
                    "RPC2",
                    "127.0.0.1:50053",
                    total_mib=2294,
                    free_mib=2223,
                    kind="server-gpu",
                    layers=2,
                    split=2,
                    layer_range=[7, 9],
                ),
                _device(
                    "RPC3",
                    "127.0.0.1:50053",
                    total_mib=15880,
                    free_mib=14123.125,
                    kind="server-cpu",
                    layers=31,
                    split=31,
                    layer_range=[9, 40],
                ),
            ]
            placement = {"tensor_split": "7,2,31", "predicted_devices": rows}
            result = validate_launch_admission(
                argv=_argv(
                    "192.168.250.3:50052,127.0.0.1:50053",
                    "RPC1,RPC2,RPC3",
                    "7,2,31",
                ),
                devices=rows,
                placement=placement,
                model_path=path,
                ctx=2048,
                coordinator_available_mib=2048,
            )
            self.assertTrue(result["ok"])
            self.assertEqual(
                [row["layer_range"] for row in result["devices"]],
                [[0, 7], [7, 9], [9, 40]],
            )
            self.assertEqual(result["prediction"]["blocks"], 1)
            self.assertEqual(result["prediction"]["charged_to_rpc"], False)
            self.assertFalse(result["prediction"]["loaded"])
            self.assertAlmostEqual(result["kv_mib"], 102.8125, places=2)
            self.assertEqual(result["command"]["runtime_split"]["runtime_layer_units"], 42)
            self.assertEqual(
                result["command"]["expected_runtime_tensor_split"], "7,2,33"
            )
            self.assertTrue(result["command"]["legacy_output_unit_unadjusted"])
            self.assertAlmostEqual(
                result["totals"]["requested_mib"],
                result["model"]["sizes"]["rpc_weight_bytes"] / MIB,
                places=2,
            )

            # Corrected split includes prediction + output units on the last
            # device and is accepted without the legacy warning.
            corrected_rows = [dict(row) for row in rows]
            corrected_rows[0]["split"] = 7
            corrected_rows[1]["split"] = 2
            corrected_rows[2]["split"] = 33
            corrected = validate_launch_admission(
                argv=_argv(
                    "192.168.250.3:50052,127.0.0.1:50053",
                    "RPC1,RPC2,RPC3",
                    "7,2,33",
                ),
                devices=corrected_rows,
                placement={"tensor_split": "7,2,33", "predicted_devices": corrected_rows},
                model_path=path,
                ctx=2048,
                coordinator_available_mib=2048,
            )
            self.assertTrue(corrected["ok"])
            self.assertFalse(corrected["command"]["legacy_output_unit_unadjusted"])
            split_meta = corrected["command"]["runtime_split"]
            self.assertEqual(split_meta["runtime_block_counts"], [7, 2, 31])
            self.assertEqual(split_meta["prediction_devices"], [2])
            self.assertEqual(split_meta["output_device"], 2)

    def test_load_mtp_charges_prediction_to_coordinator_not_rpc(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            rows = [
                _device(
                    "RPC0",
                    "10.0.0.1:50052",
                    total_mib=16000,
                    free_mib=12000,
                    kind="extra-cpu",
                    layers=40,
                    split=40,
                    layer_range=[0, 40],
                )
            ]
            placement = {"tensor_split": "40", "predicted_devices": rows}
            result = validate_launch_admission(
                argv=_argv("10.0.0.1:50052", "RPC0", "40"),
                devices=rows,
                placement=placement,
                model_path=path,
                ctx=2048,
                load_mtp=True,
                coordinator_available_mib=4096,
            )
            self.assertTrue(result["ok"])
            self.assertTrue(result["prediction"]["loaded"])
            self.assertEqual(
                result["prediction"]["memory_target"], "coordinator_draft"
            )
            self.assertAlmostEqual(
                result["coordinator"]["draft_model_mib"],
                result["prediction"]["mib"],
                places=2,
            )
            self.assertAlmostEqual(
                result["totals"]["requested_mib"],
                result["model"]["sizes"]["rpc_weight_bytes"] / MIB,
                places=2,
            )
            with self.assertRaises(AdmissionError) as raised:
                validate_launch_admission(
                    argv=_argv("10.0.0.1:50052", "RPC0", "40"),
                    devices=rows,
                    placement=placement,
                    model_path=path,
                    ctx=2048,
                    load_mtp=True,
                    coordinator_available_mib=600,
                )
            self.assertEqual(raised.exception.code, "capacity_deficit")
            self.assertEqual(raised.exception.deficits[0]["device_id"], "coordinator")


class KVFallbackAndMalformedTests(unittest.TestCase):
    def test_dense_missing_metadata_uses_legacy_fallback_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_gguf(
                Path(tmp) / "no-kv-meta.gguf",
                kvs=[
                    _kv_string("general.architecture", "llama"),
                    _kv_u32("llama.block_count", 2),
                ],
                tensors=[
                    ("blk.0.attn_q.weight", [8], 0),
                    ("blk.1.attn_q.weight", [8], 0),
                    ("token_embd.weight", [8], 0),
                    ("output.weight", [8], 0),
                ],
            )
            info = gguf_inspect.inspect_gguf(path)
            self.assertTrue(info.ok, info.error)
            est = info.estimate_kv_cache(2048)
            self.assertFalse(est.ok)
            self.assertEqual(est.reason, "missing_metadata")
            self.assertFalse(est.hybrid)
            rows = [
                _device(
                    "RPC0",
                    "10.0.0.1:50052",
                    total_mib=4000,
                    free_mib=3000,
                    layers=2,
                    split=2,
                    layer_range=[0, 2],
                )
            ]
            result = validate_launch_admission(
                argv=_argv("10.0.0.1:50052", "RPC0", "2"),
                devices=rows,
                placement={"tensor_split": "2", "predicted_devices": rows},
                model_path=path,
                ctx=2048,
                approx_params=None,
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["kv_source"], "legacy_fallback")
            self.assertAlmostEqual(
                result["kv_mib"], memory_admission.estimate_kv_mib(2048, None), places=6
            )
            self.assertFalse(result["kv_cache"]["ok"])
            self.assertEqual(result["kv_cache"]["reason"], "missing_metadata")

    def test_hybrid_missing_metadata_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_kvs = [
                _kv_string("general.architecture", "qwen35moe"),
                _kv_u32("qwen35moe.block_count", 41),
                _kv_u32("qwen35moe.embedding_length", 2048),
                _kv_u32("qwen35moe.nextn_predict_layers", 1),
                _kv_u32("qwen35moe.attention.head_count", 16),
                _kv_u32("qwen35moe.attention.head_count_kv", 2),
                _kv_u32("qwen35moe.attention.key_length", 256),
                _kv_u32("qwen35moe.attention.value_length", 256),
            ]
            path = _write_qwen35_gguf(Path(tmp) / "qwen35-missing.gguf", kvs=missing_kvs)
            info = gguf_inspect.inspect_gguf(path)
            self.assertTrue(info.ok, info.error)
            est = info.estimate_kv_cache(2048)
            self.assertFalse(est.ok)
            self.assertTrue(est.hybrid)
            self.assertEqual(est.reason, "missing_metadata")
            self.assertTrue(est.missing_fields)
            rows = [
                _device(
                    "RPC0",
                    "10.0.0.1:50052",
                    total_mib=4000,
                    free_mib=3000,
                    layers=40,
                    split=40,
                    layer_range=[0, 40],
                )
            ]
            with self.assertRaises(AdmissionError) as raised:
                validate_launch_admission(
                    argv=_argv("10.0.0.1:50052", "RPC0", "40"),
                    devices=rows,
                    placement={"tensor_split": "40", "predicted_devices": rows},
                    model_path=path,
                    ctx=2048,
                )
            self.assertEqual(raised.exception.code, "invalid_kv_metadata")
            self.assertIn("hybrid", str(raised.exception).lower())

    def test_malformed_metadata_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_kvs = [
                _kv_string("general.architecture", "qwen2"),
                _kv_u32("qwen2.block_count", 1),
                _kv_u32("qwen2.embedding_length", 128),
                _kv_u32("qwen2.attention.head_count", 0),
                _kv_u32("qwen2.attention.head_count_kv", 1),
            ]
            path = _write_gguf(
                Path(tmp) / "bad.gguf",
                kvs=bad_kvs,
                tensors=[
                    ("blk.0.attn_q.weight", [8], 0),
                    ("token_embd.weight", [8], 0),
                ],
            )
            info = gguf_inspect.inspect_gguf(path)
            self.assertFalse(info.ok)
            rows = [
                _device(
                    "RPC0",
                    "10.0.0.1:50052",
                    total_mib=4000,
                    free_mib=3000,
                    layers=1,
                    split=1,
                    layer_range=[0, 1],
                )
            ]
            with self.assertRaises(AdmissionError) as raised:
                validate_launch_admission(
                    argv=_argv("10.0.0.1:50052", "RPC0", "1"),
                    devices=rows,
                    placement={"tensor_split": "1", "predicted_devices": rows},
                    model_path=path,
                    ctx=2048,
                )
            self.assertEqual(raised.exception.code, "invalid_gguf")


class CoordinatorAndReserveAccountingTests(unittest.TestCase):
    def test_model_weight_partition_and_coordinator_capacity(self):
        qwen14 = _qwen14_model_mapping()
        partition = memory_accounting.split_model_weight_memory(qwen14)
        self.assertAlmostEqual(partition.total_mib, 8566.039, places=3)
        self.assertAlmostEqual(partition.coordinator_mapped_mib, 417.656, places=3)
        self.assertAlmostEqual(partition.rpc_total_mib, 8148.383, places=3)
        self.assertEqual(partition.prediction_mib, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            path = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            info = gguf_inspect.inspect_gguf(path)
            q35 = memory_accounting.split_model_weight_memory(info)
            self.assertAlmostEqual(q35.coordinator_mapped_mib, info.embedding_bytes / MIB, places=6)
            self.assertAlmostEqual(q35.prediction_mib, info.prediction_bytes / MIB, places=6)
            self.assertAlmostEqual(
                q35.coordinator_mapped_mib + q35.prediction_mib + q35.rpc_total_mib,
                q35.total_mib,
                places=6,
            )
            self.assertEqual(q35.n_layers, 40)

        account = memory_accounting.coordinator_memory_requirement(
            partition.coordinator_mapped_mib,
            available_mib=1200,
            os_reserve_mib=512,
            compute_output_buffers_mib=192,
        )
        self.assertAlmostEqual(account.required_mib, 417.65625 + 512 + 192, places=3)
        self.assertTrue(account.capacity_checked)
        self.assertTrue(account.fits)
        self.assertAlmostEqual(account.deficit_mib, 0.0, places=3)

        too_small = memory_accounting.coordinator_memory_requirement(
            partition.coordinator_mapped_mib,
            available_mib=700,
            os_reserve_mib=512,
            compute_output_buffers_mib=192,
        )
        self.assertFalse(too_small.fits)
        self.assertGreater(too_small.deficit_mib, 0)

    def test_coordinator_mapped_weights_not_double_charged_in_cluster_summary(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=16000,
                free_mib=9900,
                kind="extra-cpu",
            )
        ]
        qwen14 = _qwen14_model_mapping()
        # RPC allocatable = 9900 - 512 - 192 - 128 = 9068 MiB; RPC weights are
        # 8148.383 MiB, so embedding must not also be charged to RPC.
        no_coord = memory_accounting.cluster_capacity(
            rows,
            online_endpoints={"10.0.0.1:50052"},
            model_weight_mib=8566.0390625,
            kv_mib_total=384,
            model_sizes=qwen14,
            coordinator_available_mib=600,  # too small for 417.66 + 704 reserve
        )
        self.assertFalse(no_coord.sufficient_for_model())
        self.assertFalse(no_coord.coordinator.fits)
        self.assertAlmostEqual(no_coord.need_mib(), 8148.383 + 384, places=2)
        self.assertAlmostEqual(no_coord.rpc_model_weight_mib, 8148.383, places=2)
        summary = no_coord.as_dict()
        self.assertFalse(summary["sufficient_for_model"])
        self.assertAlmostEqual(summary["coordinator"]["coordinator_mapped_mib"], 417.656, places=2)
        self.assertEqual(summary["coordinator"]["capacity_checked"], True)

        fits = memory_accounting.cluster_capacity(
            rows,
            online_endpoints={"10.0.0.1:50052"},
            model_weight_mib=8566.0390625,
            kv_mib_total=384,
            model_sizes=qwen14,
            coordinator_available_mib=2048,
        )
        self.assertTrue(fits.sufficient_for_model())
        self.assertTrue(fits.coordinator.fits)

    def test_admission_coordinator_failure_and_reserve_reconciliation(self):
        rows = [
            _device(
                "RPC0",
                "10.0.0.1:50052",
                total_mib=4000,
                free_mib=3000,
                layers=1,
                split=1,
                layer_range=[0, 1],
            )
        ]
        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=_argv("10.0.0.1:50052", "RPC0", "1"),
                devices=rows,
                placement={"tensor_split": "1", "predicted_devices": rows},
                layer_sizes_mib=[10],
                embedding_bytes=100 * MIB,
                output_bytes=5 * MIB,
                kv_mib=11,
                coordinator_available_mib=600,
            )
        self.assertEqual(raised.exception.code, "capacity_deficit")
        deficit = raised.exception.deficits[0]
        self.assertEqual(deficit["device_id"], "coordinator")
        self.assertAlmostEqual(deficit["deficit_mib"], 100 + 512 + 192 - 600, places=2)

        result = validate_launch_admission(
            argv=_argv("10.0.0.1:50052", "RPC0", "1"),
            devices=rows,
            placement={"tensor_split": "1", "predicted_devices": rows},
            layer_sizes_mib=[10],
            embedding_bytes=100 * MIB,
            output_bytes=5 * MIB,
            kv_mib=11,
            coordinator_available_mib=900,
        )
        self.assertTrue(result["ok"])
        device = result["devices"][0]
        self.assertAlmostEqual(device["requested_mib"], 15.0, places=2)
        # Reconciles with memory_accounting.reserve_breakdown and admission's
        # recomputed per-device budget (free - reserves).
        expected_reserves = memory_accounting.reserve_breakdown("gpu", kv_mib=11)
        self.assertAlmostEqual(device["reserves_mib"]["safety_reserve_mib"], expected_reserves.safety_reserve_mib, places=2)
        self.assertAlmostEqual(device["reserves_mib"]["compute_buffers_mib"], expected_reserves.compute_buffers_mib, places=2)
        self.assertAlmostEqual(device["reserves_mib"]["rpc_overhead_mib"], expected_reserves.rpc_overhead_mib, places=2)
        self.assertAlmostEqual(
            device["usable_mib"],
            3000 - (expected_reserves.safety_reserve_mib + 11 + expected_reserves.compute_buffers_mib + expected_reserves.rpc_overhead_mib),
            places=2,
        )


if __name__ == "__main__":
    unittest.main()
