#!/usr/bin/env python3
"""Integration tests: GGUF memory accounting through planning and admission.

Covers deployable trunk-only scheduling, coordinator-mapped embeddings,
prediction/MTP exclusion, metadata-derived KV, runtime tensor-split emission,
and the saved Qwen3.5 worker snapshot.
"""

from __future__ import annotations

import itertools
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import distributed
import gguf_inspect
import memory_accounting
import memory_admission
from gguf_inspect import runtime_tensor_split_for_layer_counts
from memory_admission import AdmissionError, validate_launch_admission
from test_gguf_inspect import pack_kv_string, pack_kv_u32, write_gguf

MIB = 1024 * 1024
WIN = "192.168.250.3:50052"
LINUX = "127.0.0.1:50053"

# Real Qwen2.5-14B-Instruct-Q4_K_M profile layer weights (MiB) where layer 0
# historically included the token embedding and layer 47 included output+norm.
_QWEN14_PROFILE_LAYERS_MIB = (
    584.0703125, 166.4140625, 166.4140625, 166.4140625, 166.4140625, 147.72265625, 149.01171875, 165.125,
    147.72265625, 149.01171875, 166.4140625, 165.125, 147.72265625, 147.72265625, 166.4140625, 147.72265625,
    147.72265625, 166.4140625, 147.72265625, 147.72265625, 166.4140625, 147.72265625, 147.72265625, 166.4140625,
    147.72265625, 147.72265625, 166.4140625, 147.72265625, 147.72265625, 166.4140625, 147.72265625, 147.72265625,
    166.4140625, 147.72265625, 147.72265625, 166.4140625, 147.72265625, 147.72265625, 166.4140625, 147.72265625,
    147.72265625, 166.4140625, 166.4140625, 166.4140625, 166.4140625, 166.4140625, 166.4140625, 775.515625,
)
QWEN14_EMBED_BYTES = int(417.65625 * MIB)
QWEN14_OUTPUT_BYTES = int(609.08203125 * MIB)
QWEN14_NORM_BYTES = int(0.01953125 * MIB)
QWEN14_TOTAL_BYTES = 8_982_142_976
QWEN14_LAYER_BYTES = [int(round(value * MIB)) for value in _QWEN14_PROFILE_LAYERS_MIB]
QWEN14_LAYER_BYTES[0] -= QWEN14_EMBED_BYTES
QWEN14_LAYER_BYTES[-1] -= QWEN14_OUTPUT_BYTES + QWEN14_NORM_BYTES

QWEN35_KVS = [
    pack_kv_string("general.architecture", "qwen35moe"),
    pack_kv_u32("qwen35moe.block_count", 41),
    pack_kv_u32("qwen35moe.context_length", 262144),
    pack_kv_u32("qwen35moe.embedding_length", 2048),
    pack_kv_u32("qwen35moe.expert_count", 256),
    pack_kv_u32("qwen35moe.expert_used_count", 8),
    pack_kv_u32("qwen35moe.attention.head_count", 16),
    pack_kv_u32("qwen35moe.attention.head_count_kv", 2),
    pack_kv_u32("qwen35moe.attention.key_length", 256),
    pack_kv_u32("qwen35moe.attention.value_length", 256),
    pack_kv_u32("qwen35moe.full_attention_interval", 4),
    pack_kv_u32("qwen35moe.nextn_predict_layers", 1),
    pack_kv_u32("qwen35moe.ssm.conv_kernel", 4),
    pack_kv_u32("qwen35moe.ssm.inner_size", 4096),
    pack_kv_u32("qwen35moe.ssm.state_size", 128),
    pack_kv_u32("qwen35moe.ssm.time_step_rank", 32),
    pack_kv_u32("qwen35moe.ssm.group_count", 16),
]


def _write_qwen14_gguf(path: Path) -> Path:
    kvs = (
        pack_kv_string("general.architecture", "qwen2")
        + pack_kv_u32("qwen2.block_count", 48)
        + pack_kv_u32("qwen2.context_length", 32768)
        + pack_kv_u32("qwen2.embedding_length", 5120)
        + pack_kv_u32("qwen2.attention.head_count", 40)
        + pack_kv_u32("qwen2.attention.head_count_kv", 8)
    )
    tensors = [
        (f"blk.{index}.attn_q.weight", [value // 4], 0)
        for index, value in enumerate(QWEN14_LAYER_BYTES)
    ]
    tensors.extend(
        [
            ("token_embd.weight", [QWEN14_EMBED_BYTES // 4], 0),
            ("output_norm.weight", [QWEN14_NORM_BYTES // 4], 0),
            ("output.weight", [QWEN14_OUTPUT_BYTES // 4], 0),
        ]
    )
    return write_gguf(
        path, kvs=kvs, kv_count=6, tensors=tensors, include_payload=False
    )


def _write_qwen35_gguf(path: Path) -> tuple[Path, dict[str, int]]:
    total_bytes = int(round(16314.469 * MIB))
    embed_bytes = int(round(208.398 * MIB))
    output_bytes = int(round(397.852 * MIB))
    norm_bytes = int(round(0.008 * MIB))
    prediction_bytes = int(round(856.357 * MIB))
    trunk_total = total_bytes - embed_bytes - output_bytes - norm_bytes - prediction_bytes
    base, remainder = divmod(trunk_total, 40)
    trunk_layers = [base] * 40
    trunk_layers[-1] += remainder
    tensors = [
        (f"blk.{index}.attn_q.weight", [value // 4], 0)
        for index, value in enumerate(trunk_layers)
    ]
    tensors.extend(
        [
            ("blk.40.nextn.eh_proj.weight", [prediction_bytes // 4], 0),
            ("token_embd.weight", [embed_bytes // 4], 0),
            ("output_norm.weight", [norm_bytes // 4], 0),
            ("output.weight", [output_bytes // 4], 0),
        ]
    )
    write_gguf(
        path,
        kvs=b"".join(QWEN35_KVS),
        kv_count=len(QWEN35_KVS),
        tensors=tensors,
        include_payload=False,
    )
    return path, {
        "total_bytes": total_bytes,
        "embed_bytes": embed_bytes,
        "output_bytes": output_bytes,
        "norm_bytes": norm_bytes,
        "prediction_bytes": prediction_bytes,
        "trunk_total": trunk_total,
        "trunk_layers": trunk_layers,
    }


def _saved_qwen14_devices() -> list[dict]:
    return [
        {
            "id": "RPC0",
            "endpoint": WIN,
            "total_mib": 2047,
            "free_mib": 1605,
            "kind": "gpu",
            "device_key": f"{WIN}|gpu",
        },
        {
            "id": "RPC1",
            "endpoint": WIN,
            "total_mib": 16269,
            "free_mib": 4321,
            "kind": "pc-cpu",
            "device_key": f"{WIN}|cpu",
        },
        {
            "id": "RPC2",
            "endpoint": LINUX,
            "total_mib": 2294,
            "free_mib": 2227,
            "kind": "server-gpu",
            "device_key": f"{LINUX}|gpu",
        },
        {
            "id": "RPC3",
            "endpoint": LINUX,
            "total_mib": 15880,
            "free_mib": 14209,
            "kind": "server-cpu",
            "device_key": f"{LINUX}|cpu",
        },
    ]


def _saved_qwen35_devices() -> list[dict]:
    return [
        {
            "id": "RPC0",
            "endpoint": WIN,
            "total_mib": 2047,
            "free_mib": 1605,
            "kind": "gpu",
            "device_key": f"{WIN}|gpu",
        },
        {
            "id": "RPC1",
            "endpoint": WIN,
            "total_mib": 16269,
            "free_mib": 4826,
            "kind": "pc-cpu",
            "device_key": f"{WIN}|cpu",
        },
        {
            "id": "RPC2",
            "endpoint": LINUX,
            "total_mib": 2294,
            "free_mib": 2223,
            "kind": "server-gpu",
            "device_key": f"{LINUX}|gpu",
        },
        {
            "id": "RPC3",
            "endpoint": LINUX,
            "total_mib": 15880,
            "free_mib": 14123.125,
            "kind": "server-cpu",
            "device_key": f"{LINUX}|cpu",
        },
    ]


class Qwen14PlanningIntegrationTests(unittest.TestCase):
    def test_qwen14_predicted_accounting_and_preview_launch_invariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_qwen14_gguf(Path(tmp) / "qwen14.gguf")
            base = _saved_qwen14_devices()
            previews = set()
            for permutation in itertools.permutations(base):
                preview = distributed.build_placement_preview(
                    path,
                    rpc_devices=[dict(row) for row in permutation],
                    mode="balanced",
                    ctx=2048,
                    coordinator_memory={
                        "available_mib": 2048,
                        "total_mib": 32768,
                        "source": "test",
                    },
                )
                self.assertTrue(preview["ok"], preview.get("error"))
                plan = preview["plan"]
                self.assertEqual(plan["n_layers"], 48)
                self.assertEqual(plan["prediction_blocks"], 0)
                self.assertAlmostEqual(plan["total_weight_mib"], 8566.039, places=3)
                self.assertAlmostEqual(plan["rpc_weight_mib"], 8148.383, places=3)
                self.assertAlmostEqual(plan["weight_mib"], 8148.383, places=3)
                self.assertAlmostEqual(
                    plan["coordinator_mapped_mib"], 417.656, places=3
                )
                self.assertEqual(plan["kv_source"], "gguf_metadata")
                self.assertAlmostEqual(plan["kv_mib"], 384.0, places=6)
                self.assertEqual(plan["runtime_layer_units"], 49)
                rows = plan["predicted_devices"]
                self.assertEqual(sum(row["layers"] for row in rows), 48)
                self.assertEqual(
                    [row["kind"] for row in rows],
                    ["gpu", "pc-cpu", "server-gpu", "server-cpu"],
                )
                repeating = [row["layers"] for row in rows]
                emitted = [int(part) for part in plan["tensor_split"].split(",")]
                self.assertEqual(
                    tuple(emitted),
                    runtime_tensor_split_for_layer_counts(repeating),
                )
                self.assertEqual(sum(emitted), 49)
                # Repeating counts/ranges are retained in rows while split is
                # the corrected runtime unit allocation.
                cursor = 0
                for row in rows:
                    self.assertEqual(row["repeating_split"], row["layers"])
                    self.assertEqual(row["layer_range"][0], cursor)
                    self.assertEqual(
                        row["layer_range"][1] - row["layer_range"][0],
                        row["layers"],
                    )
                    cursor = row["layer_range"][1]
                self.assertEqual(cursor, 48)
                previews.add(
                    (
                        tuple(
                            (
                                row["endpoint"],
                                row["kind"],
                                row["layers"],
                                tuple(row["layer_range"]),
                                row["split"],
                            )
                            for row in rows
                        ),
                        plan["tensor_split"],
                    )
                )
                if len(previews) == 1:
                    # Preview and launch planning use the same physical mapping.
                    profile = {"name": "core", "endpoints": (WIN, LINUX)}
                    with (
                        mock.patch.object(
                            distributed, "get_core_profile", return_value=profile
                        ),
                        mock.patch.object(
                            distributed, "safe_tensor_split_override", return_value=None
                        ),
                    ):
                        launch = distributed.prepare_launch_plan(
                            path,
                            {"id": "qwen14"},
                            2048,
                            "balanced",
                            rpc_targets=lambda: "",
                            refresh_rpc=lambda **_kwargs: [],
                            phone_hosts=set(),
                            joint_list_devices=lambda _rpc: [
                                dict(row) for row in permutation
                            ],
                            profile=profile,
                            coordinator_memory={
                                "available_mib": 2048,
                                "total_mib": 32768,
                                "source": "test",
                            },
                        )
                    self.assertEqual(
                        launch["placement"]["tensor_split"], plan["tensor_split"]
                    )
                    self.assertEqual(
                        [
                            (
                                row["endpoint"],
                                row["kind"],
                                row["layers"],
                                tuple(row["layer_range"]),
                                row["split"],
                            )
                            for row in launch["placement"]["predicted_devices"]
                        ],
                        list(next(iter(previews))[0]),
                    )
            self.assertEqual(len(previews), 1)

            # Admission validates the same runtime split and predicted totals.
            devices = _saved_qwen14_devices()
            plan = distributed.build_placement_preview(
                path,
                rpc_devices=devices,
                mode="balanced",
                ctx=2048,
                coordinator_memory={
                    "available_mib": 2048,
                    "total_mib": 32768,
                    "source": "test",
                },
            )["plan"]
            plan_obj, split, _ids, rows = distributed._prepare_launch_plan_rows(
                plan["predicted_devices"],
                ctx=2048,
                model_path=path,
                tensor_split=plan["tensor_split"],
                placement=plan,
                schedule_mode="balanced",
            )
            argv, command_plan = distributed._compile_launch_plan_command(
                plan_obj,
                server_binary=Path("llama-server"),
                model_path=path,
                ctx=2048,
            )
            self.assertEqual(split, plan["tensor_split"])
            self.assertEqual(command_plan.tensor_split, plan["tensor_split"])
            self.assertEqual(
                [slot.layers for slot in plan_obj.slots],
                [row["layers"] for row in plan["predicted_devices"]],
            )
            result = validate_launch_admission(
                argv=argv,
                devices=rows,
                placement=plan,
                model_path=path,
                ctx=2048,
                coordinator_memory={
                    "available_mib": 2048,
                    "total_mib": 32768,
                    "source": "test",
                },
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["kv_source"], "gguf_metadata")
            self.assertAlmostEqual(result["kv_mib"], 384.0, places=6)
            self.assertAlmostEqual(result["totals"]["model_mib"], 8566.039, places=3)
            self.assertAlmostEqual(
                result["totals"]["coordinator_mapped_mib"], 417.656, places=3
            )
            self.assertAlmostEqual(
                result["totals"]["rpc_requested_mib"], 8148.383, places=3
            )
            self.assertAlmostEqual(
                result["coordinator"]["required_mib"],
                417.65625 + 512.0 + 192.0,
                places=2,
            )
            self.assertTrue(result["coordinator"]["fits"])
            self.assertFalse(result["command"]["legacy_output_unit_unadjusted"])
            self.assertEqual(result["command"]["runtime_split"]["total_units"], 49)
            # Coordinator capacity is enforced separately from RPC budgets.
            with self.assertRaises(AdmissionError) as raised:
                validate_launch_admission(
                    argv=argv,
                    devices=rows,
                    placement=plan,
                    model_path=path,
                    ctx=2048,
                    coordinator_available_mib=600,
                )
            self.assertEqual(raised.exception.code, "capacity_deficit")
            self.assertEqual(raised.exception.deficits[0]["device_id"], "coordinator")


class Qwen35PlanningIntegrationTests(unittest.TestCase):
    def test_qwen35_saved_devices_preview_plan_and_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, sizes = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            devices = _saved_qwen35_devices()
            results = set()
            valid_plan = None
            for permutation in itertools.permutations(devices):
                preview = distributed.build_placement_preview(
                    path,
                    rpc_devices=[dict(row) for row in permutation],
                    mode="balanced",
                    ctx=2048,
                    coordinator_memory={
                        "available_mib": 4096,
                        "total_mib": 32768,
                        "source": "test",
                    },
                )
                self.assertTrue(preview["ok"], preview.get("error"))
                plan = preview["plan"]
                valid_plan = plan
                self.assertEqual(plan["n_layers"], 40)
                self.assertEqual(plan["transformer_blocks"], 40)
                self.assertEqual(plan["prediction_blocks"], 1)
                self.assertEqual(plan["prediction_layers"], [40])
                self.assertFalse(plan["load_mtp"])
                self.assertAlmostEqual(plan["total_weight_mib"], 16314.469, places=3)
                self.assertAlmostEqual(plan["weight_mib"], 15249.714, places=3)
                self.assertAlmostEqual(
                    plan["coordinator_mapped_mib"], 208.398, places=3
                )
                self.assertAlmostEqual(plan["prediction_mib"], 856.357, places=3)
                self.assertAlmostEqual(plan["kv_mib"], 102.8125, places=6)
                self.assertEqual(plan["kv_source"], "gguf_metadata")
                rows = plan["predicted_devices"]
                self.assertEqual(sum(row["layers"] for row in rows), 40)
                cursor = 0
                for row in rows:
                    self.assertEqual(row["layer_range"][0], cursor)
                    self.assertEqual(
                        row["layer_range"][1] - row["layer_range"][0],
                        row["layers"],
                    )
                    self.assertLess(row["layer_range"][1], 41)
                    cursor = row["layer_range"][1]
                self.assertEqual(cursor, 40)
                self.assertNotIn(40, [layer for row in rows for layer in range(*row["layer_range"])])
                repeating = [row["layers"] for row in rows]
                self.assertEqual(
                    tuple(int(part) for part in plan["tensor_split"].split(",")),
                    runtime_tensor_split_for_layer_counts(
                        repeating, prediction_blocks=1
                    ),
                )
                self.assertEqual(sum(int(part) for part in plan["tensor_split"].split(",")), 42)
                results.add(
                    (
                        tuple(
                            (
                                row["endpoint"],
                                row["kind"],
                                row["layers"],
                                tuple(row["layer_range"]),
                                row["split"],
                            )
                            for row in rows
                        ),
                        plan["tensor_split"],
                    )
                )
            self.assertEqual(len(results), 1)
            self.assertIsNotNone(valid_plan)

            # Build the real launch command/plan from the preview mapping and
            # admit 40 trunk ranges; prediction block 40 stays separate.
            plan_obj, split, _ids, rows = distributed._prepare_launch_plan_rows(
                valid_plan["predicted_devices"],
                ctx=2048,
                model_path=path,
                tensor_split=valid_plan["tensor_split"],
                placement=valid_plan,
                schedule_mode="balanced",
            )
            argv, command_plan = distributed._compile_launch_plan_command(
                plan_obj,
                server_binary=Path("llama-server"),
                model_path=path,
                ctx=2048,
            )
            self.assertEqual(command_plan.tensor_split, valid_plan["tensor_split"])
            result = validate_launch_admission(
                argv=argv,
                devices=rows,
                placement=valid_plan,
                model_path=path,
                ctx=2048,
                coordinator_memory={
                    "available_mib": 4096,
                    "total_mib": 32768,
                    "source": "test",
                },
            )
            self.assertTrue(result["ok"])
            self.assertEqual(
                [row["layer_range"] for row in result["devices"]],
                [row["layer_range"] for row in valid_plan["predicted_devices"]],
            )
            self.assertEqual(result["prediction"]["blocks"], 1)
            self.assertFalse(result["prediction"]["charged_to_rpc"])
            self.assertFalse(result["prediction"]["loaded"])
            self.assertEqual(
                result["prediction"]["memory_target"], "excluded_unused"
            )
            self.assertAlmostEqual(result["kv_mib"], 102.8125, places=2)
            self.assertEqual(
                result["command"]["runtime_split"]["runtime_layer_units"], 42
            )
            self.assertEqual(
                result["command"]["runtime_split"]["runtime_block_counts"],
                [row["layers"] for row in valid_plan["predicted_devices"]],
            )
            self.assertEqual(
                result["command"]["runtime_split"]["output_device"], len(rows) - 1
            )
            self.assertIn(
                len(rows) - 1,
                result["command"]["runtime_split"]["prediction_devices"],
            )
            self.assertAlmostEqual(
                result["totals"]["requested_mib"],
                result["model"]["sizes"]["rpc_weight_bytes"] / MIB,
                places=2,
            )

            # Reject 41-block (prediction folded into RPC) placements and
            # malformed ranges.
            bad_rows = [dict(row) for row in rows]
            bad_rows[-1]["layers"] = bad_rows[-1]["layers"] + 1
            bad_rows[-1]["layer_range"] = [
                bad_rows[-1]["layer_range"][0],
                bad_rows[-1]["layer_range"][0] + bad_rows[-1]["layers"],
            ]
            with self.assertRaises(AdmissionError) as raised:
                validate_launch_admission(
                    argv=argv,
                    devices=bad_rows,
                    placement={
                        **valid_plan,
                        "predicted_devices": bad_rows,
                    },
                    model_path=path,
                    ctx=2048,
                    coordinator_available_mib=4096,
                )
            self.assertEqual(raised.exception.code, "invalid_layer_placement")
            gap_rows = [dict(row) for row in rows]
            gap_rows[-1]["layer_range"] = [
                gap_rows[-1]["layer_range"][0] + 1,
                gap_rows[-1]["layer_range"][1],
            ]
            gap_rows[-1]["layers"] = (
                gap_rows[-1]["layer_range"][1] - gap_rows[-1]["layer_range"][0]
            )
            with self.assertRaises(AdmissionError) as raised:
                validate_launch_admission(
                    argv=argv,
                    devices=gap_rows,
                    placement={**valid_plan, "predicted_devices": gap_rows},
                    model_path=path,
                    ctx=2048,
                    coordinator_available_mib=4096,
                )
            self.assertEqual(raised.exception.code, "invalid_layer_placement")

    def test_qwen35_cluster_capacity_separates_embedding_and_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _sizes = _write_qwen35_gguf(Path(tmp) / "qwen35.gguf")
            devices = _saved_qwen35_devices()
            preview = distributed.build_placement_preview(
                path,
                rpc_devices=devices,
                mode="balanced",
                ctx=2048,
                coordinator_memory={
                    "available_mib": 1200,
                    "total_mib": 32768,
                    "source": "test",
                },
            )
            plan = preview["plan"]
            self.assertTrue(preview["ok"], preview.get("error"))
            self.assertTrue(preview["capacity"]["sufficient"])
            summary = memory_accounting.cluster_capacity(
                devices,
                online_endpoints={WIN, LINUX},
                kv_mib_total=plan["kv_mib"],
                model_weight_mib=plan["total_weight_mib"],
                model_sizes=plan["model_sizes"],
                coordinator_available_mib=1200,
                coordinator_total_mib=32768,
                coordinator_source="test",
            )
            self.assertAlmostEqual(summary.model_weight_mib, 16314.469, places=3)
            self.assertAlmostEqual(summary.coordinator_mapped_mib, 208.398, places=3)
            self.assertAlmostEqual(summary.prediction_mib, 856.357, places=3)
            self.assertAlmostEqual(summary.rpc_model_weight_mib, 15249.714, places=3)
            self.assertAlmostEqual(
                summary.need_mib(), 15249.714 + 102.8125, places=2
            )
            self.assertTrue(summary.sufficient_for_model())
            self.assertTrue(summary.coordinator.fits)
            too_small = memory_accounting.cluster_capacity(
                devices,
                online_endpoints={WIN, LINUX},
                kv_mib_total=plan["kv_mib"],
                model_weight_mib=plan["total_weight_mib"],
                model_sizes=plan["model_sizes"],
                coordinator_available_mib=800,
                coordinator_total_mib=32768,
                coordinator_source="test",
            )
            self.assertFalse(too_small.sufficient_for_model())
            self.assertFalse(too_small.coordinator.fits)
            data = summary.as_dict()
            self.assertAlmostEqual(data["prediction_mib"], 856.357, places=3)
            self.assertAlmostEqual(
                data["rpc_model_weight_mib"], 15249.714, places=3
            )

    def test_qwen35_legacy_bad_mapping_regression_stays_unverified(self):
        # The saved failed 3-slot launch planned Win CPU / Linux GPU / Linux
        # CPU but emitted local --device RPC0,RPC1,RPC2 and failed allocating
        # a 987.95 MiB server-GPU buffer.
        win = WIN
        linux = LINUX
        rows = []
        for endpoint, rid, kind, layers, start, split in (
            (win, "RPC1", "pc-cpu", 8, 0, 8),
            (linux, "RPC2", "server-gpu", 2, 8, 2),
            (linux, "RPC3", "server-cpu", 31, 10, 31),
        ):
            rows.append(
                {
                    "id": rid,
                    "probe_id": rid,
                    "runtime_device_id": rid,
                    "device_key": f"{endpoint}|{rid}",
                    "backend_id": f"{endpoint}|{rid}",
                    "endpoint": endpoint,
                    "kind": kind,
                    "total_mib": 16000,
                    "free_mib": 8000,
                    "layers": layers,
                    "layer_range": [start, start + layers],
                    "split": split,
                }
            )
        placement = {
            "ok": True,
            "n_layers": 41,
            "tensor_split": "8,2,31",
            "predicted_devices": [dict(row) for row in rows],
        }
        argv = [
            "llama-server",
            "--rpc",
            f"{win},{linux}",
            "--device",
            "RPC0,RPC1,RPC2",
            "--tensor-split",
            "8,2,31",
        ]
        with self.assertRaises(AdmissionError) as raised:
            validate_launch_admission(
                argv=argv,
                devices=rows,
                placement=placement,
                layer_sizes_mib=[10.0] * 41,
                kv_mib=0,
            )
        self.assertEqual(raised.exception.code, "command_device_mismatch")
        failed_log = [
            "using device RPC0 (192.168.250.3:50052) - 1605 MiB free",
            "using device RPC1 (192.168.250.3:50052) - 5453 MiB free",
            "using device RPC2 (127.0.0.1:50053) - 2229 MiB free",
            "0.01.751.099 W [ggml_backend_rpc_buffer_type_alloc_buffer] endpoint: 127.0.0.1:50053, device: 0, size: 987.95 MiB -> failed",
            "0.01.751.116 E ggml_backend_buft_alloc_buffer_n_default: failed to allocate RPC0[127.0.0.1:50053] buffer of size 1035938048",
        ]
        actual = distributed.parse_actual_allocation(failed_log, placement=placement)
        if actual is not None:
            match = distributed.placement_match(placement, actual)
            self.assertNotEqual(
                distributed.placement_verification(actual, match),
                "runtime_verified",
            )
            self.assertFalse(actual.get("layers_observed"))


if __name__ == "__main__":
    unittest.main()
