#!/usr/bin/env python3
"""Regression tests for deterministic, order-independent placement ordering."""

from __future__ import annotations

import itertools
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core_profile
import distributed
import launch_plan as lp
from layer_split import schedule_layers
from test_gguf_inspect import pack_kv_string, pack_kv_u32, write_gguf

WIN = "192.168.250.3:50052"
LINUX = "127.0.0.1:50053"

# Real Qwen2.5-14B-Instruct-Q4_K_M GGUF layer sizes (MiB), including the
# deterministic non-layer tensor assignment used by estimate_placement:
# embedding on the first slot, output/norm/other on the last slot.
QWEN14B_LAYER_SIZES_MIB = (
    584.0703125, 166.4140625, 166.4140625, 166.4140625, 166.4140625, 147.72265625, 149.01171875, 165.125,
    147.72265625, 149.01171875, 166.4140625, 165.125, 147.72265625, 147.72265625, 166.4140625, 147.72265625,
    147.72265625, 166.4140625, 147.72265625, 147.72265625, 166.4140625, 147.72265625, 147.72265625, 166.4140625,
    147.72265625, 147.72265625, 166.4140625, 147.72265625, 147.72265625, 166.4140625, 147.72265625, 147.72265625,
    166.4140625, 147.72265625, 147.72265625, 166.4140625, 147.72265625, 147.72265625, 166.4140625, 147.72265625,
    147.72265625, 166.4140625, 166.4140625, 166.4140625, 166.4140625, 166.4140625, 166.4140625, 775.515625,
)
QWEN14B_WEIGHT_MIB = sum(QWEN14B_LAYER_SIZES_MIB)
QWEN14B_KV_MIB = 896.0


def _qwen_devices():
    """Saved four-RPC device memories (Windows PC + Linux server GPU/CPU)."""
    return [
        {
            "id": "RPC2",
            "endpoint": WIN,
            "total_mib": 2047,
            "free_mib": 1605,
            "kind": "gpu",
            "device_key": "pc|gpu",
        },
        {
            "id": "RPC3",
            "endpoint": WIN,
            "total_mib": 16269,
            "free_mib": 4321,
            "kind": "pc-cpu",
            "device_key": "pc|cpu",
        },
        {
            "id": "RPC0",
            "endpoint": LINUX,
            "total_mib": 2294,
            "free_mib": 2227,
            "kind": "server-gpu",
            "device_key": "server|gpu",
        },
        {
            "id": "RPC1",
            "endpoint": LINUX,
            "total_mib": 15880,
            "free_mib": 14209,
            "kind": "server-cpu",
            "device_key": "server|cpu",
        },
    ]


def _write_small_gguf(path: Path) -> Path:
    kvs = (
        pack_kv_string("general.architecture", "llama")
        + pack_kv_u32("llama.block_count", 8)
        + pack_kv_u32("general.file_type", 0)
    )
    tensors: list[tuple[str, list[int], int]] = []
    for index in range(8):
        width = 32 + (index % 3) * 16
        tensors.append((f"blk.{index}.attn_q.weight", [width], 0))
        tensors.append((f"blk.{index}.ffn_down.weight", [width], 0))
    tensors.extend(
        [
            ("token_embd.weight", [128], 0),
            ("output_norm.weight", [32], 0),
            ("output.weight", [128], 0),
        ]
    )
    return write_gguf(path, kvs=kvs, kv_count=3, tensors=tensors)


def _physical_rows(devices):
    return [
        (
            row["endpoint"],
            row["kind"],
            row["device_key"],
            row["layers"],
            tuple(row["layer_range"]),
            row["split"],
        )
        for row in devices
    ]


class SchedulerDeterminismTests(unittest.TestCase):
    def test_real_qwen14b_all_24_permutations_are_invariant_all_modes(self):
        base = _qwen_devices()
        for mode in ("fastest", "max_capacity", "balanced", "all_workers"):
            with self.subTest(mode=mode):
                results = set()
                for permutation in itertools.permutations(base):
                    plan = schedule_layers(
                        [dict(row) for row in permutation],
                        model_mib=QWEN14B_WEIGHT_MIB,
                        n_layers=len(QWEN14B_LAYER_SIZES_MIB),
                        layer_sizes_mib=list(QWEN14B_LAYER_SIZES_MIB),
                        mode=mode,
                        ctx=2048,
                        kv_mib=QWEN14B_KV_MIB,
                        min_devices=2,
                    )
                    self.assertTrue(plan.ok, plan.error)
                    rows = _physical_rows(plan.devices)
                    self.assertEqual(
                        plan.tensor_split,
                        ",".join(str(row["split"]) for row in plan.devices),
                    )
                    self.assertEqual(sum(row["layers"] for row in plan.devices), 48)
                    cursor = 0
                    for row in plan.devices:
                        self.assertEqual(row["layer_range"][0], cursor)
                        self.assertEqual(
                            row["layer_range"][1] - row["layer_range"][0],
                            row["layers"],
                        )
                        cursor = row["layer_range"][1]
                    self.assertEqual(cursor, 48)
                    results.add((tuple(rows), plan.tensor_split))
                self.assertEqual(len(results), 1, f"{mode} depends on input device order")
                rows, _split = next(iter(results))
                if mode in {"balanced", "max_capacity", "all_workers"}:
                    # Canonical PC-first known-good repeating split.
                    self.assertEqual([row[3] for row in rows], [1, 20, 8, 19])
                    self.assertEqual(_split, "1,20,8,19")
                if mode == "all_workers":
                    self.assertEqual(
                        {endpoint for endpoint, *_ in rows},
                        {WIN, LINUX},
                    )
                    self.assertEqual(len(rows), 4)

    def test_legacy_probe_rpc_renumbering_does_not_change_physical_assignments(self):
        # Re-enumerating the same four physical backends assigns fresh global
        # RPCn ids/device_keys in permutation order. Physical assignment must
        # still follow endpoint + stable kind, never the probe RPC index.
        base = _qwen_devices()
        results = set()
        for permutation in itertools.permutations(base):
            rows = []
            for index, original in enumerate(permutation):
                item = dict(original)
                item["id"] = f"RPC{index}"
                item["probe_id"] = f"RPC{index}"
                item["device_key"] = f"{item['endpoint']}|RPC{index}"
                rows.append(item)
            plan = schedule_layers(
                rows,
                model_mib=QWEN14B_WEIGHT_MIB,
                n_layers=len(QWEN14B_LAYER_SIZES_MIB),
                layer_sizes_mib=list(QWEN14B_LAYER_SIZES_MIB),
                mode="balanced",
                ctx=2048,
                kv_mib=QWEN14B_KV_MIB,
                min_devices=2,
            )
            self.assertTrue(plan.ok, plan.error)
            physical = tuple(
                (
                    row["endpoint"],
                    row["kind"],
                    row["layers"],
                    tuple(row["layer_range"]),
                    row["split"],
                )
                for row in plan.devices
            )
            results.add((physical, plan.tensor_split))
        self.assertEqual(len(results), 1)

    def test_core_membership_and_launch_plan_order_are_input_order_invariant(self):
        base = [
            {
                "id": "RPC0",
                "endpoint": WIN,
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "gpu",
                "device_key": "pc|gpu",
            },
            {
                "id": "RPC1",
                "endpoint": WIN,
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "pc-cpu",
                "device_key": "pc|cpu",
            },
            {
                "id": "RPC2",
                "endpoint": LINUX,
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "server-gpu",
                "device_key": "server|gpu",
            },
            {
                "id": "RPC3",
                "endpoint": LINUX,
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "server-cpu",
                "device_key": "server|cpu",
            },
        ]
        profile = core_profile.get_core_profile(
            pc_endpoint=WIN, server_endpoint=LINUX
        )
        memberships = set()
        for permutation in itertools.permutations(base):
            membership = distributed.freeze_launch_membership(
                [dict(row) for row in permutation],
                profile=profile,
                joint_ok=True,
            )
            memberships.add(
                (
                    tuple(membership["endpoints"]),
                    tuple(membership["device_keys"]),
                    tuple(row["id"] for row in membership["devices"]),
                )
            )
        self.assertEqual(len(memberships), 1)
        # Core profile endpoint order remains intact; each endpoint stays
        # contiguous and the selected rows are canonically ordered within it.
        endpoints, keys, ids = next(iter(memberships))
        self.assertEqual(endpoints, (WIN, LINUX))
        self.assertEqual(ids, ("RPC0", "RPC1", "RPC2", "RPC3"))
        self.assertEqual(
            keys,
            ("pc|gpu", "pc|cpu", "server|gpu", "server|cpu"),
        )

    def test_launch_plan_plan_placement_is_invariant_for_all_permutations(self):
        observations = []
        for index, (backend_id, endpoint, kind) in enumerate(
            (
                ("pc-gpu", WIN, "gpu"),
                ("pc-cpu", WIN, "pc-cpu"),
                ("server-gpu", LINUX, "server-gpu"),
                ("server-cpu", LINUX, "server-cpu"),
            )
        ):
            observations.append(
                lp.PlacementObservation(
                    backend_id=backend_id,
                    endpoint_id=f"ep:{endpoint}",
                    endpoint=endpoint,
                    kind=kind,
                    free_mib=8000.0,
                    total_mib=16000.0,
                    metadata={"probe_id": f"RPC{index}"},
                )
            )
        request = lp.PlacementRequest(
            model_path="/models/qwen.gguf",
            ctx=2048,
            schedule_mode="balanced",
        )
        fingerprints = set()
        for permutation in itertools.permutations(observations):
            plan = lp.plan_placement(
                request,
                permutation,
                model_weight_mib=QWEN14B_WEIGHT_MIB,
                n_layers=len(QWEN14B_LAYER_SIZES_MIB),
                layer_sizes_mib=QWEN14B_LAYER_SIZES_MIB,
                kv_mib=QWEN14B_KV_MIB,
            )
            fingerprints.add(
                (
                    plan.tensor_split,
                    tuple(
                        (slot.backend_id, slot.layers, slot.layer_range, slot.split)
                        for slot in plan.slots
                    ),
                    lp.placement_fingerprint_digest(plan),
                )
            )
        self.assertEqual(len(fingerprints), 1)


class PreviewLaunchOrderingTests(unittest.TestCase):
    def _preview_and_launch(self, path: Path, devices, profile):
        preview = distributed.build_placement_preview(
            path,
            rpc_devices=[dict(row) for row in devices],
            mode="balanced",
            ctx=2048,
        )
        self.assertTrue(preview["ok"], preview.get("error"))
        with (
            mock.patch.object(distributed, "get_core_profile", return_value=profile),
            mock.patch.object(
                distributed, "_validate_plan_admission", return_value={"ok": True}
            ),
            mock.patch.object(distributed, "_record_admission_evidence"),
            mock.patch.object(
                distributed, "safe_tensor_split_override", return_value=None
            ),
        ):
            launch = distributed.prepare_launch_plan(
                path,
                {"approx_params": None},
                2048,
                "balanced",
                rpc_targets=lambda: "",
                refresh_rpc=lambda **_kwargs: [],
                phone_hosts=set(),
                joint_list_devices=lambda _rpc: [dict(row) for row in devices],
                profile=profile,
            )
        return preview, launch

    def test_preview_and_launch_same_physical_plan_and_fingerprint_inputs(self):
        base = [
            {
                "id": "RPC2",
                "endpoint": WIN,
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "gpu",
                "device_key": f"{WIN}|gpu",
            },
            {
                "id": "RPC3",
                "endpoint": WIN,
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "pc-cpu",
                "device_key": f"{WIN}|cpu",
            },
            {
                "id": "RPC0",
                "endpoint": LINUX,
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "server-gpu",
                "device_key": f"{LINUX}|gpu",
            },
            {
                "id": "RPC1",
                "endpoint": LINUX,
                "total_mib": 16000,
                "free_mib": 12000,
                "kind": "server-cpu",
                "device_key": f"{LINUX}|cpu",
            },
        ]
        profile = {"name": "core", "endpoints": (WIN, LINUX)}
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_small_gguf(Path(tmp) / "small.gguf")
            seen = set()
            for permutation in itertools.permutations(base):
                preview, launch = self._preview_and_launch(path, permutation, profile)
                preview_rows = tuple(
                    (row["endpoint"], row["kind"], row["device_key"], row["layers"], tuple(row["layer_range"]), row["split"])
                    for row in preview["devices"]
                )
                launch_rows = tuple(
                    (row["endpoint"], row["kind"], row["device_key"], row["layers"], tuple(row["layer_range"]), row["split"])
                    for row in launch["placement"]["predicted_devices"]
                )
                self.assertEqual(preview_rows, launch_rows)
                self.assertEqual(
                    preview["plan"]["tensor_split"],
                    launch["placement"]["tensor_split"],
                )
                self.assertEqual(len(preview["fingerprint"]), 64)
                seen.add((preview["fingerprint"], preview_rows, preview["plan"]["tensor_split"]))

                plan_obj, split, _ids, _rows = distributed._prepare_launch_plan_rows(
                    launch["placement"]["predicted_devices"],
                    ctx=2048,
                    model_path=path,
                    tensor_split=launch["tensor_split"],
                    placement=launch["placement"],
                    schedule_mode="balanced",
                )
                argv, command_plan = distributed._compile_launch_plan_command(
                    plan_obj,
                    server_binary=Path("llama-server"),
                    model_path=path,
                    ctx=2048,
                )
                self.assertEqual(
                    argv[argv.index("--rpc") + 1],
                    ",".join(command_plan.rpc_endpoints),
                )
                self.assertEqual(
                    argv[argv.index("--device") + 1],
                    ",".join(command_plan.runtime_device_ids),
                )
                self.assertEqual(
                    argv[argv.index("--tensor-split") + 1],
                    launch["tensor_split"],
                )
                self.assertEqual(split, launch["placement"]["tensor_split"])
                # Launch endpoints follow the canonical placement order.
                expected_endpoints = []
                for row in launch["placement"]["predicted_devices"]:
                    if row["endpoint"] not in expected_endpoints:
                        expected_endpoints.append(row["endpoint"])
                self.assertEqual(
                    list(command_plan.rpc_endpoints), expected_endpoints
                )
                self.assertEqual(
                    command_plan.tensor_split, preview["plan"]["tensor_split"]
                )
            self.assertEqual(len(seen), 1)

    def test_preview_fingerprint_ignores_probe_rpc_renumbering(self):
        base = _qwen_devices()
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_small_gguf(Path(tmp) / "small.gguf")
            fingerprints = set()
            normalized_plans = set()
            for index_order, permutation in enumerate(itertools.permutations(base)):
                if index_order % 3:
                    continue
                rows = []
                for index, original in enumerate(permutation):
                    item = dict(original)
                    item["id"] = f"RPC{index}"
                    item["probe_id"] = f"RPC{index}"
                    item["device_key"] = f"{item['endpoint']}|RPC{index}"
                    rows.append(item)
                preview = distributed.build_placement_preview(
                    path,
                    rpc_devices=rows,
                    mode="balanced",
                    ctx=2048,
                )
                self.assertTrue(preview["ok"], preview.get("error"))
                fingerprints.add(preview["fingerprint"])
                normalized_plans.add(
                    str(
                        [
                            (
                                row["endpoint"],
                                row["kind"],
                                row["layers"],
                                row["layer_range"],
                                row["split"],
                            )
                            for row in preview["devices"]
                        ]
                    )
                )
            self.assertEqual(len(normalized_plans), 1)
            self.assertEqual(len(fingerprints), 1)


if __name__ == "__main__":
    unittest.main()
