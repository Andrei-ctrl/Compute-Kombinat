#!/usr/bin/env python3
"""Fail-closed GGUF-aware memory admission controller.

The controller validates the *final* llama-server command/placement before a
process is spawned:

* exact per-device weight bytes are derived from actual GGUF tensor sizes and
  the concrete trunk layer ranges assigned to each ordered device slot;
* token embeddings are accounted as coordinator ``CPU_Mapped`` memory (with
  OS/worker reserve and compute/output buffers) instead of being charged to the
  first RPC device; prediction/MTP blocks are tracked separately (excluded when
  ``load_mtp`` is false) and never folded into the last RPC slot;
* KV/state cache uses architecture-specific GGUF metadata when available and
  falls back to the legacy placeholder only for dense models with absent
  metadata; hybrid missing metadata fails closed rather than fabricating;
* per-device usable budgets are recomputed from reported free/total memory
  after OS/application safety reserves, KV cache share, compute buffers and
  RPC overhead; unified/shared mobile pools are counted once; runtime
  tensor-split accounting includes the output-layer unit;
* ``--rpc``, ``--device`` and ``--tensor-split`` in the final argv must agree
  with the ordered device snapshot and placement;
* malformed/invalid model metadata fails closed.

No sizes are fabricated.  Tests may supply an explicit ``ModelSizeTable`` (or
``layer_bytes``/``layer_sizes_mib``/``tensor_sizes``) instead of a GGUF file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import shlex
from typing import Any

import launch_plan as _launch_plan
import mobile_rpc_policy
import mobile_runtime
import mobile_telemetry
import mobile_policy
from gguf_inspect import (
    GGUFInfo,
    ModelSizeTable,
    assign_runtime_layer_units,
    estimate_kv_cache,
    inspect_gguf,
    runtime_tensor_split_text,
    size_table_from_explicit,
    size_table_from_tensor_sizes,
)
from layer_split import (
    COMPUTE_BUFFER_MIB,
    RPC_OVERHEAD_MIB,
    classify,
    safety_margin_mib,
)
from memory_accounting import (
    CoordinatorMemoryAccount,
    coordinator_memory_requirement,
)

MIB = 1024.0 * 1024.0
SCHEMA_VERSION = 1

# Legacy approximate estimator retained only when GGUF KV metadata is absent
# (or for explicit test size tables without metadata).  When GGUF metadata is
# available, estimate_kv_cache() computes architecture-specific KV/state bytes.
def estimate_kv_mib(ctx: int | None, approx_params: int | None = None) -> float:
    if ctx is None:
        return 0.0
    params = approx_params or 1_000_000_000
    try:
        scale = max(0.02, float(params) / 1_000_000_000)
        return max(0.0, (float(ctx) / 2048.0) * 64.0 * scale)
    except (TypeError, ValueError):
        return max(0.0, (float(ctx) / 2048.0) * 64.0)


class AdmissionError(ValueError):
    """Structured fail-closed admission rejection."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "admission_rejected",
        deficits: Sequence[Mapping[str, Any]] | None = None,
        evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.deficits = [dict(row) for row in (deficits or [])]
        self.evidence = dict(evidence or {})

    @property
    def deficit_mib(self) -> float:
        return sum(float(row.get("deficit_mib") or 0) for row in self.deficits)

    @property
    def suggested_reduction(self) -> list[dict[str, Any]]:
        return [
            dict(row.get("suggested_reduction") or {})
            for row in self.deficits
            if row.get("suggested_reduction")
        ]

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ok": False,
            "schema": SCHEMA_VERSION,
            "code": self.code,
            "error": str(self),
            "deficit_mib": round(self.deficit_mib, 3),
            "deficits": [dict(row) for row in self.deficits],
        }
        if self.evidence:
            data["evidence"] = dict(self.evidence)
        return data

    to_dict = as_dict
    as_dict_evidence = as_dict


# Alternate names for callers.
CapacityDeficitError = AdmissionError
MemoryAdmissionError = AdmissionError


def _normalize_endpoint(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        return text.lower()
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{int(port)}"


def _fmt_mib(value: float) -> str:
    rounded = round(float(value), 1)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.1f}"


def _as_positive_float(value: Any, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdmissionError(f"{label} must be numeric", code="invalid_command")
    number = float(value)
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        condition = ">= 0" if allow_zero else "> 0"
        raise AdmissionError(f"{label} must be finite and {condition}", code="invalid_command")
    return number


def _parse_split_values(raw: Any, *, label: str) -> list[float]:
    if isinstance(raw, (list, tuple)):
        parts = [str(part).strip() for part in raw]
    else:
        text = str(raw or "").strip()
        if not text:
            raise AdmissionError(f"{label} is empty", code="invalid_command")
        parts = [part.strip() for part in text.split(",")]
    if not parts or any(not part for part in parts):
        raise AdmissionError(f"invalid {label}: {raw!r}", code="invalid_command")
    values: list[float] = []
    for part in parts:
        try:
            number = float(part)
        except ValueError as exc:
            raise AdmissionError(
                f"invalid {label} value {part!r}", code="invalid_command"
            ) from exc
        if not math.isfinite(number) or number <= 0:
            raise AdmissionError(
                f"{label} values must be finite and > 0 (got {part!r})",
                code="invalid_command",
            )
        values.append(number)
    return values


def _parse_csv_text(raw: Any, *, label: str) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        raise AdmissionError(f"{label} is empty", code="invalid_command")
    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise AdmissionError(f"invalid {label}: {raw!r}", code="invalid_command")
    return parts


def _argv_flags(argv: Sequence[Any]) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    tokens = [str(token) for token in argv]
    for flag in ("--rpc", "--device", "--tensor-split"):
        found: list[str] = []
        for index, token in enumerate(tokens):
            if token == flag:
                if index + 1 >= len(tokens):
                    raise AdmissionError(
                        f"argv flag {flag} is missing its value",
                        code="invalid_command",
                    )
                found.append(tokens[index + 1])
        values[flag] = found
    return values


def _splits_equivalent(left: Sequence[float], right: Sequence[float]) -> bool:
    if len(left) != len(right) or not left:
        return False
    left_sum = sum(left)
    right_sum = sum(right)
    if left_sum <= 0 or right_sum <= 0:
        return False
    return all(
        abs((a / left_sum) - (b / right_sum)) < 1e-3
        for a, b in zip(left, right)
    )


def _runtime_block_counts_for_compare(
    split_values: Sequence[float],
    n_layers: int | None,
    include_output_layer: bool,
    prediction_blocks: int = 0,
) -> list[int] | None:
    """Translate a tensor-split to repeating-block counts for comparison.

    Corrected llama.cpp tensor-splits include the output-layer unit (sum
    ``n_layers + 1`` for integer counts); legacy scheduler splits carry only
    repeating layer counts (sum ``n_layers``) and are compared as-is.
    """
    if not include_output_layer or not n_layers or int(n_layers) <= 0:
        return None
    layers = int(n_layers)
    extra = int(prediction_blocks) + (1 if include_output_layer else 0)
    all_integers = all(float(part).is_integer() for part in split_values)
    if all_integers:
        total = int(sum(split_values))
        if total == layers:
            return [int(part) for part in split_values]
        if extra <= 0:
            return None
        try:
            allocation = assign_runtime_layer_units(
                split_values,
                layers,
                include_output_layer=include_output_layer,
                prediction_blocks=int(prediction_blocks),
            )
        except ValueError:
            return None
        return [int(count) for count in allocation.block_counts]
    if extra <= 0:
        return None
    try:
        allocation = assign_runtime_layer_units(
            split_values,
            layers,
            include_output_layer=include_output_layer,
            prediction_blocks=int(prediction_blocks),
        )
    except ValueError:
        return None
    return [int(count) for count in allocation.block_counts]


def _row_split_value(row: Mapping[str, Any]) -> float | None:
    for key in ("split", "layers"):
        value = row.get(key)
        if value is None or value == "" or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number > 0:
            return number
    return None


def _row_layer_range(row: Mapping[str, Any]) -> tuple[int, int] | None:
    raw = row.get("layer_range")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            start = int(raw[0])
            end = int(raw[1])
        except (TypeError, ValueError):
            return None
        return start, end
    return None


def _resolve_model_sizes(
    *,
    model_path: str | Path | None,
    gguf_info: GGUFInfo | Mapping[str, Any] | None,
    model_sizes: ModelSizeTable | Mapping[str, Any] | None,
    layer_bytes: Sequence[int | float] | None,
    layer_sizes_mib: Sequence[int | float] | None,
    tensor_sizes: Mapping[str, int | float] | None,
    tensor_size_units: str,
    embedding_bytes: int | None,
    output_bytes: int | None,
    norm_bytes: int | None,
    other_bytes: int | None,
    allow_missing_model: bool,
    strict_data: bool,
) -> tuple[ModelSizeTable | None, dict[str, Any], Any]:
    evidence: dict[str, Any] = {"source": None}
    kv_context: Any = None

    def apply_overrides(table: ModelSizeTable) -> ModelSizeTable:
        return table.with_non_layer(
            embedding_bytes=embedding_bytes,
            output_bytes=output_bytes,
            norm_bytes=norm_bytes,
            other_bytes=other_bytes,
        )

    explicit_layers = layer_bytes is not None or layer_sizes_mib is not None or tensor_sizes is not None
    if explicit_layers:
        if layer_bytes is not None and layer_sizes_mib is not None:
            raise AdmissionError(
                "provide either layer_bytes or layer_sizes_mib, not both",
                code="invalid_model_sizes",
            )
        try:
            if tensor_sizes is not None:
                table = size_table_from_tensor_sizes(
                    tensor_sizes, units=tensor_size_units
                )
                if layer_bytes is not None or layer_sizes_mib is not None:
                    raise ValueError(
                        "tensor_sizes cannot be combined with layer_bytes/layer_sizes_mib"
                    )
            else:
                table = size_table_from_explicit(
                    layer_bytes=layer_bytes,
                    layer_sizes_mib=layer_sizes_mib,
                    embedding_bytes=embedding_bytes or 0,
                    output_bytes=output_bytes or 0,
                    norm_bytes=norm_bytes or 0,
                    other_bytes=other_bytes or 0,
                )
            table = apply_overrides(table)
        except (TypeError, ValueError) as exc:
            raise AdmissionError(
                f"invalid explicit model size table: {exc}",
                code="invalid_model_sizes",
            ) from exc
        evidence = {"source": table.source, "sizes": table.as_dict()}
    elif model_sizes is not None:
        try:
            if isinstance(model_sizes, ModelSizeTable):
                table = model_sizes
            elif isinstance(model_sizes, Mapping):
                mapping_layer_bytes = model_sizes.get("layer_bytes")
                mapping_layer_sizes = model_sizes.get("layer_sizes_mib")
                if mapping_layer_bytes is not None:
                    mapping_layer_sizes = None
                elif mapping_layer_sizes is not None:
                    mapping_layer_bytes = None
                table = size_table_from_explicit(
                    layer_bytes=mapping_layer_bytes,
                    layer_sizes_mib=mapping_layer_sizes,
                    n_layers=model_sizes.get("n_layers") if mapping_layer_bytes is None and mapping_layer_sizes is None else None,
                    embedding_bytes=int(model_sizes.get("embedding_bytes") or 0),
                    output_bytes=int(model_sizes.get("output_bytes") or 0),
                    norm_bytes=int(model_sizes.get("norm_bytes") or 0),
                    other_bytes=int(model_sizes.get("other_bytes") or 0),
                    moe=model_sizes.get("moe"),
                    architecture=model_sizes.get("architecture"),
                    expert_bytes=int(model_sizes.get("expert_bytes") or 0),
                    prediction_bytes=int(model_sizes.get("prediction_bytes") or 0),
                    prediction_layers=model_sizes.get("prediction_layers"),
                    prediction_blocks=int(model_sizes.get("prediction_blocks") or 0),
                    transformer_blocks=model_sizes.get("transformer_blocks"),
                    source=str(model_sizes.get("source") or "explicit"),
                )
            else:
                raise TypeError("model_sizes must be ModelSizeTable or mapping")
            table = apply_overrides(table)
        except (TypeError, ValueError) as exc:
            raise AdmissionError(
                f"invalid model size table: {exc}",
                code="invalid_model_sizes",
            ) from exc
        evidence = {"source": table.source, "sizes": table.as_dict()}
    elif gguf_info is not None:
        if isinstance(gguf_info, GGUFInfo):
            info = gguf_info
        elif isinstance(gguf_info, Mapping):
            if not gguf_info.get("ok", True):
                raise AdmissionError(
                    f"invalid or malformed GGUF model: {gguf_info.get('error') or 'inspection failed'}",
                    code="invalid_gguf",
                    evidence={"gguf": dict(gguf_info)},
                )
            try:
                raw_pred_layers = gguf_info.get("prediction_layers") or ()
                raw_pred_blocks = int(gguf_info.get("prediction_blocks") or 0)
                raw_pred_bytes = int(gguf_info.get("prediction_bytes") or 0)
                raw_layer_bytes = gguf_info.get("layer_bytes")
                raw_layer_sizes_mib = gguf_info.get("layer_sizes_mib")
                raw_transformer_blocks = gguf_info.get(
                    "transformer_blocks",
                    gguf_info.get("deployable_layer_count"),
                )
                raw_n_layers = gguf_info.get("n_layers")
                expected_trunk_layers: int | None = None
                if isinstance(raw_transformer_blocks, int) and not isinstance(
                    raw_transformer_blocks, bool
                ):
                    expected_trunk_layers = int(raw_transformer_blocks)
                elif (
                    isinstance(raw_n_layers, int)
                    and not isinstance(raw_n_layers, bool)
                    and raw_pred_blocks > 0
                ):
                    expected_trunk_layers = max(0, int(raw_n_layers) - raw_pred_blocks)

                def _split_prediction_layers(
                    values: list[Any],
                    *,
                    scale: float = 1.0,
                ) -> tuple[list[Any], int]:
                    pred_indices = sorted(
                        {
                            int(index)
                            for index in raw_pred_layers
                            if 0 <= int(index) < len(values)
                        }
                    )
                    if not pred_indices and raw_pred_blocks:
                        count = min(raw_pred_blocks, len(values))
                        pred_indices = list(
                            range(len(values) - count, len(values))
                        )
                    pred_set = set(pred_indices)
                    extracted = int(
                        round(
                            sum(float(values[index]) for index in pred_indices)
                            * scale
                        )
                    )
                    return (
                        [
                            value
                            for index, value in enumerate(values)
                            if index not in pred_set
                        ],
                        extracted,
                    )

                if raw_layer_bytes is not None:
                    raw_layers = [int(value) for value in raw_layer_bytes]
                    should_strip = bool(
                        raw_pred_blocks
                        and (
                            expected_trunk_layers is None
                            or len(raw_layers) > expected_trunk_layers
                        )
                    )
                    if should_strip:
                        raw_layers, calc_pred_bytes = _split_prediction_layers(
                            raw_layers
                        )
                        if not raw_pred_bytes:
                            raw_pred_bytes = calc_pred_bytes
                        raw_layer_bytes = raw_layers
                elif raw_layer_sizes_mib is not None:
                    raw_layers_mib = [float(value) for value in raw_layer_sizes_mib]
                    should_strip = bool(
                        raw_pred_blocks
                        and (
                            expected_trunk_layers is None
                            or len(raw_layers_mib) > expected_trunk_layers
                        )
                    )
                    if should_strip:
                        raw_layers_mib, calc_pred_bytes = _split_prediction_layers(
                            raw_layers_mib, scale=MIB
                        )
                        if not raw_pred_bytes:
                            raw_pred_bytes = calc_pred_bytes
                        raw_layer_sizes_mib = raw_layers_mib
                table = size_table_from_explicit(
                    layer_bytes=raw_layer_bytes,
                    layer_sizes_mib=raw_layer_sizes_mib
                    if not raw_layer_bytes
                    else None,
                    n_layers=(
                        gguf_info.get("n_layers")
                        if not raw_layer_bytes and not raw_layer_sizes_mib
                        else None
                    ),
                    embedding_bytes=int(gguf_info.get("embedding_bytes") or 0),
                    output_bytes=int(gguf_info.get("output_bytes") or 0),
                    norm_bytes=int(gguf_info.get("norm_bytes") or 0),
                    other_bytes=int(gguf_info.get("other_bytes") or 0),
                    moe=gguf_info.get("moe"),
                    architecture=gguf_info.get("architecture"),
                    expert_bytes=int(sum(gguf_info.get("layer_expert_bytes") or [])),
                    source="gguf",
                    prediction_bytes=raw_pred_bytes,
                    prediction_layers=raw_pred_layers,
                    prediction_blocks=raw_pred_blocks,
                    transformer_blocks=gguf_info.get("transformer_blocks"),
                )
            except (TypeError, ValueError) as exc:
                raise AdmissionError(
                    f"invalid GGUF size table: {exc}",
                    code="invalid_gguf",
                    evidence={"gguf": dict(gguf_info)},
                ) from exc
            table = apply_overrides(table)
            kv_context = dict(gguf_info)
            evidence = {"source": "gguf", "sizes": table.as_dict()}
            info = None
        else:
            raise AdmissionError(
                "gguf_info must be GGUFInfo or mapping", code="invalid_model_sizes"
            )
        if info is not None:
            if not info.ok:
                raise AdmissionError(
                    f"invalid or malformed GGUF model {info.path!r}: {info.error}",
                    code="invalid_gguf",
                    evidence={"gguf": info.as_dict()},
                )
            if strict_data and info.data_truncated:
                raise AdmissionError(
                    f"invalid or malformed GGUF model {info.path!r}: tensor payload truncated",
                    code="invalid_gguf",
                    evidence={"gguf": info.as_dict()},
                )
            table = info.size_table
            if table is None:
                raise AdmissionError(
                    f"invalid GGUF model {info.path!r}: no tensor size table",
                    code="invalid_gguf",
                    evidence={"gguf": info.as_dict()},
                )
            table = apply_overrides(table)
            kv_context = info
            evidence = {"source": "gguf", "sizes": table.as_dict(), "gguf": info.as_dict()}
    elif model_path is not None:
        path = Path(model_path)
        if not path.is_file():
            if allow_missing_model:
                return None, {
                    "source": "unavailable",
                    "path": str(path),
                    "reason": "model file not found (legacy compatibility mode)",
                }, None
            raise AdmissionError(
                f"Memory admission rejected launch: model file is unavailable: {path}",
                code="model_unavailable",
                evidence={"model_path": str(path)},
            )
        info = inspect_gguf(path)
        if not info.ok:
            raise AdmissionError(
                f"Memory admission rejected launch: invalid or malformed GGUF model "
                f"{str(path)!r}: {info.error}",
                code="invalid_gguf",
                evidence={"gguf": info.as_dict()},
            )
        if strict_data and info.data_truncated:
            raise AdmissionError(
                f"Memory admission rejected launch: GGUF tensor payload is truncated "
                f"for {str(path)!r}",
                code="invalid_gguf",
                evidence={"gguf": info.as_dict()},
            )
        table = info.size_table
        if table is None:
            raise AdmissionError(
                f"Memory admission rejected launch: GGUF model {str(path)!r} has no "
                "tensor size metadata",
                code="invalid_gguf",
                evidence={"gguf": info.as_dict()},
            )
        table = apply_overrides(table)
        kv_context = info
        evidence = {"source": "gguf", "sizes": table.as_dict(), "gguf": info.as_dict()}
    else:
        if allow_missing_model:
            return None, {"source": "unavailable", "reason": "no model path supplied"}, None
        raise AdmissionError(
            "Memory admission rejected launch: model metadata is required "
            "(provide model_path, gguf_info, or explicit size table).",
            code="model_metadata_missing",
        )

    if table is None or table.total_bytes <= 0:
        raise AdmissionError(
            "Memory admission rejected launch: model metadata declares zero tensor bytes.",
            code="invalid_model_sizes",
            evidence=evidence,
        )
    if kv_context is None:
        if gguf_info is not None:
            kv_context = gguf_info
        elif model_path is not None:
            candidate_path = Path(model_path)
            if candidate_path.is_file():
                info = inspect_gguf(candidate_path)
                if not info.ok:
                    raise AdmissionError(
                        f"Memory admission rejected launch: invalid or malformed GGUF model "
                        f"{str(candidate_path)!r}: {info.error}",
                        code="invalid_gguf",
                        evidence={"gguf": info.as_dict()},
                    )
                if strict_data and info.data_truncated:
                    raise AdmissionError(
                        f"Memory admission rejected launch: GGUF tensor payload is truncated "
                        f"for {str(candidate_path)!r}",
                        code="invalid_gguf",
                        evidence={"gguf": info.as_dict()},
                    )
                kv_context = info
    return table, evidence, kv_context


def _resolve_device_rows(
    devices: Sequence[Mapping[str, Any]] | None,
    placement: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if devices is not None:
        rows = [dict(row) for row in devices if isinstance(row, Mapping)]
        source = "devices"
    elif isinstance(placement, Mapping):
        raw = placement.get("predicted_devices") or placement.get("devices") or []
        rows = [dict(row) for row in raw if isinstance(row, Mapping)]
        source = "placement"
    else:
        rows = []
        source = "none"
    if isinstance(placement, Mapping) and source == "devices" and rows:
        # Fill missing memory/placement fields from matching placement rows,
        # matching persistent keys first and never collapsing same literal id
        # from different endpoints.
        placement_rows = placement.get("predicted_devices") or placement.get("devices") or []
        by_key: dict[str, dict[str, Any]] = {}
        by_id_endpoint: dict[tuple[str, str], list[dict[str, Any]]] = {}
        by_endpoint: dict[str, list[dict[str, Any]]] = {}
        for raw in placement_rows:
            if not isinstance(raw, Mapping):
                continue
            item = dict(raw)
            endpoint = _normalize_endpoint(item.get("endpoint"))
            key = str(
                item.get("device_key")
                or item.get("persistent_device_key")
                or item.get("backend_id")
                or ""
            ).strip()
            if key:
                by_key[key] = item
            rid = str(item.get("id") or "").strip().casefold()
            if endpoint and rid:
                by_id_endpoint.setdefault((endpoint, rid), []).append(item)
            if endpoint:
                by_endpoint.setdefault(endpoint, []).append(item)
        merged: list[dict[str, Any]] = []
        for row in rows:
            endpoint = _normalize_endpoint(row.get("endpoint"))
            key = str(
                row.get("device_key")
                or row.get("persistent_device_key")
                or row.get("backend_id")
                or ""
            ).strip()
            candidate = by_key.get(key) if key else None
            if candidate is None:
                rid = str(row.get("id") or "").strip().casefold()
                matches = by_id_endpoint.get((endpoint, rid)) or [] if rid else []
                if len(matches) == 1:
                    candidate = matches[0]
            if candidate is None:
                matches = by_endpoint.get(endpoint) or []
                if len(matches) == 1 and not key:
                    candidate = matches[0]
            if candidate is not None:
                combined = dict(candidate)
                combined.update(row)
                merged.append(combined)
            else:
                merged.append(row)
        rows = merged
    return rows


def _resolve_command(
    *,
    argv: Sequence[Any] | None,
    placement: Mapping[str, Any] | None,
    rows: list[dict[str, Any]],
    tensor_split: Any,
    rpc: str | None,
    device_ids: Sequence[str] | None,
    model_n_layers: int | None = None,
    include_output_layer: bool = False,
    prediction_blocks: int = 0,
) -> dict[str, Any]:
    command: dict[str, Any] = {
        "argv": [str(token) for token in argv] if argv is not None else None,
        "source": "argv" if argv is not None else "placement",
    }
    if argv is not None:
        flags = _argv_flags(argv)
        for flag in ("--rpc", "--device", "--tensor-split"):
            values = flags[flag]
            if len(values) != 1:
                raise AdmissionError(
                    f"final command must contain exactly one {flag} flag "
                    f"(found {len(values)})",
                    code="invalid_command",
                )
        rpc_text = flags["--rpc"][0]
        device_text = flags["--device"][0]
        split_text = flags["--tensor-split"][0]
        command["rpc_text"] = rpc_text
        command["device_text"] = device_text
        command["tensor_split_text"] = split_text
    else:
        if tensor_split is None and isinstance(placement, Mapping):
            tensor_split = placement.get("tensor_split")
        if tensor_split is not None:
            split_text = str(tensor_split).strip()
        else:
            row_split_parts = []
            for row in rows:
                value = row.get("split")
                if value is None or value == "":
                    value = row.get("layers")
                if value is None or value == "":
                    value = 1
                row_split_parts.append(str(value))
            split_text = ",".join(row_split_parts) if rows else ""
        if rpc is not None:
            rpc_text = str(rpc).strip()
        elif isinstance(placement, Mapping) and placement.get("rpc"):
            rpc_text = str(placement.get("rpc")).strip()
        else:
            endpoints: list[str] = []
            for row in rows:
                endpoint = _normalize_endpoint(row.get("endpoint"))
                if endpoint and endpoint not in endpoints:
                    endpoints.append(endpoint)
            rpc_text = ",".join(endpoints)
        if device_ids is not None:
            command["device_text"] = ",".join(str(item) for item in device_ids)
        else:
            command["device_text"] = ",".join(
                str(row.get("id") or f"RPC{index}") for index, row in enumerate(rows)
            )
        command["rpc_text"] = rpc_text
        command["tensor_split_text"] = split_text

    rpc_parts = _parse_csv_text(command["rpc_text"], label="--rpc")
    rpc_norm = [_normalize_endpoint(part) for part in rpc_parts]
    if any(not part for part in rpc_norm):
        raise AdmissionError("--rpc contains an empty endpoint", code="invalid_command")
    if len(set(rpc_norm)) != len(rpc_norm):
        raise AdmissionError(
            f"--rpc contains duplicate endpoint(s): {rpc_norm}",
            code="invalid_command",
        )
    device_parts = _parse_csv_text(command["device_text"], label="--device")
    if len(set(part.upper() for part in device_parts)) != len(device_parts):
        raise AdmissionError(
            f"--device contains duplicate device id(s): {device_parts}",
            code="invalid_command",
        )
    split_text = command["tensor_split_text"]
    split_values = _parse_split_values(split_text, label="--tensor-split")
    command["rpc"] = rpc_norm
    command["device_ids"] = device_parts
    command["tensor_split_values"] = split_values
    command["tensor_split_text"] = ",".join(
        str(int(part)) if float(part).is_integer() else str(part)
        for part in split_values
    )

    row_count = len(rows)
    if row_count == 0:
        raise AdmissionError(
            "cannot validate launch admission without ordered device rows",
            code="invalid_placement",
        )
    if len(device_parts) != row_count:
        raise AdmissionError(
            f"Memory admission rejected launch: --device cardinality "
            f"{len(device_parts)} does not match ordered device count {row_count}.",
            code="command_device_mismatch",
            evidence={"command": command, "device_count": row_count},
        )
    if len(split_values) != row_count:
        raise AdmissionError(
            f"Memory admission rejected launch: --tensor-split cardinality "
            f"{len(split_values)} does not match ordered device count {row_count}.",
            code="tensor_split_cardinality",
            evidence={"command": command, "device_count": row_count},
        )

    expected_endpoints: list[str] = []
    for index, row in enumerate(rows):
        endpoint = _normalize_endpoint(row.get("endpoint"))
        if not endpoint:
            raise AdmissionError(
                f"ordered device slot {index} is missing an endpoint",
                code="invalid_placement",
                evidence={"command": command, "slot": index},
            )
        if endpoint not in expected_endpoints:
            expected_endpoints.append(endpoint)
    if rpc_norm != expected_endpoints:
        raise AdmissionError(
            "Memory admission rejected launch: --rpc endpoint order does not match "
            f"ordered device slots (command={rpc_norm}, placement={expected_endpoints}).",
            code="command_device_mismatch",
            evidence={
                "command": command,
                "expected_rpc": expected_endpoints,
            },
        )

    row_ids = [
        str(row.get("runtime_device_id") or row.get("id") or "").strip()
        for row in rows
    ]
    row_keys = [
        str(
            row.get("device_key")
            or row.get("persistent_device_key")
            or row.get("backend_id")
            or ""
        ).strip()
        for row in rows
    ]
    if any(not rid for rid in row_ids):
        raise AdmissionError(
            "Memory admission rejected launch: ordered device slot is missing its "
            "resolved runtime device id.",
            code="invalid_placement",
            evidence={"command": command, "placement_device_ids": row_ids},
        )
    for rid in row_ids:
        if not _launch_plan._valid_runtime_device_id(rid):
            raise AdmissionError(
                "Memory admission rejected launch: device slot id "
                f"{rid!r} is not a global RPCk runtime id.",
                code="invalid_placement",
                evidence={"command": command, "placement_device_ids": row_ids},
            )
    if len({rid.upper() for rid in row_ids}) != len(row_ids):
        raise AdmissionError(
            "Memory admission rejected launch: duplicate resolved runtime device "
            f"id(s): {row_ids}.",
            code="invalid_placement",
            evidence={"command": command, "placement_device_ids": row_ids},
        )
    if isinstance(placement, Mapping):
        placement_rids = placement.get("runtime_device_ids")
        if isinstance(placement_rids, (list, tuple)) and placement_rids:
            if [str(item) for item in placement_rids] != row_ids:
                raise AdmissionError(
                    "Memory admission rejected launch: ordered device rows disagree "
                    "with placement runtime_device_ids.",
                    code="command_device_mismatch",
                    evidence={
                        "command": command,
                        "placement_device_ids": row_ids,
                        "placement_runtime_device_ids": [str(item) for item in placement_rids],
                    },
                )
        placement_keys = placement.get("device_keys")
        if isinstance(placement_keys, (list, tuple)) and placement_keys:
            if [str(item) for item in placement_keys] != row_keys:
                raise AdmissionError(
                    "Memory admission rejected launch: ordered device rows disagree "
                    "with placement persistent device_keys.",
                    code="command_device_mismatch",
                    evidence={
                        "command": command,
                        "placement_device_keys": row_keys,
                        "placement_expected_device_keys": [str(item) for item in placement_keys],
                    },
                )
        enumeration = placement.get("device_enumeration")
        placement_rpc = placement.get("rpc_endpoints")
        if (
            isinstance(enumeration, (list, tuple))
            and enumeration
            and isinstance(placement_rpc, (list, tuple))
            and placement_rpc
        ):
            try:
                resolution = _launch_plan.resolve_rpc_device_ids(
                    [dict(row) for row in rows],
                    [dict(item) for item in enumeration if isinstance(item, Mapping)],
                    [str(item) for item in placement_rpc],
                )
            except _launch_plan.PlanValidationError as exc:
                raise AdmissionError(
                    "Memory admission rejected launch: placement device mapping "
                    f"could not be resolved against complete enumeration: {exc}",
                    code="command_device_mismatch",
                    evidence={"command": command, "placement_device_ids": row_ids},
                ) from exc
            if tuple(row_ids) != resolution.runtime_device_ids or tuple(row_keys) != resolution.device_keys:
                raise AdmissionError(
                    "Memory admission rejected launch: device rows do not match "
                    "resolved complete-enumeration runtime mapping.",
                    code="command_device_mismatch",
                    evidence={
                        "command": command,
                        "placement_device_ids": row_ids,
                        "resolved_runtime_device_ids": list(resolution.runtime_device_ids),
                    },
                )
    device_upper = [part.upper() for part in device_parts]
    row_ids_upper = [rid.upper() for rid in row_ids]
    if device_upper != row_ids_upper:
        raise AdmissionError(
            "Memory admission rejected launch: --device order/ids do not match "
            "resolved runtime device ids "
            f"(command={device_parts}, resolved={row_ids}).",
            code="command_device_mismatch",
            evidence={
                "command": command,
                "placement_device_ids": row_ids,
            },
        )
    command["renumbered"] = False
    command["device_keys"] = row_keys

    row_split_values: list[float] = []
    for index, row in enumerate(rows):
        value = _row_split_value(row)
        if value is None:
            row_split_values = []
            break
        row_split_values.append(value)
    if row_split_values:
        row_match = _splits_equivalent(split_values, row_split_values)
        if not row_match:
            command_blocks = _runtime_block_counts_for_compare(
                split_values,
                model_n_layers,
                include_output_layer,
                prediction_blocks=prediction_blocks,
            )
            if command_blocks is not None:
                row_match = _splits_equivalent(
                    [float(value) for value in command_blocks], row_split_values
                )
        if not row_match:
            raise AdmissionError(
                "Memory admission rejected launch: --tensor-split "
                f"{command['tensor_split_text']} does not match placement split "
                f"{row_split_values}.",
                code="tensor_split_mismatch",
                evidence={
                    "command": command,
                    "placement_split": row_split_values,
                },
            )
    placement_split = None
    if isinstance(placement, Mapping) and placement.get("tensor_split"):
        placement_split = _parse_split_values(
            placement.get("tensor_split"), label="placement tensor_split"
        )
    if placement_split is not None:
        split_match = len(placement_split) == len(split_values) and _splits_equivalent(
            split_values, placement_split
        )
        if not split_match and len(placement_split) == len(split_values):
            command_blocks = _runtime_block_counts_for_compare(
                split_values,
                model_n_layers,
                include_output_layer,
                prediction_blocks=prediction_blocks,
            )
            placement_blocks = _runtime_block_counts_for_compare(
                placement_split,
                model_n_layers,
                include_output_layer,
                prediction_blocks=prediction_blocks,
            )
            if command_blocks is not None and placement_blocks is not None:
                split_match = _splits_equivalent(
                    [float(value) for value in command_blocks],
                    [float(value) for value in placement_blocks],
                )
        if not split_match:
            raise AdmissionError(
                "Memory admission rejected launch: --tensor-split "
                f"{command['tensor_split_text']} does not match placement tensor_split "
                f"{placement.get('tensor_split')}.",
                code="tensor_split_mismatch",
                evidence={
                    "command": command,
                    "placement_split": placement_split,
                },
            )
    return command


def _resolve_layer_ranges(
    rows: list[dict[str, Any]],
    split_values: Sequence[float],
    *,
    n_layers: int | None,
    placement: Mapping[str, Any] | None,
    include_output_layer: bool = False,
    prediction_blocks: int = 0,
) -> tuple[list[tuple[int, int]], int, str, dict[str, Any]]:
    explicit_ranges = [_row_layer_range(row) for row in rows]
    has_any_range = any(item is not None for item in explicit_ranges)
    if has_any_range and not all(item is not None for item in explicit_ranges):
        raise AdmissionError(
            "Memory admission rejected launch: only some device rows have layer_range.",
            code="invalid_layer_placement",
        )

    all_integers = all(float(part).is_integer() for part in split_values)
    integer_split_sum = int(sum(split_values)) if all_integers else None
    extra_units = int(prediction_blocks) + (1 if include_output_layer else 0)
    split_uses_runtime_units = bool(
        n_layers is not None
        and int(n_layers) > 0
        and extra_units > 0
    )
    split_is_legacy = bool(
        split_uses_runtime_units
        and all_integers
        and integer_split_sum == int(n_layers)
    )
    runtime_alloc = None
    if split_uses_runtime_units and not split_is_legacy:
        try:
            runtime_alloc = assign_runtime_layer_units(
                split_values,
                int(n_layers),
                include_output_layer=bool(include_output_layer),
                prediction_blocks=int(prediction_blocks),
            )
        except ValueError as exc:
            raise AdmissionError(
                f"Memory admission rejected launch: invalid tensor split {list(split_values)}: {exc}",
                code="invalid_layer_placement",
            ) from exc

    if has_any_range:
        ranges = [item for item in explicit_ranges if item is not None]
        source = "layer_range"
    else:
        row_layers: list[int] = []
        layers_present = True
        for row in rows:
            raw = row.get("layers")
            if raw is None or raw == "" or isinstance(raw, bool):
                layers_present = False
                break
            try:
                value = int(raw)
                if float(raw) != float(value):
                    layers_present = False
                    break
            except (TypeError, ValueError):
                layers_present = False
                break
            row_layers.append(value)
        if layers_present:
            if any(value <= 0 for value in row_layers):
                raise AdmissionError(
                    "Memory admission rejected launch: device row has zero/negative layers.",
                    code="invalid_layer_placement",
                )
            ranges = []
            cursor = 0
            for count in row_layers:
                ranges.append((cursor, cursor + count))
                cursor += count
            source = "layers"
        else:
            if n_layers is None or n_layers <= 0:
                # Without GGUF metadata we can still do command/cardinality
                # validation only if no ranges were supplied.
                if placement and placement.get("n_layers"):
                    n_layers = int(placement.get("n_layers"))
                else:
                    return [], 0, "unavailable", {
                        "include_output_layer": False,
                        "runtime_layer_units": None,
                        "legacy_output_unit_unadjusted": False,
                        "expected_runtime_tensor_split": None,
                        "output_device": None,
                        "runtime_block_counts": None,
                        "runtime_unit_counts": None,
                    }
            n = int(n_layers)
            if len(rows) > n:
                raise AdmissionError(
                    f"Memory admission rejected launch: placement assigns {len(rows)} "
                    f"devices for only {n} model layer(s).",
                    code="impossible_placement",
                )
            if split_uses_runtime_units and runtime_alloc is not None:
                counts = [int(count) for count in runtime_alloc.block_counts]
                if any(count <= 0 for count in counts) or sum(counts) != n:
                    counts = []
            elif split_is_legacy:
                counts = [int(part) for part in split_values]
                if any(count <= 0 for count in counts) or sum(counts) != n:
                    counts = []
            elif all_integers and int(sum(split_values)) == n and all(
                int(part) > 0 for part in split_values
            ):
                counts = [int(part) for part in split_values]
            else:
                total = float(sum(split_values))
                counts = []
                previous = 0
                cumulative = 0.0
                for index, part in enumerate(split_values):
                    cumulative += float(part)
                    if index == len(split_values) - 1:
                        boundary = n
                    else:
                        boundary = int(round((cumulative / total) * n))
                    boundary = max(previous + (1 if index < len(split_values) else 0), boundary)
                    remaining_devices = len(split_values) - 1 - index
                    if n - boundary < remaining_devices:
                        boundary = n - remaining_devices
                    boundary = min(n, max(previous, boundary))
                    counts.append(boundary - previous)
                    previous = boundary
                if any(count <= 0 for count in counts):
                    counts = []
            if not counts:
                raise AdmissionError(
                    "Memory admission rejected launch: tensor split cannot be mapped "
                    "to model layers.",
                    code="invalid_layer_placement",
                )
            ranges = []
            cursor = 0
            for count in counts:
                ranges.append((cursor, cursor + count))
                cursor += count
            source = "tensor_split"

    if len(ranges) != len(rows):
        raise AdmissionError(
            "Memory admission rejected launch: layer range count does not match devices.",
            code="invalid_layer_placement",
        )
    if any(end <= start for start, end in ranges):
        raise AdmissionError(
            f"Memory admission rejected launch: invalid/empty layer ranges {ranges}.",
            code="invalid_layer_placement",
        )

    cursor = 0
    for index, (start, end) in enumerate(ranges):
        if start != cursor:
            raise AdmissionError(
                "Memory admission rejected launch: layer ranges must be contiguous "
                f"from layer 0 (slot {index} starts at {start}, expected {cursor}).",
                code="invalid_layer_placement",
                evidence={"ranges": [list(item) for item in ranges]},
            )
        cursor = end
    range_total = cursor
    if n_layers is not None and n_layers > 0:
        if range_total != int(n_layers):
            raise AdmissionError(
                f"Memory admission rejected launch: layer ranges cover {range_total} "
                f"layers but model has {int(n_layers)}.",
                code="invalid_layer_placement",
                evidence={"ranges": [list(item) for item in ranges], "n_layers": int(n_layers)},
            )
    for index, row in enumerate(rows):
        start, end = ranges[index]
        raw_layers = row.get("layers")
        if raw_layers is not None and raw_layers != "" and not isinstance(raw_layers, bool):
            try:
                declared_layers = int(raw_layers)
            except (TypeError, ValueError):
                declared_layers = None
            if declared_layers is not None and declared_layers != (end - start):
                raise AdmissionError(
                    "Memory admission rejected launch: row layer count "
                    f"{declared_layers} does not match layer_range {[start, end]}.",
                    code="invalid_layer_placement",
                )
    range_counts = [end - start for start, end in ranges]
    if source == "layer_range":
        # If split values are integer assignments, they should match layer
        # counts too rather than silently allocating different tensors.
        integer_splits = [int(part) for part in split_values] if all_integers else None
        if integer_splits is not None:
            if (
                split_uses_runtime_units
                and not split_is_legacy
                and runtime_alloc is not None
            ):
                if [int(count) for count in runtime_alloc.block_counts] != range_counts:
                    raise AdmissionError(
                        "Memory admission rejected launch: runtime tensor split "
                        f"{integer_splits} (including output/prediction units) assigns "
                        f"block counts {list(runtime_alloc.block_counts)} but layer "
                        f"ranges declare {range_counts}.",
                        code="invalid_layer_placement",
                    )
            elif split_is_legacy:
                if not _splits_equivalent(
                    [float(v) for v in integer_splits],
                    [float(v) for v in range_counts],
                ):
                    raise AdmissionError(
                        "Memory admission rejected launch: integer tensor split "
                        f"{integer_splits} disagrees with layer ranges {range_counts}.",
                        code="invalid_layer_placement",
                    )
            elif not _splits_equivalent(
                [float(v) for v in integer_splits],
                [float(v) for v in range_counts],
            ):
                raise AdmissionError(
                    "Memory admission rejected launch: integer tensor split "
                    f"{integer_splits} disagrees with layer ranges {range_counts}.",
                    code="invalid_layer_placement",
                )
        elif split_uses_runtime_units and runtime_alloc is not None:
            if [int(count) for count in runtime_alloc.block_counts] != range_counts:
                raise AdmissionError(
                    "Memory admission rejected launch: runtime tensor split "
                    f"{list(split_values)} assigns block counts "
                    f"{list(runtime_alloc.block_counts)} but layer ranges declare "
                    f"{range_counts}.",
                    code="invalid_layer_placement",
                )

    if split_uses_runtime_units and runtime_alloc is not None and not split_is_legacy:
        output_device = runtime_alloc.output_device
        prediction_devices = list(runtime_alloc.prediction_devices)
        runtime_block_counts = [int(count) for count in runtime_alloc.block_counts]
        runtime_unit_counts = [int(count) for count in runtime_alloc.unit_counts]
    elif split_uses_runtime_units and rows:
        output_device = len(rows) - 1 if include_output_layer else None
        prediction_devices = (
            [len(rows) - 1] * int(prediction_blocks)
            if int(prediction_blocks) > 0
            else []
        )
        runtime_block_counts = range_counts
        runtime_unit_counts = None
    else:
        output_device = None
        prediction_devices = []
        runtime_block_counts = range_counts
        runtime_unit_counts = None

    runtime_layer_units = (
        int(n_layers) + extra_units
        if n_layers is not None and int(n_layers) > 0 and extra_units > 0
        else (int(n_layers) if n_layers is not None and int(n_layers) > 0 else None)
    )
    split_meta = {
        "include_output_layer": bool(include_output_layer),
        "prediction_blocks": int(prediction_blocks),
        "runtime_layer_units": runtime_layer_units,
        "total_units": runtime_layer_units,
        "legacy_output_unit_unadjusted": bool(split_is_legacy),
        "expected_runtime_tensor_split": (
            runtime_tensor_split_text(
                range_counts,
                include_output_layer=include_output_layer,
                prediction_blocks=int(prediction_blocks),
            )
            if extra_units > 0 and range_counts
            else ",".join(str(count) for count in range_counts)
        ),
        "output_device": output_device,
        "prediction_devices": prediction_devices,
        "runtime_block_counts": runtime_block_counts,
        "runtime_unit_counts": runtime_unit_counts,
    }
    return ranges, range_total, source, split_meta

def _resolve_reserve_settings(
    *,
    safety_reserve_mib: float | Mapping[str, float] | None,
    compute_buffer_mib: float | None,
    rpc_overhead_mib: float | None,
) -> dict[str, Any]:
    safety_map = safety_reserve_mib if isinstance(safety_reserve_mib, Mapping) else None
    safety_default = (
        _as_positive_float(safety_reserve_mib, "safety_reserve_mib", allow_zero=True)
        if safety_reserve_mib is not None and safety_map is None
        else None
    )
    compute = (
        _as_positive_float(compute_buffer_mib, "compute_buffer_mib", allow_zero=True)
        if compute_buffer_mib is not None
        else float(COMPUTE_BUFFER_MIB)
    )
    rpc = (
        _as_positive_float(rpc_overhead_mib, "rpc_overhead_mib", allow_zero=True)
        if rpc_overhead_mib is not None
        else float(RPC_OVERHEAD_MIB)
    )
    mobile_policy = mobile_rpc_policy.policy_metadata()
    return {
        "safety_default": safety_default,
        "safety_map": dict(safety_map) if safety_map else {},
        "compute_buffer_mib": compute,
        "rpc_overhead_mib": rpc,
        "mobile_rpc_policy": mobile_policy,
        "mobile_rpc_enabled": bool(mobile_policy.get("enabled")),
        "mobile_worker_overhead_mib": float(mobile_policy.get("worker_overhead_mib") or 0.0),
        "mobile_min_layer_share": mobile_policy.get("mobile_min_layer_share"),
        "mobile_min_layer_share_source": mobile_policy.get(
            "mobile_min_layer_share_source"
        ),
        "mobile_min_reserve_mib": float(
            mobile_policy.get("mobile_min_reserve_mib") or 0.0
        ),
        "mobile_overhead_margin_mib": float(
            mobile_policy.get("mobile_overhead_margin_mib") or 0.0
        ),
        "automatic_fallback": bool(mobile_policy.get("automatic_fallback", True)),
    }


def _device_safety(kind: str, settings: Mapping[str, Any]) -> float:
    safety_map = settings.get("safety_map") or {}
    if kind in safety_map:
        return _as_positive_float(
            safety_map[kind], f"safety_reserve_mib[{kind}]", allow_zero=True
        )
    if settings.get("safety_default") is not None:
        return float(settings["safety_default"])
    return float(safety_margin_mib(kind))


def _num_mib(value: Any, label: str, *, allow_none: bool = True) -> float | None:
    if value is None or value == "":
        if allow_none:
            return None
        raise AdmissionError(f"{label} is missing", code="memory_evidence_missing")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdmissionError(f"{label} must be numeric", code="memory_evidence_missing")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise AdmissionError(
            f"{label} must be finite and >= 0", code="memory_evidence_missing"
        )
    return number


def _estimate_suggestion(
    *,
    deficit_mib: float,
    layer_bytes: Sequence[int],
    start: int | None,
    end: int | None,
    non_layer_bytes: int,
    usable_mib: float,
) -> dict[str, Any]:
    deficit_to_free = int(math.ceil(max(0.0, deficit_mib)))
    suggestion: dict[str, Any] = {
        "deficit_mib": deficit_to_free,
        "min_free_mib": deficit_to_free,
        "layers_to_remove": 0,
        "remaining_layers": None,
    }
    notes: list[str] = []
    if start is not None and end is not None:
        budget_bytes = max(0, int(math.floor(usable_mib * MIB)))
        remaining_budget = budget_bytes - max(0, int(non_layer_bytes))
        kept = [int(value) for value in layer_bytes[start:end]]
        original = len(kept)
        removed = 0
        if remaining_budget < 0:
            removed = original
        else:
            total = sum(kept)
            while kept and total > remaining_budget:
                total -= kept.pop()
                removed += 1
        suggestion["layers_to_remove"] = removed
        suggestion["remaining_layers"] = original - removed
        if removed > 0 and original - removed > 0:
            notes.append(
                f"remove at least {removed} layer(s) from this device "
                f"(keep at most {original - removed})"
            )
        elif removed > 0:
            notes.append(
                f"remove all {removed} assigned layer(s) from this device"
            )
    notes.append(f"free at least {deficit_to_free} MiB on this device")
    notes.append("or shift layers to another device with headroom / reduce context KV")
    suggestion["message"] = "; ".join(notes)
    return suggestion


def _build_deficit_row(
    *,
    row: Mapping[str, Any],
    index: int,
    kind: str,
    shared_group: str,
    layer_range: tuple[int, int] | None,
    requested_bytes: int,
    layer_bytes_requested: int,
    non_layer_bytes: int,
    usable_mib: float,
    free_mib: float | None,
    total_mib: float | None,
    reserves: Mapping[str, float],
    budget_source: str,
    model_layer_bytes: Sequence[int],
    deficit_mib: float,
    memory_basis_mib: float | None = None,
    memory_basis_source: str = "",
    mobile: bool = False,
) -> dict[str, Any]:
    start = layer_range[0] if layer_range else None
    end = layer_range[1] if layer_range else None
    suggestion = _estimate_suggestion(
        deficit_mib=deficit_mib,
        layer_bytes=model_layer_bytes,
        start=start,
        end=end,
        non_layer_bytes=non_layer_bytes,
        usable_mib=usable_mib,
    )
    runtime_id = str(row.get("runtime_device_id") or row.get("id") or f"RPC{index}")
    deficit_row = {
        "device_id": runtime_id,
        "runtime_device_id": runtime_id,
        "device_key": str(
            row.get("device_key")
            or row.get("persistent_device_key")
            or row.get("backend_id")
            or ""
        ),
        "placement_index": row.get("placement_index", index),
        "endpoint": str(row.get("endpoint") or ""),
        "kind": kind,
        "shared_group": shared_group,
        "layer_range": list(layer_range) if layer_range else None,
        "layers": (layer_range[1] - layer_range[0]) if layer_range else 0,
        "available_mib": round(free_mib, 2) if free_mib is not None else None,
        "free_mib": round(free_mib, 2) if free_mib is not None else None,
        "total_mib": round(total_mib, 2) if total_mib is not None else None,
        "usable_mib": round(usable_mib, 2),
        "requested_mib": round(requested_bytes / MIB, 2),
        "layer_requested_mib": round(layer_bytes_requested / MIB, 2),
        "non_layer_requested_mib": round(non_layer_bytes / MIB, 2),
        "deficit_mib": round(deficit_mib, 2),
        "requested_bytes": int(requested_bytes),
        "budget_source": budget_source,
        "reserves_mib": {key: round(float(value), 2) for key, value in reserves.items()},
        "suggested_reduction": suggestion,
    }
    if memory_basis_mib is not None:
        deficit_row["memory_basis_mib"] = round(float(memory_basis_mib), 2)
    if memory_basis_source:
        deficit_row["memory_basis_source"] = memory_basis_source
    if mobile:
        deficit_row["mobile"] = True
        deficit_row["phone"] = True
    return deficit_row


def _format_deficit_line(deficit: Mapping[str, Any]) -> str:
    device_id = deficit.get("device_id") or "unknown"
    endpoint = deficit.get("endpoint") or "unknown"
    kind = deficit.get("kind") or "unknown"
    available = deficit.get("available_mib")
    available_text = _fmt_mib(available) if available is not None else "unknown"
    reserves = deficit.get("reserves_mib") or {}
    reserve_text = (
        f"safety={_fmt_mib(reserves.get('safety_reserve_mib', 0))}, "
        f"kv={_fmt_mib(reserves.get('kv_reserve_mib', 0))}, "
        f"compute={_fmt_mib(reserves.get('compute_buffers_mib', 0))}, "
        f"rpc={_fmt_mib(reserves.get('rpc_overhead_mib', 0))}"
    )
    if float(reserves.get("mobile_worker_overhead_mib", 0) or 0) > 0:
        reserve_text += (
            f", mobile_worker_overhead="
            f"{_fmt_mib(reserves.get('mobile_worker_overhead_mib', 0))}"
        )
    if float(reserves.get("peak_worker_overhead_mib", 0) or 0) > 0:
        reserve_text += (
            f", peak_worker_overhead="
            f"{_fmt_mib(reserves.get('peak_worker_overhead_mib', 0))}"
        )
    if float(reserves.get("overhead_margin_mib", 0) or 0) > 0:
        reserve_text += (
            f", overhead_margin="
            f"{_fmt_mib(reserves.get('overhead_margin_mib', 0))}"
        )
    if float(reserves.get("mobile_min_reserve_mib", 0) or 0) > 0:
        reserve_text += (
            f", mobile_min_reserve="
            f"{_fmt_mib(reserves.get('mobile_min_reserve_mib', 0))}"
        )
    line = (
        f"- {device_id} {endpoint} ({kind}): available {available_text} MiB, "
        f"usable {_fmt_mib(deficit.get('usable_mib', 0))} MiB ({reserve_text}), "
        f"requested {_fmt_mib(deficit.get('requested_mib', 0))} MiB, "
        f"deficit {_fmt_mib(deficit.get('deficit_mib', 0))} MiB"
    )
    if deficit.get("layer_range"):
        line += f", layers {list(deficit['layer_range'])}"
    suggestion = (deficit.get("suggested_reduction") or {}).get("message")
    if suggestion:
        line += f"; suggested reduction: {suggestion}"
    return line


def _kind_for_row(
    row: Mapping[str, Any],
    *,
    seen_pc: int,
    phone_hosts: set[str] | None,
) -> tuple[str, int]:
    explicit = str(row.get("kind") or "").strip()
    if explicit:
        return explicit, seen_pc
    endpoint = str(row.get("endpoint") or "")
    total = int(float(row.get("total_mib") or 0))
    kind, updated = classify(endpoint, total, seen_pc, phone_hosts)
    return kind, updated


def _shared_group_for_row(
    row: Mapping[str, Any], *, kind: str, endpoint: str, device_id: str
) -> str:
    explicit = str(row.get("shared_group") or "").strip()
    if explicit:
        return explicit
    host = endpoint.rsplit(":", 1)[0] if endpoint else ""
    if kind in {"phone", "unified"}:
        return f"unified:{host}"
    return f"device:{endpoint}:{device_id}"


def validate_launch_admission(
    argv: Sequence[Any] | str | None = None,
    devices: Sequence[Mapping[str, Any]] | None = None,
    placement: Mapping[str, Any] | None = None,
    model_path: str | Path | None = None,
    *,
    command: Sequence[Any] | str | None = None,
    gguf_info: GGUFInfo | Mapping[str, Any] | None = None,
    model_sizes: ModelSizeTable | Mapping[str, Any] | None = None,
    layer_bytes: Sequence[int | float] | None = None,
    layer_sizes_mib: Sequence[int | float] | None = None,
    tensor_sizes: Mapping[str, int | float] | None = None,
    tensor_size_units: str = "bytes",
    embedding_bytes: int | None = None,
    output_bytes: int | None = None,
    norm_bytes: int | None = None,
    other_bytes: int | None = None,
    tensor_split: Any = None,
    rpc: str | None = None,
    device_ids: Sequence[str] | None = None,
    ctx: int | None = None,
    kv_mib: float | None = None,
    approx_params: int | None = None,
    phone_hosts: set[str] | None = None,
    online_endpoints: set[str] | None = None,
    safety_reserve_mib: float | Mapping[str, float] | None = None,
    compute_buffer_mib: float | None = None,
    rpc_overhead_mib: float | None = None,
    allow_missing_model: bool = False,
    strict_data: bool = True,
    coordinator_memory: Mapping[str, Any] | None = None,
    coordinator_available_mib: float | None = None,
    coordinator_reserve_mib: float | None = None,
    coordinator_os_reserve_mib: float | None = None,
    coordinator_compute_output_buffers_mib: float | None = None,
    coordinator_buffers_mib: float | None = None,
    coordinator_output_buffers_mib: float | None = None,
    coordinator_total_mib: float | None = None,
    coordinator_source: str = "",
    embedding_placement: str = "coordinator",
    load_mtp: bool | None = None,
) -> dict[str, Any]:
    """Validate final launch command/placement before spawning llama-server.

    Returns a JSON-serializable admission evidence dict on success.  Raises
    :class:`AdmissionError` (a ``ValueError``) with structured ``deficits`` on
    any failure, including capacity deficits, malformed GGUF metadata and
    command/device/split mismatches.
    """
    del online_endpoints  # reserved for future online filtering; rows are final
    argv_obj = argv if argv is not None else command
    if isinstance(argv_obj, str):
        argv_obj = shlex.split(argv_obj)
    rows = _resolve_device_rows(devices, placement)
    # Explicit test size tables may also travel inside a placement dict.
    if isinstance(placement, Mapping):
        if model_sizes is None and placement.get("model_sizes") is not None:
            model_sizes = placement.get("model_sizes")
        if gguf_info is None and placement.get("gguf_info") is not None:
            gguf_info = placement.get("gguf_info")
        if layer_bytes is None and placement.get("layer_bytes") is not None:
            layer_bytes = placement.get("layer_bytes")
        if layer_sizes_mib is None and placement.get("layer_sizes_mib") is not None:
            layer_sizes_mib = placement.get("layer_sizes_mib")
        if tensor_sizes is None and placement.get("tensor_sizes") is not None:
            tensor_sizes = placement.get("tensor_sizes")

    embedding_mode = str(embedding_placement or "coordinator").strip().lower()
    if embedding_mode not in {"coordinator", "first_device"}:
        raise AdmissionError(
            f"invalid embedding_placement {embedding_placement!r} "
            "(expected 'coordinator' or 'first_device')",
            code="invalid_admission_input",
        )
    embedding_on_coordinator = embedding_mode == "coordinator"
    model_table, model_evidence, kv_context = _resolve_model_sizes(
        model_path=model_path,
        gguf_info=gguf_info,
        model_sizes=model_sizes,
        layer_bytes=layer_bytes,
        layer_sizes_mib=layer_sizes_mib,
        tensor_sizes=tensor_sizes,
        tensor_size_units=tensor_size_units,
        embedding_bytes=embedding_bytes,
        output_bytes=output_bytes,
        norm_bytes=norm_bytes,
        other_bytes=other_bytes,
        allow_missing_model=allow_missing_model,
        strict_data=strict_data,
    )
    include_output_layer = bool(
        model_table is not None
        and model_table.n_layers > 0
        and (model_table.output_bytes > 0 or kv_context is not None)
    )
    prediction_blocks = (
        int(model_table.prediction_blocks or 0) if model_table is not None else 0
    )
    prediction_bytes = int(model_table.prediction_bytes or 0) if model_table is not None else 0
    prediction_mib = prediction_bytes / MIB
    if load_mtp is not None:
        load_mtp_flag = bool(load_mtp)
    elif isinstance(placement, Mapping) and placement.get("load_mtp") is not None:
        load_mtp_flag = bool(placement.get("load_mtp"))
    else:
        load_mtp_flag = False

    command_info = _resolve_command(
        argv=argv_obj,
        placement=placement,
        rows=rows,
        tensor_split=tensor_split,
        rpc=rpc,
        device_ids=device_ids,
        model_n_layers=(
            model_table.n_layers if model_table is not None and model_table.n_layers > 0 else None
        ),
        include_output_layer=include_output_layer,
        prediction_blocks=prediction_blocks,
    )
    split_values = command_info["tensor_split_values"]

    expected_n_layers: int | None = (
        model_table.n_layers if model_table is not None and model_table.n_layers > 0 else None
    )
    if expected_n_layers is None and isinstance(placement, Mapping):
        raw_n = placement.get("n_layers")
        if isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n > 0:
            expected_n_layers = raw_n
    ranges, range_total, range_source, split_meta = _resolve_layer_ranges(
        rows,
        split_values,
        n_layers=expected_n_layers,
        placement=placement,
        include_output_layer=include_output_layer,
        prediction_blocks=prediction_blocks,
    )
    command_info["layer_ranges"] = [list(item) for item in ranges]
    command_info["layer_range_source"] = range_source
    command_info["runtime_split"] = dict(split_meta)
    command_info["legacy_output_unit_unadjusted"] = bool(
        split_meta.get("legacy_output_unit_unadjusted")
    )
    command_info["expected_runtime_tensor_split"] = split_meta.get(
        "expected_runtime_tensor_split"
    )

    # Structural admission still applies when model metadata is unavailable
    # (legacy placeholder paths in unit tests).
    if model_table is None:
        return {
            "ok": True,
            "schema": SCHEMA_VERSION,
            "code": "admitted_structural_only",
            "capacity_checked": False,
            "model": model_evidence,
            "command": command_info,
            "devices": [
                {
                    "device_id": str(row.get("runtime_device_id") or row.get("id") or ""),
                    "runtime_device_id": str(row.get("runtime_device_id") or row.get("id") or ""),
                    "device_key": str(
                        row.get("device_key")
                        or row.get("persistent_device_key")
                        or row.get("backend_id")
                        or ""
                    ),
                    "placement_index": row.get("placement_index", index),
                    "endpoint": str(row.get("endpoint") or ""),
                    "layer_range": list(ranges[index]) if index < len(ranges) else None,
                }
                for index, row in enumerate(rows)
            ],
        }

    n_layers = model_table.n_layers
    if n_layers <= 0:
        if len(rows) != 1:
            raise AdmissionError(
                "Memory admission rejected launch: model has no transformer layers "
                f"but placement uses {len(rows)} devices.",
                code="impossible_placement",
            )
        if range_source == "unavailable":
            ranges = [(0, 0)]
    elif len(ranges) != len(rows) or range_total != n_layers:
        raise AdmissionError(
            f"Memory admission rejected launch: placement covers {range_total} layers "
            f"but model declares {n_layers}.",
            code="invalid_layer_placement",
            evidence={"ranges": [list(item) for item in ranges], "n_layers": n_layers},
        )

    # llama.cpp loads token embeddings into coordinator CPU_Mapped memory, not
    # onto the first RPC device.  Output/norm/other non-block weights follow the
    # runtime output-layer unit device (last device for standard splits).
    output_slot_raw = split_meta.get("output_device")
    output_slot: int | None = None
    if (
        isinstance(output_slot_raw, int)
        and not isinstance(output_slot_raw, bool)
        and 0 <= output_slot_raw < len(rows)
    ):
        output_slot = output_slot_raw
    elif rows:
        output_slot = len(rows) - 1
    non_layer_by_slot: list[int] = [0 for _ in rows]
    coordinator_mapped_bytes = 0
    if rows:
        if embedding_on_coordinator:
            coordinator_mapped_bytes = int(model_table.embedding_bytes)
        else:
            non_layer_by_slot[0] += int(model_table.embedding_bytes)
        if output_slot is not None:
            non_layer_by_slot[output_slot] += (
                model_table.output_bytes
                + model_table.norm_bytes
                + model_table.other_bytes
            )
    else:
        coordinator_mapped_bytes = int(model_table.embedding_bytes)

    requested_bytes_by_slot: list[int] = []
    layer_requested_by_slot: list[int] = []
    total_requested = 0
    for index, (start, end) in enumerate(ranges):
        layer_part = int(sum(model_table.layer_bytes[start:end]))
        requested = layer_part + int(non_layer_by_slot[index])
        layer_requested_by_slot.append(layer_part)
        requested_bytes_by_slot.append(requested)
        total_requested += requested
    if (
        total_requested + coordinator_mapped_bytes + prediction_bytes
        != model_table.total_bytes
    ):
        raise AdmissionError(
            "Memory admission internal consistency failure: assigned RPC weights "
            f"{total_requested} + coordinator mapped {coordinator_mapped_bytes} + "
            f"prediction/MTP {prediction_bytes} bytes do not equal model total "
            f"{model_table.total_bytes}.",
            code="admission_internal_error",
        )

    if ctx is not None and (
        isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 0
    ):
        raise AdmissionError(
            f"invalid ctx value: {ctx!r}", code="invalid_admission_input"
        )
    resolved_kv: Any = None
    kv_source = ""
    kv_estimate_obj = None
    metadata_missing = False
    if kv_context is not None and ctx is not None:
        kv_estimate_obj = estimate_kv_cache(kv_context, ctx)
        if kv_estimate_obj.ok:
            # Authoritative GGUF metadata always wins over stale placement /
            # caller placeholders (e.g. 896/2240 MiB estimates).
            resolved_kv = kv_estimate_obj.total_mib
            kv_source = "gguf_metadata"
        elif kv_estimate_obj.reason == "malformed_metadata":
            raise AdmissionError(
                "Memory admission rejected launch: malformed GGUF KV metadata: "
                f"{kv_estimate_obj.error}",
                code="invalid_kv_metadata",
                evidence={
                    "model": model_evidence,
                    "kv_estimate": kv_estimate_obj.as_dict(),
                },
            )
        elif kv_estimate_obj.reason == "invalid_context":
            raise AdmissionError(
                f"invalid ctx value: {ctx!r}", code="invalid_admission_input"
            )
        elif kv_estimate_obj.reason == "invalid_arguments":
            raise AdmissionError(
                f"invalid KV estimate arguments: {kv_estimate_obj.error}",
                code="invalid_admission_input",
            )
        elif kv_estimate_obj.hybrid:
            if kv_mib is None:
                # Hybrid/recurrent architectures (Qwen3.5) must not fall back
                # to a fabricated proportional placeholder from incomplete
                # metadata; require explicit kv_mib or complete metadata.
                raise AdmissionError(
                    "Memory admission rejected launch: cannot estimate KV/state "
                    "cache for hybrid architecture "
                    f"{kv_estimate_obj.architecture or 'unknown'} from incomplete "
                    f"GGUF metadata: {kv_estimate_obj.error}. Supply kv_mib or "
                    "complete GGUF KV/SSM metadata.",
                    code="invalid_kv_metadata",
                    evidence={
                        "model": model_evidence,
                        "kv_estimate": kv_estimate_obj.as_dict(),
                    },
                )
            resolved_kv = kv_mib
            kv_source = "explicit"
        else:
            metadata_missing = True
    if resolved_kv is None:
        candidate = kv_mib
        candidate_source = "explicit"
        if (
            candidate is None
            and isinstance(placement, Mapping)
            and placement.get("kv_mib") is not None
        ):
            candidate = placement.get("kv_mib")
            candidate_source = "placement"
        if candidate is not None:
            try:
                resolved_kv = float(candidate)
            except (TypeError, ValueError) as exc:
                raise AdmissionError(
                    f"invalid kv_mib value: {candidate!r}",
                    code="invalid_admission_input",
                ) from exc
            kv_source = candidate_source
        elif metadata_missing or kv_context is None or ctx is None:
            resolved_kv = estimate_kv_mib(ctx, approx_params)
            kv_source = "legacy_fallback" if ctx is not None else "none"
        else:
            # Metadata was evaluated but produced no usable value.
            resolved_kv = estimate_kv_mib(ctx, approx_params)
            kv_source = "legacy_fallback" if ctx is not None else "none"
    if not math.isfinite(float(resolved_kv)) or float(resolved_kv) < 0:
        raise AdmissionError(
            f"invalid kv_mib value: {resolved_kv!r}", code="invalid_admission_input"
        )
    kv_total = float(resolved_kv)

    settings = _resolve_reserve_settings(
        safety_reserve_mib=safety_reserve_mib,
        compute_buffer_mib=compute_buffer_mib,
        rpc_overhead_mib=rpc_overhead_mib,
    )
    compute_reserve = float(settings["compute_buffer_mib"])
    rpc_reserve = float(settings["rpc_overhead_mib"])
    n_rows = len(rows)
    kv_per_row = kv_total / n_rows if n_rows else 0.0

    # Coordinator-local memory accounting: CPU_Mapped embedding weights plus
    # OS/worker reserve and compute/output buffers.  These are never charged to
    # RPC devices; when coordinator memory evidence is supplied admission fails
    # closed if it is insufficient.
    coord_mapping: dict[str, Any] = {}
    if isinstance(coordinator_memory, Mapping):
        coord_mapping.update(dict(coordinator_memory))
    elif (
        isinstance(placement, Mapping)
        and isinstance(placement.get("coordinator_memory"), Mapping)
    ):
        coord_mapping.update(dict(placement.get("coordinator_memory")))

    def _coord_input(param_value: Any, *keys: str) -> Any:
        if param_value is not None:
            return param_value
        for key in keys:
            if key in coord_mapping and coord_mapping.get(key) is not None:
                return coord_mapping.get(key)
        if isinstance(placement, Mapping):
            for key in keys:
                if placement.get(key) is not None:
                    return placement.get(key)
        return None

    coord_available = _coord_input(
        coordinator_available_mib,
        "available_mib",
        "free_mib",
        "memory_available_mib",
    )
    coord_total = _coord_input(coordinator_total_mib, "total_mib")
    coord_os_reserve = _coord_input(
        coordinator_os_reserve_mib,
        "os_reserve_mib",
        "os_worker_reserve_mib",
    )
    coord_reserve = _coord_input(
        coordinator_reserve_mib,
        "reserve_mib",
        "coordinator_reserve_mib",
    )
    coord_combined = _coord_input(
        coordinator_compute_output_buffers_mib,
        "compute_output_buffers_mib",
    )
    coord_compute = _coord_input(coordinator_buffers_mib, "compute_buffers_mib")
    coord_output = _coord_input(coordinator_output_buffers_mib, "output_buffers_mib")
    coord_source = (
        coordinator_source
        or coord_mapping.get("source")
        or (
            placement.get("coordinator_memory_source")
            if isinstance(placement, Mapping)
            else None
        )
        or ""
    )
    coord_inputs_present = bool(coord_mapping) or any(
        value is not None
        for value in (
            coord_available,
            coord_total,
            coord_os_reserve,
            coord_reserve,
            coord_combined,
            coord_compute,
            coord_output,
        )
    )
    coordinator_account: CoordinatorMemoryAccount | None = None
    coord_mapped_mib = float(coordinator_mapped_bytes) / MIB
    coord_draft_mib = prediction_mib if load_mtp_flag else 0.0
    if coord_mapped_mib > 0 or coord_draft_mib > 0 or coord_inputs_present:
        try:
            if coord_combined is not None:
                coordinator_account = coordinator_memory_requirement(
                    coord_mapped_mib,
                    available_mib=coord_available,
                    total_mib=coord_total,
                    os_reserve_mib=coord_os_reserve,
                    reserve_mib=coord_reserve,
                    compute_output_buffers_mib=coord_combined,
                    source=str(coord_source or ""),
                    draft_model_mib=coord_draft_mib,
                )
            elif coord_compute is not None or coord_output is not None:
                coordinator_account = coordinator_memory_requirement(
                    coord_mapped_mib,
                    available_mib=coord_available,
                    total_mib=coord_total,
                    os_reserve_mib=coord_os_reserve,
                    reserve_mib=coord_reserve,
                    compute_buffers_mib=coord_compute,
                    output_buffers_mib=coord_output,
                    source=str(coord_source or ""),
                    draft_model_mib=coord_draft_mib,
                )
            else:
                coordinator_account = coordinator_memory_requirement(
                    coord_mapped_mib,
                    available_mib=coord_available,
                    total_mib=coord_total,
                    os_reserve_mib=coord_os_reserve,
                    reserve_mib=coord_reserve,
                    compute_output_buffers_mib=compute_reserve,
                    source=str(coord_source or ""),
                    draft_model_mib=coord_draft_mib,
                )
        except (TypeError, ValueError) as exc:
            raise AdmissionError(
                f"invalid coordinator memory evidence: {exc}",
                code="invalid_admission_input",
            ) from exc

    seen_pc = 0
    device_records: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        kind, seen_pc = _kind_for_row(
            row, seen_pc=seen_pc, phone_hosts=set(phone_hosts or set())
        )
        device_id = str(row.get("runtime_device_id") or row.get("id") or f"RPC{index}")
        device_key = str(
            row.get("device_key")
            or row.get("persistent_device_key")
            or row.get("backend_id")
            or ""
        )
        endpoint = str(row.get("endpoint") or "")
        shared_group = _shared_group_for_row(
            row, kind=kind, endpoint=endpoint, device_id=device_id
        )
        is_mobile = bool(
            kind in {"phone", "unified"}
            or mobile_rpc_policy.is_mobile_row(
                row,
                phone_hosts=set(phone_hosts or set()),
            )
        )
        if is_mobile and not settings["mobile_rpc_enabled"]:
            disabled_code, disabled_reason = mobile_rpc_policy.mobile_placement_disabled_reason()
            raise AdmissionError(
                "Memory admission rejected launch: "
                f"{disabled_reason or mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON} "
                f"(code: {disabled_code or mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE})",
                code=disabled_code or mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE,
                evidence={
                    "model": model_evidence,
                    "command": command_info,
                    "endpoint": endpoint,
                    "device_id": device_id,
                    "mobile_rpc_policy": dict(settings["mobile_rpc_policy"]),
                    "mobile_min_layer_share": settings.get(
                        "mobile_min_layer_share"
                    ),
                    "mobile_min_layer_share_source": settings.get(
                        "mobile_min_layer_share_source"
                    ),
                    "reason": disabled_reason or mobile_rpc_policy.MOBILE_RPC_DISABLED_REASON,
                    "exclusion_code": disabled_code or mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE,
                },
            )
        if is_mobile:
            runtime_excl = mobile_runtime.monitor_exclusion_info(row)
            if runtime_excl is not None:
                raise AdmissionError(
                    "Memory admission rejected launch: mobile worker "
                    f"{device_id} {endpoint} is {runtime_excl.get('state') or 'unavailable'}: "
                    f"{runtime_excl.get('reason')}",
                    code=str(runtime_excl.get("code") or "mobile_worker_drained"),
                    evidence={
                        "model": model_evidence,
                        "command": command_info,
                        "endpoint": endpoint,
                        "device_id": device_id,
                        "monitor": runtime_excl,
                        "reason": runtime_excl.get("reason"),
                        "exclusion_code": runtime_excl.get("code"),
                    },
                )
        free_mib = _num_mib(
            row.get("free_mib", row.get("reported_free_mib", row.get("available_mib"))),
            f"free_mib for {device_id}",
            allow_none=bool(is_mobile),
        )
        total_mib = _num_mib(row.get("total_mib"), f"total_mib for {device_id}")
        placement_usable_raw = row.get("weight_budget_mib", row.get("usable_mib"))
        placement_usable = _num_mib(
            placement_usable_raw, f"usable_mib for {device_id}"
        )
        allocatable_mib = (
            mobile_rpc_policy.explicit_allocatable_mib(row) if is_mobile else None
        )
        mobile_overhead = 0.0
        safety = _device_safety(kind, settings)
        mobile_contract: dict[str, Any] = {}
        mobile_admission: dict[str, Any] = {}
        if is_mobile:
            mobile_admission = mobile_rpc_policy.mobile_admission_budget(
                row,
                kv_mib=kv_per_row,
                compute_buffers_mib=compute_reserve,
                rpc_overhead_mib=rpc_reserve,
                safety_margin_mib=safety,
            )
            mobile_contract = dict(mobile_admission.get("contract") or {})
            exclusion_code = str(mobile_admission.get("excluded_code") or "")
            if exclusion_code in {
                mobile_rpc_policy.MOBILE_STALE_TELEMETRY_CODE,
                mobile_rpc_policy.MOBILE_TELEMETRY_UNAVAILABLE_CODE,
                mobile_rpc_policy.MOBILE_RPC_DISABLED_CODE,
            }:
                raise AdmissionError(
                    "Memory admission rejected launch: "
                    f"{mobile_admission.get('excluded_reason')} "
                    f"(code: {exclusion_code})",
                    code=exclusion_code,
                    evidence={
                        "model": model_evidence,
                        "command": command_info,
                        "endpoint": endpoint,
                        "device_id": device_id,
                        "mobile_rpc_policy": dict(settings["mobile_rpc_policy"]),
                        "memory_contract": mobile_contract,
                        "mobile_admission": mobile_admission,
                        "exclusion_code": exclusion_code,
                        "reason": mobile_admission.get("excluded_reason"),
                    },
                )
            mobile_overhead = float(
                mobile_admission.get("mobile_worker_overhead_mib") or 0.0
            )
            if (
                not exclusion_code
                and float(mobile_admission.get("usable_mib") or 0.0) > 0
            ):
                memory_basis = mobile_admission.get("memory_basis_mib")
                memory_basis_source = str(
                    mobile_admission.get("memory_basis_source") or ""
                )
                usable_mib = float(mobile_admission.get("usable_mib") or 0.0)
                reserves = dict(mobile_admission.get("reserves") or {})
                if not reserves.get("reserves_total_mib"):
                    reserves["reserves_total_mib"] = (
                        safety
                        + kv_per_row
                        + compute_reserve
                        + rpc_reserve
                        + mobile_overhead
                        + float(reserves.get("mobile_min_reserve_mib") or 0.0)
                    )
                budget_source = (
                    "recomputed_from_allocatable"
                    if mobile_contract.get("allocatable_basis") == "explicit_alloc"
                    else "recomputed_from_estimated"
                )
            elif exclusion_code == mobile_rpc_policy.MOBILE_INSUFFICIENT_MEMORY_CODE:
                memory_basis = mobile_admission.get("memory_basis_mib")
                memory_basis_source = str(
                    mobile_admission.get("memory_basis_source") or "allocatable_mib"
                )
                usable_mib = 0.0
                reserves = dict(mobile_admission.get("reserves") or {})
                budget_source = "recomputed_from_allocatable"
            elif placement_usable is not None:
                memory_basis = mobile_admission.get("memory_basis_mib")
                memory_basis_source = str(
                    mobile_admission.get("memory_basis_source") or "placement_usable"
                )
                usable_mib = max(0.0, placement_usable)
                budget_source = "placement_usable"
                reserves = dict(mobile_admission.get("reserves") or {})
            elif allocatable_mib is not None or free_mib is not None:
                memory_basis = mobile_admission.get("memory_basis_mib")
                memory_basis_source = str(
                    mobile_admission.get("memory_basis_source") or "allocatable_mib"
                )
                usable_mib = float(mobile_admission.get("usable_mib") or 0.0)
                reserves = dict(mobile_admission.get("reserves") or {})
                if not reserves.get("reserves_total_mib"):
                    reserves["reserves_total_mib"] = (
                        safety
                        + kv_per_row
                        + compute_reserve
                        + rpc_reserve
                        + mobile_overhead
                        + float(reserves.get("mobile_min_reserve_mib") or 0.0)
                    )
                budget_source = "recomputed_from_allocatable"
            else:
                raise AdmissionError(
                    f"Memory admission rejected launch: unavailable telemetry for "
                    f"{device_id} {endpoint}: no measured allocatable/free memory.",
                    code=mobile_rpc_policy.MOBILE_TELEMETRY_UNAVAILABLE_CODE,
                    evidence={
                        "model": model_evidence,
                        "command": command_info,
                        "missing_device": device_id,
                        "endpoint": endpoint,
                        "memory_contract": mobile_contract,
                        "exclusion_code": mobile_rpc_policy.MOBILE_TELEMETRY_UNAVAILABLE_CODE,
                    },
                )
        elif allocatable_mib is not None or free_mib is not None:
            memory_basis = (
                float(allocatable_mib)
                if allocatable_mib is not None
                else float(free_mib)  # type: ignore[arg-type]
            )
            memory_basis_source = (
                "allocatable_mib" if allocatable_mib is not None else "free_mib"
            )
            usable_mib = mobile_rpc_policy.compute_usable_weight_budget_mib(
                memory_basis_mib=memory_basis,
                safety_reserve_mib=safety,
                kv_reserve_mib=kv_per_row,
                compute_buffers_mib=compute_reserve,
                rpc_overhead_mib=rpc_reserve,
                mobile_worker_overhead_mib=mobile_overhead,
            )
            budget_source = (
                "recomputed_from_allocatable"
                if allocatable_mib is not None
                else "recomputed_from_free"
            )
            reserves_total = (
                safety
                + kv_per_row
                + compute_reserve
                + rpc_reserve
                + mobile_overhead
            )
            reserves = {
                "safety_reserve_mib": safety,
                "kv_reserve_mib": kv_per_row,
                "compute_buffers_mib": compute_reserve,
                "rpc_overhead_mib": rpc_reserve,
                "mobile_worker_overhead_mib": mobile_overhead,
                "reserves_total_mib": reserves_total,
            }
        elif placement_usable is not None:
            memory_basis = None
            memory_basis_source = "placement_usable"
            usable_mib = max(0.0, placement_usable)
            budget_source = "placement_usable"
            reserves = {
                "safety_reserve_mib": 0.0,
                "kv_reserve_mib": 0.0,
                "compute_buffers_mib": 0.0,
                "rpc_overhead_mib": 0.0,
                "mobile_worker_overhead_mib": 0.0,
                "reserves_total_mib": 0.0,
            }
        else:
            raise AdmissionError(
                f"Memory admission rejected launch: memory evidence is missing for "
                f"{device_id} {endpoint} (need free_mib/total_mib or usable_mib).",
                code="memory_evidence_missing",
                evidence={
                    "model": model_evidence,
                    "command": command_info,
                    "missing_device": device_id,
                    "endpoint": endpoint,
                },
            )
        device_records.append(
            {
                "index": index,
                "row": row,
                "device_id": device_id,
                "runtime_device_id": device_id,
                "device_key": device_key,
                "placement_index": row.get("placement_index", index),
                "endpoint": endpoint,
                "kind": kind,
                "shared_group": shared_group,
                "mobile": is_mobile,
                "free_mib": free_mib,
                "total_mib": total_mib,
                "memory_basis_mib": memory_basis,
                "memory_basis_source": memory_basis_source,
                "usable_mib": usable_mib,
                "placement_usable": placement_usable,
                "budget_source": budget_source,
                "reserves": reserves,
                "mobile_contract": mobile_contract,
                "mobile_admission": mobile_admission,
                "layer_range": ranges[index] if index < len(ranges) else None,
                "requested_bytes": requested_bytes_by_slot[index],
                "layer_requested_bytes": layer_requested_by_slot[index],
                "non_layer_bytes": non_layer_by_slot[index],
            }
        )
    # Mandatory qualified-phone minimum layer share is a planner invariant;
    # admission re-checks it on the final slot snapshot so a manual/malformed
    # placement can never silently assign a qualified phone zero/too few layers.
    mobile_records = [record for record in device_records if record["mobile"]]
    if (
        mobile_records
        and settings["mobile_rpc_enabled"]
        and n_layers > 0
    ):
        mobile_count = len(mobile_records)
        min_share = mobile_rpc_policy.mobile_min_layer_share(mobile_count)
        min_share_source = mobile_rpc_policy.mobile_min_layer_share_source(
            mobile_count
        )
        min_share_percent = mobile_rpc_policy.mobile_min_layer_share_percent(
            mobile_count
        )
        per_phone_min = max(
            1,
            mobile_rpc_policy.mobile_min_layer_share_layers(mobile_count, n_layers),
        )
        smallest_layer_mib = sorted(
            int(value) for value in model_table.layer_bytes
        )
        minimum_weight_mib = (
            sum(smallest_layer_mib[:per_phone_min]) / MIB
            if per_phone_min > 0
            else 0.0
        )
        for record in mobile_records:
            layer_range = record.get("layer_range")
            assigned_layers = (
                int(layer_range[1]) - int(layer_range[0])
                if layer_range
                else 0
            )
            if assigned_layers >= per_phone_min:
                continue
            usable_mib = float(record.get("usable_mib") or 0.0)
            basis_mib = record.get("memory_basis_mib")
            overhead_mib = float(
                (record.get("reserves") or {}).get(
                    "mobile_worker_overhead_mib", 0.0
                )
                or 0.0
            )
            deficit_row = {
                "device_id": record["device_id"],
                "runtime_device_id": record["runtime_device_id"],
                "endpoint": record["endpoint"],
                "kind": record["kind"],
                "layer_range": list(layer_range) if layer_range else None,
                "assigned_layers": assigned_layers,
                "required_layers": per_phone_min,
                "available_layers": n_layers,
                "required_min_layer_share": min_share,
                "required_min_weight_mib": round(minimum_weight_mib, 2),
                "available_mib": round(
                    float(record["free_mib"])
                    if record.get("free_mib") is not None
                    else 0.0,
                    2,
                ),
                "usable_mib": round(usable_mib, 2),
                "memory_basis_mib": (
                    round(float(basis_mib), 2)
                    if basis_mib is not None
                    else None
                ),
                "memory_basis_source": record.get("memory_basis_source") or "",
                "reserves_mib": {
                    key: round(float(value), 2)
                    for key, value in (record.get("reserves") or {}).items()
                },
                "deficit_mib": round(
                    max(0.0, minimum_weight_mib - usable_mib), 2
                ),
                "mobile_min_layer_share_source": min_share_source,
                "mobile_worker_overhead_source": (
                    settings["mobile_rpc_policy"].get("overhead_source")
                ),
            }
            overhead_source = settings["mobile_rpc_policy"].get(
                "overhead_source"
            )
            raise AdmissionError(
                "Memory admission rejected launch: phone layer quota cannot be "
                f"satisfied for {record['device_id']} ({record['endpoint']}): "
                f"requires at least {per_phone_min} layer(s) "
                f"(~{minimum_weight_mib:.1f} MiB min weight; "
                f"{min_share_percent}% min share source {min_share_source}) but "
                f"assigned {assigned_layers} of {n_layers} available layer(s) "
                f"with {usable_mib:.1f} MiB usable memory"
                + (
                    f" of {float(basis_mib):.0f} MiB "
                    f"{record.get('memory_basis_source') or 'basis'}"
                    if basis_mib is not None
                    else ""
                )
                + f"; mobile worker overhead {overhead_mib:.0f} MiB "
                f"(source {overhead_source}).",
                code="phone_layer_quota",
                deficits=[deficit_row],
                evidence={
                    "model": model_evidence,
                    "command": command_info,
                    "device": deficit_row,
                    "mobile_rpc_policy": dict(settings["mobile_rpc_policy"]),
                    "mobile_min_layer_share": min_share,
                    "mobile_min_layer_share_source": min_share_source,
                },
            )

    # Per-phone maximum layer share until sustained qualification expands it.
    if mobile_records and settings["mobile_rpc_enabled"] and n_layers > 0:
        policy_settings = mobile_policy.policy_settings()
        policy_sources = policy_settings.get("sources") or {}
        mobile_count = len(mobile_records)
        min_share_fraction = mobile_rpc_policy.mobile_min_layer_share(mobile_count)
        per_phone_min_base = max(
            1,
            mobile_rpc_policy.mobile_min_layer_share_layers(mobile_count, n_layers),
        )
        for record in mobile_records:
            row = record.get("row") if isinstance(record.get("row"), Mapping) else {}
            sustained = mobile_rpc_policy.mobile_worker_is_sustained(row)
            cap_key = (
                "mobile_max_layer_share_qualified"
                if sustained
                else "mobile_max_layer_share"
            )
            cap_share = float(policy_settings.get(cap_key) or 0.0)
            cap_source = str(policy_sources.get(cap_key) or "default")
            max_share_layers = int(math.floor(n_layers * cap_share + 1e-9))
            if max_share_layers < per_phone_min_base:
                if cap_source != "default" and cap_share + 1e-9 < min_share_fraction:
                    raise AdmissionError(
                        "Memory admission rejected launch: mobile max layer share "
                        f"infeasible: {cap_key}={cap_share:g} ({cap_source}) allows at "
                        f"most {max_share_layers} layer(s) per phone for {n_layers} "
                        f"layers, below mandatory minimum share {min_share_fraction:g} "
                        f"({per_phone_min_base} layer(s) per phone).",
                        code="mobile_max_layer_share",
                        evidence={
                            "model": model_evidence,
                            "command": command_info,
                            "mobile_rpc_policy": dict(settings["mobile_rpc_policy"]),
                            "max_layer_share": cap_share,
                            "max_layer_share_source": cap_source,
                            "max_layers": max_share_layers,
                            "min_layers": per_phone_min_base,
                            "reason": "mobile_max_layer_share_infeasible",
                        },
                    )
                max_share_layers = per_phone_min_base
            layer_range = record.get("layer_range")
            assigned_layers = (
                int(layer_range[1]) - int(layer_range[0]) if layer_range else 0
            )
            if assigned_layers > max_share_layers:
                deficit_row = {
                    "device_id": record["device_id"],
                    "runtime_device_id": record["runtime_device_id"],
                    "endpoint": record["endpoint"],
                    "kind": record["kind"],
                    "layer_range": list(layer_range) if layer_range else None,
                    "assigned_layers": assigned_layers,
                    "max_layers": max_share_layers,
                    "max_layer_share": cap_share,
                    "max_layer_share_source": cap_source,
                    "sustained_qualified": sustained,
                    "available_layers": n_layers,
                    "usable_mib": round(float(record.get("usable_mib") or 0.0), 2),
                }
                raise AdmissionError(
                    "Memory admission rejected launch: mobile max layer share "
                    f"exceeded for {record['device_id']} ({record['endpoint']}): "
                    f"assigned {assigned_layers} layer(s), max {max_share_layers} "
                    f"layer(s) from {cap_key}={cap_share:g} ({cap_source}) over "
                    f"{n_layers} layers (sustained_qualified={sustained}).",
                    code="mobile_max_layer_share",
                    deficits=[deficit_row],
                    evidence={
                        "model": model_evidence,
                        "command": command_info,
                        "device": deficit_row,
                        "mobile_rpc_policy": dict(settings["mobile_rpc_policy"]),
                        "reason": "mobile_max_layer_share_exceeded",
                    },
                )

    # Shared/unified pools must be counted once and checked as one pool.
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in device_records:
        grouped.setdefault(str(record["shared_group"]), []).append(record)

    deficits: list[dict[str, Any]] = []
    device_evidence: list[dict[str, Any]] = []
    group_evidence: list[dict[str, Any]] = []
    deficits_by_index: dict[int, dict[str, Any]] = {}

    for group_key, members in grouped.items():
        if len(members) > 1 and any(member["memory_basis_mib"] is not None for member in members):
            # Unified/shared pool: max basis is a single physical pool; do not
            # sum duplicate host free/allocatable across backends. Mobile pools
            # subtract the measured worker overhead once per physical worker.
            pool_free = max(
                float(member["memory_basis_mib"])
                if member["memory_basis_mib"] is not None
                else float(member["free_mib"])
                for member in members
            )
            pool_kind = str(members[0]["kind"])
            pool_safety = _device_safety(pool_kind, settings)
            pool_mobile = any(bool(member["mobile"]) for member in members)
            pool_overhead = (
                max(
                    float((member.get("reserves") or {}).get("mobile_worker_overhead_mib") or 0.0)
                    for member in members
                )
                if pool_mobile and settings["mobile_rpc_enabled"]
                else 0.0
            )
            pool_min_reserve = max(
                (
                    float((member.get("reserves") or {}).get("mobile_min_reserve_mib") or 0.0)
                    for member in members
                ),
                default=0.0,
            )
            member_count = len(members)
            pool_compute = compute_reserve * member_count
            pool_rpc = rpc_reserve * member_count
            pool_usable = max(
                0.0,
                pool_free
                - pool_safety
                - kv_total
                - pool_compute
                - pool_rpc
                - pool_overhead
                - pool_min_reserve,
            )
            pool_requested = sum(int(member["requested_bytes"]) for member in members)
            pool_requested_mib = pool_requested / MIB
            group_row = {
                "shared_group": group_key,
                "shared": True,
                "device_ids": [member["device_id"] for member in members],
                "endpoints": [member["endpoint"] for member in members],
                "member_count": member_count,
                "pool_free_mib": round(pool_free, 2),
                "usable_mib": round(pool_usable, 2),
                "requested_mib": round(pool_requested_mib, 2),
                "deficit_mib": round(max(0.0, pool_requested_mib - pool_usable), 2),
                "reserves_mib": {
                    "safety_reserve_mib": round(pool_safety, 2),
                    "kv_reserve_mib": round(kv_total, 2),
                    "compute_buffers_mib": round(pool_compute, 2),
                    "rpc_overhead_mib": round(pool_rpc, 2),
                    "mobile_worker_overhead_mib": round(pool_overhead, 2),
                    "mobile_min_reserve_mib": round(pool_min_reserve, 2),
                    "reserves_total_mib": round(
                        pool_safety
                        + kv_total
                        + pool_compute
                        + pool_rpc
                        + pool_overhead
                        + pool_min_reserve,
                        2,
                    ),
                },
            }
            group_evidence.append(group_row)
            if pool_requested_mib > pool_usable + 1e-6:
                group_deficit = pool_requested_mib - pool_usable
                first = members[0]
                suggestion = _estimate_suggestion(
                    deficit_mib=group_deficit,
                    layer_bytes=model_table.layer_bytes,
                    start=None,
                    end=None,
                    non_layer_bytes=0,
                    usable_mib=pool_usable,
                )
                suggestion["message"] = (
                    f"shared memory pool {group_key} is over budget: free at least "
                    f"{int(math.ceil(group_deficit))} MiB or remove/shift layers "
                    "off this shared pool"
                )
                deficits.append(
                    {
                        "device_id": ",".join(member["device_id"] for member in members),
                        "endpoint": ",".join(
                            sorted({member["endpoint"] for member in members})
                        ),
                        "kind": pool_kind,
                        "shared_group": group_key,
                        "shared_pool": True,
                        "members": [
                            {
                                "device_id": member["device_id"],
                                "endpoint": member["endpoint"],
                                "layer_range": list(member["layer_range"])
                                if member["layer_range"]
                                else None,
                                "requested_mib": round(
                                    member["requested_bytes"] / MIB, 2
                                ),
                            }
                            for member in members
                        ],
                        "available_mib": round(pool_free, 2),
                        "free_mib": round(pool_free, 2),
                        "total_mib": round(
                            max(
                                float(member["total_mib"] or 0)
                                for member in members
                            ),
                            2,
                        ),
                        "usable_mib": round(pool_usable, 2),
                        "requested_mib": round(pool_requested_mib, 2),
                        "deficit_mib": round(group_deficit, 2),
                        "reserves_mib": group_row["reserves_mib"],
                        "suggested_reduction": suggestion,
                    }
                )
        else:
            if len(members) > 1:
                group_evidence.append(
                    {
                        "shared_group": group_key,
                        "shared": True,
                        "device_ids": [member["device_id"] for member in members],
                        "endpoints": [member["endpoint"] for member in members],
                        "usable_mib": None,
                        "deficit_mib": None,
                    }
                )

    for record in device_records:
        index = int(record["index"])
        requested_mib = int(record["requested_bytes"]) / MIB
        usable_mib = float(record["usable_mib"])
        deficit_mib = requested_mib - usable_mib
        fits = deficit_mib <= 1e-6
        reserves = record["reserves"]
        if not fits:
            deficit_row = _build_deficit_row(
                row=record["row"],
                index=index,
                kind=str(record["kind"]),
                shared_group=str(record["shared_group"]),
                layer_range=record["layer_range"],
                requested_bytes=int(record["requested_bytes"]),
                layer_bytes_requested=int(record["layer_requested_bytes"]),
                non_layer_bytes=int(record["non_layer_bytes"]),
                usable_mib=usable_mib,
                free_mib=record["free_mib"],
                total_mib=record["total_mib"],
                reserves=reserves,
                budget_source=str(record["budget_source"]),
                model_layer_bytes=model_table.layer_bytes,
                deficit_mib=max(0.0, deficit_mib),
                memory_basis_mib=record.get("memory_basis_mib"),
                memory_basis_source=str(record.get("memory_basis_source") or ""),
                mobile=bool(record.get("mobile")),
            )
            deficits.append(deficit_row)
            deficits_by_index[index] = deficit_row

        device_evidence.append(
            {
                "device_id": record["device_id"],
                "runtime_device_id": record["runtime_device_id"],
                "device_key": record["device_key"],
                "placement_index": record["placement_index"],
                "endpoint": record["endpoint"],
                "kind": record["kind"],
                "shared_group": record["shared_group"],
                "layer_range": list(record["layer_range"])
                if record["layer_range"]
                else None,
                "layers": (
                    record["layer_range"][1] - record["layer_range"][0]
                    if record["layer_range"]
                    else 0
                ),
                "available_mib": round(float(record["free_mib"]), 2)
                if record["free_mib"] is not None
                else None,
                "free_mib": round(float(record["free_mib"]), 2)
                if record["free_mib"] is not None
                else None,
                "total_mib": round(float(record["total_mib"]), 2)
                if record["total_mib"] is not None
                else None,
                "usable_mib": round(usable_mib, 2),
                "requested_mib": round(requested_mib, 2),
                "layer_requested_mib": round(
                    int(record["layer_requested_bytes"]) / MIB, 2
                ),
                "non_layer_requested_mib": round(
                    int(record["non_layer_bytes"]) / MIB, 2
                ),
                "deficit_mib": round(max(0.0, deficit_mib), 2),
                "fits": fits,
                "requested_bytes": int(record["requested_bytes"]),
                "budget_source": record["budget_source"],
                "reserves_mib": {
                    key: round(float(value), 2) for key, value in reserves.items()
                },
            }
        )
        if record.get("memory_basis_mib") is not None:
            device_evidence[-1]["memory_basis_mib"] = round(
                float(record["memory_basis_mib"]), 2
            )
        if record.get("memory_basis_source"):
            device_evidence[-1]["memory_basis_source"] = record["memory_basis_source"]
        if record.get("mobile"):
            device_evidence[-1]["mobile"] = True
            device_evidence[-1]["phone"] = True
            mobile_ev = dict(record.get("mobile_admission") or {})
            for key in (
                "telemetry_quality",
                "observed_at",
                "telemetry_quality_reason",
                "physical_memory",
                "system_available_memory",
                "worker_rss",
                "worker_native_allocations",
                "worker_backend_cache",
                "allocatable_memory",
                "allocatable_basis",
                "allocatable_basis_source",
                "peak_worker_overhead_mib",
                "overhead_margin_mib",
                "mobile_min_reserve_mib",
                "mobile_worker_overhead_source",
                "overhead_source_detail",
                "profile_measured",
                "profile_device_id",
                "profile_confidence",
                "profile_sample_count",
                "sustained_qualified",
            ):
                if key in mobile_ev and mobile_ev.get(key) is not None:
                    device_evidence[-1][key] = mobile_ev.get(key)
            device_evidence[-1]["reserves_mib"]["peak_worker_overhead_mib"] = round(
                float(reserves.get("peak_worker_overhead_mib", 0.0) or 0.0), 2
            )
            device_evidence[-1]["reserves_mib"]["overhead_margin_mib"] = round(
                float(reserves.get("overhead_margin_mib", 0.0) or 0.0), 2
            )
            device_evidence[-1]["reserves_mib"]["mobile_min_reserve_mib"] = round(
                float(reserves.get("mobile_min_reserve_mib", 0.0) or 0.0), 2
            )

    if (
        coordinator_account is not None
        and coordinator_account.capacity_checked
        and not coordinator_account.fits
    ):
        coord_deficit = coordinator_account.deficit_mib
        coord_usable = max(
            0.0,
            float(coordinator_account.available_mib or 0.0)
            - coordinator_account.reserves_total_mib,
        )
        coord_deficit_row = {
            "device_id": "coordinator",
            "runtime_device_id": "coordinator",
            "device_key": "coordinator",
            "placement_index": None,
            "endpoint": "coordinator",
            "kind": "coordinator",
            "shared_group": "coordinator",
            "layer_range": None,
            "layers": 0,
            "available_mib": round(float(coordinator_account.available_mib or 0.0), 2),
            "free_mib": round(float(coordinator_account.available_mib or 0.0), 2),
            "total_mib": (
                round(float(coordinator_account.total_mib), 2)
                if coordinator_account.total_mib is not None
                else None
            ),
            "usable_mib": round(coord_usable, 2),
            "requested_mib": round(
                coordinator_account.mapped_model_mib + coordinator_account.draft_model_mib,
                2,
            ),
            "layer_requested_mib": round(
                coordinator_account.mapped_model_mib + coordinator_account.draft_model_mib,
                2,
            ),
            "non_layer_requested_mib": 0.0,
            "deficit_mib": round(coord_deficit, 2),
            "requested_bytes": int(coordinator_mapped_bytes),
            "budget_source": "coordinator_memory",
            "reserves_mib": {
                "safety_reserve_mib": round(coordinator_account.os_reserve_mib, 2),
                "kv_reserve_mib": 0.0,
                "compute_buffers_mib": round(
                    coordinator_account.compute_output_buffers_mib, 2
                ),
                "rpc_overhead_mib": 0.0,
                "reserves_total_mib": round(
                    coordinator_account.reserves_total_mib, 2
                ),
            },
            "suggested_reduction": {
                "deficit_mib": int(math.ceil(max(0.0, coord_deficit))),
                "message": (
                    f"free at least {int(math.ceil(max(0.0, coord_deficit)))} MiB on "
                    "the coordinator or reduce mapped model weights/coordinator reserve"
                ),
            },
        }
        deficits.append(coord_deficit_row)

    coordinator_evidence = (
        coordinator_account.as_dict() if coordinator_account is not None else None
    )
    prediction_evidence = {
        "bytes": prediction_bytes,
        "mib": round(prediction_mib, 3),
        "blocks": prediction_blocks,
        "layers": [int(layer) for layer in (model_table.prediction_layers or ())],
        "loaded": bool(load_mtp_flag),
        "memory_target": (
            "coordinator_draft" if load_mtp_flag else "excluded_unused"
        ),
        "charged_to_rpc": False,
    }
    evidence: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "model": model_evidence,
        "command": command_info,
        "devices": device_evidence,
        "shared_groups": group_evidence,
        "mobile_rpc_policy": dict(settings["mobile_rpc_policy"]),
        "mobile_min_layer_share": settings.get("mobile_min_layer_share"),
        "mobile_min_layer_share_source": settings.get(
            "mobile_min_layer_share_source"
        ),
        "mobile_min_reserve_mib": settings.get("mobile_min_reserve_mib"),
        "mobile_overhead_margin_mib": settings.get("mobile_overhead_margin_mib"),
        "mobile_policy": mobile_policy.policy_metadata(),
        "kv_mib": round(kv_total, 3),
        "kv_source": kv_source,
        "kv_cache": (
            kv_estimate_obj.as_dict() if kv_estimate_obj is not None else None
        ),
        "coordinator": coordinator_evidence,
        "prediction": prediction_evidence,
        "totals": {
            "model_bytes": model_table.total_bytes,
            "model_mib": round(model_table.total_mib, 3),
            "requested_mib": round(total_requested / MIB, 3),
            "rpc_requested_mib": round(total_requested / MIB, 3),
            "coordinator_mapped_mib": round(coordinator_mapped_bytes / MIB, 3),
            "prediction_mib": round(prediction_mib, 3),
            "usable_mib": round(sum(float(r["usable_mib"]) for r in device_evidence), 3),
            "deficit_mib": round(
                sum(float(row.get("deficit_mib") or 0) for row in deficits), 3
            ),
        },
    }

    if deficits:
        capacity_deficits = [
            row
            for row in deficits
            if not row.get("shared_pool")
            or (row.get("deficit_mib") or 0) > 0
        ]
        lines = [
            f"Memory admission rejected launch for {model_evidence.get('source', 'model')} "
            f"({_fmt_mib(model_table.total_mib)} MiB weights, {_fmt_mib(kv_total)} MiB KV): "
            f"capacity deficit on {len(capacity_deficits)} device(s)/pool(s)."
        ]
        for row in capacity_deficits:
            lines.append(_format_deficit_line(row))
        raise AdmissionError(
            "\n".join(lines),
            code="capacity_deficit",
            deficits=capacity_deficits,
            evidence=evidence,
        )

    return {
        "ok": True,
        "schema": SCHEMA_VERSION,
        "code": "admitted",
        "capacity_checked": True,
        "model": model_evidence,
        "command": command_info,
        "devices": device_evidence,
        "shared_groups": group_evidence,
        "mobile_rpc_policy": dict(settings["mobile_rpc_policy"]),
        "mobile_min_layer_share": settings.get("mobile_min_layer_share"),
        "mobile_min_layer_share_source": settings.get(
            "mobile_min_layer_share_source"
        ),
        "mobile_min_reserve_mib": settings.get("mobile_min_reserve_mib"),
        "mobile_overhead_margin_mib": settings.get("mobile_overhead_margin_mib"),
        "mobile_policy": mobile_policy.policy_metadata(),
        "kv_mib": round(kv_total, 3),
        "kv_source": kv_source,
        "kv_cache": (
            kv_estimate_obj.as_dict() if kv_estimate_obj is not None else None
        ),
        "coordinator": coordinator_evidence,
        "prediction": prediction_evidence,
        "totals": evidence["totals"],
    }


# Convenient alias.
validate_admission = validate_launch_admission
