#!/usr/bin/env python3
"""Pure GGUF metadata/tensor inspector for memory admission.

This module is deliberately stdlib-only and side-effect free: it reads GGUF
headers and tensor metadata (v2/v3, explicit little-endian decoding) and
derives exact tensor byte sizes from the declared dimensions and GGML types.
It never guesses or fabricates tensor/layer sizes.  Malformed or unsupported
files return ``GGUFInfo(ok=False, ...)`` instead of raising through library
callers; ``inspect_gguf_strict`` is available when an exception is preferred.

Layer grouping:
  * ``blk.<n>.*`` tensors (including MoE expert tensors such as
    ``blk.<n>.ffn_*_exps.weight``) are grouped into layer ``n``.
  * Prediction/MTP blocks (``nextn_predict_layers`` / ``nextn`` tensors) are
    marked separately; deployable trunk properties and ``size_table`` exclude
    them from RPC layer budgets while ``prediction_bytes`` preserves totals.
  * ``token_embd`` / embedding tensors are tracked separately and correspond
    to coordinator ``CPU_Mapped`` model memory in llama.cpp.
  * ``output`` / ``lm_head`` tensors are tracked separately (output-layer unit
    participates in llama.cpp tensor-split distribution).
  * non-block norm tensors and any other unclassified tensors are tracked
    separately so callers can decide where they are placed.

KV cache estimation and runtime tensor-split helpers use GGUF metadata to
reproduce llama.cpp's architecture-specific KV/state and output-unit accounting
instead of proportional placeholders.

The module also supports explicit test tables via ``ModelSizeTable`` and the
``size_table_from_*`` helpers.  Those tables still contain only caller-supplied
sizes; no values are invented.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO, Mapping, Sequence

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = frozenset({2, 3})
DEFAULT_ALIGNMENT = 32
MIB = 1024.0 * 1024.0

# GGML type -> (elements per block, bytes per block).  Mirrors ggml's
# GGML_QUANT_SIZES / type_traits table.  Unknown types are rejected rather
# than approximated.
GGML_QUANT_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    9: (32, 36),  # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),  # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),  # I8
    25: (1, 2),  # I16
    26: (1, 4),  # I32
    27: (1, 8),  # I64
    28: (1, 8),  # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),  # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),  # MXFP4
    40: (64, 36),  # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),  # Q2_0
}

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
}

FILE_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "IQ2_XXS",
    16: "IQ2_XS",
    17: "IQ3_XXS",
    18: "IQ1_S",
    19: "IQ4_NL",
    20: "IQ3_S",
    21: "IQ2_S",
    22: "IQ4_XS",
    23: "IQ1_M",
    24: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4",
}

_GTYPE_UINT8 = 0
_GTYPE_INT8 = 1
_GTYPE_UINT16 = 2
_GTYPE_INT16 = 3
_GTYPE_UINT32 = 4
_GTYPE_INT32 = 5
_GTYPE_FLOAT32 = 6
_GTYPE_BOOL = 7
_GTYPE_STRING = 8
_GTYPE_ARRAY = 9
_GTYPE_UINT64 = 10
_GTYPE_INT64 = 11
_GTYPE_FLOAT64 = 12

_FIXED_VALUE_SIZES: dict[int, int] = {
    _GTYPE_UINT8: 1,
    _GTYPE_INT8: 1,
    _GTYPE_BOOL: 1,
    _GTYPE_UINT16: 2,
    _GTYPE_INT16: 2,
    _GTYPE_UINT32: 4,
    _GTYPE_INT32: 4,
    _GTYPE_FLOAT32: 4,
    _GTYPE_UINT64: 8,
    _GTYPE_INT64: 8,
    _GTYPE_FLOAT64: 8,
}

_MAX_KV_COUNT = 1_000_000
_MAX_TENSOR_COUNT = 1_000_000
_MAX_DIMS = 8
_MAX_STRING_BYTES = 64 * 1024 * 1024
_MAX_ARRAY_ELEMENTS = 50_000_000
_MAX_ELEMENT_PRODUCT = 1 << 62

_BLK_RE = re.compile(r"(?:^|[.])blk\.(\d+)\.")
_EMBED_RE = re.compile(
    r"(?:token_embd|tok_embeddings|embed_tokens|word_embeddings)(?:\.weight)?$",
    re.IGNORECASE,
)
_OUTPUT_RE = re.compile(r"(?:^|[./])(?:output|lm_head)\.weight$", re.IGNORECASE)
_EXPERT_RE = re.compile(
    r"(?:_exps(?:\.|$)|experts?(?:\.|$)|\.ffn_(?:gate|up|down)\.\d+\.)",
    re.IGNORECASE,
)
_NEXTN_RE = re.compile(r"(?:^|[._])nextn(?:[._]|$)", re.IGNORECASE)

# Architectures whose main context mixes recurrent/linear-attention layers with
# full-attention layers (or otherwise does not allocate one K/V cache per block).
HYBRID_KV_ARCHITECTURES = frozenset(
    {
        "qwen35",
        "qwen35moe",
        "qwen3next",
        "qwen4exp",
        "jamba",
        "falcon_h1",
        "granite_hybrid",
        "lfm2",
        "lfm2moe",
        "nemotron_h",
        "nemotron_h_moe",
        "bailingmoe3",
        "kimi_linear",
        "kimi_k3",
        "minimax_01",
        "deepseek4",
    }
)
KV_TYPE_BYTES_F16 = 2
RECURRENT_STATE_TYPE_BYTES_F32 = 4


class GGUFInspectError(ValueError):
    """Raised when a GGUF file cannot be inspected safely."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    type_name: str
    offset: int
    nbytes: int
    role: str
    layer: int | None
    is_expert: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dims": list(self.dims),
            "ggml_type": self.ggml_type,
            "type_name": self.type_name,
            "offset": self.offset,
            "nbytes": self.nbytes,
            "mib": round(self.nbytes / MIB, 6),
            "role": self.role,
            "layer": self.layer,
            "is_expert": self.is_expert,
        }


@dataclass(frozen=True)
class ModelSizeTable:
    """Exact per-layer and non-layer weight bytes for admission checks.

    ``layer_bytes`` contains only deployable transformer/trunk block tensors.
    Prediction/MTP blocks (``prediction_bytes``) are tracked separately and
    never charged to RPC slot budgets.  Token embeddings remain coordinator
    ``CPU_Mapped`` memory; output/global norm/other follow the last RPC/output
    slot.  ``total_bytes`` still includes every tensor category so metadata
    totals reconcile exactly.
    """

    layer_bytes: tuple[int, ...] = ()
    embedding_bytes: int = 0
    output_bytes: int = 0
    norm_bytes: int = 0
    other_bytes: int = 0
    moe: bool | None = None
    architecture: str | None = None
    expert_bytes: int = 0
    source: str = "explicit"
    # Prediction/MTP blocks (for example Qwen3.5 ``blk.40.*`` with
    # ``nextn_predict_layers=1``) are not deployable repeating transformer
    # blocks.  ``layer_bytes`` covers only deployable trunk blocks; prediction
    # block bytes are tracked separately in ``prediction_bytes`` and included
    # in ``total_bytes`` so metadata totals still reconcile exactly.
    prediction_bytes: int = 0
    prediction_layers: tuple[int, ...] = ()
    prediction_blocks: int = 0
    transformer_blocks: int | None = None

    def __post_init__(self) -> None:
        layers = tuple(int(value) for value in self.layer_bytes)
        if any(value < 0 for value in layers):
            raise ValueError("layer_bytes must be non-negative")
        object.__setattr__(self, "layer_bytes", layers)
        for name in ("embedding_bytes", "output_bytes", "norm_bytes", "other_bytes", "expert_bytes", "prediction_bytes"):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)
        prediction = tuple(sorted({int(layer) for layer in self.prediction_layers}))
        if any(layer < 0 for layer in prediction):
            raise ValueError("prediction_layers must be non-negative")
        prediction_blocks = int(self.prediction_blocks or len(prediction))
        if prediction_blocks < len(prediction):
            prediction_blocks = len(prediction)
        object.__setattr__(self, "prediction_layers", prediction)
        object.__setattr__(self, "prediction_blocks", prediction_blocks)
        if self.transformer_blocks is None:
            transformer = (
                max(0, len(layers) - prediction_blocks)
                if self.prediction_bytes == 0 and self.prediction_blocks == 0
                else len(layers)
            )
        else:
            transformer = int(self.transformer_blocks)
        if transformer < 0:
            raise ValueError("transformer_blocks must be non-negative")
        object.__setattr__(self, "transformer_blocks", transformer)

    @property
    def n_layers(self) -> int:
        return len(self.layer_bytes)

    @property
    def total_bytes(self) -> int:
        return int(sum(self.layer_bytes)) + (
            self.embedding_bytes
            + self.output_bytes
            + self.norm_bytes
            + self.other_bytes
            + self.prediction_bytes
        )

    @property
    def total_mib(self) -> float:
        return self.total_bytes / MIB

    @property
    def layer_sizes_mib(self) -> tuple[float, ...]:
        return tuple(value / MIB for value in self.layer_bytes)

    @property
    def coordinator_mapped_bytes(self) -> int:
        """Weights llama.cpp keeps in coordinator ``CPU_Mapped`` memory."""
        return int(self.embedding_bytes)

    @property
    def coordinator_mapped_mib(self) -> float:
        return self.coordinator_mapped_bytes / MIB

    @property
    def rpc_weight_bytes(self) -> int:
        """Deployable weights placed on RPC devices.

        Excludes coordinator-mapped embeddings and unused prediction/MTP block
        tensors (which llama.cpp skips for normal serving when load_mtp=false).
        """
        return (
            int(self.total_bytes)
            - self.coordinator_mapped_bytes
            - int(self.prediction_bytes)
        )

    @property
    def rpc_weight_mib(self) -> float:
        return self.rpc_weight_bytes / MIB

    @property
    def prediction_mib(self) -> float:
        return int(self.prediction_bytes) / MIB

    @property
    def runtime_layer_units(self) -> int:
        """llama.cpp offload units: trunk+prediction blocks plus output unit."""
        block_units = int(self.n_layers) + int(self.prediction_blocks)
        return block_units + (1 if block_units > 0 else 0)

    @property
    def prediction_layer_bytes(self) -> tuple[int, ...]:
        # Deployable layer_bytes exclude prediction blocks; prediction bytes
        # are represented as a separate budget entry.
        if self.prediction_bytes > 0:
            return (int(self.prediction_bytes),)
        return ()

    @property
    def transformer_layer_bytes(self) -> tuple[int, ...]:
        return tuple(self.layer_bytes)

    def as_dict(self, *, include_layers: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "source": self.source,
            "n_layers": self.n_layers,
            "transformer_blocks": self.transformer_blocks,
            "prediction_blocks": self.prediction_blocks,
            "prediction_layers": list(self.prediction_layers),
            "layer_bytes": list(self.layer_bytes),
            "layer_sizes_mib": [round(value, 6) for value in self.layer_sizes_mib],
            "embedding_bytes": self.embedding_bytes,
            "coordinator_mapped_bytes": self.coordinator_mapped_bytes,
            "coordinator_mapped_mib": round(self.coordinator_mapped_mib, 6),
            "rpc_weight_bytes": self.rpc_weight_bytes,
            "rpc_weight_mib": round(self.rpc_weight_mib, 6),
            "prediction_bytes": self.prediction_bytes,
            "prediction_mib": round(self.prediction_mib, 6),
            "output_bytes": self.output_bytes,
            "norm_bytes": self.norm_bytes,
            "other_bytes": self.other_bytes,
            "expert_bytes": self.expert_bytes,
            "total_bytes": self.total_bytes,
            "total_mib": round(self.total_mib, 6),
            "moe": self.moe,
            "architecture": self.architecture,
        }
        if not include_layers:
            data.pop("layer_bytes", None)
            data.pop("layer_sizes_mib", None)
        return data

    def with_non_layer(
        self,
        *,
        embedding_bytes: int | None = None,
        output_bytes: int | None = None,
        norm_bytes: int | None = None,
        other_bytes: int | None = None,
    ) -> "ModelSizeTable":
        return replace(
            self,
            embedding_bytes=self.embedding_bytes if embedding_bytes is None else int(embedding_bytes),
            output_bytes=self.output_bytes if output_bytes is None else int(output_bytes),
            norm_bytes=self.norm_bytes if norm_bytes is None else int(norm_bytes),
            other_bytes=self.other_bytes if other_bytes is None else int(other_bytes),
        )


@dataclass(frozen=True)
class GGUFInfo:
    ok: bool
    path: str
    error: str | None = None
    version: int | None = None
    tensor_count: int = 0
    kv_count: int = 0
    architecture: str | None = None
    quant: str | None = None
    alignment: int = DEFAULT_ALIGNMENT
    n_layers: int = 0
    transformer_blocks: int = 0
    prediction_blocks: int = 0
    prediction_layers: tuple[int, ...] = ()
    layer_bytes: tuple[int, ...] = ()
    layer_expert_bytes: tuple[int, ...] = ()
    embedding_bytes: int = 0
    output_bytes: int = 0
    norm_bytes: int = 0
    other_bytes: int = 0
    total_bytes: int = 0
    file_size_bytes: int = 0
    data_offset: int = 0
    data_truncated: bool = False
    moe: bool | None = None
    expert_count: int | None = None
    context_length: int | None = None
    block_count: int | None = None
    nextn_predict_layers: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: tuple[TensorInfo, ...] = ()

    @property
    def layer_sizes_mib(self) -> tuple[float, ...]:
        return tuple(value / MIB for value in self.layer_bytes)

    @property
    def coordinator_mapped_bytes(self) -> int:
        """Token embedding bytes loaded into coordinator ``CPU_Mapped`` memory."""
        return int(self.embedding_bytes)

    @property
    def coordinator_mapped_mib(self) -> float:
        return self.coordinator_mapped_bytes / MIB

    @property
    def rpc_weight_bytes(self) -> int:
        """Deployable weights offloaded to RPC devices.

        Excludes coordinator ``CPU_Mapped`` embeddings and prediction/MTP block
        tensors (skipped by normal llama.cpp serving when load_mtp=false).
        """
        return (
            int(self.total_bytes)
            - self.coordinator_mapped_bytes
            - int(self.prediction_bytes)
        )

    @property
    def rpc_weight_mib(self) -> float:
        return self.rpc_weight_bytes / MIB

    @property
    def prediction_layer_bytes(self) -> tuple[int, ...]:
        prediction = set(self.prediction_layers)
        if prediction:
            return tuple(
                value for index, value in enumerate(self.layer_bytes) if index in prediction
            )
        if self.prediction_blocks > 0:
            count = min(self.prediction_blocks, len(self.layer_bytes))
            return tuple(self.layer_bytes[len(self.layer_bytes) - count :]) if count else ()
        return ()

    @property
    def transformer_layer_bytes(self) -> tuple[int, ...]:
        prediction = set(self.prediction_layers)
        if prediction:
            return tuple(
                value for index, value in enumerate(self.layer_bytes) if index not in prediction
            )
        if self.prediction_blocks > 0:
            count = min(self.prediction_blocks, len(self.layer_bytes))
            return tuple(self.layer_bytes[: len(self.layer_bytes) - count])
        return tuple(self.layer_bytes)

    @property
    def prediction_bytes(self) -> int:
        return int(sum(self.prediction_layer_bytes))

    @property
    def transformer_bytes(self) -> int:
        return int(sum(self.transformer_layer_bytes))

    @property
    def trunk_layer_bytes(self) -> tuple[int, ...]:
        """Deployable transformer/trunk blocks (prediction/MTP blocks excluded)."""
        return self.transformer_layer_bytes

    @property
    def deployable_layer_bytes(self) -> tuple[int, ...]:
        return self.transformer_layer_bytes

    @property
    def deployable_layer_count(self) -> int:
        return int(self.transformer_blocks)

    @property
    def output_layer_units(self) -> int:
        """llama.cpp always offloads an output layer unit after block tensors."""
        return 1 if self.n_layers > 0 else 0

    @property
    def runtime_layer_units(self) -> int:
        # All metadata blocks (trunk + prediction/MTP) consume tensor-split
        # units even when prediction tensors are skipped, followed by output.
        return int(self.n_layers) + self.output_layer_units

    def estimate_kv_cache(self, ctx: int | None, **kwargs: Any) -> "KVCacheEstimate":
        return estimate_kv_cache(self, ctx, **kwargs)

    @property
    def layer_tensor_bytes(self) -> tuple[int, ...]:
        return self.layer_bytes

    @property
    def weight_bytes(self) -> int:
        return self.total_bytes

    @property
    def weight_mib(self) -> float:
        return self.total_bytes / MIB

    @property
    def layer_expert_mib(self) -> tuple[float, ...]:
        return tuple(value / MIB for value in self.layer_expert_bytes)

    @property
    def size_table(self) -> ModelSizeTable | None:
        if not self.ok:
            return None
        return ModelSizeTable(
            layer_bytes=self.transformer_layer_bytes,
            embedding_bytes=self.embedding_bytes,
            output_bytes=self.output_bytes,
            norm_bytes=self.norm_bytes,
            other_bytes=self.other_bytes,
            moe=self.moe,
            architecture=self.architecture,
            expert_bytes=int(sum(self.layer_expert_bytes)),
            source="gguf",
            prediction_bytes=self.prediction_bytes,
            prediction_layers=self.prediction_layers,
            prediction_blocks=self.prediction_blocks,
            transformer_blocks=self.transformer_blocks,
        )

    def as_dict(self, *, include_tensors: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ok": self.ok,
            "path": self.path,
            "error": self.error,
            "version": self.version,
            "tensor_count": self.tensor_count,
            "kv_count": self.kv_count,
            "architecture": self.architecture,
            "quant": self.quant,
            "alignment": self.alignment,
            "n_layers": self.n_layers,
            "transformer_blocks": self.transformer_blocks,
            "prediction_blocks": self.prediction_blocks,
            "prediction_layers": list(self.prediction_layers),
            "runtime_layer_units": self.runtime_layer_units,
            "output_layer_units": self.output_layer_units,
            "layer_bytes": list(self.layer_bytes),
            "layer_sizes_mib": [round(value, 6) for value in self.layer_sizes_mib],
            "transformer_bytes": self.transformer_bytes,
            "prediction_bytes": self.prediction_bytes,
            "prediction_mib": round(self.prediction_bytes / MIB, 6),
            "deployable_layer_count": self.deployable_layer_count,
            "layer_expert_bytes": list(self.layer_expert_bytes),
            "embedding_bytes": self.embedding_bytes,
            "coordinator_mapped_bytes": self.coordinator_mapped_bytes,
            "coordinator_mapped_mib": round(self.coordinator_mapped_mib, 6),
            "rpc_weight_bytes": self.rpc_weight_bytes,
            "rpc_weight_mib": round(self.rpc_weight_mib, 6),
            "output_bytes": self.output_bytes,
            "norm_bytes": self.norm_bytes,
            "other_bytes": self.other_bytes,
            "total_bytes": self.total_bytes,
            "weight_mib": round(self.weight_mib, 6),
            "file_size_bytes": self.file_size_bytes,
            "data_offset": self.data_offset,
            "data_truncated": self.data_truncated,
            "moe": self.moe,
            "expert_count": self.expert_count,
            "context_length": self.context_length,
            "block_count": self.block_count,
            "nextn_predict_layers": self.nextn_predict_layers,
            "metadata": dict(self.metadata),
            "tensor_count_declared": self.tensor_count,
        }
        if include_tensors:
            data["tensors"] = [tensor.as_dict() for tensor in self.tensors]
        return data


def _check_nonneg_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{label} must be an integer byte count")
        value = int(value)
    value = int(value)
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def size_table_from_explicit(
    layer_bytes: Sequence[int | float] | None = None,
    layer_sizes_mib: Sequence[int | float] | None = None,
    *,
    n_layers: int | None = None,
    embedding_bytes: int = 0,
    output_bytes: int = 0,
    norm_bytes: int = 0,
    other_bytes: int = 0,
    moe: bool | None = None,
    architecture: str | None = None,
    expert_bytes: int = 0,
    source: str = "explicit",
    prediction_bytes: int = 0,
    prediction_layers: Sequence[int] | None = None,
    prediction_blocks: int = 0,
    transformer_blocks: int | None = None,
) -> ModelSizeTable:
    """Build a ModelSizeTable from explicit test sizes (bytes or MiB)."""
    if layer_bytes is not None and layer_sizes_mib is not None:
        raise ValueError("provide either layer_bytes or layer_sizes_mib, not both")
    if layer_sizes_mib is not None:
        layers: list[int] = []
        for index, value in enumerate(layer_sizes_mib):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"layer_sizes_mib[{index}] must be numeric")
            number = float(value)
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"layer_sizes_mib[{index}] must be finite and >= 0")
            layers.append(int(round(number * MIB)))
    elif layer_bytes is not None:
        layers = [
            _check_nonneg_int(value, f"layer_bytes[{index}]")
            for index, value in enumerate(layer_bytes)
        ]
    else:
        layers = []
    if n_layers is not None:
        count = _check_nonneg_int(n_layers, "n_layers")
        if not layers:
            layers = [0] * count
        elif len(layers) != count:
            raise ValueError(
                f"n_layers={count} does not match len(layer_bytes)={len(layers)}"
            )
    prediction = tuple(int(layer) for layer in (prediction_layers or ()))
    return ModelSizeTable(
        layer_bytes=tuple(layers),
        embedding_bytes=_check_nonneg_int(embedding_bytes, "embedding_bytes"),
        output_bytes=_check_nonneg_int(output_bytes, "output_bytes"),
        norm_bytes=_check_nonneg_int(norm_bytes, "norm_bytes"),
        other_bytes=_check_nonneg_int(other_bytes, "other_bytes"),
        moe=moe,
        architecture=architecture,
        expert_bytes=_check_nonneg_int(expert_bytes, "expert_bytes"),
        source=source,
        prediction_bytes=_check_nonneg_int(prediction_bytes, "prediction_bytes"),
        prediction_layers=prediction,
        prediction_blocks=int(prediction_blocks or len(prediction)),
        transformer_blocks=transformer_blocks,
    )


def size_table_from_layer_mib(
    layer_sizes_mib: Sequence[int | float],
    **kwargs: Any,
) -> ModelSizeTable:
    return size_table_from_explicit(layer_sizes_mib=layer_sizes_mib, **kwargs)


def _is_prediction_tensor_name(name: str) -> bool:
    lowered = name.lower()
    return ".nextn." in lowered or bool(_NEXTN_RE.search(name))


def _classify_tensor_name(name: str) -> tuple[str, int | None, bool]:
    block_match = _BLK_RE.search(name)
    if block_match:
        layer = int(block_match.group(1))
        is_expert = bool(_EXPERT_RE.search(name))
        return "layer", layer, is_expert
    lowered = name.lower()
    if _EMBED_RE.search(name):
        return "embedding", None, False
    if _OUTPUT_RE.search(name):
        return "output", None, False
    if "norm" in lowered:
        return "norm", None, False
    return "other", None, False


def size_table_from_tensor_sizes(
    tensor_sizes: Mapping[str, int | float],
    *,
    units: str = "bytes",
    moe: bool | None = None,
    architecture: str | None = None,
    prediction_layers: Sequence[int] | None = None,
) -> ModelSizeTable:
    """Build a ModelSizeTable from an explicit test tensor name->size table.

    ``units`` may be ``"bytes"`` or ``"mib"``.  Tensor names are classified
    with the same rules as real GGUF tensors.
    """
    unit = str(units or "bytes").strip().lower()
    if unit not in {"bytes", "mib", "mib_float"}:
        raise ValueError("units must be 'bytes' or 'mib'")
    layer_map: dict[int, int] = {}
    prediction_set = {int(layer) for layer in (prediction_layers or ())}
    embed = output = norm = other = expert = 0
    for raw_name, raw_value in tensor_sizes.items():
        name = str(raw_name)
        value = float(raw_value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"tensor {name!r} size must be finite and >= 0")
        size = int(round(value * MIB)) if unit != "bytes" else _check_nonneg_int(raw_value, f"tensor {name!r}")
        role, layer, is_expert = _classify_tensor_name(name)
        if role == "layer" and layer is not None:
            layer_map[layer] = layer_map.get(layer, 0) + size
            if is_expert:
                expert += size
            if _is_prediction_tensor_name(name):
                prediction_set.add(layer)
        elif role == "embedding":
            embed += size
        elif role == "output":
            output += size
        elif role == "norm":
            norm += size
        else:
            other += size
    prediction_bytes = sum(
        layer_map.get(layer, 0) for layer in prediction_set
    )
    trunk_indices = [index for index in layer_map if index not in prediction_set]
    n_layers = (max(trunk_indices) + 1) if trunk_indices else 0
    layers = [layer_map.get(index, 0) for index in range(n_layers)]
    if moe is None and expert > 0:
        moe = True
    prediction = tuple(sorted(layer for layer in prediction_set if layer >= 0))
    return ModelSizeTable(
        layer_bytes=tuple(layers),
        embedding_bytes=embed,
        output_bytes=output,
        norm_bytes=norm,
        other_bytes=other,
        moe=moe,
        architecture=architecture,
        expert_bytes=expert,
        source="explicit_tensor_table",
        prediction_bytes=prediction_bytes,
        prediction_layers=prediction,
        prediction_blocks=len(prediction),
        transformer_blocks=n_layers,
    )


def tensor_nbytes(dims: Sequence[int], ggml_type: int) -> int:
    """Exact tensor byte size from GGML dimensions and quant type."""
    if not dims:
        raise GGUFInspectError("tensor has no dimensions")
    n_elem = 1
    for dim in dims:
        value = int(dim)
        if value <= 0:
            raise GGUFInspectError(f"invalid tensor dimension {value}")
        n_elem *= value
        if n_elem > _MAX_ELEMENT_PRODUCT:
            raise GGUFInspectError("tensor element count too large")
    sizes = GGML_QUANT_SIZES.get(int(ggml_type))
    if sizes is None:
        raise GGUFInspectError(f"unsupported ggml type: {ggml_type}")
    block_size, type_size = sizes
    if block_size <= 0 or type_size <= 0:
        raise GGUFInspectError(f"invalid quant size for ggml type {ggml_type}")
    if n_elem % block_size != 0:
        raise GGUFInspectError(
            f"tensor element count {n_elem} is not a multiple of "
            f"block size {block_size} for ggml type {ggml_type}"
        )
    return int((n_elem // block_size) * type_size)


class _Reader:
    def __init__(self, stream: BinaryIO, file_size: int) -> None:
        self.stream = stream
        self.file_size = int(file_size)

    def position(self) -> int:
        return int(self.stream.tell())

    def remaining(self) -> int:
        return max(0, self.file_size - self.position())

    def read_exact(self, count: int) -> bytes:
        if count < 0 or count > self.remaining():
            raise GGUFInspectError(
                f"unexpected EOF at offset {self.position()} "
                f"(wanted {count} bytes, {self.remaining()} remaining)"
            )
        data = self.stream.read(count)
        if len(data) != count:
            raise GGUFInspectError(
                f"unexpected EOF at offset {self.position()} "
                f"(wanted {count} bytes, got {len(data)})"
            )
        return data

    def skip(self, count: int) -> None:
        if count < 0 or count > self.remaining():
            raise GGUFInspectError(
                f"unexpected EOF at offset {self.position()} (skipping {count} bytes)"
            )
        self.stream.seek(count, 1)

    def u8(self) -> int:
        return self.read_exact(1)[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.read_exact(2))[0]

    def i16(self) -> int:
        return struct.unpack("<h", self.read_exact(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read_exact(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read_exact(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read_exact(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.read_exact(8))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.read_exact(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.read_exact(8))[0]

    def string(self, *, max_bytes: int = _MAX_STRING_BYTES) -> str:
        length = self.u64()
        if length > max_bytes:
            raise GGUFInspectError(f"string length too large: {length}")
        raw = self.read_exact(int(length))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFInspectError("invalid UTF-8 string in GGUF metadata") from exc


def _skip_value(reader: _Reader, vtype: int, depth: int = 0) -> None:
    if depth > 8:
        raise GGUFInspectError("GGUF metadata nesting too deep")
    fixed = _FIXED_VALUE_SIZES.get(vtype)
    if fixed is not None:
        reader.skip(fixed)
        return
    if vtype == _GTYPE_STRING:
        length = reader.u64()
        if length > _MAX_STRING_BYTES:
            raise GGUFInspectError(f"string length too large: {length}")
        reader.skip(int(length))
        return
    if vtype == _GTYPE_ARRAY:
        etype = reader.u32()
        count = reader.u64()
        if count > _MAX_ARRAY_ELEMENTS:
            raise GGUFInspectError(f"array length too large: {count}")
        fixed_elem = _FIXED_VALUE_SIZES.get(etype)
        if fixed_elem is not None:
            reader.skip(int(count) * fixed_elem)
            return
        if etype == _GTYPE_STRING:
            # Strings are length-prefixed; each element needs at least 8 bytes.
            if count > reader.remaining() // 8 + 1:
                raise GGUFInspectError("array count exceeds file size")
            for _ in range(int(count)):
                length = reader.u64()
                if length > _MAX_STRING_BYTES:
                    raise GGUFInspectError(f"string length too large: {length}")
                reader.skip(int(length))
            return
        if etype == _GTYPE_ARRAY:
            if count > reader.remaining() // 12 + 1:
                raise GGUFInspectError("array count exceeds file size")
            for _ in range(int(count)):
                _skip_value(reader, _GTYPE_ARRAY, depth + 1)
            return
        raise GGUFInspectError(f"unknown GGUF array element type: {etype}")
    raise GGUFInspectError(f"unknown GGUF value type: {vtype}")


def _read_scalar_value(reader: _Reader, vtype: int) -> Any:
    if vtype == _GTYPE_UINT8:
        return reader.u8()
    if vtype == _GTYPE_INT8:
        return struct.unpack("<b", reader.read_exact(1))[0]
    if vtype == _GTYPE_UINT16:
        return reader.u16()
    if vtype == _GTYPE_INT16:
        return reader.i16()
    if vtype == _GTYPE_UINT32:
        return reader.u32()
    if vtype == _GTYPE_INT32:
        return reader.i32()
    if vtype == _GTYPE_FLOAT32:
        return reader.f32()
    if vtype == _GTYPE_BOOL:
        return bool(reader.u8())
    if vtype == _GTYPE_STRING:
        return reader.string()
    if vtype == _GTYPE_UINT64:
        return reader.u64()
    if vtype == _GTYPE_INT64:
        return reader.i64()
    if vtype == _GTYPE_FLOAT64:
        return reader.f64()
    raise GGUFInspectError(f"value type {vtype} is not scalar")


_MAX_INTERESTING_ARRAY_ELEMENTS = 4096


def _read_interesting_array(reader: _Reader, key: str) -> list[Any]:
    """Read a small numeric metadata array needed for admission math.

    Large arrays (tokenizer vocabulary/merges) are never read because
    ``_interesting_key`` excludes them.  Unexpected element types or
    unreasonably large arrays fail closed.
    """
    etype = reader.u32()
    count = reader.u64()
    if count > _MAX_INTERESTING_ARRAY_ELEMENTS:
        raise GGUFInspectError(
            f"metadata array {key!r} unreasonably large: {count}"
        )
    if etype not in _FIXED_VALUE_SIZES:
        raise GGUFInspectError(
            f"metadata array {key!r} has unsupported element type {etype}"
        )
    values: list[Any] = []
    for _ in range(int(count)):
        raw = reader.read_exact(_FIXED_VALUE_SIZES[etype])
        if etype == _GTYPE_UINT8:
            value: Any = raw[0]
        elif etype == _GTYPE_INT8:
            value = struct.unpack("<b", raw)[0]
        elif etype == _GTYPE_UINT16:
            value = struct.unpack("<H", raw)[0]
        elif etype == _GTYPE_INT16:
            value = struct.unpack("<h", raw)[0]
        elif etype == _GTYPE_UINT32:
            value = struct.unpack("<I", raw)[0]
        elif etype == _GTYPE_INT32:
            value = struct.unpack("<i", raw)[0]
        elif etype == _GTYPE_FLOAT32:
            value = struct.unpack("<f", raw)[0]
        elif etype == _GTYPE_BOOL:
            value = bool(raw[0])
        elif etype == _GTYPE_UINT64:
            value = struct.unpack("<Q", raw)[0]
        elif etype == _GTYPE_INT64:
            value = struct.unpack("<q", raw)[0]
        elif etype == _GTYPE_FLOAT64:
            value = struct.unpack("<d", raw)[0]
        else:  # pragma: no cover - guarded above
            raise GGUFInspectError(
                f"metadata array {key!r} has unsupported element type {etype}"
            )
        values.append(value)
    return values


def _validate_int_metadata(
    metadata: Mapping[str, Any],
    key: str,
    *,
    minimum: int = 0,
) -> int | None:
    if key not in metadata:
        return None
    value = metadata[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise GGUFInspectError(
            f"invalid {key} metadata value {value!r} (expected integer >= {minimum})"
        )
    return int(value)


def _validate_layer_int_metadata(
    metadata: Mapping[str, Any],
    key: str,
    *,
    maximum_layers: int | None = None,
    minimum: int = 1,
) -> None:
    if key not in metadata:
        return
    value = metadata[key]
    if isinstance(value, list):
        if not value:
            raise GGUFInspectError(f"invalid {key} metadata: empty array")
        if maximum_layers is not None and len(value) > maximum_layers:
            raise GGUFInspectError(
                f"invalid {key} metadata: {len(value)} entries exceed block count {maximum_layers}"
            )
        for index, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
                raise GGUFInspectError(
                    f"invalid {key}[{index}] metadata value {item!r} "
                    f"(expected integer >= {minimum})"
                )
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise GGUFInspectError(
            f"invalid {key} metadata value {value!r} (expected integer >= {minimum})"
        )


_INTERESTING_KEY_SUFFIXES = (
    ".block_count",
    ".context_length",
    ".expert_count",
    ".expert_used_count",
    ".embedding_length",
    ".feed_forward_length",
    # Attention / KV metadata (needed for architecture-specific KV estimation)
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.key_length_swa",
    ".attention.value_length_swa",
    ".attention.recurrent_layers",
    # MTP / hybrid linear-attention metadata
    ".nextn_predict_layers",
    ".full_attention_interval",
    ".ssm.conv_kernel",
    ".ssm.inner_size",
    ".ssm.state_size",
    ".ssm.time_step_rank",
    ".ssm.group_count",
)


def _interesting_key(key: str) -> bool:
    if key in {
        "general.architecture",
        "general.file_type",
        "general.alignment",
        "general.name",
    }:
        return True
    return key.endswith(_INTERESTING_KEY_SUFFIXES)


def _infer_quant(metadata: Mapping[str, Any], type_counts: Mapping[int, int]) -> str | None:
    file_type = metadata.get("general.file_type")
    if isinstance(file_type, int) and not isinstance(file_type, bool):
        if file_type in FILE_TYPE_NAMES:
            return FILE_TYPE_NAMES[file_type]
    if type_counts:
        ranked = sorted(type_counts.items(), key=lambda item: (-item[1], item[0]))
        for ggml_type, _count in ranked:
            name = GGML_TYPE_NAMES.get(ggml_type)
            if name and name not in {"F32", "F16", "BF16", "I8", "I16", "I32", "I64", "F64"}:
                return name
        return GGML_TYPE_NAMES.get(ranked[0][0])
    return None


def _error_info(path: Path, error: str, *, file_size: int = 0) -> GGUFInfo:
    return GGUFInfo(
        ok=False,
        path=str(path),
        error=error,
        file_size_bytes=file_size,
    )


def inspect_gguf(path: str | Path) -> GGUFInfo:
    """Inspect a GGUF file and return exact size metadata.

    Missing/malformed/unsupported files return ``ok=False`` with an error
    instead of raising.  Metadata-only synthetic fixtures with no payload are
    accepted; a partially present/truncated payload is flagged via
    ``data_truncated`` and rejected by ``inspect_gguf_strict``.
    """
    path = Path(path)
    try:
        file_size = path.stat().st_size
        if not path.is_file():
            return _error_info(path, f"not a file: {path}", file_size=file_size)
        with path.open("rb") as stream:
            return _parse_gguf(stream, path, file_size)
    except (GGUFInspectError, OSError, struct.error, UnicodeError, ValueError, OverflowError) as exc:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        return _error_info(path, str(exc), file_size=size)


def inspect_gguf_strict(path: str | Path) -> GGUFInfo:
    """Like inspect_gguf, but raises GGUFInspectError on malformed files."""
    info = inspect_gguf(path)
    if not info.ok:
        raise GGUFInspectError(info.error or f"failed to inspect GGUF: {path}")
    if info.data_truncated:
        raise GGUFInspectError(
            f"GGUF tensor payload is truncated: {info.path} "
            f"(declared data beyond {info.file_size_bytes} bytes)"
        )
    return info


def _parse_gguf(stream: BinaryIO, path: Path, file_size: int) -> GGUFInfo:
    reader = _Reader(stream, file_size)
    magic = reader.read_exact(4)
    if magic != GGUF_MAGIC:
        raise GGUFInspectError(f"not a GGUF file (magic={magic!r})")
    version = reader.u32()
    if version not in SUPPORTED_VERSIONS:
        raise GGUFInspectError(f"unsupported GGUF version: {version}")
    tensor_count = reader.u64()
    kv_count = reader.u64()
    if tensor_count > _MAX_TENSOR_COUNT:
        raise GGUFInspectError(f"tensor count unreasonably large: {tensor_count}")
    if kv_count > _MAX_KV_COUNT:
        raise GGUFInspectError(f"metadata KV count unreasonably large: {kv_count}")
    if tensor_count > (file_size // 16) + 1:
        raise GGUFInspectError("tensor count exceeds file size")
    if kv_count > (file_size // 8) + 1:
        raise GGUFInspectError("KV count exceeds file size")

    metadata: dict[str, Any] = {}
    for _ in range(int(kv_count)):
        key = reader.string()
        vtype = reader.u32()
        if vtype == _GTYPE_ARRAY:
            if _interesting_key(key):
                metadata[key] = _read_interesting_array(reader, key)
            else:
                _skip_value(reader, vtype)
            continue
        if _interesting_key(key):
            metadata[key] = _read_scalar_value(reader, vtype)
        else:
            _skip_value(reader, vtype)

    tensors: list[TensorInfo] = []
    type_counts: dict[int, int] = {}
    layer_bytes_map: dict[int, int] = {}
    layer_expert_map: dict[int, int] = {}
    prediction_layer_set: set[int] = set()
    embed_bytes = output_bytes = norm_bytes = other_bytes = 0
    max_data_end = 0

    for _ in range(int(tensor_count)):
        name = reader.string()
        n_dims = reader.u32()
        if n_dims <= 0 or n_dims > _MAX_DIMS:
            raise GGUFInspectError(f"tensor {name!r}: invalid dimension count {n_dims}")
        dims = tuple(reader.u64() for _ in range(int(n_dims)))
        ggml_type = reader.u32()
        offset = reader.u64()
        if offset > _MAX_ELEMENT_PRODUCT:
            raise GGUFInspectError(f"tensor {name!r}: offset too large")
        type_name = GGML_TYPE_NAMES.get(ggml_type)
        if type_name is None:
            raise GGUFInspectError(f"tensor {name!r}: unsupported ggml type {ggml_type}")
        nbytes = tensor_nbytes(dims, ggml_type)
        role, layer, is_expert = _classify_tensor_name(name)
        tensor = TensorInfo(
            name=name,
            dims=dims,
            ggml_type=ggml_type,
            type_name=type_name,
            offset=int(offset),
            nbytes=nbytes,
            role=role,
            layer=layer,
            is_expert=is_expert,
        )
        tensors.append(tensor)
        type_counts[ggml_type] = type_counts.get(ggml_type, 0) + 1
        max_data_end = max(max_data_end, int(offset) + nbytes)
        if role == "layer" and layer is not None:
            layer_bytes_map[layer] = layer_bytes_map.get(layer, 0) + nbytes
            if is_expert:
                layer_expert_map[layer] = layer_expert_map.get(layer, 0) + nbytes
            if _is_prediction_tensor_name(name):
                prediction_layer_set.add(layer)
        elif role == "embedding":
            embed_bytes += nbytes
        elif role == "output":
            output_bytes += nbytes
        elif role == "norm":
            norm_bytes += nbytes
        else:
            other_bytes += nbytes

    architecture = metadata.get("general.architecture")
    if not isinstance(architecture, str):
        architecture = None
    alignment_raw = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    alignment = DEFAULT_ALIGNMENT
    if isinstance(alignment_raw, int) and not isinstance(alignment_raw, bool):
        if alignment_raw <= 0 or alignment_raw > (1 << 20):
            raise GGUFInspectError(f"invalid general.alignment: {alignment_raw}")
        alignment = int(alignment_raw)

    data_offset = (reader.position() + alignment - 1) // alignment * alignment
    data_truncated = bool(
        file_size > data_offset and max_data_end > 0 and data_offset + max_data_end > file_size
    )

    block_count: int | None = None
    expert_count: int | None = None
    context_length: int | None = None
    nextn_predict_layers: int | None = None
    if architecture:
        block_count = _validate_int_metadata(
            metadata, f"{architecture}.block_count", minimum=1
        )
        expert_count = _validate_int_metadata(
            metadata, f"{architecture}.expert_count", minimum=0
        )
        context_length = _validate_int_metadata(
            metadata, f"{architecture}.context_length", minimum=1
        )
        _validate_int_metadata(
            metadata, f"{architecture}.embedding_length", minimum=1
        )
        _validate_int_metadata(
            metadata, f"{architecture}.feed_forward_length", minimum=1
        )
        _validate_int_metadata(
            metadata, f"{architecture}.expert_used_count", minimum=0
        )
        nextn_predict_layers = _validate_int_metadata(
            metadata, f"{architecture}.nextn_predict_layers", minimum=0
        )
        if (
            nextn_predict_layers is not None
            and block_count is not None
            and nextn_predict_layers > block_count
        ):
            raise GGUFInspectError(
                f"{architecture}.nextn_predict_layers={nextn_predict_layers} "
                f"exceeds block_count={block_count}"
            )
        inferred_for_validation = (
            max(layer_bytes_map) + 1 if layer_bytes_map else block_count
        )
        _validate_layer_int_metadata(
            metadata,
            f"{architecture}.attention.head_count",
            maximum_layers=inferred_for_validation,
            minimum=1,
        )
        _validate_layer_int_metadata(
            metadata,
            f"{architecture}.attention.head_count_kv",
            maximum_layers=inferred_for_validation,
            minimum=1,
        )
        _validate_layer_int_metadata(
            metadata,
            f"{architecture}.attention.key_length",
            maximum_layers=inferred_for_validation,
            minimum=1,
        )
        _validate_layer_int_metadata(
            metadata,
            f"{architecture}.attention.value_length",
            maximum_layers=inferred_for_validation,
            minimum=1,
        )
        for suffix in (
            ".full_attention_interval",
            ".ssm.conv_kernel",
            ".ssm.inner_size",
            ".ssm.state_size",
            ".ssm.time_step_rank",
            ".ssm.group_count",
        ):
            _validate_int_metadata(
                metadata, f"{architecture}{suffix}", minimum=1
            )
        head_count_value = metadata.get(f"{architecture}.attention.head_count")
        head_kv_value = metadata.get(f"{architecture}.attention.head_count_kv")
        if isinstance(head_count_value, int) and isinstance(head_kv_value, int):
            if head_kv_value > head_count_value:
                raise GGUFInspectError(
                    f"{architecture}.attention.head_count_kv={head_kv_value} "
                    f"exceeds head_count={head_count_value}"
                )

    inferred_layers = (max(layer_bytes_map) + 1) if layer_bytes_map else 0
    n_layers = max(block_count or 0, inferred_layers)
    if nextn_predict_layers is not None and nextn_predict_layers > n_layers:
        raise GGUFInspectError(
            f"nextn_predict_layers={nextn_predict_layers} exceeds layer count {n_layers}"
        )
    if nextn_predict_layers:
        prediction_layer_set.update(
            range(n_layers - int(nextn_predict_layers), n_layers)
        )
    layer_bytes = tuple(layer_bytes_map.get(index, 0) for index in range(n_layers))
    layer_expert_bytes = tuple(layer_expert_map.get(index, 0) for index in range(n_layers))
    prediction_layers = tuple(
        sorted(layer for layer in prediction_layer_set if 0 <= layer < n_layers)
    )
    prediction_blocks = len(prediction_layers)
    transformer_blocks = max(0, n_layers - prediction_blocks)
    total_bytes = (
        sum(layer_bytes)
        + embed_bytes
        + output_bytes
        + norm_bytes
        + other_bytes
    )
    if total_bytes <= 0 and tensor_count > 0:
        raise GGUFInspectError("GGUF declares tensors but zero tensor bytes")
    moe: bool | None = None
    if expert_count is not None:
        moe = expert_count > 1
    elif any(tensor.is_expert for tensor in tensors):
        moe = True
    elif architecture:
        moe = "moe" in architecture.lower()

    return GGUFInfo(
        ok=True,
        path=str(path),
        error=None,
        version=version,
        tensor_count=int(tensor_count),
        kv_count=int(kv_count),
        architecture=architecture,
        quant=_infer_quant(metadata, type_counts),
        alignment=alignment,
        n_layers=n_layers,
        transformer_blocks=transformer_blocks,
        prediction_blocks=prediction_blocks,
        prediction_layers=prediction_layers,
        layer_bytes=layer_bytes,
        layer_expert_bytes=layer_expert_bytes,
        embedding_bytes=embed_bytes,
        output_bytes=output_bytes,
        norm_bytes=norm_bytes,
        other_bytes=other_bytes,
        total_bytes=total_bytes,
        file_size_bytes=file_size,
        data_offset=data_offset,
        data_truncated=data_truncated,
        moe=moe,
        expert_count=expert_count,
        context_length=context_length,
        block_count=block_count,
        nextn_predict_layers=nextn_predict_layers,
        metadata=metadata,
        tensors=tuple(tensors),
    )


@dataclass(frozen=True)
class KVCacheEstimate:
    """Architecture-specific llama.cpp KV/state cache estimate from metadata."""

    ok: bool
    ctx: int
    total_bytes: int = 0
    attention_kv_bytes: int = 0
    recurrent_state_bytes: int = 0
    attention_layers: int = 0
    recurrent_layers: int = 0
    kv_type_bytes: int = KV_TYPE_BYTES_F16
    architecture: str | None = None
    hybrid: bool = False
    source: str = "gguf_metadata"
    reason: str = ""
    error: str | None = None
    missing_fields: tuple[str, ...] = ()

    @property
    def total_mib(self) -> float:
        return self.total_bytes / MIB

    @property
    def attention_kv_mib(self) -> float:
        return self.attention_kv_bytes / MIB

    @property
    def recurrent_state_mib(self) -> float:
        return self.recurrent_state_bytes / MIB

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "ctx": self.ctx,
            "total_bytes": self.total_bytes,
            "total_mib": round(self.total_mib, 6),
            "attention_kv_bytes": self.attention_kv_bytes,
            "attention_kv_mib": round(self.attention_kv_mib, 6),
            "recurrent_state_bytes": self.recurrent_state_bytes,
            "recurrent_state_mib": round(self.recurrent_state_mib, 6),
            "attention_layers": self.attention_layers,
            "recurrent_layers": self.recurrent_layers,
            "kv_type_bytes": self.kv_type_bytes,
            "architecture": self.architecture,
            "hybrid": self.hybrid,
            "source": self.source,
            "reason": self.reason,
            "error": self.error,
            "missing_fields": list(self.missing_fields),
        }


def _extract_kv_metadata(
    model: "GGUFInfo | Mapping[str, Any] | None",
) -> tuple[dict[str, Any], str | None, int | None]:
    if model is None:
        return {}, None, None
    if isinstance(model, GGUFInfo):
        metadata = dict(model.metadata)
        return metadata, model.architecture, model.block_count
    if isinstance(model, Mapping):
        nested = model.get("metadata")
        if isinstance(nested, Mapping):
            metadata = dict(nested)
            arch = model.get("architecture") or metadata.get("general.architecture")
            block_hint = model.get("block_count")
            return metadata, (str(arch) if arch else None), (
                int(block_hint)
                if isinstance(block_hint, int) and not isinstance(block_hint, bool)
                else None
            )
        # Flat GGUF metadata mapping (e.g. model_profile's kv dict)
        metadata = dict(model)
        arch = metadata.get("general.architecture")
        return metadata, (str(arch) if isinstance(arch, str) and arch else None), None
    return {}, None, None


def estimate_kv_cache(
    model: "GGUFInfo | Mapping[str, Any] | None",
    ctx: int | None,
    *,
    kv_type_bytes: int = KV_TYPE_BYTES_F16,
    include_recurrent_state: bool = True,
    sequence_count: int = 1,
) -> KVCacheEstimate:
    """Compute llama.cpp KV/state cache bytes from GGUF metadata.

    Dense attention formula (K and V, f16 by default)::

        bytes = ctx * sum_layers[head_count_kv * (key_length + value_length)] * 2

    Hybrid gated-delta-net / Mamba-style recurrent layers have no growing KV
    tensor; their recurrent state is constant with context::

        rows = sequence_count  # n_seq_max * (1 + n_rs_seq) with default rollback 0
        n_embd_r = (conv_kernel - 1) * (inner_size + 2 * group_count * state_size)
        n_embd_s = state_size * inner_size
        bytes = recurrent_layers * (n_embd_r + n_embd_s) * 4 * rows

    Prediction/MTP blocks (``nextn_predict_layers``) are excluded from the
    main context cache, matching llama.cpp's ``il < hparams.n_layer()`` filter.
    Missing metadata returns ``ok=False`` (never a fabricated estimate);
    malformed metadata returns ``ok=False, reason="malformed_metadata"``.
    """
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 0:
        return KVCacheEstimate(
            ok=False,
            ctx=int(ctx) if isinstance(ctx, int) and not isinstance(ctx, bool) else 0,
            source="unavailable",
            reason="invalid_context",
            error=f"ctx must be a non-negative integer (got {ctx!r})",
        )
    if isinstance(kv_type_bytes, bool) or not isinstance(kv_type_bytes, int) or kv_type_bytes <= 0:
        return KVCacheEstimate(
            ok=False,
            ctx=ctx,
            source="unavailable",
            reason="invalid_arguments",
            error=f"kv_type_bytes must be a positive integer (got {kv_type_bytes!r})",
        )
    if (
        isinstance(sequence_count, bool)
        or not isinstance(sequence_count, int)
        or sequence_count <= 0
    ):
        return KVCacheEstimate(
            ok=False,
            ctx=ctx,
            source="unavailable",
            reason="invalid_arguments",
            error=f"sequence_count must be a positive integer (got {sequence_count!r})",
        )
    metadata, architecture, block_hint = _extract_kv_metadata(model)
    if not architecture:
        return KVCacheEstimate(
            ok=False,
            ctx=ctx,
            source="unavailable",
            reason="missing_metadata",
            error="GGUF architecture metadata is missing",
            missing_fields=("general.architecture",),
        )
    if ctx == 0:
        return KVCacheEstimate(
            ok=True,
            ctx=0,
            architecture=architecture,
            hybrid=architecture.lower() in HYBRID_KV_ARCHITECTURES,
        )

    def malformed(message: str) -> KVCacheEstimate:
        return KVCacheEstimate(
            ok=False,
            ctx=ctx,
            architecture=architecture,
            source="gguf_metadata",
            reason="malformed_metadata",
            error=message,
        )

    def lookup(suffix: str) -> Any:
        return metadata.get(f"{architecture}{suffix}")

    def missing_result(missing: list[str], *, hybrid: bool) -> KVCacheEstimate:
        return KVCacheEstimate(
            ok=False,
            ctx=ctx,
            architecture=architecture,
            hybrid=hybrid,
            source="gguf_metadata",
            reason="missing_metadata",
            error=(
                "GGUF KV metadata is incomplete for "
                f"{architecture}: missing {', '.join(missing)}"
            ),
            missing_fields=tuple(missing),
        )

    raw_block_count = lookup(".block_count")
    if raw_block_count is None:
        if block_hint is not None:
            raw_block_count = block_hint
        else:
            return missing_result([f"{architecture}.block_count"], hybrid=False)
    if (
        isinstance(raw_block_count, bool)
        or not isinstance(raw_block_count, int)
        or raw_block_count <= 0
    ):
        return malformed(f"invalid {architecture}.block_count={raw_block_count!r}")
    block_count = int(raw_block_count)

    raw_nextn = lookup(".nextn_predict_layers")
    if raw_nextn is None:
        nextn = 0
    elif isinstance(raw_nextn, bool) or not isinstance(raw_nextn, int) or raw_nextn < 0:
        return malformed(
            f"invalid {architecture}.nextn_predict_layers={raw_nextn!r}"
        )
    else:
        nextn = int(raw_nextn)
    if nextn > block_count:
        return malformed(
            f"nextn_predict_layers={nextn} exceeds block_count={block_count}"
        )
    trunk_layers = block_count - nextn
    if trunk_layers <= 0:
        return malformed(
            f"model has no trunk layers (block_count={block_count}, nextn={nextn})"
        )

    hybrid_keys = (".full_attention_interval", ".attention.recurrent_layers", ".ssm.state_size", ".ssm.inner_size")
    hybrid = architecture.lower() in HYBRID_KV_ARCHITECTURES or any(
        metadata.get(f"{architecture}{suffix}") is not None for suffix in hybrid_keys
    )

    raw_head_count = lookup(".attention.head_count")
    raw_head_kv = lookup(".attention.head_count_kv")
    raw_key_length = lookup(".attention.key_length")
    raw_value_length = lookup(".attention.value_length")
    raw_embedding_length = lookup(".embedding_length")

    def normalize_layer_values(
        raw: Any,
        label: str,
        *,
        minimum: int = 1,
    ) -> tuple[list[int] | None, KVCacheEstimate | None]:
        if raw is None:
            return None, None
        if isinstance(raw, list):
            if len(raw) != block_count:
                return None, malformed(
                    f"{label} array length {len(raw)} does not match block_count {block_count}"
                )
            values: list[int] = []
            for index, item in enumerate(raw):
                if (
                    isinstance(item, bool)
                    or not isinstance(item, int)
                    or item < minimum
                ):
                    return None, malformed(
                        f"invalid {label}[{index}]={item!r}"
                    )
                values.append(int(item))
            return values, None
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < minimum:
            return None, malformed(f"invalid {label}={raw!r}")
        return [int(raw)] * block_count, None

    head_count_values, err = normalize_layer_values(
        raw_head_count, f"{architecture}.attention.head_count", minimum=1
    )
    if err:
        return err
    head_kv_values, err = normalize_layer_values(
        raw_head_kv, f"{architecture}.attention.head_count_kv", minimum=1
    )
    if err:
        return err
    key_length_values, err = normalize_layer_values(
        raw_key_length, f"{architecture}.attention.key_length", minimum=1
    )
    if err:
        return err
    value_length_values, err = normalize_layer_values(
        raw_value_length, f"{architecture}.attention.value_length", minimum=1
    )
    if err:
        return err
    embedding_values, err = normalize_layer_values(
        raw_embedding_length, f"{architecture}.embedding_length", minimum=1
    )
    if err:
        return err

    if head_kv_values is None and head_count_values is not None:
        # llama.cpp defaults n_head_kv to n_head when the KV head key is absent.
        head_kv_values = list(head_count_values)

    missing_attention: list[str] = []
    if head_kv_values is None:
        missing_attention.append(f"{architecture}.attention.head_count_kv")
    if key_length_values is None or value_length_values is None:
        if head_count_values is None:
            missing_attention.append(f"{architecture}.attention.head_count")
        if embedding_values is None:
            missing_attention.append(f"{architecture}.embedding_length")

    if head_kv_values is not None and head_count_values is not None:
        for head_count, head_kv in zip(head_count_values, head_kv_values):
            if head_kv > head_count:
                return malformed(
                    f"head_count_kv={head_kv} exceeds head_count={head_count}"
                )

    if missing_attention:
        return missing_result(missing_attention, hybrid=hybrid)

    # Derive per-layer head dimensions from embedding_length / head_count when
    # explicit key/value length metadata is absent (Qwen2.5, Llama, ...).
    if key_length_values is None or value_length_values is None:
        assert head_count_values is not None and embedding_values is not None
        derived_lengths: list[int] = []
        for embedding, head_count in zip(embedding_values, head_count_values):
            if head_count <= 0 or embedding % head_count != 0:
                return malformed(
                    f"embedding_length={embedding} is not divisible by head_count={head_count}"
                )
            derived_lengths.append(embedding // head_count)
        if key_length_values is None:
            key_length_values = list(derived_lengths)
        if value_length_values is None:
            value_length_values = list(derived_lengths)
    assert head_kv_values is not None and key_length_values is not None and value_length_values is not None

    recurrent_impl: list[bool] = [False] * trunk_layers
    if hybrid:
        raw_recurrent = lookup(".attention.recurrent_layers")
        raw_interval = lookup(".full_attention_interval")
        if raw_recurrent is not None:
            if not isinstance(raw_recurrent, list) or len(raw_recurrent) not in {
                trunk_layers,
                block_count,
            }:
                return malformed(
                    f"invalid {architecture}.attention.recurrent_layers metadata"
                )
            for il in range(trunk_layers):
                item = raw_recurrent[il]
                if isinstance(item, bool):
                    recurrent_impl[il] = item
                elif isinstance(item, int) and item in (0, 1):
                    recurrent_impl[il] = bool(item)
                else:
                    return malformed(
                        f"invalid {architecture}.attention.recurrent_layers[{il}]={item!r}"
                    )
        elif raw_interval is not None:
            if (
                isinstance(raw_interval, bool)
                or not isinstance(raw_interval, int)
                or raw_interval <= 0
            ):
                return malformed(
                    f"invalid {architecture}.full_attention_interval={raw_interval!r}"
                )
            # Matches llama_model_qwen35moe::load_arch_hparams:
            # recurrent when (il + 1) % interval != 0.
            for il in range(trunk_layers):
                recurrent_impl[il] = ((il + 1) % int(raw_interval)) != 0
        else:
            return missing_result(
                [
                    f"{architecture}.full_attention_interval",
                    f"{architecture}.attention.recurrent_layers",
                ],
                hybrid=True,
            )

    attention_kv_bytes = 0
    attention_layers = 0
    recurrent_layers = 0
    for il in range(trunk_layers):
        if hybrid and recurrent_impl[il]:
            recurrent_layers += 1
            continue
        attention_layers += 1
        head_kv = head_kv_values[il]
        key_len = key_length_values[il]
        value_len = value_length_values[il]
        attention_kv_bytes += (
            ctx * head_kv * (key_len + value_len) * kv_type_bytes
        )

    recurrent_state_bytes = 0
    if hybrid and recurrent_layers > 0 and include_recurrent_state:
        required_ssm = {
            "conv_kernel": lookup(".ssm.conv_kernel"),
            "inner_size": lookup(".ssm.inner_size"),
            "state_size": lookup(".ssm.state_size"),
            "group_count": lookup(".ssm.group_count"),
        }
        missing_ssm = [
            f"{architecture}.ssm.{name}"
            for name, value in required_ssm.items()
            if value is None
        ]
        if missing_ssm:
            return missing_result(missing_ssm, hybrid=True)
        for name, value in required_ssm.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                return malformed(
                    f"invalid {architecture}.ssm.{name}={value!r}"
                )
        conv_kernel = int(required_ssm["conv_kernel"])
        inner_size = int(required_ssm["inner_size"])
        state_size = int(required_ssm["state_size"])
        group_count = int(required_ssm["group_count"])
        n_embd_r = (conv_kernel - 1) * (
            inner_size + 2 * group_count * state_size
        )
        n_embd_s = state_size * inner_size
        recurrent_state_bytes = (
            recurrent_layers
            * (n_embd_r + n_embd_s)
            * RECURRENT_STATE_TYPE_BYTES_F32
            * sequence_count
        )

    total_bytes = attention_kv_bytes + recurrent_state_bytes
    return KVCacheEstimate(
        ok=True,
        ctx=ctx,
        total_bytes=total_bytes,
        attention_kv_bytes=attention_kv_bytes,
        recurrent_state_bytes=recurrent_state_bytes,
        attention_layers=attention_layers,
        recurrent_layers=recurrent_layers,
        kv_type_bytes=kv_type_bytes,
        architecture=architecture,
        hybrid=hybrid,
        source="gguf_metadata",
    )


def estimate_kv_mib(
    model: "GGUFInfo | Mapping[str, Any] | None",
    ctx: int | None,
    **kwargs: Any,
) -> float | None:
    estimate = estimate_kv_cache(model, ctx, **kwargs)
    return estimate.total_mib if estimate.ok else None


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


@dataclass(frozen=True)
class RuntimeSplitAllocation:
    """llama.cpp runtime tensor-split allocation including extra units."""

    tensor_split: tuple[float, ...]
    n_layers: int
    include_output_layer: bool
    total_units: int
    unit_counts: tuple[int, ...]
    block_counts: tuple[int, ...]
    output_device: int | None
    prediction_blocks: int = 0
    prediction_devices: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "tensor_split": list(self.tensor_split),
            "n_layers": self.n_layers,
            "include_output_layer": self.include_output_layer,
            "prediction_blocks": self.prediction_blocks,
            "total_units": self.total_units,
            "unit_counts": list(self.unit_counts),
            "block_counts": list(self.block_counts),
            "output_device": self.output_device,
            "prediction_devices": list(self.prediction_devices),
        }


def assign_runtime_layer_units(
    tensor_split: Sequence[int | float],
    n_layers: int,
    *,
    include_output_layer: bool = True,
    prediction_blocks: int = 0,
) -> RuntimeSplitAllocation:
    """Mirror llama.cpp ``get_layer_buft_list`` / ``upper_bound`` split math.

    llama.cpp assigns ``n_layer_all`` repeating/prediction block units plus one
    output-layer unit (``il == n_layer_all``) using normalized cumulative
    tensor-split boundaries::

        frac = il / act_gpu_layers          # act_gpu_layers = n_layer_all + 1
        device = upper_bound(splits, frac)

    Therefore a tensor-split expressed as repeating layer counts summing to N
    is applied over N+1 units unless the output unit is accounted for.  This
    helper returns both total unit counts (including the output unit) and block
    counts (excluding output) plus the device receiving the output layer.
    """
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 0:
        raise GGUFInspectError(f"n_layers must be a non-negative integer (got {n_layers!r})")
    if (
        isinstance(prediction_blocks, bool)
        or not isinstance(prediction_blocks, int)
        or prediction_blocks < 0
    ):
        raise GGUFInspectError(
            "prediction_blocks must be a non-negative integer "
            f"(got {prediction_blocks!r})"
        )
    if not tensor_split:
        raise GGUFInspectError("tensor_split must not be empty")
    values: list[float] = []
    for index, raw in enumerate(tensor_split):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise GGUFInspectError(
                f"tensor_split[{index}] must be numeric (got {raw!r})"
            )
        number = float(raw)
        if not math.isfinite(number) or number <= 0:
            raise GGUFInspectError(
                f"tensor_split[{index}] must be finite and > 0 (got {raw!r})"
            )
        values.append(_f32(number))
    total_units = int(n_layers) + int(prediction_blocks) + (
        1 if include_output_layer else 0
    )
    if total_units <= 0:
        return RuntimeSplitAllocation(
            tensor_split=tuple(float(v) for v in tensor_split),
            n_layers=int(n_layers),
            include_output_layer=bool(include_output_layer),
            prediction_blocks=int(prediction_blocks),
            total_units=0,
            unit_counts=tuple(0 for _ in values),
            block_counts=tuple(0 for _ in values),
            output_device=None,
        )
    split_sum = _f32(0.0)
    for index, value in enumerate(values):
        split_sum = _f32(split_sum + value)
        values[index] = split_sum
    if split_sum <= 0:
        raise GGUFInspectError("tensor_split sum must be > 0")
    for index in range(len(values)):
        values[index] = _f32(values[index] / split_sum)
    unit_counts = [0] * len(values)
    block_counts = [0] * len(values)
    output_device: int | None = None
    prediction_devices: list[int] = []
    layers = int(n_layers)
    for il in range(total_units):
        frac = _f32(float(il) / float(total_units))
        idx = bisect_right(values, frac)
        if idx >= len(values):
            idx = len(values) - 1
        unit_counts[idx] += 1
        if il < layers:
            block_counts[idx] += 1
        elif il < layers + int(prediction_blocks):
            prediction_devices.append(idx)
        elif include_output_layer and il == layers + int(prediction_blocks):
            output_device = idx
    return RuntimeSplitAllocation(
        tensor_split=tuple(float(v) for v in tensor_split),
        n_layers=int(n_layers),
        include_output_layer=bool(include_output_layer),
        prediction_blocks=int(prediction_blocks),
        total_units=total_units,
        unit_counts=tuple(unit_counts),
        block_counts=tuple(block_counts),
        output_device=output_device,
        prediction_devices=tuple(prediction_devices),
    )


def runtime_tensor_split_for_layer_counts(
    layer_counts: Sequence[int],
    *,
    include_output_layer: bool = True,
    prediction_blocks: int = 0,
) -> tuple[int, ...]:
    """Convert desired repeating-block counts to llama.cpp tensor-split units.

    llama.cpp includes an extra output-layer unit after the final block.  A
    scheduler allocating ``[c0, c1, ...]`` repeating layers (sum N) must emit
    ``[c0, c1, ..., c_last + 1]`` (sum N+1) so the runtime split boundaries map
    to the intended blocks and place the output layer on the last device.
    """
    counts: list[int] = []
    for index, raw in enumerate(layer_counts):
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise GGUFInspectError(
                f"layer_counts[{index}] must be a non-negative integer (got {raw!r})"
            )
        counts.append(int(raw))
    if not counts:
        raise GGUFInspectError("layer_counts must not be empty")
    if (
        isinstance(prediction_blocks, bool)
        or not isinstance(prediction_blocks, int)
        or prediction_blocks < 0
    ):
        raise GGUFInspectError("prediction_blocks must be a non-negative integer")
    extra = int(prediction_blocks) + (1 if include_output_layer else 0)
    if extra:
        counts = list(counts)
        counts[-1] += extra
    return tuple(counts)


def runtime_tensor_split_text(
    layer_counts: Sequence[int],
    *,
    include_output_layer: bool = True,
    prediction_blocks: int = 0,
) -> str:
    return ",".join(
        str(value)
        for value in runtime_tensor_split_for_layer_counts(
            layer_counts,
            include_output_layer=include_output_layer,
            prediction_blocks=prediction_blocks,
        )
    )


# Friendly aliases for callers/tests.
inspect_gguf_file = inspect_gguf
parse_gguf = inspect_gguf
tensor_size_bytes = tensor_nbytes
size_table_from_layers = size_table_from_explicit
size_table_from_tensor_table = size_table_from_tensor_sizes
