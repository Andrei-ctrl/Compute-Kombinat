#!/usr/bin/env python3
"""GGUF model profiling for Compute Kombinat Adaptive Layer Scheduler.

Reads local GGUF metadata (header / KV / tensor info) when possible.
On parse failure returns a conservative file-size-only profile — never
invents benchmark numbers or fake layer timings.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Any, BinaryIO

# GGML type → (block_size elements, type_size bytes per block)
# Mirrors ggml / llama.cpp GGML_QUANT_SIZES for types we may encounter.
_GGML_QUANT_SIZES: dict[int, tuple[int, int]] = {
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
    43: (1, 1),  # F8_E4M3
}

_GGML_TYPE_NAMES: dict[int, str] = {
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
    43: "F8_E4M3",
}

# general.file_type → name (llama.cpp GGUFValueType / LlamaFileType subset)
_FILE_TYPE_NAMES: dict[int, str] = {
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

_GGUF_MAGIC = b"GGUF"
_SUPPORTED_VERSIONS = {2, 3}
_DEFAULT_ALIGNMENT = 32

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

_BLK_RE = re.compile(r"(?:^|[.])blk\.(\d+)\.")
_EMBED_RE = re.compile(
    r"(?:token_embd|tok_embeddings|embedding|embed_tokens)\.weight$",
    re.I,
)
_OUTPUT_RE = re.compile(r"(?:output|lm_head)\.weight$", re.I)


class _GgufError(Exception):
    pass


def _empty_profile(path: Path, *, ok: bool, error: str | None, weight_mib: float | None) -> dict[str, Any]:
    return {
        "ok": ok,
        "path": str(path),
        "architecture": None,
        "quant": None,
        "n_layers": None,
        "layer_sizes_mib": None,
        "weight_mib": weight_mib,
        "embed_mib": None,
        "output_mib": None,
        "ctx_train": None,
        "moe": None,
        "error": error,
    }


def _file_size_mib(path: Path) -> float:
    return path.stat().st_size / (1024.0 * 1024.0)


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise _GgufError(f"unexpected EOF (wanted {n} bytes, got {len(data)})")
    return data


def _u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _i64(f: BinaryIO) -> int:
    return struct.unpack("<q", _read_exact(f, 8))[0]


def _f32(f: BinaryIO) -> float:
    return struct.unpack("<f", _read_exact(f, 4))[0]


def _f64(f: BinaryIO) -> float:
    return struct.unpack("<d", _read_exact(f, 8))[0]


def _string(f: BinaryIO) -> str:
    n = _u64(f)
    if n > 1 << 20:
        raise _GgufError(f"string length too large: {n}")
    raw = _read_exact(f, n)
    return raw.decode("utf-8", errors="replace")


def _skip_value(f: BinaryIO, vtype: int) -> None:
    _read_value(f, vtype, keep=False)


def _read_value(f: BinaryIO, vtype: int, *, keep: bool = True) -> Any:
    if vtype == _GTYPE_UINT8:
        return _read_exact(f, 1)[0] if keep else _read_exact(f, 1)
    if vtype == _GTYPE_INT8:
        b = _read_exact(f, 1)
        return struct.unpack("<b", b)[0] if keep else None
    if vtype == _GTYPE_UINT16:
        b = _read_exact(f, 2)
        return struct.unpack("<H", b)[0] if keep else None
    if vtype == _GTYPE_INT16:
        b = _read_exact(f, 2)
        return struct.unpack("<h", b)[0] if keep else None
    if vtype == _GTYPE_UINT32:
        v = _u32(f)
        return v if keep else None
    if vtype == _GTYPE_INT32:
        b = _read_exact(f, 4)
        return struct.unpack("<i", b)[0] if keep else None
    if vtype == _GTYPE_FLOAT32:
        v = _f32(f)
        return v if keep else None
    if vtype == _GTYPE_BOOL:
        b = _read_exact(f, 1)[0]
        return bool(b) if keep else None
    if vtype == _GTYPE_STRING:
        s = _string(f)
        return s if keep else None
    if vtype == _GTYPE_UINT64:
        v = _u64(f)
        return v if keep else None
    if vtype == _GTYPE_INT64:
        v = _i64(f)
        return v if keep else None
    if vtype == _GTYPE_FLOAT64:
        v = _f64(f)
        return v if keep else None
    if vtype == _GTYPE_ARRAY:
        etype = _u32(f)
        n = _u64(f)
        if n > 1 << 24:
            raise _GgufError(f"array length too large: {n}")
        if keep:
            return [_read_value(f, etype, keep=True) for _ in range(n)]
        for _ in range(n):
            _skip_value(f, etype)
        return None
    raise _GgufError(f"unknown GGUF value type: {vtype}")


def _tensor_nbytes(dims: list[int], ggml_type: int) -> int:
    if not dims:
        return 0
    n_elem = 1
    for d in dims:
        if d < 0:
            raise _GgufError(f"negative tensor dim: {d}")
        n_elem *= int(d)
    sizes = _GGML_QUANT_SIZES.get(ggml_type)
    if sizes is None:
        raise _GgufError(f"unsupported ggml type: {ggml_type}")
    block_size, type_size = sizes
    if block_size <= 0 or type_size <= 0:
        raise _GgufError(f"invalid quant size for type {ggml_type}")
    if n_elem % block_size != 0:
        # Conservative ceil — still derived from dims, not invented benchmarks.
        n_blocks = math.ceil(n_elem / block_size)
    else:
        n_blocks = n_elem // block_size
    return int(n_blocks * type_size)


def _bytes_to_mib(n: int | float) -> float:
    return float(n) / (1024.0 * 1024.0)


def _infer_quant(kv: dict[str, Any], type_counts: dict[int, int]) -> str | None:
    ft = kv.get("general.file_type")
    if isinstance(ft, int) and ft in _FILE_TYPE_NAMES:
        return _FILE_TYPE_NAMES[ft]
    if type_counts:
        # Prefer quantized weight types (skip F32/F16/BF16 norms when possible).
        ranked = sorted(type_counts.items(), key=lambda kv_: (-kv_[1], kv_[0]))
        for t, _ in ranked:
            name = _GGML_TYPE_NAMES.get(t)
            if name and name not in {"F32", "F16", "BF16", "I8", "I16", "I32", "I64", "F64"}:
                return name
        t0 = ranked[0][0]
        return _GGML_TYPE_NAMES.get(t0)
    return None


def _parse_gguf(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != _GGUF_MAGIC:
            raise _GgufError(f"not a GGUF file (magic={magic!r})")
        version = _u32(f)
        if version not in _SUPPORTED_VERSIONS:
            raise _GgufError(f"unsupported GGUF version: {version}")
        tensor_count = _u64(f)
        kv_count = _u64(f)
        if tensor_count > 1 << 20 or kv_count > 1 << 20:
            raise _GgufError("tensor/kv count unreasonably large")

        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _string(f)
            vtype = _u32(f)
            # Keep scalar metadata; skip huge arrays' contents after type/len when not needed.
            # We still must consume them correctly.
            value = _read_value(f, vtype, keep=True)
            kv[key] = value

        tensors: list[dict[str, Any]] = []
        type_counts: dict[int, int] = {}
        for _ in range(tensor_count):
            name = _string(f)
            n_dims = _u32(f)
            if n_dims > 8:
                raise _GgufError(f"tensor {name!r}: too many dims ({n_dims})")
            dims = [_i64(f) for _ in range(n_dims)]
            ggml_type = _u32(f)
            _offset = _u64(f)  # relative to data section; unused for size math
            nbytes = _tensor_nbytes(dims, ggml_type)
            tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "type": ggml_type,
                    "nbytes": nbytes,
                }
            )
            type_counts[ggml_type] = type_counts.get(ggml_type, 0) + 1

    architecture = kv.get("general.architecture")
    if not isinstance(architecture, str):
        architecture = None

    n_layers: int | None = None
    ctx_train: int | None = None
    expert_count: int | None = None
    if architecture:
        bc = kv.get(f"{architecture}.block_count")
        if isinstance(bc, (int, float)) and not isinstance(bc, bool):
            n_layers = int(bc)
        cl = kv.get(f"{architecture}.context_length")
        if isinstance(cl, (int, float)) and not isinstance(cl, bool):
            ctx_train = int(cl)
        ec = kv.get(f"{architecture}.expert_count")
        if isinstance(ec, (int, float)) and not isinstance(ec, bool):
            expert_count = int(ec)

    # Infer layer count from blk.N tensors if metadata missing.
    blk_indices: set[int] = set()
    layer_bytes: dict[int, int] = {}
    embed_bytes = 0
    output_bytes = 0
    total_bytes = 0
    for t in tensors:
        name = t["name"]
        nbytes = int(t["nbytes"])
        total_bytes += nbytes
        m = _BLK_RE.search(name)
        if m:
            idx = int(m.group(1))
            blk_indices.add(idx)
            layer_bytes[idx] = layer_bytes.get(idx, 0) + nbytes
        elif _EMBED_RE.search(name):
            embed_bytes += nbytes
        elif _OUTPUT_RE.search(name):
            output_bytes += nbytes

    if n_layers is None and blk_indices:
        n_layers = max(blk_indices) + 1

    layer_sizes_mib: list[float] | None = None
    if n_layers is not None and n_layers > 0 and layer_bytes:
        layer_weights = [layer_bytes.get(i, 0) for i in range(n_layers)]
        unassigned_bytes = total_bytes - sum(layer_weights)
        if unassigned_bytes > 0:
            # GGUF embeddings, output tensors, and other non-block weights
            # must be included in the memory budget used for layer placement.
            output_in_unassigned = min(output_bytes, unassigned_bytes)
            layer_weights[0] += unassigned_bytes - output_in_unassigned
            layer_weights[-1] += output_in_unassigned
        layer_sizes_mib = [_bytes_to_mib(size) for size in layer_weights]

    moe: bool | None = None
    if expert_count is not None:
        moe = expert_count > 1
    elif architecture:
        moe = "moe" in architecture.lower()

    quant = _infer_quant(kv, type_counts)
    weight_mib = _bytes_to_mib(total_bytes) if total_bytes > 0 else _file_size_mib(path)

    return {
        "ok": True,
        "path": str(path),
        "architecture": architecture,
        "quant": quant,
        "n_layers": n_layers,
        "layer_sizes_mib": layer_sizes_mib,
        "weight_mib": weight_mib,
        "embed_mib": _bytes_to_mib(embed_bytes) if embed_bytes else None,
        "output_mib": _bytes_to_mib(output_bytes) if output_bytes else None,
        "ctx_train": ctx_train,
        "moe": moe,
        "error": None,
    }


def profile_gguf(path: Path) -> dict[str, Any]:
    """Profile a local GGUF file.

    Returns a dict with keys:
      ok, path, architecture, quant, n_layers, layer_sizes_mib,
      weight_mib, embed_mib, output_mib, ctx_train, moe, error

    Missing measurements stay None. Never invents benchmark timings.
    """
    path = Path(path)
    if not path.is_file():
        return _empty_profile(path, ok=False, error=f"file not found: {path}", weight_mib=None)

    try:
        return _parse_gguf(path)
    except (_GgufError, OSError, struct.error, UnicodeError, ValueError) as exc:
        # Conservative fallback: file size only — no fake layer/benchmark data.
        try:
            weight = _file_size_mib(path)
        except OSError as size_exc:
            return _empty_profile(
                path,
                ok=False,
                error=f"parse failed ({exc}); size unavailable ({size_exc})",
                weight_mib=None,
            )
        profile = _empty_profile(
            path,
            ok=True,
            error=f"parse failed, using file size only: {exc}",
            weight_mib=weight,
        )
        return profile
