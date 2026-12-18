"""Runtime placement evidence parsing and comparison.

This module is deliberately independent from coordinator lifecycle code.  The
legacy names remain imported by ``distributed`` so existing callers continue to
work while evidence rules have one owner.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

TENSOR_SPLIT_LOG_RE = re.compile(
    r"(?:tensor[_\s-]?split|tsplit)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?(?:\s*,\s*[0-9]+(?:\.[0-9]+)?)+)",
    re.IGNORECASE,
)
DEVICE_LAYERS_RE = re.compile(
    r"(RPC\d+|CUDA\d+|GPU\d+|CPU)\s*[:=].*?(?:layers?\s*[:=]?\s*|offload(?:ing|ed)?\s+)(\d+)",
    re.IGNORECASE,
)
LAYER_RANGE_RE = re.compile(
    r"(?:layers?|assign(?:ing|ed)?)\s+(\d+)\s*[-–]\s*(\d+)\s+(?:to|on|→|->)\s+(RPC\d+|CUDA\d+|GPU\d+|CPU)",
    re.IGNORECASE,
)


def parse_actual_allocation(lines: Iterable[str]) -> dict | None:
    """Parse runtime layer and tensor-split allocation from server logs."""
    tensor_split: str | None = None
    by_device: dict[str, dict[str, Any]] = {}
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        split_match = TENSOR_SPLIT_LOG_RE.search(line)
        if split_match:
            parts = [p.strip() for p in split_match.group(1).split(",") if p.strip()]
            if parts:
                tensor_split = ",".join(parts)
        for match in DEVICE_LAYERS_RE.finditer(line):
            device_id = match.group(1)
            entry = by_device.setdefault(device_id, {"id": device_id, "layers": 0})
            entry["layers"] = int(match.group(2))
        range_match = LAYER_RANGE_RE.search(line)
        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))
            device_id = range_match.group(3)
            entry = by_device.setdefault(device_id, {"id": device_id})
            entry["layers"] = max(0, end - start + 1)
            entry["layer_range"] = [start, end + 1]
    if not tensor_split and not by_device:
        return None
    device_observed = bool(by_device)
    devices = list(by_device.values())
    if tensor_split and not devices:
        parts = [p.strip() for p in tensor_split.split(",") if p.strip()]
        devices = [{"id": f"RPC{i}", "split": _coerce_split_part(p)} for i, p in enumerate(parts)]
    elif tensor_split and devices:
        parts = [p.strip() for p in tensor_split.split(",") if p.strip()]
        for i, device in enumerate(devices):
            if i < len(parts) and "split" not in device:
                device["split"] = _coerce_split_part(parts[i])
    return {
        "tensor_split": tensor_split,
        "devices": devices,
        "source": "log",
        "device_observed": device_observed,
    }


def _coerce_split_part(value: str) -> float | int:
    try:
        number = float(value)
    except ValueError:
        return value  # type: ignore[return-value]
    return int(number) if number.is_integer() else number


def placement_match(predicted: dict | None, actual: dict | None) -> bool | None:
    """Compare predicted and observed device identity and layer allocation."""
    if not predicted or not actual:
        return None
    pred_devices = predicted.get("predicted_devices") or predicted.get("devices") or []
    actual_devices = actual.get("devices") or []
    pred_ids = [str(d.get("id") or "").strip() for d in pred_devices if isinstance(d, dict)]
    actual_ids = [str(d.get("id") or "").strip() for d in actual_devices if isinstance(d, dict)]
    if pred_ids and actual_ids and len(pred_ids) == len(pred_devices) and len(actual_ids) == len(actual_devices):
        if pred_ids != actual_ids:
            return False
    pred_split = (predicted.get("tensor_split") or "").replace(" ", "")
    actual_split = (actual.get("tensor_split") or "").replace(" ", "")
    if pred_split and actual_split:
        return _splits_equivalent(pred_split, actual_split)
    if not pred_devices or not actual_devices:
        return None
    pred_layers = [_device_layer_count(d) for d in pred_devices]
    actual_layers = [_device_layer_count(d) for d in actual_devices]
    if None in pred_layers or None in actual_layers:
        return None
    return len(pred_layers) == len(actual_layers) and pred_layers == actual_layers


def _device_layer_count(device: dict) -> int | None:
    if device.get("layers") is not None:
        return int(device["layers"])
    if device.get("split") is not None:
        try:
            return int(float(device["split"]))
        except (TypeError, ValueError):
            return None
    return None


def _splits_equivalent(left: str, right: str) -> bool:
    try:
        a = [float(x) for x in left.split(",") if x]
        b = [float(x) for x in right.split(",") if x]
    except ValueError:
        return left == right
    if len(a) != len(b) or not a:
        return False
    sa, sb = sum(a), sum(b)
    if sa <= 0 or sb <= 0:
        return a == b
    return all(abs(x / sa - y / sb) < 1e-3 for x, y in zip(a, b))


def placement_verification(actual: dict | None, match: bool | None) -> str:
    """Classify the strength of placement evidence."""
    if not actual:
        return "unavailable"
    source = str(actual.get("source") or "").lower()
    if source == "runtime_probe":
        return "launch_verified"
    if source == "runtime_log" and actual.get("device_observed") is True:
        return "runtime_verified" if match is True else "runtime_mismatch"
    if source == "log" and actual.get("device_observed") is True:
        return "runtime_verified" if match is True else "runtime_mismatch"
    if source == "log":
        return "runtime_split_only"
    # A health poll proves readiness only.  It does not prove which runtime
    # devices received layers, so this source must remain below the runtime
    # qualification gate until device-level evidence is observed.
    if source == "health_verified":
        return "health_verified" if match is True else "runtime_mismatch"
    if source == "launch_verified":
        return "launch_verified"
    return "unknown"
