#!/usr/bin/env python3
"""Transport-independent device endpoint registry.

This module is deliberately pure: it does not probe, persist, or mutate a
running deployment.  A device owns one stable ``device_id`` and may advertise
LAN and Tailscale addresses.  Resolution is deterministic and can therefore
be used by a later launch/qualification layer without registering one device
twice when its address changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from core_profile import normalize_endpoint

TRANSPORT_LAN = "lan"
TRANSPORT_TAILSCALE = "tailscale"
TRANSPORT_AUTO = "auto"
TRANSPORTS = frozenset({TRANSPORT_LAN, TRANSPORT_TAILSCALE, TRANSPORT_AUTO})


def normalize_transport(value: str | None) -> str:
    mode = str(value or TRANSPORT_AUTO).strip().lower()
    if mode not in TRANSPORTS:
        raise ValueError(f"unsupported transport mode: {value!r}")
    return mode


@dataclass(frozen=True)
class DeviceEndpoint:
    """Stable device identity with optional addresses on each network."""

    device_id: str
    lan: str | None = None
    tailscale: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        identity = str(self.device_id or "").strip()
        if not identity:
            raise ValueError("device_id is required")
        object.__setattr__(self, "device_id", identity)
        for name in ("lan", "tailscale"):
            raw = getattr(self, name)
            if raw:
                value = normalize_endpoint(str(raw))
                object.__setattr__(self, name, value or None)

    def endpoint_for(self, mode: str = TRANSPORT_AUTO) -> str | None:
        mode = normalize_transport(mode)
        if mode == TRANSPORT_LAN:
            return self.lan
        if mode == TRANSPORT_TAILSCALE:
            return self.tailscale
        return self.lan or self.tailscale

    def as_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "lan": self.lan,
            "tailscale": self.tailscale,
            "metadata": dict(self.metadata),
        }


def merge_registry(rows: Iterable[Mapping[str, Any]]) -> dict[str, DeviceEndpoint]:
    """Merge endpoint advertisements by stable device ID.

    Later rows may fill or replace an address, but never create a second
    registry entry for the same device.
    """
    merged: dict[str, DeviceEndpoint] = {}
    for raw in rows:
        device_id = str(raw.get("device_id") or raw.get("id") or "").strip()
        if not device_id:
            continue
        previous = merged.get(device_id)
        metadata = dict(previous.metadata) if previous else {}
        supplied_meta = raw.get("metadata")
        if isinstance(supplied_meta, Mapping):
            metadata.update(supplied_meta)
        lan = raw.get("lan") or raw.get("lan_endpoint")
        tailscale = raw.get("tailscale") or raw.get("tailscale_endpoint")
        merged[device_id] = DeviceEndpoint(
            device_id=device_id,
            lan=str(lan or (previous.lan if previous else "")) or None,
            tailscale=str(tailscale or (previous.tailscale if previous else "")) or None,
            metadata=metadata,
        )
    return merged


def resolve_endpoints(
    registry: Mapping[str, DeviceEndpoint],
    mode: str = TRANSPORT_AUTO,
    *,
    reachable: Iterable[str] | None = None,
) -> list[tuple[str, str]]:
    """Return deterministic ``(device_id, endpoint)`` pairs.

    ``reachable`` is an optional set of normalized endpoints supplied by a
    caller's read-only probe.  Auto mode prefers LAN, then falls back to
    Tailscale; explicit modes never silently fall back.
    """
    mode = normalize_transport(mode)
    allowed = {normalize_endpoint(str(item)) for item in reachable or ()}
    result: list[tuple[str, str]] = []
    for device_id in sorted(registry):
        device = registry[device_id]
        candidates = [device.lan] if mode == TRANSPORT_LAN else [device.tailscale] if mode == TRANSPORT_TAILSCALE else [device.lan, device.tailscale]
        chosen = next((item for item in candidates if item and (not allowed or item in allowed)), None)
        if chosen:
            result.append((device_id, chosen))
    return result
