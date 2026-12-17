"""Pure mobile worker lifecycle policy.

This module classifies telemetry for scheduling. It does not start RPC, change
device settings, or promote a mobile worker into inference membership.
"""

from __future__ import annotations

from dataclasses import dataclass


STATE_DISCOVERED = "discovered"
STATE_READY = "ready"
STATE_STANDBY = "standby"
STATE_THERMAL_LIMIT = "thermal_limit"
STATE_MEMORY_PRESSURE = "memory_pressure"
STATE_OFFLINE = "offline"


@dataclass(frozen=True)
class MobileSnapshot:
    platform: str
    foreground: bool = True
    screen_on: bool = True
    network_reachable: bool = True
    thermal_c: float | None = None
    thermal_limit_c: float | None = None
    battery_percent: float | None = None
    charging: bool | None = None
    memory_available_mib: float | None = None
    memory_required_mib: float | None = None


def classify(snapshot: MobileSnapshot) -> dict[str, object]:
    platform = str(snapshot.platform or "unknown").strip().lower()
    if not snapshot.network_reachable:
        state = STATE_OFFLINE
        reason = "network unreachable"
    elif snapshot.thermal_limit_c is not None and snapshot.thermal_c is not None and snapshot.thermal_c >= snapshot.thermal_limit_c:
        state = STATE_THERMAL_LIMIT
        reason = "thermal limit reached"
    elif snapshot.memory_required_mib is not None and snapshot.memory_available_mib is not None and snapshot.memory_available_mib < snapshot.memory_required_mib:
        state = STATE_MEMORY_PRESSURE
        reason = "available memory below model requirement"
    elif snapshot.platform.lower() == "ios" and (not snapshot.foreground or not snapshot.screen_on):
        state = STATE_STANDBY
        reason = "iOS worker is backgrounded or screen-off"
    elif snapshot.battery_percent is not None and snapshot.battery_percent < 15 and snapshot.charging is False:
        state = STATE_STANDBY
        reason = "low battery while not charging"
    elif not snapshot.foreground or not snapshot.screen_on:
        state = STATE_STANDBY
        reason = "worker is backgrounded or screen-off"
    else:
        state = STATE_READY
        reason = "lifecycle and resource checks are currently clear"
    return {
        "platform": platform,
        "state": state,
        "reason": reason,
        "inference_candidate": state == STATE_READY,
        "qualification_required": True,
    }
