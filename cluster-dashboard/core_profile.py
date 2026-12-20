#!/usr/bin/env python3
"""Named launch profiles for Compute Kombinat distributed inference.

New configurations default to **collective** (all qualified machines,
including qualified phones).  Existing deployments remain compatible with the
**core** (PC + cluster-server) and **server-only** profiles; set
``COMPUTE_KOMBINAT_LAUNCH_PROFILE=collective`` to opt into collective
membership, or ``core`` for the legacy desktop/Linux diagnostic fallback.
Addresses resolve from configuration (PC_ENDPOINT / SERVER_ENDPOINT) with
stable defaults when unset.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

import membership_policy as _membership_policy
import mobile_rpc_policy
from envfile import env
from launch_plan import canonical_device_sort_key

CORE_PROFILE_NAME = "core"
SERVER_ONLY_PROFILE_NAME = "server-only"
COLLECTIVE_PROFILE_NAME = "collective"
EXPRESS_PROFILE_NAME = "express"
BALANCED_PROFILE_NAME = "balanced"
MAXIMUM_CAPACITY_PROFILE_NAME = "maximum_capacity"
MANUAL_PROFILE_NAME = "manual"

# Existing live deployments keep explicit core/server-only config.  New
# configuration helpers default to Collective, while the legacy
# get_core_profile()/get_server_only_profile() helpers remain unchanged.
DEFAULT_LAUNCH_PROFILE_NAME = COLLECTIVE_PROFILE_NAME
DEFAULT_PROFILE_NAME = DEFAULT_LAUNCH_PROFILE_NAME

LAUNCH_PROFILE_ALIASES: dict[str, str] = {
    "core": CORE_PROFILE_NAME,
    "desktop": CORE_PROFILE_NAME,
    "desktop-linux": CORE_PROFILE_NAME,
    "desktop_linux": CORE_PROFILE_NAME,
    "core-fallback": CORE_PROFILE_NAME,
    "core_fallback": CORE_PROFILE_NAME,
    "diagnostic": CORE_PROFILE_NAME,
    "server-only": SERVER_ONLY_PROFILE_NAME,
    "server_only": SERVER_ONLY_PROFILE_NAME,
    "server": SERVER_ONLY_PROFILE_NAME,
    "collective": COLLECTIVE_PROFILE_NAME,
    "all": COLLECTIVE_PROFILE_NAME,
    "all-qualified": COLLECTIVE_PROFILE_NAME,
    "all_qualified": COLLECTIVE_PROFILE_NAME,
    "collective-profile": COLLECTIVE_PROFILE_NAME,
    "collective_profile": COLLECTIVE_PROFILE_NAME,
}

SCHEDULE_PROFILE_ALIASES: dict[str, str] = {
    "collective": COLLECTIVE_PROFILE_NAME,
    "all": COLLECTIVE_PROFILE_NAME,
    "all_qualified": COLLECTIVE_PROFILE_NAME,
    "express": EXPRESS_PROFILE_NAME,
    "fast": EXPRESS_PROFILE_NAME,
    "fastest": EXPRESS_PROFILE_NAME,
    "speed": EXPRESS_PROFILE_NAME,
    "balanced": BALANCED_PROFILE_NAME,
    "balance": BALANCED_PROFILE_NAME,
    "maximum": MAXIMUM_CAPACITY_PROFILE_NAME,
    "maximum_capacity": MAXIMUM_CAPACITY_PROFILE_NAME,
    "max_capacity": MAXIMUM_CAPACITY_PROFILE_NAME,
    "max": MAXIMUM_CAPACITY_PROFILE_NAME,
    "capacity": MAXIMUM_CAPACITY_PROFILE_NAME,
    "core": CORE_PROFILE_NAME,
    "desktop": CORE_PROFILE_NAME,
    "diagnostic": CORE_PROFILE_NAME,
    "manual": MANUAL_PROFILE_NAME,
}

SCHEDULE_PROFILE_SPECS: dict[str, dict[str, Any]] = {
    COLLECTIVE_PROFILE_NAME: {
        "id": COLLECTIVE_PROFILE_NAME,
        "label": "Collective",
        "schedule_mode": "collective",
        "launch_profile": COLLECTIVE_PROFILE_NAME,
        "goal": "All qualified machines participate, including qualified phones with mandatory layer floors",
    },
    EXPRESS_PROFILE_NAME: {
        "id": EXPRESS_PROFILE_NAME,
        "label": "Express",
        "schedule_mode": "fastest",
        "launch_profile": COLLECTIVE_PROFILE_NAME,
        "goal": "Prefer measured fastest end-to-end latency",
    },
    BALANCED_PROFILE_NAME: {
        "id": BALANCED_PROFILE_NAME,
        "label": "Balanced",
        "schedule_mode": "balanced",
        "launch_profile": COLLECTIVE_PROFILE_NAME,
        "goal": "Balance speed, capacity headroom and RPC hops",
    },
    MAXIMUM_CAPACITY_PROFILE_NAME: {
        "id": MAXIMUM_CAPACITY_PROFILE_NAME,
        "label": "Maximum capacity",
        "schedule_mode": "max_capacity",
        "launch_profile": COLLECTIVE_PROFILE_NAME,
        "goal": "Prefer maximum weight capacity",
    },
    CORE_PROFILE_NAME: {
        "id": CORE_PROFILE_NAME,
        "label": "Core",
        "schedule_mode": "core",
        "launch_profile": CORE_PROFILE_NAME,
        "goal": "Desktop/Linux diagnostic fallback; phones excluded",
    },
    MANUAL_PROFILE_NAME: {
        "id": MANUAL_PROFILE_NAME,
        "label": "Manual",
        "schedule_mode": None,
        "launch_profile": COLLECTIVE_PROFILE_NAME,
        "manual": True,
        "goal": "Operator-supplied split via schedule_profiles.ManualOverride",
    },
}

# Stable defaults when .env omits endpoints (plan §1).
if env("TRANSPORT_MODE", "").lower() == "lan" or __import__("os").name != "nt":
    DEFAULT_PC_ENDPOINT = "192.168.250.3:50052"
    DEFAULT_SERVER_ENDPOINT = "192.168.250.14:50053"
else:
    DEFAULT_PC_ENDPOINT = "127.0.0.1:50052"
    DEFAULT_SERVER_ENDPOINT = "100.120.220.60:50053"

PC_MEMBER = "pc"
SERVER_MEMBER = "cluster-server"


@dataclass(frozen=True)
class LaunchProfile:
    """Ordered membership for one launch / reuse fingerprint."""

    name: str
    endpoints: tuple[str, ...]
    members: tuple[str, ...] = field(default_factory=tuple)

    def rpc_csv(self) -> str:
        return ",".join(self.endpoints)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "endpoints": list(self.endpoints),
            "members": list(self.members),
        }


def normalize_endpoint(endpoint: str) -> str:
    """Canonical host:port form for comparison (lowercase host, strip brackets)."""
    raw = (endpoint or "").strip()
    if not raw:
        return ""
    host, sep, port = raw.rpartition(":")
    if not sep or not port.isdigit():
        return raw.lower()
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        host = "127.0.0.1"
    return f"{host}:{int(port)}"


def endpoint_host(endpoint: str) -> str:
    normalized = normalize_endpoint(endpoint)
    if not normalized:
        return ""
    return normalized.rsplit(":", 1)[0]


def resolve_pc_endpoint(override: str | None = None) -> str:
    value = (override if override is not None else env("PC_ENDPOINT") or DEFAULT_PC_ENDPOINT).strip()
    return normalize_endpoint(value) or DEFAULT_PC_ENDPOINT


def resolve_server_endpoint(override: str | None = None) -> str:
    value = (
        override if override is not None else env("SERVER_ENDPOINT") or DEFAULT_SERVER_ENDPOINT
    ).strip()
    return normalize_endpoint(value) or DEFAULT_SERVER_ENDPOINT


def core_endpoints(
    *,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
) -> list[str]:
    """Ordered core launch endpoints: PC then cluster-server. Phones never included."""
    pc = resolve_pc_endpoint(pc_endpoint)
    server = resolve_server_endpoint(server_endpoint)
    ordered: list[str] = []
    seen: set[str] = set()
    for endpoint in (pc, server):
        if not endpoint or endpoint in seen:
            continue
        seen.add(endpoint)
        ordered.append(endpoint)
    return ordered


def get_core_profile(
    *,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
) -> LaunchProfile:
    endpoints = tuple(core_endpoints(pc_endpoint=pc_endpoint, server_endpoint=server_endpoint))
    return LaunchProfile(
        name=CORE_PROFILE_NAME,
        endpoints=endpoints,
        members=(PC_MEMBER, SERVER_MEMBER),
    )


def server_only_endpoints(*, server_endpoint: str | None = None) -> list[str]:
    """Return the configured server endpoint as a one-node launch set."""
    endpoint = resolve_server_endpoint(server_endpoint)
    return [endpoint] if endpoint else []


def normalize_launch_profile_name(
    value: str | None,
    *,
    default: str | None = None,
) -> str:
    """Normalize legacy/collective launch profile names and aliases."""
    raw = str(value or "").strip().lower()
    if not raw:
        if default is not None:
            return default
        raise ValueError("launch profile name is required")
    key = raw.replace(" ", "-")
    mapped = LAUNCH_PROFILE_ALIASES.get(key, LAUNCH_PROFILE_ALIASES.get(raw, raw))
    if mapped not in {CORE_PROFILE_NAME, SERVER_ONLY_PROFILE_NAME, COLLECTIVE_PROFILE_NAME}:
        raise ValueError(
            "COMPUTE_KOMBINAT_LAUNCH_PROFILE must be 'collective', 'core' or 'server-only'."
        )
    return mapped


def normalize_schedule_profile_name(value: str | None) -> str:
    """Normalize Collective/Express/Balanced/Maximum/Core/Manual aliases."""
    raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    mapped = SCHEDULE_PROFILE_ALIASES.get(raw)
    if mapped is None:
        raise ValueError(
            f"unknown schedule profile {value!r}; expected one of "
            "collective, express, balanced, maximum_capacity, core, manual"
        )
    return mapped


def schedule_profile_spec(value: str | None) -> dict[str, Any]:
    name = normalize_schedule_profile_name(value)
    return dict(SCHEDULE_PROFILE_SPECS[name])


def list_schedule_profiles() -> list[dict[str, Any]]:
    return [dict(SCHEDULE_PROFILE_SPECS[name]) for name in (
        COLLECTIVE_PROFILE_NAME,
        EXPRESS_PROFILE_NAME,
        BALANCED_PROFILE_NAME,
        MAXIMUM_CAPACITY_PROFILE_NAME,
        CORE_PROFILE_NAME,
        MANUAL_PROFILE_NAME,
    )]


def profile_schedule_mode(value: str | None) -> str | None:
    """Canonical scheduler mode for a profile (Manual returns None)."""
    return SCHEDULE_PROFILE_SPECS[normalize_schedule_profile_name(value)]["schedule_mode"]


def get_launch_profile(
    name: str | None = None,
    *,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
    endpoints: Iterable[str] | None = None,
) -> LaunchProfile:
    """Resolve any launch profile; new callers default to Collective."""
    selected = normalize_launch_profile_name(
        name, default=DEFAULT_LAUNCH_PROFILE_NAME
    )
    if selected == COLLECTIVE_PROFILE_NAME:
        return get_collective_profile(endpoints=endpoints)
    if selected == CORE_PROFILE_NAME:
        return get_core_profile(
            pc_endpoint=pc_endpoint, server_endpoint=server_endpoint
        )
    return get_server_only_profile(server_endpoint=server_endpoint)


def get_collective_profile(
    *,
    endpoints: Iterable[str] | None = None,
) -> LaunchProfile:
    """Dynamic all-qualified-machines profile (no fixed mandatory endpoints).

    Explicit ``endpoints`` may be supplied for diagnostics/tests; otherwise
    collective membership is resolved from qualified candidate observations.
    """
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in endpoints or ():
        endpoint = normalize_endpoint(str(raw or ""))
        if endpoint and endpoint not in seen:
            seen.add(endpoint)
            ordered.append(endpoint)
    return LaunchProfile(
        name=COLLECTIVE_PROFILE_NAME,
        endpoints=tuple(ordered),
        members=(),
    )


def get_server_only_profile(*, server_endpoint: str | None = None) -> LaunchProfile:
    """Build a serializable profile that can launch on the server alone.

    The profile intentionally contains only ``SERVER_MEMBER`` and the resolved
    server endpoint. PC, Android and iOS devices cannot enter this profile even
    when they appear in a discovery result.
    """
    return LaunchProfile(
        name=SERVER_ONLY_PROFILE_NAME,
        endpoints=tuple(server_only_endpoints(server_endpoint=server_endpoint)),
        members=(SERVER_MEMBER,),
    )


def is_core_endpoint(
    endpoint: str,
    core: Iterable[str] | LaunchProfile | None = None,
) -> bool:
    """True when the normalized host:port belongs to the core launch set."""
    if core is None:
        allowed = core_endpoints()
    elif isinstance(core, LaunchProfile):
        allowed = list(core.endpoints)
    else:
        allowed = list(core)
    target = normalize_endpoint(endpoint)
    if not target:
        return False
    allowed_norm = {normalize_endpoint(e) for e in allowed if e}
    return target in allowed_norm


def filter_to_core_devices(
    devices: Iterable[dict],
    core: Iterable[str] | LaunchProfile | None = None,
) -> list[dict]:
    """Keep devices whose endpoint is in the core set; drop phones / extras."""
    if core is None:
        profile = get_core_profile()
        allowed = list(profile.endpoints)
    elif isinstance(core, LaunchProfile):
        allowed = list(core.endpoints)
    else:
        allowed = list(core)
    kept: list[dict] = []
    for raw in devices:
        row = dict(raw)
        endpoint = str(row.get("endpoint") or "")
        if row.get("mobile") or row.get("phone"):
            continue
        if not is_core_endpoint(endpoint, allowed):
            continue
        kept.append(row)
    return kept


def filter_to_collective_devices(
    devices: Iterable[dict],
    profile: LaunchProfile | None = None,
) -> list[dict]:
    """Keep every qualified machine; candidate phones remain excluded.

    Explicit qualification/protocol evidence is required for mobile workers.
    Mobile workers are additionally excluded by default while the measured
    phone worker overhead fix is pending; set COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED
    after verification to opt in. Non-mobile RPC workers are kept unless
    explicitly unqualified/incompatible.
    """
    del profile
    mobile_enabled = mobile_rpc_policy.mobile_rpc_enabled()
    kept: list[dict] = []
    for raw in devices:
        row = dict(raw)
        assessment = _membership_policy.device_rpc_qualification(
            row,
            strict_phone_qualification=True,
        )
        if not assessment.get("qualified"):
            continue
        if bool(assessment.get("mobile")) and not mobile_enabled:
            continue
        kept.append(row)
    return kept


def filter_to_server_only_devices(
    devices: Iterable[dict],
    profile: LaunchProfile | None = None,
) -> list[dict]:
    """Keep only non-mobile devices matching the server-only profile."""
    selected = profile or get_server_only_profile()
    allowed = {normalize_endpoint(endpoint) for endpoint in selected.endpoints}
    kept: list[dict] = []
    for raw in devices:
        row = dict(raw)
        if row.get("mobile") or row.get("phone"):
            continue
        endpoint = normalize_endpoint(str(row.get("endpoint") or ""))
        if endpoint in allowed:
            kept.append(row)
    return kept


def order_devices_by_endpoints(
    devices: Iterable[dict],
    endpoints: Iterable[str],
) -> list[dict]:
    """Reorder devices to follow the frozen endpoint order.

    Within each endpoint backends are ordered by the shared canonical identity
    key (stable backend identity/kind, never a probe-assigned ``RPCn`` number);
    otherwise-indistinguishable rows keep their probe enumeration order so
    runtime device numbering remains aligned. Deduplication uses the
    persistent ``(endpoint, identity)`` pair, never a bare runtime ``id`` that
    may repeat across endpoints or change after endpoint reordering.
    """
    by_endpoint: dict[str, list[dict]] = {}
    for raw in devices:
        row = dict(raw)
        endpoint = normalize_endpoint(str(row.get("endpoint") or ""))
        if not endpoint:
            continue
        by_endpoint.setdefault(endpoint, []).append(row)

    ordered: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for endpoint in endpoints:
        key = normalize_endpoint(endpoint)
        bucket = by_endpoint.get(key, [])
        if len(bucket) > 1:
            # Sort only by persistent endpoint/backend identity/kind; leave
            # totally indistinguishable probe rows in their original order.
            bucket = sorted(bucket, key=lambda row: canonical_device_sort_key(row)[:5])
        for row in bucket:
            explicit = str(
                row.get("device_key")
                or row.get("persistent_device_key")
                or row.get("backend_id")
                or ""
            ).strip()
            rid = str(row.get("id") or row.get("probe_id") or "").strip()
            row_endpoint = key or normalize_endpoint(row.get("endpoint"))
            identity = explicit or (
                f"{row_endpoint}|{rid}" if row_endpoint and rid else (rid or row_endpoint)
            )
            if not identity:
                identity = row_endpoint
            dedupe_key = (row_endpoint, identity)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            copy = dict(row)
            copy["endpoint"] = row_endpoint
            if not copy.get("device_key"):
                copy["device_key"] = identity
            ordered.append(copy)
    return ordered


def missing_required_endpoints(
    devices: Iterable[dict],
    required: Iterable[str],
) -> list[str]:
    """Required endpoints with no matching device in the probe result."""
    present_endpoints = {
        normalize_endpoint(str(d.get("endpoint") or ""))
        for d in devices
        if d.get("endpoint")
    }
    missing: list[str] = []
    for endpoint in required:
        key = normalize_endpoint(endpoint)
        if not key:
            continue
        if key in present_endpoints:
            continue
        missing.append(key)
    return missing


# ---------------------------------------------------------------------------
# Capability-driven membership policy integration
# ---------------------------------------------------------------------------
#
# The legacy LaunchProfile helpers above remain the compatibility surface.
# The helpers below build deterministic MembershipPolicy objects from the same
# ordered core/server-only membership and evaluate explicit canonical
# candidates against them.  Policy evaluation itself is pure: only the policy
# builders consult existing resolve_* configuration helpers.


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _profile_field(profile: Any, key: str, default: Any = None) -> Any:
    if isinstance(profile, Mapping):
        return profile.get(key, default)
    return getattr(profile, key, default)


def _migrate_launch_profile(
    profile: Any,
    *,
    operator_pins: Iterable[str] = (),
    server_only_fallback: bool = False,
    server_endpoint: str | None = None,
) -> _membership_policy.MembershipPolicy:
    """Migrate an existing core/server-only profile to MembershipPolicy.

    The legacy profile's ordered endpoints/members are preserved.  Core keeps
    PC before cluster-server; server-only keeps its single server endpoint.
    """
    if profile is None:
        raise ValueError("profile is required")
    raw_name = _text(_profile_field(profile, "name", "core")).lower() or "core"
    name = LAUNCH_PROFILE_ALIASES.get(
        raw_name.replace(" ", "-"), LAUNCH_PROFILE_ALIASES.get(raw_name, raw_name)
    )
    pins = tuple(_text(pin) for pin in operator_pins if _text(pin))
    if name == "collective":
        return _gate_collective_mobile_policy(
            _membership_policy.migrate_collective_profile(operator_pins=pins)
        )
    if name == "core":
        policy = _membership_policy.migrate_core_profile(
            profile,
            operator_pins=pins,
        )
        if server_only_fallback:
            endpoints = [
                normalize_endpoint(str(e))
                for e in (_profile_field(profile, "endpoints", ()) or ())
                if normalize_endpoint(str(e))
            ]
            fallback_endpoint = server_endpoint
            if fallback_endpoint is None:
                fallback_endpoint = endpoints[-1] if endpoints else resolve_server_endpoint()
            policy = _membership_policy.with_server_only_fallback(
                policy,
                _membership_policy.migrate_server_only_profile(
                    server_endpoint=fallback_endpoint
                ),
            )
        return policy
    if name == "server-only":
        return _membership_policy.migrate_server_only_profile(
            profile,
            server_endpoint=server_endpoint,
            operator_pins=pins,
        )
    raise ValueError(f"unsupported legacy profile: {name!r}")


def _gate_collective_mobile_policy(
    policy: _membership_policy.MembershipPolicy,
) -> _membership_policy.MembershipPolicy:
    """Disable mobile membership unless the explicit opt-in gate is enabled."""
    if policy.name != COLLECTIVE_PROFILE_NAME:
        return policy
    if mobile_rpc_policy.mobile_rpc_enabled():
        return policy
    return replace(
        policy,
        allow_mobile=False,
        description=(
            "all qualified machines (mobile RPC placement paused by policy: "
            "measured phone worker memory overhead fix not yet verified)"
        ),
    )


def collective_membership_policy(
    *,
    operator_pins: Iterable[str] = (),
    server_only_fallback: bool = False,
    server_endpoint: str | None = None,
) -> _membership_policy.MembershipPolicy:
    """Build the dynamic all-qualified-machines membership policy."""
    pins = tuple(_text(pin) for pin in operator_pins if _text(pin))
    policy = _gate_collective_mobile_policy(
        _membership_policy.migrate_collective_profile(operator_pins=pins)
    )
    if server_only_fallback:
        fallback_endpoint = (
            server_endpoint
            if server_endpoint is not None
            else resolve_server_endpoint()
        )
        policy = _membership_policy.with_server_only_fallback(
            policy,
            _membership_policy.migrate_server_only_profile(
                server_endpoint=fallback_endpoint
            ),
        )
    return policy


def core_membership_policy(
    *,
    profile: LaunchProfile | Mapping[str, Any] | None = None,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
    operator_pins: Iterable[str] = (),
    server_only_fallback: bool = False,
) -> _membership_policy.MembershipPolicy:
    """Build the migrated core membership policy (PC then cluster-server).

    When ``profile`` is supplied its ordered endpoints/members are migrated.
    Otherwise endpoints resolve through the existing ``resolve_*`` config
    helpers so env/config profiles keep identical behavior.  Set
    ``server_only_fallback`` to attach an explicit server-only fallback policy.
    """
    if profile is not None:
        policy = _migrate_launch_profile(
            profile,
            operator_pins=operator_pins,
            server_only_fallback=server_only_fallback,
            server_endpoint=server_endpoint,
        )
        if policy.name != CORE_PROFILE_NAME:
            raise ValueError("expected a core profile")
        return policy

    pc = resolve_pc_endpoint(pc_endpoint)
    server = resolve_server_endpoint(server_endpoint)
    policy = _membership_policy.migrate_core_profile(
        pc_endpoint=pc,
        server_endpoint=server,
        operator_pins=tuple(_text(pin) for pin in operator_pins if _text(pin)),
    )
    if server_only_fallback:
        policy = _membership_policy.with_server_only_fallback(
            policy,
            _membership_policy.migrate_server_only_profile(server_endpoint=server),
        )
    return policy


def server_only_membership_policy(
    *,
    profile: LaunchProfile | Mapping[str, Any] | None = None,
    server_endpoint: str | None = None,
    operator_pins: Iterable[str] = (),
) -> _membership_policy.MembershipPolicy:
    """Build the migrated server-only fallback membership policy."""
    pins = tuple(_text(pin) for pin in operator_pins if _text(pin))
    if profile is not None:
        policy = _migrate_launch_profile(
            profile,
            operator_pins=pins,
            server_endpoint=server_endpoint,
        )
        if policy.name != SERVER_ONLY_PROFILE_NAME:
            raise ValueError("expected a server-only profile")
        return policy
    endpoint = resolve_server_endpoint(server_endpoint)
    return _membership_policy.migrate_server_only_profile(
        server_endpoint=endpoint,
        operator_pins=pins,
    )


def migrate_profile_config(
    config: Mapping[str, Any] | None = None,
    *,
    profile_name: str | None = None,
    pc_endpoint: str | None = None,
    server_endpoint: str | None = None,
    operator_pins: Iterable[str] = (),
    server_only_fallback: bool | None = None,
) -> _membership_policy.MembershipPolicy:
    """Migrate env/config style launch settings into a MembershipPolicy.

    Recognizes ``LAUNCH_PROFILE``/``COMPUTE_KOMBINAT_LAUNCH_PROFILE``,
    ``PC_ENDPOINT``/``SERVER_ENDPOINT``, pin keys and
    ``server_only_fallback``.  Missing endpoints fall back to the existing
    resolve_* config helpers.  Core preserves PC-then-cluster-server order and
    can attach an explicit server-only fallback.
    """
    cfg: Mapping[str, Any] = config if config is not None else {}
    if not isinstance(cfg, Mapping):
        raise TypeError("config must be a mapping")

    nested_profile = cfg.get("profile")
    if isinstance(nested_profile, Mapping) and (
        "endpoints" in nested_profile or "members" in nested_profile
    ):
        pins = tuple(_text(pin) for pin in operator_pins if _text(pin))
        if not pins:
            raw_pins = cfg.get("operator_pins", cfg.get("pins", ()))
            pins = tuple(_text(pin) for pin in _as_iterable(raw_pins) if _text(pin))
        fallback_flag = (
            bool(server_only_fallback)
            if server_only_fallback is not None
            else bool(
                cfg.get("server_only_fallback") is True or cfg.get("fallback") is True
            )
        )
        return _migrate_launch_profile(
            nested_profile,
            operator_pins=pins,
            server_only_fallback=fallback_flag,
            server_endpoint=(
                server_endpoint
                if server_endpoint is not None
                else _text(cfg.get("SERVER_ENDPOINT") or cfg.get("server_endpoint")) or None
            ),
        )

    raw_name = (
        profile_name
        or cfg.get("COMPUTE_KOMBINAT_LAUNCH_PROFILE")
        or cfg.get("LAUNCH_PROFILE")
        or cfg.get("launch_profile")
        or cfg.get("profile_name")
        or (nested_profile if isinstance(nested_profile, str) else "")
        or cfg.get("name")
        or DEFAULT_LAUNCH_PROFILE_NAME
    )
    raw_name_text = _text(raw_name).lower() or DEFAULT_LAUNCH_PROFILE_NAME
    name = LAUNCH_PROFILE_ALIASES.get(
        raw_name_text.replace(" ", "-"),
        LAUNCH_PROFILE_ALIASES.get(raw_name_text, raw_name_text),
    )
    if name not in {CORE_PROFILE_NAME, SERVER_ONLY_PROFILE_NAME, COLLECTIVE_PROFILE_NAME}:
        raise ValueError(f"unsupported legacy launch profile: {name!r}")

    pins = tuple(_text(pin) for pin in operator_pins if _text(pin))
    if not pins:
        raw_pins = cfg.get("operator_pins", cfg.get("pins", ()))
        pins = tuple(_text(pin) for pin in _as_iterable(raw_pins) if _text(pin))

    fallback_flag = (
        bool(server_only_fallback)
        if server_only_fallback is not None
        else bool(
            cfg.get("server_only_fallback") is True or cfg.get("fallback") is True
        )
    )
    if name == COLLECTIVE_PROFILE_NAME:
        return collective_membership_policy(
            operator_pins=pins,
            server_only_fallback=fallback_flag,
            server_endpoint=server_endpoint
            if server_endpoint is not None
            else (
                _text(cfg.get("SERVER_ENDPOINT") or cfg.get("server_endpoint")) or None
            ),
        )

    pc_value = pc_endpoint if pc_endpoint is not None else (
        cfg.get("PC_ENDPOINT") if cfg.get("PC_ENDPOINT") is not None else cfg.get("pc_endpoint")
    )
    server_value = server_endpoint if server_endpoint is not None else (
        cfg.get("SERVER_ENDPOINT")
        if cfg.get("SERVER_ENDPOINT") is not None
        else cfg.get("server_endpoint")
    )

    if name == SERVER_ONLY_PROFILE_NAME:
        endpoint = resolve_server_endpoint(server_value) if server_value is not None else resolve_server_endpoint()
        return _membership_policy.migrate_server_only_profile(
            server_endpoint=endpoint,
            operator_pins=pins,
        )

    pc = resolve_pc_endpoint(pc_value) if pc_value is not None else resolve_pc_endpoint()
    server = resolve_server_endpoint(server_value) if server_value is not None else resolve_server_endpoint()
    policy = _membership_policy.migrate_core_profile(
        pc_endpoint=pc,
        server_endpoint=server,
        operator_pins=pins,
    )
    if fallback_flag:
        policy = _membership_policy.with_server_only_fallback(
            policy,
            _membership_policy.migrate_server_only_profile(server_endpoint=server),
        )
    return policy


def _as_iterable(value: Any) -> Iterable[Any]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    return value


def _coerce_policy(
    policy: Any,
) -> _membership_policy.MembershipPolicy | Mapping[str, Any]:
    if isinstance(policy, _membership_policy.MembershipPolicy):
        return policy
    if isinstance(policy, LaunchProfile):
        return _migrate_launch_profile(policy)
    if isinstance(policy, Mapping):
        if "selectors" in policy or "schema_version" in policy:
            return policy
        return _migrate_launch_profile(policy)
    raise TypeError("policy must be MembershipPolicy, LaunchProfile or mapping")


def evaluate_profile(
    policy: Any,
    candidates: Iterable[Any],
    *,
    request: _membership_policy.MembershipRequest | Mapping[str, Any] | None = None,
    now_seconds: float | None = None,
) -> _membership_policy.MembershipDecision:
    """Evaluate explicit candidates against a membership policy.

    Pure with respect to configuration: no env reads, probing or I/O.  ``now``
    must be supplied via ``request`` or ``now_seconds``.
    """
    coerced_policy = _coerce_policy(policy)
    request_obj: Any = request
    if now_seconds is not None:
        if request is None:
            request_obj = _membership_policy.MembershipRequest(
                now_seconds=float(now_seconds)
            )
        elif isinstance(request, _membership_policy.MembershipRequest):
            request_obj = replace(request, now_seconds=float(now_seconds))
        elif isinstance(request, Mapping):
            updated = dict(request)
            updated["now_seconds"] = float(now_seconds)
            request_obj = updated
        else:
            raise TypeError("request must be MembershipRequest, mapping or None")
    return _membership_policy.evaluate_membership(
        coerced_policy,
        candidates,
        request_obj,
    )


def profile_from_policy(
    policy: Any,
    candidates: Iterable[Any],
    *,
    request: _membership_policy.MembershipRequest | Mapping[str, Any] | None = None,
    now_seconds: float | None = None,
    name: str | None = None,
    strict: bool = True,
) -> LaunchProfile:
    """Evaluate candidates and return a LaunchProfile-compatible result.

    Endpoints preserve policy selector/pin order and rpc_csv is the ordered
    comma join, matching legacy core/server-only launch profiles.
    """
    decision = evaluate_profile(
        policy,
        candidates,
        request=request,
        now_seconds=now_seconds,
    )
    if strict and not decision.ok:
        details = list(decision.missing_required_selectors) + list(
            decision.missing_required_pins
        )
        if decision.capacity_reason:
            details.append(decision.capacity_reason)
        raise ValueError(
            f"membership policy '{decision.policy_name}' not satisfied"
            + (": " + ", ".join(details) if details else "")
        )
    return LaunchProfile(
        name=name or decision.policy_name,
        endpoints=decision.endpoints,
        members=tuple(
            member.selector_id or member.device_id for member in decision.selected
        ),
    )
