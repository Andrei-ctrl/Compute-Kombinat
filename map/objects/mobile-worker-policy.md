---
type: object
cluster: cluster
universe: live
status: verified
verified_at: 2026-12-21
entity: ../../cluster-dashboard/mobile_rpc_policy.py
---

# Mobile worker policy

Dynamic per-device policy, memory accounting, qualification, and runtime lifecycle for Android/iOS RPC workers.

## Why this shape

Mobile devices have heterogeneous allocatable memory, worker overhead, thermal/lifecycle state, and network behavior. Admission must be per device and tied to fresh evidence instead of a blanket exclusion or unverified capacity estimate.

## Shape

- `mobile_worker.py` classifies lifecycle and resource observations; it does not admit a phone into inference membership.
- `mobile_telemetry.py` normalizes the per-device memory contract (`measured`, `estimated`, `stale`, `unavailable`); stale/unavailable telemetry gives zero scheduling capacity. Explicit post-overhead sources `mdns_txt_alloc` and `mdns_txt_ios_usable_ram` are not reduced by the default overhead again.
- `mobile_rpc_policy.py` computes per-device usable weight budget using allocatable memory, effective worker overhead, margins, KV/compute/RPC buffers, and minimum reserve. Optional `mobile_min_layer_share` defaults to 15% for one/two phones and 10% for three or more; env/policy override is supported.
- `mobile_policy.py` persists runtime settings atomically in `mobile_policy.json` (configurable path); environment variables override stored values. Defaults enable dynamic per-device admission with an operator kill-switch and automatic fallback.
- `mobile_worker_profiles.py` persists measured per-device worker overhead profiles and resolves effective overhead (default conservative 4403 MiB Galaxy S23 measurement when needed).
- `mobile_runtime.py` tracks `discovered -> telemetry_ready -> rpc_qualified -> planned -> serving` plus failure states; automatic recovery requires fresh telemetry after failure.
- `mobile_qualification.py` stores operator qualification gates; `mobile_canary.py` runs/fresh-checks preflight evidence and placement admission.
- `mdns_discovery.py` parses `_privatelm._tcp.local` TXT records; `docs/MOBILE_WORKER_LIFECYCLE.md` documents the lifecycle contract.
- Coordinator integration: `distributed.prepare_launch_plan()` excludes failed/quarantined endpoints, `_admit_mobile_preflight()` invokes canary preflight, and `_mark_mobile_placement_failed()` quarantines/drains failed mobile placements for replanning.
- Dashboard APIs: `GET/POST /api/mobile/policy`, `GET /api/mobile/status` (alias `/api/mobile/runtime`), `GET/POST /api/workers/mobile-profiles` (alias `/api/mobile/profiles`), and qualification-evidence routes.

Citations: `cluster-dashboard/mobile_rpc_policy.py:1`, `cluster-dashboard/mobile_rpc_policy.py:28`, `cluster-dashboard/mobile_policy.py:1`, `cluster-dashboard/mobile_telemetry.py:1`, `cluster-dashboard/mobile_runtime.py:1`, `cluster-dashboard/mobile_worker_profiles.py:1`, `cluster-dashboard/distributed.py:4698`, `cluster-dashboard/distributed.py:4734`, `cluster-dashboard/server.py:13152`, `cluster-dashboard/server.py:13554`, `docs/MOBILE_WORKER_LIFECYCLE.md:21`

## Connected to

- **owns:** mobile admission policy, memory contract, overhead profiles, qualification/canary preflight, and runtime drain/quarantine state
- **owned-by:** cluster dashboard coordinator and operator policy APIs
- **joins:** cluster dashboard, placement evidence, inference validation
- **looks-like-but-is-not:** Flutter `ClusterService` UI/worker telemetry client alone, or a blanket global mobile exclusion; placement is dynamic per device

## If you change this

- **Hits:** placement planning/capacity, mobile qualification and canary gates, dashboard mobile policy/status/profiles APIs and UI, mobile lifecycle docs/env template, disk persistence, distributed/mobile regression tests.
- **Does not hit:** Flutter chat rendering/CloudService reasoning handling or the public simulated GitHub Pages demo.

## Surfaces

| Surface | Role |
| --- | --- |
| `cluster-dashboard/mobile_rpc_policy.py` | per-device admission and memory budget |
| `cluster-dashboard/mobile_policy.py` | persistent policy settings with env overrides |
| `cluster-dashboard/mobile_worker_profiles.py` | measured per-device overhead profiles |
| `cluster-dashboard/mobile_runtime.py` | runtime lifecycle/drain/quarantine monitor |
| `cluster-dashboard/mobile_qualification.py` | persistent qualification records |
| `cluster-dashboard/mobile_canary.py` | fresh gate evidence and mobile preflight |
| `cluster-dashboard/server.py` | mobile policy/status/profiles APIs |

## See

- Source: `../../cluster-dashboard/mobile_rpc_policy.py`
- Source: `../../cluster-dashboard/mobile_telemetry.py`
- Source: `../../cluster-dashboard/mobile_runtime.py`
- Source: `../../docs/MOBILE_WORKER_LIFECYCLE.md`
