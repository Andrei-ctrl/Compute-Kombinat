---
type: object
cluster: cluster
universe: live
status: verified
verified_at: 2026-12-20
entity: ../../cluster-dashboard/memory_accounting.py
---

# Memory admission

Memory admission is the contract that turns observed worker memory into scheduling capacity without subtracting a reserve twice.

## Why this shape

Raw system free memory, worker allocatable memory and model reserves answer different questions. The planner must preserve their provenance and know whether an explicit allocatable value already includes worker overhead.

## Shape

- `physical_memory` and `system_available_memory` are diagnostic observations.
- `allocatable_memory`/`scheduling_capacity` is the value used for placement.
- `allocatable_basis_source` records whether capacity came from explicit worker telemetry or a fallback.
- `allocatable_includes_worker_overhead` prevents historical overhead from being subtracted again.
- Admission reports weights, KV, compute buffers, safety reserve, usable capacity and deficit.
- Missing or stale telemetry is fail-closed for placement, but remains visible as a diagnostic reason.

Citations: `cluster-dashboard/memory_accounting.py:1`, `cluster-dashboard/server.py:2054`, `cluster-dashboard/server.py:8376`

## Connected to

- **owns:** capacity and reserve arithmetic
- **owned-by:** worker telemetry and model metadata
- **joins:** mobile policy, placement preview and qualification gates
- **looks-like-but-is-not:** raw RAM shown in the Operations row

## If you change this

- **Hits:** scheduler admission, mobile qualification, placement preview, deployment errors and Dashboard Details.
- **Does not hit:** endpoint discovery unless telemetry fields or freshness rules change.

## Surfaces

| Surface | Role |
|---|---|
| `cluster-dashboard/memory_accounting.py` | computes budgets and deficits |
| `cluster-dashboard/mobile_worker.py` | classifies mobile telemetry |
| Dashboard | shows compact memory plus detailed provenance |

## See

- Source: `../../cluster-dashboard/memory_accounting.py`
