---
type: object
cluster: cluster
universe: live
status: verified
verified_at: 2026-12-20
entity: ../../cluster-dashboard/distributed.py
---

# Placement plan

The placement plan is the immutable preview of model requirements mapped to RPC slots, with a fingerprint that gates deployment.

## Why this shape

Preview and launch must describe the same plan. A refreshed worker snapshot, changed memory contract or changed model invalidates the old fingerprint; deployment must refuse stale plans rather than launch an allocation the operator did not review.

## Shape

- Model requirements: deployable layers, weight bytes, KV cache, compute buffers and safety reserve.
- Slot allocation: canonical slot identity, contiguous layer range, layer count, weight bytes and remaining capacity.
- `predicted` placement is distinct from `actual` runtime evidence; unknown actual assignment is explicitly unverified.
- Physical-machine summaries are projections of slots, never additional allocations.
- Plan fingerprint binds model, context, mode, workers, memory observations and split.
- Status can be `planned`, `stale`, `failed` or runtime-verified; stale plans cannot deploy.

Citations: `cluster-dashboard/distributed.py:619`, `cluster-dashboard/distributed.py:881`, `cluster-dashboard/server.py:1213`

## Connected to

- **owns:** predicted split and deployment admission
- **owned-by:** model metadata, worker identity and memory admission
- **joins:** runtime placement evidence and deployment history
- **looks-like-but-is-not:** a machine inventory row or a runtime allocation proof

## If you change this

- **Hits:** Model Factory, deploy controls, layer bars, stale-plan errors and inference qualification.
- **Does not hit:** mobile app telemetry transport unless the plan input contract changes.

## Surfaces

| Surface | Role |
|---|---|
| `cluster-dashboard/distributed.py` | predicts and verifies plans |
| `cluster-dashboard/server.py` | exposes preview and deployment APIs |
| Dashboard Model Factory | reviews and submits the fingerprinted plan |

## See

- Source: `../../cluster-dashboard/distributed.py`
