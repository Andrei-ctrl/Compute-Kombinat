---
type: process
status: verified
verified_at: 2026-12-21
consumes: ../objects/cluster-dashboard.md, ../objects/load-lifecycle.md, ../objects/mobile-worker-policy.md, ../objects/inference-validation.md
produces: ../objects/cluster-dashboard.md, ../objects/load-lifecycle.md
---

# Diagnose and recover

The operator turns worker failures, stalled loads and stale mobile state into bounded recovery actions with recorded evidence and explicit blocked conditions.

## Input → Movement → Output

Health, socket/memory/disk observations, logs and failed qualification evidence enter diagnostics. Stall classification and recovery policies isolate only an attributed endpoint, quarantine/drain unsafe mobile workers and replan within configured limits. The output is a recovered serving state, a bounded retry/failed classification, or an explicit blocked condition.

## Why this shape

Recovery must preserve observed evidence and avoid destructive retries on slow-but-active transfers or healthy peers. A stalled load needs a deterministic classification before any endpoint quarantine or replan.

## Steps

1. Classify load/stall evidence in `../../cluster-dashboard/load_stall.py:2065` using socket sampling in `../../cluster-dashboard/load_stall.py:619`, endpoint evidence ranking in `../../cluster-dashboard/load_stall.py:1824`, and memory/disk evidence collectors.
2. Apply bounded stall recovery in `../../cluster-dashboard/distributed.py:5090`: quarantine only an attributed endpoint via `../../cluster-dashboard/distributed.py:4971`, replan on remaining verified workers up to `STALL_REPLAN_RETRIES`, and preserve operator cancellation (`../../cluster-dashboard/load_stall.py:311`–`337`).
3. Handle worker loss during load or generation through `../../cluster-dashboard/distributed.py:4657` and `../../cluster-dashboard/distributed.py:3669`, sharing bounded recovery semantics with `../../cluster-dashboard/recovery.py`.
4. Drain/quarantine failed mobile placements in `../../cluster-dashboard/mobile_runtime.py:78` / `../../cluster-dashboard/distributed.py:4698`; automatic recovery requires fresh telemetry after failure (`../../cluster-dashboard/mobile_runtime.py:11`).
5. Expose the resulting state, operations alerts and deployment-history diagnostics through `../../cluster-dashboard/server.py:13289` and `../../cluster-dashboard/dashboard_presentation.py:4239`.

## If you change this

- **Hits:** watchdog/recovery behavior, load retry/quarantine policy, mobile lifecycle state, operator alerts/history and qualification readiness.
- **Does not hit:** static GitHub Pages simulation, Flutter chat presentation or model catalog metadata.

## Surfaces

| Surface | Role |
| --- | --- |
| dashboard | shows state, alerts and recovery history |
| recovery/load modules | classify failures and change cluster state |
| tests | verify bounded transitions and classification |

## See

- Objects: [cluster dashboard](../objects/cluster-dashboard.md), [load lifecycle](../objects/load-lifecycle.md), [mobile worker policy](../objects/mobile-worker-policy.md), [inference validation](../objects/inference-validation.md)
- Source: `../../cluster-dashboard/load_stall.py`
- Source: `../../cluster-dashboard/distributed.py`
- Source: `../../cluster-dashboard/recovery.py`
