---
type: process
status: verified
verified_at: fe3d65f
consumes: ../objects/cluster-dashboard.md, ../objects/inference-validation.md
produces: ../objects/cluster-dashboard.md
---

# Diagnose and recover

The operator turns worker failures and stale state into a bounded recovery action with a recorded result.

## Input → Movement → Output

Health, logs and failed qualification evidence enter diagnostics. Recovery classifies the failure, isolates unsafe peers and updates cluster state. The output is a recoverable serving state or an explicit blocked condition.

## Why this shape

Recovery must preserve evidence and avoid silently reintroducing a dead peer into mandatory RPC placement.

## Steps

1. Collect and classify failure state in `../../cluster-dashboard/recovery.py`.
2. Exercise recovery transitions in `../../cluster-dashboard/test_recovery.py:472`.
3. Expose the resulting state through the dashboard server.

## If you change this

- **Hits:** watchdog behavior, operator controls and qualification readiness.
- **Does not hit:** static GitHub Pages simulation.

## Surfaces

| Surface | Role |
|---|---|
| dashboard | shows state and actions |
| recovery module | changes cluster state |
| tests | verify transitions |

## See

- Objects: [cluster dashboard](../objects/cluster-dashboard.md), [inference validation](../objects/inference-validation.md)
- Source: `../../cluster-dashboard/recovery.py`
