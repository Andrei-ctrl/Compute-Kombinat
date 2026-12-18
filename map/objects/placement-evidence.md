---
type: object
cluster: validation
universe: live
status: verified
verified_at: fe3d65f
entity: ../../cluster-dashboard/placement_evidence.py
---

# Placement evidence

Placement evidence is the shared parser and comparison contract used to decide whether a model allocation was observed at runtime.

## Why this shape

Coordinator lifecycle and evidence interpretation change at different rates, so evidence rules have a focused module with a stable compatibility surface.

## Shape

- Parses tensor splits and concrete device layer ranges from runtime logs.
- Compares device identity before layer counts or relative splits.
- Distinguishes `runtime_verified`, `runtime_split_only`, `health_verified`, `launch_verified` and unavailable evidence.
- `health_verified` proves readiness only and cannot satisfy runtime placement qualification.
- Process command-line evidence (`runtime_probe`) is classified as `launch_verified` and cannot qualify actual layer allocation.

Citations: `cluster-dashboard/placement_evidence.py:1`, `cluster-dashboard/distributed.py:21`

## Connected to

- **owns:** runtime allocation evidence classification
- **owned-by:** dashboard coordinator and benchmark gates
- **joins:** cluster placement and inference validation
- **looks-like-but-is-not:** a launch plan without runtime log observation

## If you change this

- **Hits:** dashboard status, benchmark qualification and schedule profiles.
- **Does not hit:** Flutter presentation unless the API schema changes.

## Surfaces

| Surface | Role |
|---|---|
| `cluster-dashboard/placement_evidence.py` | parses and compares |
| `cluster-dashboard/distributed.py` | compatibility exports |
| `tools/bench_matrix.py` | consumes qualification evidence |

## See

- Source: `../../cluster-dashboard/placement_evidence.py`
