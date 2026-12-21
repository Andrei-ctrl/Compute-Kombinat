---
type: object
cluster: cluster
universe: live
status: verified
verified_at: 2026-12-21
entity: ../../cluster-dashboard/load_stall.py
---

# Load lifecycle and stall diagnostics

Observed model-load progression, load-stage state machine, stall classification, and bounded quarantine/replan recovery.

## Why this shape

A slow load must be distinguished from a stalled endpoint, memory pressure, disk I/O, coordinator failure, or stale dashboard progress before destructive recovery runs. Observed evidence and explicit lifecycle stages prevent invented progress/ETAs and avoid quarantining healthy workers.

## Shape

- `load_lifecycle.py` defines explicit load stages, transitions, failure metadata, and stage inference (`LoadLifecycle`, `infer_stage`, `infer_progress`).
- `load_progress.py` parses llama.cpp log phases and tracks observed process RSS/HWM, optional I/O, worker telemetry, endpoint sockets, and bounded phase history. Unavailable values stay null; fixed stage estimates are not presented as transfer bytes or rates.
- `load_stall.py` reads Linux `/proc/net/tcp`/`tcp6`, tracks send-queue trends, collects memory-pressure/disk-I/O evidence, ranks endpoint evidence deterministically, and returns structured classifications: `active_slow_transfer`, `stalled_rpc_endpoint`, `stalled_unattributed`, `memory_pressure`, `disk_io_bottleneck`, `stale_dashboard_progress`, `coordinator_failure`, `timeout`, `cancelled`, `idle`, `succeeded`.
- Configuration: `COMPUTE_KOMBINAT_LOAD_INACTIVITY_TIMEOUT_S` (alias `LOAD_INACTIVITY_TIMEOUT_S`, default 180s), `COMPUTE_KOMBINAT_STALL_REPLAN_RETRIES` (default 1), and `COMPUTE_KOMBINAT_STALL_RECOVERY_ENABLED` (default enabled).
- `distributed.py` owns the load attempt loop: captures `stall_diagnostics`, quarantines only an attributed endpoint, replans on remaining verified workers up to the retry limit, preserves operator cancellation, and records retry/outcome in Deployment History.
- `/api/state` attaches the current load-progress snapshot; Operations/Deployment History presentation consumes lifecycle and history data through `dashboard_presentation.py`.

Citations: `cluster-dashboard/load_lifecycle.py:1`, `cluster-dashboard/load_progress.py:1`, `cluster-dashboard/load_stall.py:1`, `cluster-dashboard/load_stall.py:2065`, `cluster-dashboard/load_stall.py:2439`, `cluster-dashboard/distributed.py:4971`, `cluster-dashboard/distributed.py:5090`, `cluster-dashboard/distributed.py:6236`, `cluster-dashboard/server.py:13289`

## Connected to

- **owns:** load-stage model, observed progress telemetry, stall classification, bounded recoverable stall diagnostics
- **owned-by:** cluster dashboard coordinator load loop
- **joins:** cluster dashboard, placement evidence, mobile worker policy, inference validation
- **looks-like-but-is-not:** inference benchmark timing or invented byte/rate progress; stall diagnostics describe why a load attempt is failing, not model performance

## If you change this

- **Hits:** `/api/state` load progress shape, Operations and Deployment History UI/API, load retry/quarantine policy, recovery behavior, env configuration documentation, load-stall/load-lifecycle/UI contract tests.
- **Does not hit:** Flutter chat reasoning presentation, GitHub Pages demo, or model placement math outside recovery inputs.

## Surfaces

| Surface | Role |
| --- | --- |
| `cluster-dashboard/load_lifecycle.py` | explicit stages and transition validation |
| `cluster-dashboard/load_progress.py` | observed progress snapshots and monitoring |
| `cluster-dashboard/load_stall.py` | socket/memory/disk evidence and classification |
| `cluster-dashboard/distributed.py` | load loop, quarantine, bounded replan |
| `cluster-dashboard/dashboard_presentation.py` | history/operations serialization |

## See

- Source: `../../cluster-dashboard/load_stall.py`
- Source: `../../cluster-dashboard/load_progress.py`
- Source: `../../cluster-dashboard/load_lifecycle.py`
- Source: `../../cluster-dashboard/distributed.py`
