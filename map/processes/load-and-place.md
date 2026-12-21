---
type: process
status: verified
verified_at: 2026-12-21
consumes: ../objects/cluster-dashboard.md, ../objects/native-runtimes.md, ../objects/mobile-worker-policy.md, ../objects/load-lifecycle.md, ../objects/placement-evidence.md
produces: ../objects/inference-validation.md, ../objects/placement-evidence.md, ../objects/load-lifecycle.md
---

# Load and place a model

The coordinator freezes membership, plans a memory-aware allocation, admits eligible mobile workers, runs the bounded load lifecycle, and records whether placement is actually verified.

## Input → Movement → Output

Worker capabilities, mobile policy/qualification, model requirements and operator load requests enter the coordinator. Placement logic selects devices and distributes layers while the load lifecycle starts llama.cpp, observes progress, classifies stalls and performs bounded recovery. The output is a serving allocation with runtime evidence that validation can accept or reject.

## Why this shape

Separating discovery, allocation, mobile admission and verification prevents a plausible device list, stale phone telemetry or a stalled transfer from being mistaken for an active serving placement.

## Steps

1. Freeze launch membership and run the joint probe in `../../cluster-dashboard/distributed.py:4286`; excluded/quarantined endpoints are removed before probing and diagnostic refresh never certifies membership.
2. Build the memory-aware placement plan/preview in `../../cluster-dashboard/distributed.py:680` and `../../cluster-dashboard/distributed.py:1513` using GGUF metadata, layer splitting, memory admission and per-device mobile policy.
3. Admit mobile preflight and canary evidence in `../../cluster-dashboard/distributed.py:4734` / `../../cluster-dashboard/mobile_canary.py:533`; failed mobile placements are quarantined/drained for replanning in `../../cluster-dashboard/distributed.py:4698`.
4. Run the load attempt loop in `../../cluster-dashboard/distributed.py:5090` with explicit stages from `../../cluster-dashboard/load_lifecycle.py:304`, observed progress from `../../cluster-dashboard/load_progress.py:1222`, and stall classification from `../../cluster-dashboard/load_stall.py:2065`.
5. Verify runtime allocation/placement evidence in `../../cluster-dashboard/distributed.py:2887` and record serving/standby membership in `../../cluster-dashboard/distributed.py:4215`.

## If you change this

- **Hits:** coordinator API, runtime evidence, mobile admission/preflight, load diagnostics/recovery, model placement and benchmark qualification.
- **Does not hit:** public demo-only state, Flutter chat reasoning rendering or GitHub Pages assets.

## Surfaces

| Surface | Role |
| --- | --- |
| dashboard API | reports placement, lifecycle and load diagnostics |
| RPC/mobile workers | provide capabilities and telemetry |
| validation tools | consume runtime placement evidence |

## See

- Objects: [cluster dashboard](../objects/cluster-dashboard.md), [mobile worker policy](../objects/mobile-worker-policy.md), [load lifecycle](../objects/load-lifecycle.md), [placement evidence](../objects/placement-evidence.md), [inference validation](../objects/inference-validation.md)
- Source: `../../cluster-dashboard/distributed.py`
- Source: `../../cluster-dashboard/load_progress.py`
