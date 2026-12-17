---
type: process
status: verified
verified_at: fe3d65f
consumes: ../objects/cluster-dashboard.md, ../objects/native-runtimes.md
produces: ../objects/inference-validation.md
---

# Load and place a model

The coordinator discovers eligible workers, allocates layers and records whether placement is actually verified.

## Input → Movement → Output

Worker capabilities and model requirements enter the coordinator. Placement logic selects devices and distributes layers while tracking evidence. The output is a serving allocation that validation can accept or reject.

## Why this shape

Separating discovery, allocation and verification prevents a plausible device list from being mistaken for an active serving placement.

## Steps

1. Read worker and model state in `../../cluster-dashboard/distributed.py:1684`.
2. Build the placement plan in `../../cluster-dashboard/distributed.py:2067`.
3. Verify allocation state before reporting it in `../../cluster-dashboard/distributed.py:2241`.

## If you change this

- **Hits:** coordinator API, runtime evidence and benchmark qualification.
- **Does not hit:** public demo-only state.

## Surfaces

| Surface | Role |
|---|---|
| dashboard API | reports placement |
| RPC workers | provide capabilities |
| validation tools | consume evidence |

## See

- Objects: [cluster dashboard](../objects/cluster-dashboard.md), [native runtimes](../objects/native-runtimes.md), [inference validation](../objects/inference-validation.md)
- Source: `../../cluster-dashboard/distributed.py`
