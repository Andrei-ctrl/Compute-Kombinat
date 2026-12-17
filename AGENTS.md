# Compute Kombinat

Compute Kombinat is a Flutter client plus a Python RPC cluster dashboard and a simulated GitHub Pages demo.

## Where things live

| Area | Purpose |
|---|---|
| `lib/`, `test/` | Flutter application and tests |
| `cluster-dashboard/` | Live dashboard, coordinator, placement and recovery |
| `tools/` | Diagnostics, benchmarks and qualification runners |
| `docs/` | Public simulated demo |
| `map/` | ICM system map and change-impact routing |
| `INFERENCE_PLAN.md` | Validation gates and performance plan |
| `.agents/` | Agent skills and architecture method |

For architecture and change impact, start at [map/AGENTS.md](map/AGENTS.md). For validation gates, read [INFERENCE_PLAN.md](INFERENCE_PLAN.md).

## Rules

Keep source files as the source of truth. Update the map when a load-bearing interface changes. Do not promote a benchmark without runtime placement evidence.
