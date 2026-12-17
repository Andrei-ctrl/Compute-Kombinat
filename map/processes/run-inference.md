---
type: process
status: verified
verified_at: fe3d65f
consumes: ../objects/cluster-dashboard.md, ../objects/inference-validation.md
produces: ../objects/inference-validation.md
---

# Run inference qualification

The harness executes controlled prompts, records latency and throughput, then applies the configured evidence gates. It also records the first SSE event and the client-visible delay after server prompt timing so unexplained TTFT remains visible.

## Input → Movement → Output

A qualified placement and test matrix enter the runner. The runner executes short, long and sustained workloads and captures errors and decode rates. The output is a report that is either eligible for promotion or explicitly blocked.

## Why this shape

The evidence gate must stay in the same movement as the measurement so a fast but mis-placed run cannot pass.

## Steps

1. Load runtime settings in `../../tools/stage_a_plus_sustained.py:408`.
2. Execute the workload in `../../tools/stage_a_plus_sustained.py:500`.
3. Write qualification evidence in `../../tools/stage_a_plus_sustained.py:589`.
4. Compare saved evidence offline with freshness gates in `../../tools/performance_report.py:47`.
5. Run the dry-run TTFT plan with `python tools/ttft_profile.py`; use `--live` only during an approved measurement window.
6. Evaluate saved responses with `python tools/quality_eval.py --input responses.json`; use `--suite` to export the fixed case set.
7. Compare saved speculative measurements with the pure profitability helper before enabling a draft profile.

## If you change this

- **Hits:** benchmark artifacts, release gates and performance claims.
- **Does not hit:** Flutter presentation-only changes.

## Surfaces

| Surface | Role |
|---|---|
| `tools/` | executes tests and timing breakdown |
| `audit_current/` | stores reports |
| CI | runs regression checks |

## See

- Objects: [cluster dashboard](../objects/cluster-dashboard.md), [inference validation](../objects/inference-validation.md)
- Source: `../../tools/stage_a_plus_sustained.py`
- Source: `../../tools/performance_report.py`
