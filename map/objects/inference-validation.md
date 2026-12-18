---
type: object
cluster: validation
universe: live
status: verified
verified_at: fe3d65f
entity: ../../tools/
---

# Inference validation

The validation harness measures inference and qualifies configurations only when runtime placement evidence is present.

## Why this shape

Performance numbers without verified placement can certify the wrong machine, so benchmarks and evidence gates travel together.

## Shape

- `INFERENCE_PLAN.md` defines Stage A+ and B1-B10 gates.
- `tools/` contains matrix, sustained-soak and evidence runners.
- `tools/performance_report.py` compares saved evidence offline with freshness and runtime-verification gates.
- `tools/ttft_profile.py` measures prompt-length effects and keeps TTFT/prefill evidence separate from decode rankings.
- `tools/quality_suite.py` and `tools/quality_eval.py` define and score the fixed offline 30-case quality gate.
- `tools/speculation_profitability.py` classifies speculative runs using committed-token throughput and full cycle cost.
- `tools/qualify_mobile.py` validates joint RPC membership by stable `endpoint + backend/device id`, allowing multiple backends on one host while rejecting repeated identities.
- `tools/lan_network_audit.py` records read-only LAN/Tailscale TCP and ICMP baselines without changing transport or placement.
- Dashboard-facing tools accept a private HTTPS CA through
  `COMPUTE_KOMBINAT_CA_CERT`, and benchmark artifacts use
  `COMPUTE_KOMBINAT_DIAGNOSTICS_DIR` instead of creating Windows paths on Linux.
- Diagnostic exports are redacted before they become public artifacts.

Citations: `INFERENCE_PLAN.md:1`, `tools/bench_matrix.py:580`, `tools/performance_report.py:47`

## Connected to

- **owns:** benchmark evidence and qualification reports
- **owned-by:** cluster runtime observations
- **joins:** dashboard placement and release checks
- **looks-like-but-is-not:** a raw throughput sample without placement evidence

## If you change this

- **Hits:** benchmark tests, qualification gates and release evidence.
- **Does not hit:** UI-only layout changes.

## Surfaces

| Surface | Role |
|---|---|
| `tools/` | runs measurements |
| `audit_current/` | stores generated reports |
| `INFERENCE_PLAN.md` | defines gates |

## See

- Source: `../../tools/`
- Source: `../../INFERENCE_PLAN.md`
- Source: `../../tools/performance_report.py`
