# Cluster diagnostic

- **Verdict:** needs_attention
- **Generated:** 2026-12-16T10:19:44.355885+00:00
- **Dashboard:** http://127.0.0.1:8787 (available)

## Coordinator

- Running / ready / healthy: True / True / True
- PID: missing
- Ownership: orphan
- Active RPC endpoints: not exposed (expected-list match: None)

## Expected RPC endpoints

| Endpoint | TCP listener | Dashboard RPC device handshake |
| --- | --- | --- |
| 127.0.0.1:50052 | unreachable | failed |
| 100.119.147.60:50053 | unreachable | failed |

## Actual placement

- **Status:** missing
- **Predicted device IDs:** unavailable
- **Actual devices:** none

## Findings

- Dashboard reports an external/orphan coordinator.
- Dashboard does not expose a coordinator PID.
- 127.0.0.1:50052: expected RPC listener is unreachable.
- 100.119.147.60:50053: expected RPC listener is unreachable.
- Actual layer placement is missing or incomplete.

> Read-only checks only. TCP reachability is listener evidence, not proof of process identity or an RPC device handshake; handshake status is based on the dashboard's worker probe state. No model or inference request was sent.
