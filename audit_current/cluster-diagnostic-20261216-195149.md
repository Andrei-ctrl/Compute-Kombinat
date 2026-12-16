# Cluster diagnostic

- **Verdict:** healthy
- **Generated:** 2026-12-16T19:51:49.679866+00:00
- **Dashboard:** http://127.0.0.1:8787 (available)

## Coordinator

- Running / ready / healthy: True / True / True
- PID: present (57132)
- Ownership: dashboard_owned
- Active RPC endpoints: 127.0.0.1:50052, 100.119.147.60:50053 (expected-list match: True)

## Expected RPC endpoints

| Endpoint | TCP listener | Dashboard RPC device handshake |
| --- | --- | --- |
| 127.0.0.1:50052 | reachable | succeeded |
| 100.119.147.60:50053 | unreachable | succeeded |

## Actual placement

- **Status:** verified
- **Predicted device IDs:** RPC2, RPC3
- **Actual devices:** RPC2, RPC3

## Findings

- 100.119.147.60:50053: direct TCP probe is unreachable, but RPC device handshake succeeded.

> Read-only checks only. TCP reachability is listener evidence, not proof of process identity or an RPC device handshake; handshake status is based on the dashboard's worker probe state. No model or inference request was sent.
