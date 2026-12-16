# Stage A+ integration smoke — SMOKE_FAILED

**This is a two-minute integration smoke, not a 30-minute soak or sustained qualification.**

Run id: `stage_a_plus_smoke_20261216-143353_b220bfc0`
Target duration: 120.0 seconds
Elapsed duration: 0.0 seconds
Started UTC: 2026-12-16T14:33:53Z → 2026-12-16T14:33:53Z
RPC: `127.0.0.1:50052,100.119.147.60:50053`
Device: `RPC0,RPC1,RPC2,RPC3`
max_tokens: 256

## Smoke checks

| Check | Result |
|-------|--------|
| health_start_end | PASS |
| coordinator_status_start_end | FAIL |
| coordinator_identity_stable | FAIL |
| coordinator_pid_stable | PASS |
| warmup | FAIL |
| streamed_completions | FAIL |
| duration_reached | FAIL |
| final_healthy_state | FAIL |

Requests: 0
Smoke healthy: **False**
## Verdict: **SMOKE_FAILED**

**Sustained qualification: NOT EVALUATED.**

Failure reasons:

- dashboard coordinator status validation failed at start: RPC worker 100.119.147.60:50053 is not active: dashboard state OFFLINE; dashboard placement device order mismatch: expected ['RPC0', 'RPC1', 'RPC2', 'RPC3'], got ['RPC2', 'RPC3']; dashboard actual allocation device order mismatch: expected ['RPC0', 'RPC1', 'RPC2', 'RPC3'], got []; dashboard cannot verify actual layer placement; dashboard does not confirm actual placement matches the plan
- coordinator model/RPC/device identity mismatch: device mismatch: expected ['RPC0', 'RPC1', 'RPC2', 'RPC3'] got ['RPC2', 'RPC3']
- dashboard coordinator status validation failed at end: RPC worker 100.119.147.60:50053 is not active: dashboard state OFFLINE; dashboard placement device order mismatch: expected ['RPC0', 'RPC1', 'RPC2', 'RPC3'], got ['RPC2', 'RPC3']; dashboard actual allocation device order mismatch: expected ['RPC0', 'RPC1', 'RPC2', 'RPC3'], got []; dashboard cannot verify actual layer placement; dashboard does not confirm actual placement matches the plan
- coordinator model/RPC/device identity mismatch at end: device mismatch: expected ['RPC0', 'RPC1', 'RPC2', 'RPC3'] got ['RPC2', 'RPC3']
