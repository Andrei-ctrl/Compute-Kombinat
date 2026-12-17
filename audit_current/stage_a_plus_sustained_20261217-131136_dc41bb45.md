# Stage A+ sustained — PASS

Run id: `stage_a_plus_sustained_20261217-131136_dc41bb45`
Minutes: **30** (back-to-back, no intentional sleeps)
Started UTC: 2026-12-17T13:11:36Z → 2026-12-17T13:42:23Z
RPC: `127.0.0.1:50052,100.119.147.60:50053`
Device: `RPC0,RPC1,RPC2,RPC3`
Flags: ctx 2048 / b128 / ub64 / np1
max_tokens: 256

## Duty cycle

- Wall elapsed: 1837.265 s
- Request time: 1836.869 s
- Idle time: 0.396 s
- Duty cycle: 0.9998
- Requests: 14/14 ok

## Throughput summary

- Decode tok/s median / mean: 1.577 / 1.579
- Wall tok/s median: 1.369
- TTFT ms median (stream first visible): 18153.882
- Truncated (flagged separately): 10
- Empty fails: 0

## First vs last window decode

- Window: 10.0 min
- First median: 1.612 (n=5)
- Last median: 1.563 (n=5)
- Drop: 3.04% (threshold 10%)
- Exceeds >10% drop: **False**

## Health / placement

- Health start/end: True / True
- Peer/crash: False
- PID changed: False

## Checks

| Check | Result |
|-------|--------|
| health_start_end | PASS |
| all_requests_valid | PASS |
| no_crash | PASS |
| pid_stable | PASS |
| identity_stable | PASS |
| dashboard_status_available | PASS |
| actual_placement_verified | PASS |
| decode_drop_ok | PASS |
| duration_reached | PASS |

## Verdict: **PASS**

