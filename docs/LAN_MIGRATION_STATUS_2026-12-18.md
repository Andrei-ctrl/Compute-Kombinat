# LAN migration status

The migration has a working Linux service layer and a verified Windows to
Linux RPC path. This status records the evidence that is available before the
full qualification matrix.

## Verified

- Linux `compute-kombinat.target`, dashboard and RPC services are enabled and
  active.
- Linux RPC listens on `0.0.0.0:50053`.
- Windows to Linux TCP and RPC probes work during a maintenance window.
- The core 14B load used `127.0.0.1:50052` and `192.168.250.14:50053`.
- The diagnostic log observed model, KV and compute buffers for all four core
  RPC devices.
- Samsung S10 and S23 answer individual LAN RPC probes from Linux.
- iPhone LAN RPC is currently unavailable.
- A guarded Linux updater performs backup, runtime provisioning, RPC restart,
  dashboard restart and an API health check.

## Implemented in source

- Platform-aware Linux llama.cpp and model directory defaults.
- Explicit LAN and Tailscale endpoint lists with stable device identity.
- Per-endpoint discovery fallback that remains diagnostic until a complete
  membership snapshot is available.
- Runtime buffer evidence parsing for endpoint-local RPC device IDs.
- Command-line evidence is classified as launch evidence. It cannot alone
  satisfy runtime placement qualification.
- The Stage A+ harness accepts `STAGE_A_EXPECTED_RPC` for LAN runs.

## Remaining gates

1. Install the latest updater on Linux and provision the native
   `llama-server`, `llama-cli` and shared libraries.
2. Copy Qwen2.5-14B to the Linux model directory and verify its checksum.
3. Configure a non-loopback dashboard bind with a real bearer token, then
   verify access from Windows over LAN.
4. Start Linux as coordinator and load the model with LAN endpoints only.
5. Confirm `runtime_verified` from model buffer evidence and the ordered
   device map.
6. Run a short canary and the A+ 30-minute sustained workload.
7. Run LAN-B0 through LAN-B11 with one configuration change per experiment.
8. Qualify Windows, S10, S23 and iPhone separately before mobile joint loads.
9. Test worker loss, recovery, rollback and the 60-minute final soak.

The migration is ready for the next controlled maintenance window. It is not
yet a production qualification because the Linux coordinator, mobile joins,
recovery run and sustained gates are incomplete.
