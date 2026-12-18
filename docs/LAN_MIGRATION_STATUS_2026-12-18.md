# LAN migration status

The migration has a working Linux service layer and a verified bidirectional
LAN RPC path. This status records the evidence that is available before the
full qualification matrix.

## Verified

- Linux `compute-kombinat.target`, dashboard and RPC services are enabled and
  active.
- Linux RPC listens on `0.0.0.0:50053`.
- Windows to Linux TCP and RPC probes work during a maintenance window.
- Linux can reach the Windows RPC endpoint at `192.168.250.3:50052` and its own
  RPC endpoint at `192.168.250.14:50053`; a joint `--list-devices` probe returns
  four RPC devices.
- A direct tiny-model canary with `--no-warmup --flash-attn off` completed and
  emitted device-level layer assignments. See
  `audit_current/lan_runtime_canary_20261218.md`.
- Qwen2.5-14B also completed a diagnostic canary with explicit
  `--tensor-split 4,10,4,31`, `--no-warmup` and Flash Attention disabled;
  final runtime evidence matched the Windows GPU/CPU + Linux Vulkan/CPU map.
  See `audit_current/lan_qwen_runtime_canary_20261218.md`.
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
- A named `server-only` launch profile for a Linux-only fallback, with bounded
  core/server refresh scopes so mobile discovery cannot block a core load.
- Opt-in `LLAMA_FLASH_ATTN` and `LLAMA_NO_WARMUP` flags are included in the
  runtime fingerprint and diagnostics artifacts.
- A Windows firewall helper that narrows RPC ingress to the home LAN and
  Tailscale CIDRs (requires an elevated PowerShell session).
- Command-line evidence is classified as launch evidence. It cannot alone
  satisfy runtime placement qualification.
- The Stage A+ harness accepts `STAGE_A_EXPECTED_RPC` for LAN runs.

## Remaining gates

1. Deploy the `linux-compute` source to the Linux service. The current remote
   checkout has uncommitted changes, so it must be backed up or replaced by a
   clean worktree before the updater is run.
2. Run the Windows firewall helper elevated if the PC must also accept LAN
   initiated RPC; the current Linux coordinator path already reaches Windows.
3. Repeat the Qwen canary with default warmup/Flash-Attention flags and compare
   stability against the diagnostic run.
4. Run a short dashboard-managed canary followed by the A+ 30-minute sustained
   workload.
5. Run LAN-B0 through LAN-B11 with one configuration change per experiment.
6. Qualify Windows, S10, S23 and iPhone separately before mobile joint loads.
7. Test worker loss, recovery, rollback and the 60-minute final soak.

The migration is ready for the next controlled maintenance window. It is not
yet a production qualification because the Linux coordinator, mobile joins,
recovery run and sustained gates are incomplete.
