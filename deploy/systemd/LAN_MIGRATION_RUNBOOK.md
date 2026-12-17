# LAN migration runbook

This procedure is for a maintenance window. It preserves Tailscale and the
Windows deployment until LAN validation is complete.

## Preconditions

- Save the active dashboard state and the current model profile.
- Record the coordinator PID, RPC endpoint list, device order and tensor split.
- Confirm the Windows rollback command and model path.
- Confirm that the Linux host has a reserved LAN address.
- Confirm that port 50053 is reachable from the coordinator before changing
  the transport policy.

## Controlled migration

1. Stop new inference requests in the dashboard.
2. Wait for the active request to finish or mark it interrupted in diagnostics.
3. Stop the coordinator through the dashboard API.
4. Stop the Linux RPC worker and verify that port 50053 is closed.
5. Start the Linux RPC worker with the LAN interface and the recorded device
   list.
6. Run `tools/lan_network_audit.py` against the Linux LAN endpoint.
7. Run a joint `--list-devices` probe using LAN endpoints only.
8. Set `TRANSPORT_MODE=lan` and `LAN_RPC_ENDPOINTS` in the Linux environment.
9. Start the dashboard and verify worker identity, health and actual placement.
10. Run an isolated canary completion and save the diagnostics artifact.
11. Continue with short, long and sustained LAN qualification only when all
    previous checks pass.

## Rollback

1. Stop new requests and stop the Linux coordinator.
2. Restore `TRANSPORT_MODE=tailscale` and the previous RPC endpoint list.
3. Restart the known-good RPC workers.
4. Restore the saved model profile and coordinator command.
5. Verify health, identity, placement and one canary completion.
6. Keep the LAN endpoint in discovery-only state until its failure reason is
   resolved.

Rollback never replays an interrupted user request automatically.

## Validation result (2026-12-17)

The controlled migration was completed on the Windows coordinator with
`TRANSPORT_MODE=lan` and the Linux RPC endpoint `192.168.250.14:50053`.

- Dashboard backend reported `transport_mode=lan` and `source_stale=false`.
- LAN TCP reachability passed before model launch.
- Qwen2.5 14B Q4_K_M loaded successfully with `max_capacity` placement.
- `/health` returned `status=ok`.
- A live canary completed successfully at approximately 1.51 decode tok/s.
- The reduced TTFT profile is archived at
  `audit_current/lan_ttft_profile.json`.

The LAN path is therefore usable for controlled inference. Full A+ LAN
qualification still requires the longer workload and a clean runtime placement
probe. Keep the Tailscale values available for rollback.

## Operational blocker

Installing or enabling the Linux `systemd` units still requires a maintenance
account with passwordless `sudo` or an operator-supplied sudo session. The
deployment templates are ready, but this privilege boundary was not bypassed.
