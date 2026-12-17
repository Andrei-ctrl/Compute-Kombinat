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

## Current blocker

The current Linux RPC process has one established Tailscale coordinator
connection and a listen backlog of one. Do not restart it during an active
session. A maintenance window is required before the LAN-only steps above can
be executed.
