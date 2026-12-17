# LAN migration and network performance audit

Date: 2026-12-17  
Scope: read-only discovery and baseline; no transport or firewall changes made.

## Current architecture

Compute Kombinat currently treats RPC endpoints as the worker identity. The runtime configuration and several operational scripts use Tailscale addresses directly. The coordinator, dashboard probes, SSH restart path and mobile qualification tooling therefore have no transport-independent endpoint registry yet. Flutter accepts arbitrary `host:port` values, but the cluster control plane does not currently resolve LAN and Tailscale endpoints for one stable device identity.

Hard-coded or Tailscale-oriented paths were found in `cluster-dashboard/server.py`, `cluster-dashboard/distributed.py`, `tools/start_cluster.ps1`, `tools/check_mobile_rpc.ps1`, `tools/qualify_mobile.py`, `tools/diagnose_cluster.py`, `.env.example`, and the Android power-management helpers. These must remain unchanged until the inventory and benchmark gates are complete.

## Inventory

| Device | LAN endpoint | Tailscale endpoint | OS | RPC | Current observation |
|---|---|---|---|---|---|
| workstation | 192.168.250.3 | 100.120.221.9 | Windows | 127.0.0.1:50052 | Wi-Fi, 866.7 Mbps link |
| cluster-server | 192.168.250.14 | 100.120.220.60 | Linux | :50053 | LAN address; SSH works over Tailscale |
| Galaxy S10 | 192.168.250.17 | 100.120.222.84 | Android | :50052 | LAN and Tailscale port probes passed |
| Galaxy S23 | 192.168.250.16 | 100.120.223.74 | Android | :50052 | LAN and Tailscale port probes passed; high LAN jitter |
| iPhone 15 | 192.168.250.8 | 100.120.224.119 | iOS | :50052 | LAN and Tailscale port probes passed; high LAN jitter |

The Linux host reports `192.168.250.14/24` on `wlp3s0`, and its RPC process is bound to `0.0.0.0:50053`. A later read-only TCP check observed that port as unreachable from Windows despite the Linux listener, so the firewall path must be diagnosed before LAN qualification. No firewall rule was changed.

## Baseline observations

ICMP averages from the workstation (four samples) were:

| Peer | LAN avg | Tailscale avg | Notes |
|---|---:|---:|---|
| cluster-server | ~1.25 ms | ~5.5 ms | LAN is materially lower when reachable |
| S10 | ~5.25 ms | ~9.25 ms | LAN advantage |
| S23 | ~52.25 ms | ~70.25 ms | high jitter; unsuitable for an unqualified layer split |
| iPhone | ~19.5 ms | ~78.25 ms | large Tailscale penalty in this sample |

`tailscale status --json` shows peers online and reports `Relay: fra`, but that field alone is not sufficient to claim all traffic uses DERP. Retain `tailscale ping` evidence with each benchmark to distinguish direct peer paths from relay paths.

A single `llama-cli --list-devices` invocation is dominated by process startup, so it is not a useful transport benchmark by itself; repeated persistent TCP and RPC workload measurements are required.

## Wave 1 automated baseline

The read-only runner `tools/lan_network_audit.py` recorded ten TCP connect
probes and four ICMP samples per endpoint in
`audit_current/lan_network_audit_wave1.json`.

The Linux RPC endpoint was the critical failure in this wave. ICMP reached
`192.168.250.14` and `100.120.220.60`, while all TCP probes to port 50053
failed. This confirms that the problem is transport or service acceptance at
the RPC port and does not indicate a missing IP route.

The follow-up socket inspection found one established coordinator connection
from `100.120.221.9` and a listen queue of one. The Linux RPC process was using
about half a CPU and half of the host memory. This explains the current
behavior: the existing Tailscale session owns the RPC service and additional
LAN probes are not accepted. A restart is a maintenance action because it
would interrupt the active inference session, so it remains pending until a
controlled migration window.

The mobile results were variable. S10 accepted all ten LAN probes and none of
the Tailscale probes during this run. S23 and iPhone accepted all probes on
both transports, with LAN median TCP connect times of about 15 ms. These
results are suitable for discovery diagnostics, but they are not inference
qualification because no model load or layer placement was performed.

A later wave after the Linux RPC restart restored ten-of-ten TCP success for
the server LAN and Tailscale endpoints. Mobile availability changed during
the same window: S10 accepted five of ten LAN probes, S23 accepted ten of ten
LAN probes, and iPhone accepted none. This variability is evidence for keeping
mobile workers outside the serving profile until their foreground, network and
recovery behavior is measured over a sustained window.

## Decision

LAN migration is feasible, but not yet safe to make default. The server and S10 are the first candidates. S23 and iPhone must be benchmarked separately because their Wi-Fi latency/jitter can make a distributed layer split slower than the existing core profile. Tailscale remains enabled as rollback and management access.

## Next gates

1. Diagnose why `192.168.250.14:50053` is listening on Linux but intermittently unreachable from Windows (host firewall/profile, Wi-Fi isolation and AP client isolation are the leading candidates).
2. Add a read-only persistent TCP/RPC benchmark that records p50/p95 latency, loss, bytes and CPU for LAN and Tailscale endpoints.
3. Introduce a stable device registry with `lan_endpoint`, `tailscale_endpoint`, `transport_mode` and qualification state; do not change active placement until its tests pass.
4. Qualify devices one at a time on LAN while Tailscale stays available, then compare identical baseline, LAN-all-device and LAN-adaptive placements.
5. Make LAN the local default only after runtime placement, recovery and sustained inference evidence pass.
