---
type: object
cluster: cluster
universe: live
status: verified
verified_at: 2026-12-20
entity: ../../cluster-dashboard/server.py
---

# Worker identity

Worker identity is the canonical physical-device record joined to one or more RPC slots and network aliases.

## Why this shape

The dashboard must count physical machines once while placement still addresses distinct RPC devices. Endpoint strings, hostnames and loopback addresses are aliases, not additional machines.

## Shape

- A physical worker has one stable `name`/device identity and platform metadata.
- An RPC slot is an addressable `(endpoint, backend/device id)` under that worker.
- LAN and Tailscale addresses are transport aliases selected by `transport.py`; they do not create new worker identities.
- Operations presents one row per physical worker; RPC slots belong in details and placement records.

Citations: `cluster-dashboard/server.py:1213`, `cluster-dashboard/server.py:10333`, `cluster-dashboard/distributed.py:881`

## Connected to

- **owns:** physical worker presentation and alias normalization
- **owned-by:** worker registry and discovery observations
- **joins:** placement plan, memory admission and transport selection
- **looks-like-but-is-not:** an RPC endpoint or a Tailscale peer

## If you change this

- **Hits:** Operations rows, placement preview identity, worker status and RPC launch arguments.
- **Does not hit:** GGUF tensor accounting unless slot membership changes.

## Surfaces

| Surface | Role |
|---|---|
| `cluster-dashboard/server.py` | reads and emits machine/slot snapshots |
| `cluster-dashboard/transport.py` | resolves network aliases |
| Dashboard Operations | renders one physical row and expandable slot details |

## See

- Source: `../../cluster-dashboard/server.py`
