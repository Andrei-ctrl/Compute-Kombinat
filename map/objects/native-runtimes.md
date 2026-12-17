---
type: object
cluster: cluster
universe: live
status: verified
verified_at: fe3d65f
entity: ../../local_plugins/
---

# Native runtimes

The native runtime plugins bridge Flutter to platform inference engines and their device-specific constraints.

## Why this shape

Native memory, threading and acceleration behavior is platform-specific and must be isolated from shared UI code.

## Shape

- `local_plugins/` contains vendored runtime plugins and native build metadata.
- Android runtime documentation defines the native integration boundary.

Citations: `README.md:201`, `local_plugins/llama_flutter_android/README.md:1`

## Connected to

- **owns:** native inference bridge
- **owned-by:** platform targets and Flutter application
- **joins:** RPC workers and placement validation
- **looks-like-but-is-not:** Python RPC orchestration

## If you change this

- **Hits:** native builds, device tests and runtime evidence.
- **Does not hit:** simulated demo state.

## Surfaces

| Surface | Role |
|---|---|
| `local_plugins/` | native bridge |
| platform targets | packages runtime |

## See

- Source: `../../local_plugins/`
