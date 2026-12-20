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
- Android and iOS vendored llama.cpp sources are pinned to b13501
  (`76559a2ae`) with RPC protocol 12.0.0; the source checker validates that
  both trees expose the same protocol and GGML operation count before a mobile
  build is accepted.
- Android RPC workers publish both raw `memoryAvailableMb` and the guarded
  `allocatableMb` budget (with `memoryReserveMb`), and use a sticky foreground
  service for best-effort restart after process pressure. The raw value remains
  diagnostic; placement must consume the allocatable value.

Citations: `README.md:201`, `local_plugins/llama_flutter_android/README.md:1`,
`local_plugins/llama_flutter_android/scripts/runtime_pin.json`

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
