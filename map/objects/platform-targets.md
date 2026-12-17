---
type: object
cluster: application
universe: live
status: verified
verified_at: fe3d65f
entity: ../../android/
---

# Platform targets

Android, iOS, macOS and web are separately buildable targets for the Flutter client.

## Why this shape

Platform-specific permissions, packaging and native bridges cannot be safely collapsed into the shared Dart layer.

## Shape

- Native target folders are `android/`, `ios/`, `macos/` and `web/`.
- CI exercises the supported target checks and web demo checks.

Citations: `README.md:166`, `.github/workflows/ci.yml:25`

## Connected to

- **owns:** target manifests and native entry points
- **owned-by:** Flutter application
- **joins:** native runtime plugins
- **looks-like-but-is-not:** `docs/`, which is the public simulated demo

## If you change this

- **Hits:** platform builds, signing and plugin compatibility.
- **Does not hit:** dashboard placement algorithms.

## Surfaces

| Surface | Role |
|---|---|
| target folders | package and launch |
| CI | validates supported targets |

## See

- Source: `../../android/`
- Source: `../../ios/`
- Source: `../../macos/`
- Source: `../../web/`
