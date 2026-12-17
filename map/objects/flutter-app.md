---
type: object
cluster: application
universe: live
status: verified
verified_at: fe3d65f
entity: ../../lib/
---

# Flutter application

The Flutter application is the user-facing client for configuring and observing Compute Kombinat.

## Why this shape

The client keeps product behavior in Dart while platform adapters remain in the platform folders and plugins.

## Shape

- Controllers, views, services and widgets live under `lib/`.
- Regression coverage lives under `test/`.
- Package and platform constraints are declared in `pubspec.yaml`.

Citations: `README.md:64`, `pubspec.yaml:1`

## Connected to

- **owns:** client navigation and presentation state
- **owned-by:** Flutter tooling and CI
- **joins:** platform targets and native runtime plugins
- **looks-like-but-is-not:** `cluster-dashboard/`, which is the Python operator surface

## If you change this

- **Hits:** Flutter tests, platform builds and plugin integration.
- **Does not hit:** Python coordinator internals unless an API contract changes.

## Surfaces

| Surface | Role |
|---|---|
| `lib/` | reads and writes client state |
| `test/` | verifies behavior |
| `.github/workflows/ci.yml` | builds and tests |

## See

- Source: `../../lib/`
