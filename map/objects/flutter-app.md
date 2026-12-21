---
type: object
cluster: application
universe: live
status: verified
verified_at: 2026-12-21
entity: ../../lib/
---

# Flutter application

The Flutter application is the user-facing client for configuring and observing Compute Kombinat.

## Why this shape

The client keeps product behavior in Dart while platform adapters remain in the platform folders and plugins.

## Shape

- Controllers, views, services and widgets live under `lib/`.
- `CloudService` supports cloud/custom OpenAI-compatible providers, separates reasoning into think tags for streaming and non-streaming responses, and exposes token callbacks to chat streaming.
- `ChatController`, `ChatBubble`, `ChatView` and `ThoughtDisclosure` parse/display reasoning via `splitThoughtTags`, with live thinking state and collapsed post-answer summary.
- Regression coverage lives under `test/`.
- Package and platform constraints are declared in `pubspec.yaml`.

Citations: `lib/services/cloud_service.dart:256`, `lib/services/cloud_service.dart:721`, `lib/utils/thought_parser.dart:15`, `lib/widgets/thought_disclosure.dart:7`, `lib/controllers/chat_controller.dart:653`, `pubspec.yaml:1`

## Connected to

- **owns:** client navigation, chat streaming/presentation state and collapsible reasoning display
- **owned-by:** Flutter tooling and CI
- **joins:** platform targets, native runtime plugins, reasoning disclosure
- **looks-like-but-is-not:** `cluster-dashboard/`, which is the Python operator surface

## If you change this

- **Hits:** Flutter tests, platform builds, plugin integration, CloudService provider parsing and chat thought disclosure rendering/timing.
- **Does not hit:** Python coordinator internals unless an API or NDJSON/chat contract changes.

## Surfaces

| Surface | Role |
|---|---|
| `lib/` | reads and writes client state |
| `test/` | verifies behavior |
| `.github/workflows/ci.yml` | builds and tests |

## See

- Source: `../../lib/`
