---
type: object
cluster: application
universe: live
status: verified
verified_at: 2026-12-21
entity: ../../lib/utils/thought_parser.dart
---

# Reasoning disclosure

Reasoning content is transported and rendered separately from the final assistant answer in both the dashboard and the Flutter client.

## Why this shape

Reasoning must remain inspectable without polluting the answer, history replay, copy actions, or follow-up model context. A separate field/tag preserves a clean answer while reusing the existing thought UI.

## Shape

- `cluster-dashboard/distributed.py` converts OpenAI SSE deltas: `reasoning_content`, `reasoning`, and `thinking` map to `message.thinking`; only `content` maps to `message.content`. The `[DONE]` record is unchanged.
- `cluster-dashboard/server.py` streams `/api/chat` through this transform and accumulates only `message.content` for interruption recovery.
- Dashboard `applyChatEvent` accumulates `reply.thinking`; `renderChat` renders a collapsible `details.thought-disclosure` block with live `Thinking…` and collapsed `Thought for Ns` labels; history stores `thinking` and `thoughtDurationSeconds`; copy/export uses answer content only.
- Flutter `CloudService` maps non-streaming and streaming `reasoning_content`/`reasoning`/`thinking` into think tags; `splitThoughtTags` extracts thought vs answer; `ThoughtDisclosure` expands while thinking and collapses on answer; `ChatController.trackThoughtTiming` measures duration.
- Regression tests: `cluster-dashboard/test_distributed.py`, `cluster-dashboard/test_ui_radio.py`, `test/cloud_service_test.dart`.

Citations: `cluster-dashboard/distributed.py:7610`, `cluster-dashboard/server.py:14394`, `cluster-dashboard/index.html:7747`, `cluster-dashboard/index.html:8052`, `lib/services/cloud_service.dart:256`, `lib/utils/thought_parser.dart:15`, `lib/widgets/thought_disclosure.dart:7`

## Connected to

- **owns:** reasoning/answer separation contract and collapsible thought presentation state
- **owned-by:** cluster dashboard streaming proxy and Flutter chat client
- **joins:** cluster dashboard, Flutter application
- **looks-like-but-is-not:** runtime placement evidence, benchmark output, or a generation parameter; reasoning is presentation/stream data, not qualification evidence

## If you change this

- **Hits:** `/api/chat` NDJSON schema, Radio Room history/copy/regenerate/render behavior, Flutter CloudService streaming/non-streaming parsing, ChatBubble/ChatView/ThoughtDisclosure widgets, chat timing state, dashboard and Dart chat tests.
- **Does not hit:** llama.cpp placement/memory accounting, mobile worker policy, or the simulated GitHub Pages demo.

## Surfaces

| Surface | Role |
| --- | --- |
| `cluster-dashboard/distributed.py` | transforms upstream SSE into separate content/thinking records |
| `cluster-dashboard/server.py` | proxies streaming chat and recovery partial text |
| `cluster-dashboard/index.html` | renders and persists collapsible thought disclosure |
| `lib/services/cloud_service.dart` | normalizes provider reasoning into think-tag/answer text |
| `lib/widgets/thought_disclosure.dart` | collapsible thinking panel |

## See

- Source: `../../cluster-dashboard/distributed.py`
- Source: `../../cluster-dashboard/index.html`
- Source: `../../lib/services/cloud_service.dart`
- Source: `../../lib/widgets/thought_disclosure.dart`
- Source: `../../lib/utils/thought_parser.dart`
