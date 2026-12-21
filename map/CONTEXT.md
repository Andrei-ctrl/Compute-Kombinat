# System map context

The map describes the live repository tree. Product files stay in the repository and are linked from cards. Generated artifacts are not treated as source.

## Universes

- `live` means the current implementation and tests.
- `leftover` means a retained compatibility path.
- `ghost` means a planned or documented path without verified implementation.

## Clusters

| Cluster | Cards |
|---|---|
| Application | `objects/flutter-app.md`, `objects/platform-targets.md`, `objects/reasoning-disclosure.md` |
| Cluster | `objects/cluster-dashboard.md`, `objects/native-runtimes.md`, `objects/load-lifecycle.md`, `objects/mobile-worker-policy.md` |
| Validation | `objects/inference-validation.md`, `objects/placement-evidence.md` |
| Public surface | `objects/github-demo.md` |
| Research | `objects/distributed-computing-research.md` |

## Name collisions

- `Chat` / `Radio Room` is the dashboard chat UI in `cluster-dashboard/index.html`; `ChatView`/`ChatController` is the Flutter chat surface. Neither is a model runtime.
- Reasoning presentation (`message.thinking`, think tags, `ThoughtDisclosure`) is UI/stream data, not `placement_evidence`.
- `mobile-worker-policy` is the coordinator's dynamic scheduler admission subsystem; Flutter `ClusterService` is the worker-side client and telemetry/app control surface.
- The research card (`distributed-computing-research`) documents ghost/future Popcorn/Strata directions and does not qualify current runtime support.

## Check

The map is valid when each card has a source citation and `python -I map/_tools/links.py` passes.
