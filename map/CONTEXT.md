# System map context

The map describes the live repository tree. Product files stay in the repository and are linked from cards. Generated artifacts are not treated as source.

## Universes

- `live` means the current implementation and tests.
- `leftover` means a retained compatibility path.
- `ghost` means a planned or documented path without verified implementation.

## Clusters

| Cluster | Cards |
|---|---|
| Application | `objects/flutter-app.md`, `objects/platform-targets.md` |
| Cluster | `objects/cluster-dashboard.md`, `objects/worker-identity.md`, `objects/memory-admission.md`, `objects/placement-plan.md`, `objects/native-runtimes.md` |
| Validation | `objects/inference-validation.md`, `objects/placement-evidence.md` |
| Public surface | `objects/github-demo.md` |

## Check

The map is valid when each card has a source citation and `python -I map/_tools/links.py` passes.
