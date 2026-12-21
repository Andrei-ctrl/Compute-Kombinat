# Compute Kombinat system map

This map makes the repository editable by later agents. It records verified objects, real processes and first-order change impact.

## Where things live

| Folder | Purpose |
|---|---|
| `objects/` | verified source nouns grouped by editor task |
| `processes/` | real source-to-output movements |
| `effects/` | change-impact routing |
| `_meta/` | closed card schema |
| `_templates/` | blank card starters |
| `_tools/` | map checks and generated indexes |

## Route by change

| Change | Open first |
|---|---|
| Flutter behavior | [objects/flutter-app.md](objects/flutter-app.md) and [effects/CONTEXT.md](effects/CONTEXT.md) |
| Chat streaming or reasoning display | [objects/reasoning-disclosure.md](objects/reasoning-disclosure.md) and [effects/CONTEXT.md](effects/CONTEXT.md) |
| Dashboard or coordinator | [objects/cluster-dashboard.md](objects/cluster-dashboard.md) and [effects/CONTEXT.md](effects/CONTEXT.md) |
| Load lifecycle, stalled load or recovery | [objects/load-lifecycle.md](objects/load-lifecycle.md) and [processes/diagnose-and-recover.md](processes/diagnose-and-recover.md) |
| Mobile worker policy, memory or qualification | [objects/mobile-worker-policy.md](objects/mobile-worker-policy.md) and [processes/load-and-place.md](processes/load-and-place.md) |
| Benchmark or qualification | [objects/inference-validation.md](objects/inference-validation.md) and [effects/CONTEXT.md](effects/CONTEXT.md) |
| Placement evidence or qualification gates | [objects/placement-evidence.md](objects/placement-evidence.md) and [processes/run-inference.md](processes/run-inference.md) |
| Public demo or release/deploy | [objects/github-demo.md](objects/github-demo.md) and [processes/release-and-deploy.md](processes/release-and-deploy.md) |
| Distributed OS, interconnect or Strata research | [objects/distributed-computing-research.md](objects/distributed-computing-research.md) |

## Check

Run `python -I map/_tools/links.py` from the repository root. A failing link stops map work until the cited path is corrected.
