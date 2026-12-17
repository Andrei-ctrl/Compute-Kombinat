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
| Dashboard or coordinator | [objects/cluster-dashboard.md](objects/cluster-dashboard.md) and [effects/CONTEXT.md](effects/CONTEXT.md) |
| Benchmark or qualification | [objects/inference-validation.md](objects/inference-validation.md) and [effects/CONTEXT.md](effects/CONTEXT.md) |
| Placement evidence or qualification gates | [objects/placement-evidence.md](objects/placement-evidence.md) and [processes/run-inference.md](processes/run-inference.md) |
| Public demo or release | [objects/github-demo.md](objects/github-demo.md) and [processes/release-and-deploy.md](processes/release-and-deploy.md) |

## Check

Run `python -I map/_tools/links.py` from the repository root. A failing link stops map work until the cited path is corrected.
