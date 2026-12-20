# Change impact index

Use this index after opening the object card for the changed area. It lists first-order impacts only; source tests remain authoritative.

| If you change | Inspect next |
|---|---|
| Flutter client or navigation | [Flutter application](../objects/flutter-app.md), [platform targets](../objects/platform-targets.md) |
| Dashboard APIs, placement or recovery | [Cluster dashboard](../objects/cluster-dashboard.md), [load and place](../processes/load-and-place.md), [diagnose and recover](../processes/diagnose-and-recover.md) |
| Worker rows, endpoint aliases or RPC slot display | [Worker identity](../objects/worker-identity.md), [Cluster dashboard](../objects/cluster-dashboard.md) |
| RAM/VRAM, mobile overhead or admission | [Memory admission](../objects/memory-admission.md), [Cluster dashboard](../objects/cluster-dashboard.md), [load and place](../processes/load-and-place.md) |
| Predicted split, stale preview or deploy rejection | [Placement plan](../objects/placement-plan.md), [load and place](../processes/load-and-place.md), [Placement evidence](../objects/placement-evidence.md) |
| Benchmarks or evidence gates | [Inference validation](../objects/inference-validation.md), [run inference](../processes/run-inference.md) |
| Placement evidence or runtime allocation | [Placement evidence](../objects/placement-evidence.md), [load and place](../processes/load-and-place.md), [run inference](../processes/run-inference.md) |
| Native plugin or device runtime | [Native runtimes](../objects/native-runtimes.md), [platform targets](../objects/platform-targets.md) |
| Public demo or deployment | [GitHub Pages demo](../objects/github-demo.md), [release and deploy](../processes/release-and-deploy.md) |

## External consumers

GitHub Pages, GitHub Actions, Flutter tooling, shell runners and operator SSH configuration consume these surfaces. They are not all discoverable as repository links, so changes to their contracts require a manual audit.

## Check

Run `python -I map/_tools/links.py` from the repository root after changing cards.
