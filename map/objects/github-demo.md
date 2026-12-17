---
type: object
cluster: public-surface
universe: live
status: verified
verified_at: fe3d65f
entity: ../../docs/index.html
---

# GitHub Pages demo

The `docs/` site is a public simulated dashboard that demonstrates the product without live credentials or cluster access.

## Why this shape

The demo must remain safe and deterministic while still showing the same operator story and visual language.

## Shape

- `docs/index.html` defines the public shell.
- `docs/sim.js` supplies simulated state and interactions.
- `docs/robot-emblem.png` is a direct public asset.

Citations: `docs/README.md:3`, `docs/sim.js:2`, `.github/workflows/ci.yml:68`

## Connected to

- **owns:** public narrative and visual demo
- **owned-by:** GitHub Pages deployment
- **joins:** release validation and shared brand assets
- **looks-like-but-is-not:** the live Python dashboard

## If you change this

- **Hits:** asset checks, visual regression and deployment workflow.
- **Does not hit:** live RPC placement.

## Surfaces

| Surface | Role |
|---|---|
| `docs/` | public demo |
| GitHub Pages | publishes demo |

## See

- Source: `../../docs/index.html`
- Source: `../../docs/sim.js`
