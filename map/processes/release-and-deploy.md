---
type: process
status: verified
verified_at: fe3d65f
consumes: ../objects/github-demo.md, ../objects/inference-validation.md
produces: ../objects/github-demo.md
---

# Release and deploy

CI validates source, tests and public assets before the validated `docs/` payload is handed to the repository's GitHub Pages configuration.

## Input → Movement → Output

Source changes and generated evidence enter CI. Jobs run tests, syntax checks and demo asset validation. The workflow in this repository does not contain a Pages deployment job. The output is a validated `docs/` payload consumed by the repository's Pages configuration.

## Why this shape

Deployment is intentionally decoupled from live credentials and cluster state, so the public surface cannot accidentally become an operator endpoint.

## Steps

1. Run repository validation in `../../.github/workflows/ci.yml:50`.
2. Validate public demo assets in `../../.github/workflows/ci.yml:68`.

## If you change this

- **Hits:** GitHub Pages output, public asset integrity and release confidence.
- **Does not hit:** live RPC serving state.

## Surfaces

| Surface | Role |
|---|---|
| GitHub Actions | validates |
| `docs/` | deployment payload |

## See

- Objects: [GitHub Pages demo](../objects/github-demo.md), [inference validation](../objects/inference-validation.md)
- Source: `../../.github/workflows/ci.yml`
