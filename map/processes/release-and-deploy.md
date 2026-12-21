---
type: process
status: verified
verified_at: 2026-12-21
consumes: ../objects/cluster-dashboard.md, ../objects/github-demo.md, ../objects/inference-validation.md
produces: ../objects/cluster-dashboard.md, ../objects/github-demo.md
---

# Release and deploy

CI validates source, tests and public assets; the Linux production path stages an immutable dashboard release and deploys it with health verification and rollback; the validated `docs/` payload is consumed by the repository's GitHub Pages configuration.

## Input → Movement → Output

Source changes, tests, release metadata and runtime configuration enter CI and the Linux deployment tools. CI runs Flutter, dashboard and web checks; `compute-kombinat-admin` snapshots a worktree into an immutable root-owned release and the updater installs it, backs up the prior dashboard, writes release metadata, restarts services and verifies health/backend info, rolling back on failure. The output is a validated public demo payload and/or a healthy live release reporting honest release identity.

## Why this shape

Deployment is intentionally decoupled from live credentials and cluster state, and live updates use immutable staged trees with explicit backups/health checks. The public demo stays safe while production rollout remains reversible.

## Steps

1. Validate repository changes in `../../.github/workflows/ci.yml:49` (dashboard/tools tests), `../../.github/workflows/ci.yml:58` (System Map schema/links) and `../../.github/workflows/ci.yml:75` (demo JavaScript/assets).
2. Stage an immutable release from a cursor worktree with `../../deploy/linux/compute-kombinat-admin:479`; stage/publish/deploy entry points are in `../../deploy/linux/compute-kombinat-admin:539` and `../../deploy/linux/compute-kombinat-admin:1117`.
3. Copy the release tree excluding mutable state/secrets and write release metadata in `../../deploy/linux/compute-kombinat-update:253` and `../../deploy/linux/compute-kombinat-update:368`; the prior dashboard is backed up before swap/restart.
4. Report release identity through `../../cluster-dashboard/server.py:148` (`release_metadata()`) and `../../cluster-dashboard/server.py:828` (`backend_info_payload()`), exposed at `/api/backend_info` (`../../cluster-dashboard/server.py:13286`). Optional deployed `runtime.env` is loaded without overriding process env (`../../cluster-dashboard/envfile.py:27`).
5. The workflow contains no Pages deployment job; `docs/` is a validated payload for the repository's external Pages configuration.

## If you change this

- **Hits:** release metadata/backend info, systemd units and environment, backups/rollback, live dashboard restart behavior and public demo asset checks.
- **Does not hit:** runtime placement math unless a deploy/restart changes live services, or Flutter chat presentation-only changes.

## Surfaces

| Surface | Role |
| --- | --- |
| GitHub Actions | validates source, map and demo assets |
| `deploy/linux/` | stages, installs, restarts and rolls back live releases |
| `docs/` | validated public demo payload |
| `/api/backend_info` | reports release identity and runtime metadata |

## See

- Objects: [cluster dashboard](../objects/cluster-dashboard.md), [GitHub Pages demo](../objects/github-demo.md), [inference validation](../objects/inference-validation.md)
- Source: `../../.github/workflows/ci.yml`
- Source: `../../deploy/linux/compute-kombinat-admin`
- Source: `../../deploy/linux/compute-kombinat-update`
