# Compute Kombinat — delegated work queue

The Codex session is the lead integrator. OpenCode tasks are bounded, run in a
separate worktree, and must not commit, push, deploy, change secrets, or touch
production services.

| ID | Owner | Scope | Status | Acceptance |
|---|---|---|---|---|
| QWEN35-COMPAT | OpenCode | Check llama.cpp/Qwen3.5-35B-A3B GGUF support and required runtime flags | complete | Written report with exact model filename, compatibility result, and smoke-test command |
| QWEN35-CATALOG | Codex | Add model-manager catalog entry and validate model metadata | complete | Catalog/API tests pass; no fabricated size or URL |
| QWEN35-LIVE | Codex | Verify LAN RPC, memory budget, Q3_K_M download, load, health and one inference request | in progress | Runtime evidence captured; restore the known-good model on failure |
| RAM-TELEMETRY | OpenCode | Add tests for qualified/unqualified worker memory accounting | integrated | 29 focused tests pass; no fabricated mobile capacity |
| ORCHESTRATOR | Codex | Add repeatable task/status/report files and JSON runner | complete | Runner has timeout, report persistence, and no implicit deploy/push |

Do not mark a task complete from unit tests alone when it has a live-runtime
acceptance criterion.

## Linux follow-up, 2026-12-20

QWEN35-LIVE is blocked on device identity and per-device admission. The
[ordered queue](reports/2026-12-20-linux-follow-up.md) defines owners, files,
dependencies and acceptance tests for P0-A through P1-B. Implementation is pending.
