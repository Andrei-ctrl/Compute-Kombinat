# Engineering decisions

## 2026-12-20 - Qualification evidence

Keep requested split, observed buffers and verified per-layer placement distinct.
Use Stories as the working rollback target. The next large-model validation
target is Qwen3.5-35B-A3B Q3_K_M after the 14B and device admission gates in
the [Linux follow-up](reports/2026-12-20-linux-follow-up.md).

## 2026-12-19 - Split inference transport from telemetry transport

- Keep inference/RPC placement on the trusted LAN (`TRANSPORT_MODE=lan`, `LAN_RPC_ENDPOINTS`).
- Allow worker agents to register and post RAM/VRAM telemetry through the Tailscale dashboard URL when LAN access is unreliable.
- Tailscale reachability alone is not memory telemetry and must not make a device deployable. Phones stay candidate-only until a worker agent posts metrics and qualification succeeds.
- The coordinator must continue to reject mobile endpoints from mandatory `--rpc` lists until their RPC handshake and runtime qualification are verified.

## 2026-12-19 — Codex/OpenCode boundary

Codex owns architecture, integration, security-sensitive changes, deployment,
and final validation. OpenCode may edit only explicitly assigned files inside a
dedicated worktree. Neither OpenCode nor its subagents may commit, push, deploy,
modify secrets, or alter production services.

## 2026-12-19 — Qwen3.5 target

The initial target is `Qwen_Qwen3.5-35B-A3B-Q4_K_M.gguf` from the bartowski
GGUF repository. The model is approximately 22.3 GB and must be treated as a
runtime experiment, not as a qualified benchmark. The known-good `stories15M`
profile remains the rollback target.
