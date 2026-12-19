# Current status

Updated: 2026-12-19

- Codex is running the Qwen3.5-35B-A3B Q3_K_M live qualification while keeping Q4_K_M as a higher-memory target.
- OpenCode authentication is verified for the OpenCode account (`auth list` shows the stored account).
- OpenCode completed the RAM/VRAM telemetry test task in an isolated Linux worktree: 29 focused tests passed; two unrelated full-suite failures remain documented in its report.
- The dashboard and local RPC services are enabled on Linux. The previous `stories15M` process was healthy, but its dashboard API had become unresponsive until restart.
- Qwen3.5-35B-A3B Q4_K_M is cataloged with the verified Hugging Face URL and 22,285,080,384-byte size. Its partial download is retained for a future high-memory window.
- Qwen3.5-35B-A3B Q3_K_M is now the active test target (17,117,951,808 bytes, verified SHA256) because Q4_K_M weights alone exceed the current core free-RAM budget before KV/cache overhead.
- No benchmark or model qualification is promoted until runtime placement evidence is present.
- OpenCode compatibility audit completed: the installed b13501 runtime supports `qwen35moe`; use `--load-mode auto`, `--split-mode layer`, `--fit off`, `-fa off`, `--no-warmup`, and bounded cache/checkpoints for the first smoke test. `--no-mmap` and `--direct-io` are not valid b13501 flags.
- Network policy: `TRANSPORT_MODE=lan` and `LAN_RPC_ENDPOINTS` remain authoritative for inference layer placement. Worker telemetry may use the Tailscale dashboard URL independently; a Tailscale address must never be inserted into the RPC list unless explicitly qualified.

## Active next actions

1. Verify all core RPC endpoints and available memory while Q3_K_M downloads.
2. Load Q3_K_M with a conservative context and record placement/health evidence.
3. Run one short inference request; restore `stories15M` if any gate fails.
4. Revisit Q4_K_M only after freeing/adding enough RAM for weights plus runtime reserves.
