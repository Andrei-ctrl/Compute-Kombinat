# Current status

Updated: 2026-12-19

- Qwen3.5-35B-A3B Q3_K_M live qualification was attempted and failed closed; the model is downloaded and catalog-ready, but b13501 stalls after RPC model buffers are allocated. No Qwen benchmark is promoted.
- OpenCode authentication is verified for the OpenCode account (`auth list` shows the stored account).
- OpenCode completed the RAM/VRAM telemetry test task in an isolated Linux worktree: 29 focused tests passed; two unrelated full-suite failures remain documented in its report.
- The dashboard and local RPC services are enabled on Linux. After clearing a stuck `--list-devices` probe and restarting the two services, `stories15M` was restored and `/health` returned 200.
- Qwen3.5-35B-A3B Q4_K_M is cataloged with the verified Hugging Face URL and 22,285,080,384-byte size. Its partial download is retained for a future high-memory window.
- Qwen3.5-35B-A3B Q3_K_M is now the active test target (17,117,951,808 bytes, verified SHA256) because Q4_K_M weights alone exceed the current core free-RAM budget before KV/cache overhead.
- No benchmark or model qualification is promoted until runtime placement evidence is present.
- OpenCode compatibility audit completed: the installed b13501 runtime supports `qwen35moe`; use `--load-mode auto`, `--split-mode layer`, `--fit off`, `-fa off`, `--no-warmup`, and bounded cache/checkpoints for the first smoke test. `--no-mmap` and `--direct-io` are not valid b13501 flags.
- Network policy: `TRANSPORT_MODE=lan` and `LAN_RPC_ENDPOINTS` remain authoritative for inference layer placement. Worker telemetry may use the Tailscale dashboard URL independently; a Tailscale address must never be inserted into the RPC list unless explicitly qualified.
- Live network check: Tailscale presence is visible for the Windows host, Linux server and phones, while the successful `stories15M` launch used `--rpc 192.168.250.3:50052` only. The Qwen diagnostic command likewise contained only LAN/loopback endpoints and no `100.*` address.
- Mobile RAM remains intentionally unknown: the phones are reachable/present but do not register `/api/v1/workers` telemetry and fail the llama.cpp RPC handshake. The dashboard must not infer RAM from Tailscale presence.

## Active next actions

1. Update/align the Windows RPC worker with the Linux b13501 runtime, then retry Q3 with a measured split; the current failure occurs after `offloaded 42/42 layers`, not during download or discovery.
2. Add mobile worker registration + periodic metrics if phone RAM is required for adaptive scheduling.
3. Keep `stories15M` as the known-good rollback and do not run A+ qualification on stale placement evidence.
4. Revisit Q4_K_M only after freeing/adding enough RAM for weights plus runtime reserves.
