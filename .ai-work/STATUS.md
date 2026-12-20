# Current status

Updated 2026-12-20

The Android/iOS mobile runtime was upgraded to the pinned llama.cpp b13501
(`76559a2ae`) / RPC 12.0.0 source. The rebuilt Android APK (version 1.0.7)
was installed and verified on Galaxy S10 only: its worker reports 7,419 MiB
total, 3,439 MiB allocatable, and RPC port 50052 is reachable on LAN. A
b13501 coordinator probe sees `RPC0 192.168.250.17:50052` with 7,419 MiB, so the
S10 runtime/transport path is compatible. Galaxy S23 was deliberately not
modified while its separate 10-cycle test was running.

The S23 APK was subsequently upgraded to the same build and the worker was
force-restarted so the native library was reloaded. It now advertises
`rpc12`/`12.0.0` over mDNS and a b13501 coordinator probe sees
`RPC0 192.168.250.16:50052` with 7,072 MiB. Its current mDNS sample reports
3,518 MiB available and 2,494 MiB allocatable. The earlier S23 RSS-cycle
result was made with the pre-upgrade RPC7 APK and must not be used as evidence
for this build.

Post-upgrade small-model smoke tests passed on 2026-12-20: `stories15M-q4_0`
loaded and generated a response through S23 alone, S10 alone, and a joint
S23+S10 RPC list (`RPC0,RPC1`, tensor split `1,1`). The timed joint canary
reported 81.6 prompt tokens/s and 16.1 generation tokens/s. Both phones
remained LAN-online and continued to advertise RPC 12 after the tests.

The live Dashboard still has an old in-memory backend snapshot that labels the
S10 as RPC 7 even though the fresh mDNS record says RPC 12. This is a dashboard
process/cache issue, not an S10 runtime failure; do not restart the production
service from the older checkout until the protocol-aware backend release is
selected. The source/runtime checker and both Python test suites pass.

The [Linux audit](reports/2026-12-20-linux-follow-up.md) supersedes the earlier
next actions below. Stories is healthy. Qwen2.5 14B served a short request
before the latest release with memory-only placement evidence. Qwen3.5 35B
Q3_K_M is unqualified. The last saved attempt failed a Linux GPU allocation.

## Previous snapshot, 2026-12-19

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
