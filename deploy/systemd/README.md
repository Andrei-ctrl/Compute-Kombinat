# Linux server deployment

These units define a Linux-hosted Compute Kombinat control plane. The guarded
updater in `deploy/linux/compute-kombinat-update` provisions the native
llama.cpp runtime when the expected build directory is present, then restarts
the RPC worker before the dashboard and checks the API health endpoint.

## Layout

The units assume this installation layout.

```text
/opt/compute-kombinat/application/cluster-dashboard
/opt/compute-kombinat/bin/ggml-rpc-server
/etc/compute-kombinat/compute-kombinat.env
/var/lib/compute-kombinat/{models,diagnostics}
```

Create a dedicated unprivileged `compute-kombinat` user, copy the application
and model files, install the environment file from
`compute-kombinat.env.example`, and review every endpoint before enabling the
units. The dashboard currently contains manager, discovery and monitoring
logic in one process. Separate units can be introduced after the Linux smoke
gate passes.

```text
sudo install -Dm644 deploy/systemd/compute-kombinat.target /etc/systemd/system/compute-kombinat.target
sudo install -Dm644 deploy/systemd/compute-kombinat-dashboard.service /etc/systemd/system/compute-kombinat-dashboard.service
sudo install -Dm644 deploy/systemd/compute-kombinat-rpc.service /etc/systemd/system/compute-kombinat-rpc.service
sudo install -Dm755 deploy/systemd/start-rpc.sh /usr/local/lib/compute-kombinat/start-rpc.sh
sudo systemctl daemon-reload
sudo systemctl enable compute-kombinat.target
sudo systemctl enable compute-kombinat-dashboard.service compute-kombinat-rpc.service
sudo systemctl start compute-kombinat.target
```

The target owns both services. They start with the platform, and the dashboard
follows the RPC worker lifecycle so a worker loss causes a clean dashboard
restart path.

The model coordinator remains an explicit dashboard action until runtime
placement evidence and recovery checks pass. `compute-kombinat-rpc.service`
only starts the local worker.

## Mobile RPC placement policy (paused by default)

Mobile/phone RPC placement, launch membership and capacity are disabled by
default (`COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED=0`; alias `MOBILE_RPC_ENABLED`).
The Galaxy S23 PrivateLM cluster worker was measured with a fixed ~4.3 GiB
memory overhead on top of model weights (493 MB model → ~4.8 GB lmkd kill;
1.27 GB model → ~5.6 GB kill), about 12× the previously assumed ~0.35 GiB, and
was killed mid-transfer during a Qwen3.5-35B load. While paused, qualified or
persisted phone qualifications can still be discovered and shown as candidates,
but every planner, preview, lifecycle and admission surface excludes phones
with code `mobile_rpc_disabled_worker_overhead` and reason
"Mobile RPC placement paused until phone worker memory-overhead fix is verified
(measured ~4.3 GiB overhead)"; collective launches proceed desktop/Linux-only
without a mandatory phone quota.

After the phone-side worker memory-overhead fix is verified, opt in explicitly:

```text
COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED=1
COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB=4403
```

The overhead is configurable (`COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB` or
`MOBILE_WORKER_OVERHEAD_MIB`, default 4403 MiB) so it can be updated with new
measurements. When enabled, a phone is budgeted as
`weights <= allocatable_mib - mobile_worker_overhead - safety - KV - compute -
RPC`, preferring an explicit `allocatable_mib` field from the phone row or its
mDNS/registry metadata and falling back to `free_mib` only when absent. The
active overhead value/source and evidence are recorded in planner, preview,
accounting and admission metadata. Unqualified or protocol-mismatched phones
remain excluded even when enabled, and mandatory qualified-phone layer quotas
still apply.

After updating the admin allowlist in `deploy/linux/compute-kombinat-admin`,
reinstall/refresh the deployed root-owned admin wrapper (via the reviewed
updater/release staging path) before using `config set` for the new keys; add
the two settings to `/etc/compute-kombinat/compute-kombinat.env` (or the
template) and restart the dashboard service.

The default inference profile is `core`, which requires the configured PC and
Linux server endpoints. Set `COMPUTE_KOMBINAT_LAUNCH_PROFILE=server-only`
for a controlled diagnostic load that probes and launches only the Linux
server RPC endpoint; phones and the Windows worker remain discovery-only.
This profile is a fallback for qualification, not evidence that the PC worker
is healthy.

For RPC warmup diagnosis, `LLAMA_FLASH_ATTN=off|on|auto` and
`LLAMA_NO_WARMUP=1` are opt-in launch flags. `LLAMA_LOAD_MODE=auto|none|mmap|dio`
adds the llama.cpp b13501 `--load-mode <mode>` argument for controlled load
experiments; invalid values (including the memory-pinning `mlock` and
`mmap+mlock` modes) are ignored and leave the build default unchanged. These
flags are recorded in the diagnostics artifacts and must not be used to promote
a run unless the exact flags are included in its benchmark identity.
If a systemd unit already exports `LLAMA_*` values, set
`COMPUTE_KOMBINAT_SAFE_RUNTIME=1` in the dashboard dotenv file to force the
bounded diagnostic pair (`-fa off --no-warmup`) without changing the unit.
The override also passes `--fit off` so llama.cpp does not rewrite an explicit
heterogeneous tensor split. It is recorded as `safe_runtime`/`fit=off` in
placement evidence and is for recovery/canary work only.
For the measured Qwen 14B LAN canary, `COMPUTE_KOMBINAT_SAFE_TENSOR_SPLIT=4,10,4,31`
can be paired with that switch. It is ignored unless the frozen launch has
exactly four devices and remains diagnostic evidence, not an adaptive ranking.

The dashboard stays on loopback unless `COMPUTE_KOMBINAT_BIND_HOST` names a
LAN address. A non-loopback bind requires a real
`COMPUTE_KOMBINAT_AUTH_TOKEN` plus `COMPUTE_KOMBINAT_TLS_CERT` and
`COMPUTE_KOMBINAT_TLS_KEY`. The server refuses an unauthenticated or
unencrypted LAN bind. Add a trusted LAN firewall rule before exposing the
dashboard to other devices.

The updater allows up to 30 seconds for its first authenticated state request,
because the first refresh may perform bounded LAN discovery. Override this
with `COMPUTE_KOMBINAT_HEALTH_TIMEOUT` only when the deployment environment
has a justified, measured need.
`COMPUTE_KOMBINAT_LOAD_TIMEOUT` bounds one dashboard-owned llama.cpp load
(default 600 seconds; large RPC models on this cluster have taken 205–283
seconds to load); a timed-out coordinator is cleaned up and reported as a
failed load instead of remaining an untracked long-running job.
The privileged `--secure-access` maintenance path also refreshes the installed
updater from this reviewed source copy, so later updates keep the bounded
health timeout and rollback behavior without a separate manual install.

On Windows, run `tools/configure_windows_rpc_firewall.ps1` from an elevated
PowerShell prompt (use `-WhatIf` first). It replaces the legacy broad RPC
program rules with TCP/50052 rules limited to the configured LAN and Tailscale
CIDRs. The script never changes rules unless explicitly run as Administrator.

Set `COMPUTE_KOMBINAT_TRUSTED_NETWORKS=` when local Wi-Fi
clients should use the Dashboard without entering a bearer token. Tailscale
clients remain authenticated unless their CIDR is explicitly added to this
setting.

Use `LAN_MIGRATION_RUNBOOK.md` for the controlled transport change and rollback
sequence. It requires a maintenance window while an active RPC session exists.
