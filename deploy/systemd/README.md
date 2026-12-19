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

The default inference profile is `core`, which requires the configured PC and
Linux server endpoints. Set `COMPUTE_KOMBINAT_LAUNCH_PROFILE=server-only`
for a controlled diagnostic load that probes and launches only the Linux
server RPC endpoint; phones and the Windows worker remain discovery-only.
This profile is a fallback for qualification, not evidence that the PC worker
is healthy.

For RPC warmup diagnosis, `LLAMA_FLASH_ATTN=off|on|auto` and
`LLAMA_NO_WARMUP=1` are opt-in launch flags. They are recorded in the
diagnostics artifacts and must not be used to promote a run unless the exact
flags are included in its benchmark identity.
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
(default 180 seconds); a timed-out coordinator is cleaned up and reported as a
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

### Split telemetry and inference paths

Inference placement is selected independently from worker telemetry. Keep
`TRANSPORT_MODE=lan` and `LAN_RPC_ENDPOINTS` pointed at LAN RPC workers so layer
traffic stays local. A Windows or mobile worker agent may use the Dashboard's
Tailscale URL for `/api/v1/workers/register` and `/metrics` when LAN access is
unreliable; this does not add the Tailscale address to `--rpc`. A peer is not
deployable until it reports explicit memory metrics and passes RPC/runtime
qualification.
