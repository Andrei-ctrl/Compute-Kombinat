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

The dashboard stays on loopback unless `COMPUTE_KOMBINAT_BIND_HOST` names a
LAN address. A non-loopback bind requires a real
`COMPUTE_KOMBINAT_AUTH_TOKEN` plus `COMPUTE_KOMBINAT_TLS_CERT` and
`COMPUTE_KOMBINAT_TLS_KEY`. The server refuses an unauthenticated or
unencrypted LAN bind. Add a trusted LAN firewall rule before exposing the
dashboard to other devices.

Set `COMPUTE_KOMBINAT_TRUSTED_NETWORKS=192.168.1.0/24` when local Wi-Fi
clients should use the Dashboard without entering a bearer token. Tailscale
clients remain authenticated unless their CIDR is explicitly added to this
setting.

Use `LAN_MIGRATION_RUNBOOK.md` for the controlled transport change and rollback
sequence. It requires a maintenance window while an active RPC session exists.
