# Linux server deployment

These units are templates for a Linux-hosted Compute Kombinat control plane.
They are source artifacts only. They do not alter the current Windows
deployment and they do not start or stop a remote service when copied into the
repository.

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
sudo systemctl enable --now compute-kombinat.target
```

The model coordinator remains an explicit dashboard action until runtime
placement evidence and recovery checks pass. `compute-kombinat-rpc.service`
only starts the local worker.

The dashboard stays on loopback unless `COMPUTE_KOMBINAT_BIND_HOST` names a
LAN address and `COMPUTE_KOMBINAT_AUTH_TOKEN` is set. The server refuses an
unauthenticated non-loopback bind. Add HTTPS termination and a trusted LAN
firewall rule before exposing the dashboard to other devices.

Use `LAN_MIGRATION_RUNBOOK.md` for the controlled transport change and rollback
sequence. It requires a maintenance window while an active RPC session exists.
