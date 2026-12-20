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

## Stalled-load telemetry and bounded recovery

`GET /api/state` exposes a live structured `load_progress` snapshot (also
mirrored at `state.job.load_progress` and `llama.load_progress`) with observed
phase/log activity, labeled stage-estimate progress or observed bytes/buffers
only when parsed (otherwise `null`), bounded recent logs, per-endpoint local
TCP socket state from `/proc/net/tcp`/`tcp6` including explicit
`send_queue_stuck` trend evidence, observed worker RSS/memory pressure/probe
state, coordinator process RSS/HWM/IO/health from `process_probe`, memory
pressure signals, and a pure `classification` (`category`, `label`, `reason`,
`stalled_endpoint`, `evidence`, `at`). Unavailable observations stay `null` with
explicit source/quality fields; transfer rates, ETAs and tensor-split-derived
progress are never fabricated.

Configuration (environment keys are also accepted by `compute-kombinat-admin
config set`):

| Key / alias | Default | Behavior |
| --- | --- | --- |
| `COMPUTE_KOMBINAT_LOAD_INACTIVITY_TIMEOUT_S` / `LOAD_INACTIVITY_TIMEOUT_S` | `180` | Positive finite inactivity window in seconds; invalid values are ignored |
| `COMPUTE_KOMBINAT_STALL_REPLAN_RETRIES` / `STALL_REPLAN_RETRIES` | `1` | Bounded automatic stall replans per load (`0` disables retries) |
| `COMPUTE_KOMBINAT_STALL_RECOVERY_ENABLED` / `STALL_RECOVERY_ENABLED` | `true` | Set `0`/`false` to disable automatic stalled-load cleanup/replan; diagnostics remain visible |

When inactivity exceeds the window and the classifier reports a real stall
(`stalled_rpc_endpoint`, `memory_pressure`, `disk_io_bottleneck`,
`coordinator_failure`, or `stalled_unattributed`), the attempt captures full
`stall_diagnostics`, terminates/waits the owned coordinator child via existing
cleanup, quarantines only the evidenced failing RPC endpoint (core or mobile)
with reason/code/phase, and prepares a fresh layer split excluding it. The
automatic retry is bounded by the configured replan count; insufficient
capacity without the failed endpoint fails precisely with the
capacity/placement reason and does not retry the same placement. Operator
cancellation never triggers automatic replan. `active_slow_transfer` and
`stale_dashboard_progress` are informational only and never cause destructive
recovery. Load diagnostics and Deployment History `extra`/attempt records carry
`stall_diagnostics`, `failed_endpoint`, `failure_category`, `failed_phase`,
`last_progress`, `retry_result`, `final_placement`, `excluded_endpoint`,
`retry`, and `cleanup`.

## Dynamic per-device mobile placement

Mobile placement is dynamic per device by default — there is no blanket global
exclusion. Every qualified, protocol-compatible phone is admitted independently
from its own memory telemetry contract and measured overhead profile. An explicit
operator kill-switch remains available (`COMPUTE_KOMBINAT_MOBILE_RPC_ENABLED=0`
or dashboard policy `allow_mobile_placement=false`); unset means per-device
admission.

### Memory contract and zero-capacity telemetry

Each mobile worker exposes `physical_memory`, `system_available_memory`,
`worker_rss`, `worker_native_allocations`, `worker_backend_cache`,
`allocatable_memory`, `observed_at` and `telemetry_quality`
(`measured|estimated|stale|unavailable`) through `/api/v1/workers`, `/api/state`,
planner rows, capacity accounting and admission evidence. Values come only from
what the phone advertises — missing fields stay `null`. mDNS TXT keys `alloc`,
`reserve`, `rss`, `native` and `cache` are parsed when present; registry
registration/metrics carry the same fields. Explicit `alloc` is preferred
(`measured` when fresh); raw available RAM is only an `estimated` fallback.
Stale or unavailable telemetry yields zero scheduling capacity for that device
with explicit exclusion codes (`stale_telemetry`, `unavailable_telemetry`).

### Per-device budget formula

```text
usable = allocatable_memory
       - peak_worker_overhead - overhead_margin
       - kv_share - compute_buffer - rpc_overhead
       - safety_margin - min_reserve
```

`usable <= 0` excludes only that device with `insufficient_allocatable_memory`
and its usable/deficit numbers; remaining desktop/Linux workers still place.
Overhead profiles are persisted at
`/var/lib/compute-kombinat/mobile_worker_profiles.json`
(`COMPUTE_KOMBINAT_MOBILE_WORKER_PROFILES_PATH`): a measured profile requires
`sample_count >= 1` and non-empty `evidence` and uses
`peak_overhead_mib + overhead_margin`. Without a valid profile the conservative
4403 MiB Galaxy S23 measurement is the default. An explicit
`COMPUTE_KOMBINAT_MOBILE_WORKER_OVERHEAD_MIB` override still wins.

### Policy controls and admin APIs

Runtime controls persist atomically in
`/var/lib/compute-kombinat/mobile_policy.json`
(`COMPUTE_KOMBINAT_MOBILE_POLICY_PATH`) and are exposed to the dashboard:

* `GET/POST /api/mobile/policy` — `allow_mobile_placement` (default true),
  `mobile_min_reserve_mib` (default 0), `mobile_max_layer_share` (default 0.15
  per phone) and `mobile_max_layer_share_qualified` (default 1.0 after
  sustained qualification), `mobile_canary_size`/`mobile_canary_model`/
  `mobile_canary_context`, `automatic_fallback` (default true),
  `mobile_overhead_margin_mib`, `mobile_sustained_min_hours`,
  `mobile_telemetry_ttl_s`, `mobile_runtime_pressure_mib`.
  Env keys/aliases are listed in `compute-kombinat.env.example`; policy changes
  invalidate cached previews/fingerprints.
* `GET/POST /api/workers/mobile-profiles` — list/record measured per-device
  overhead profiles validated against `sample_count`/`evidence`.
* `GET /api/mobile/status` — effective policy, runtime monitor state/events and
  profile summaries.
* `POST /api/workers/qualification-evidence` — persist raw operator canary/
  latency evidence (does not qualify by itself; `/api/workers/qualify` still
  runs the live probe and validates/persists all gates fail-closed).

Mobile layer allocation uses complete GGUF layers only (no splitting), retains
KV/output/40-trunk prediction accounting, enforces the per-phone maximum layer
share until sustained qualification expands it, and reports exact reasons when
max share, min reserve or min share constraints are infeasible.

### Pre-deployment canary, runtime monitor and stale protection

Before launching a full model that includes mobile devices, the coordinator
runs a bounded mobile preflight: fresh telemetry contract + live RPC shape/
handshake presence + persisted `small_model_canary` and `latency_bandwidth`
qualification gates that are passed and fresh (fail closed when missing). An
optional bounded llama-cli small-model canary runs when
`COMPUTE_KOMBINAT_MOBILE_CANARY_MODEL` is configured. On failure the phone is
marked failed/quarantined with reason and history, stale placement evidence is
cleared, and when `automatic_fallback` is enabled the load replans without it;
otherwise the load fails explicitly rather than silently dropping a mandatory
phone. During loading/serving the runtime monitor drains disconnected, stale,
handshake-failed or memory-pressured mobile workers, clears stale active
placement state on failure, and requires fresh evidence after failure for
automatic recovery. Duplicate discovery advertisements are deduplicated.

The default inference profile is `core`, which requires the configured PC and
Linux server endpoints. Set `COMPUTE_KOMBINAT_LAUNCH_PROFILE=server-only`
for a controlled diagnostic load that probes and launches only the Linux
server RPC endpoint; phones and the Windows worker remain discovery-only.
This profile is a fallback for qualification, not evidence that the PC worker
is healthy.

## Release metadata and `/api/backend_info`

The dashboard serves `GET /api/backend_info` (viewer/read-only, same auth
policy as `/api/state`) and embeds the identical payload at
`/api/state.backend_info`. Schema v2 reports `schema_version` /
`api_schema_version` = 2, `release_id`, `release_version`, `git_commit` /
`git_revision`, `runtime_version`, `llama_runtime_version`, expected
`rpc_protocol` (`12.0.0`), `build_timestamp` / `source_build_timestamp`,
`started_at`, `source_stale`, `transport_mode`, and `release_metadata_source`.
Missing values stay `null`; the server never fabricates a commit.

Deploy/updater metadata contract (precedence: environment > manifest >
fallback `RELEASE_VERSION` / local `.git` / source mtime):

* Write `release_metadata.json` beside `server.py` (or point
  `COMPUTE_KOMBINAT_RELEASE_METADATA_PATH` at one) with any of
  `release_id`, `release_version`, `git_commit` (or `git_revision`) and
  `build_timestamp` (or `source_build_timestamp`).
* Or supply `COMPUTE_KOMBINAT_RELEASE_ID`, `COMPUTE_KOMBINAT_RELEASE_VERSION`,
  `COMPUTE_KOMBINAT_GIT_COMMIT` and `COMPUTE_KOMBINAT_BUILD_TIMESTAMP` to the
  updater; it merges them into the staged immutable release manifest.
* `compute-kombinat-admin deploy` passes the staged `release_id` and
  `RELEASE_VERSION` to the updater. Supply `COMPUTE_KOMBINAT_GIT_COMMIT`
  directly to `compute-kombinat-update` (or include `release_metadata.json` in
  the staged source tree) so the deployed release reports an exact commit.
* Updater health now verifies both `/api/state` and `/api/backend_info` schema
  v2 (and release/commit equality when `COMPUTE_KOMBINAT_EXPECTED_RELEASE_ID`
  / `COMPUTE_KOMBINAT_EXPECTED_GIT_COMMIT` are set), rolling back on failure.

## Worker registry persistence and mobile payload

The coordinator persists the worker registry at
`/var/lib/compute-kombinat/worker_registry.json` (override with
`COMPUTE_KOMBINAT_WORKER_REGISTRY_PATH` or `WORKER_REGISTRY_PATH`), atomically
reloading it on restart. Registration tokens are stored only as SHA-256 hashes,
expire after `COMPUTE_KOMBINAT_WORKER_TOKEN_TTL_S` (default 30 days), can be
rotated with `POST /api/v1/workers/<id>/rotate-token`, and are never exposed in
`GET /api/v1/workers` or `/api/v1/workers/<id>`. Expired/offline entries remain
listed with explicit `stale`/`token_expired`/`fresh` fields.

Expected phone registration body (`POST /api/v1/workers/register`) includes
`device_id`, `name`, `platform`, `endpoints` (`lan`, `tailscale`, optional
`rpc`), optional top-level `rpc_endpoint`, `rpc_protocol`,
`expected_rpc_protocol`, `runtime_version`, `allocatable_mib`,
`memory_total_mib`, `memory_available_mib`, `transport`/`transport_mode`, and
`observed_at`. Heartbeats/metrics use the issued `registration_token`.
`GET /api/v1/workers` also hydrates fresh mDNS advertisements (source `mdns`,
`hydrated: true`, explicit age/observed_at) without inventing a registration
token when a phone has not yet called the HTTP registry. Registered and
hydrated mobile rows include the normalized `memory_contract` and top-level
contract fields (`physical_memory`, `system_available_memory`, `worker_rss`,
`worker_native_allocations`, `worker_backend_cache`, `allocatable_memory`,
`observed_at`, `telemetry_quality`); duplicate discovery rows are deduplicated.

## Mobile qualification gates

`POST /api/workers/qualify` persists structured gates:
`direct_list_devices`, `rpc_protocol`, `memory_admission` (explicit
`allocatable_mib` or measured free memory minus measured mobile overhead and
safety reserve from `mobile_rpc_policy`), `small_model_canary`, and
`latency_bandwidth`. Missing/not-run gate evidence stays `not_run` with
`passed: false` and `evidence: null`; qualification fails closed (HTTP 422)
unless all required gates pass. Operators may submit gate evidence in the POST
body (for example `evidence.canary` with `ok: true` and `evidence.latency`
with measured `latency_ms` and `bandwidth_gbps`, plus `allocatable_mib` when
available). Never infer canary/latency values server-side.
