# Compute Kombinat

Forked from [PrivateLM by orailnoor](https://github.com/orailnoor/cross-platform-llm-client), a Flutter client for on-device and cloud AI. Compute Kombinat builds on that foundation with a dashboard, placement planning, and heterogeneous inference through llama.cpp RPC.

**Put the computers and phones you already own to work as one inference cluster.**

[Open the simulated dashboard](https://andrei-ctrl.github.io/Compute-Kombinat/) · [System map](map/AGENTS.md) · [Research roadmap](#research-roadmap)

`master` uses the stable runtime from `stable-production-63930c7`. The reference deployment runs the dashboard and coordinator on Linux. Windows and qualified phones contribute compute over the private LAN. The public demo uses simulated data and has no connection to your machines.

## Why Compute Kombinat?

A useful language model can outgrow the memory of a single device long before that device becomes otherwise obsolete. Meanwhile, an older desktop, a spare laptop, and a home server may each have usable RAM and a small GPU. Compute Kombinat explores how to make those resources available together.

The idea is a small compute collective: a coordinator loads a GGUF model and assigns portions of its layers to selected CPU and GPU backends exposed by RPC workers. The dashboard brings deployment, chat, memory accounting, and diagnostics into one place. Android and iOS are first-class compute targets in the product, with mobile workers joining the cluster through the same qualification and recovery controls as desktop workers.

The practical advantages are:

- **More usable model capacity.** Spread model weights across several memory pools when a single device cannot hold them, while budgeting for context, runtime buffers, and system headroom.
- **Reuse existing hardware.** Combine CPU RAM with supported CUDA or Vulkan devices instead of requiring a new, uniform GPU fleet.
- **Control where inference runs.** The cluster path runs on your selected machines; cloud providers remain a separate choice in the client.
- **One place to operate the cluster.** Inspect workers, choose a placement strategy, load or unload a model, and stream responses from the dashboard.
- **An inspectable experiment.** Compare configurations using recorded timings, configuration identity, diagnostics, and benchmark artifacts.

Capacity and speed are separate questions. Layer splitting introduces network transfers, and a slow worker can increase latency. More devices do not automatically mean more tokens per second. This is an experimental inference project; sustained stability, recovery, and speed must be measured for each configuration.

## What is included?

| Part | Purpose |
| --- | --- |
| **Cluster dashboard** | Browser UI with machine and memory views, Model Factory deployment controls, and Radio Room chat. Served by a local Python HTTP backend. |
| **Placement and lifecycle** | A named core profile, joint RPC discovery, device selection, contiguous layer planning, process ownership, watchdog state, and bounded recovery logic. |
| **Flutter client** | Android/iOS local GGUF inference, cloud and custom API providers, chat persistence, document attachments, and model management. |
| **Phone cluster controls** | First-class Android/iOS worker mode, Android master mode, and QR/manual pairing. Mobile membership is qualified per device and participates in the same placement and recovery model. |
| **Other native features** | LiteRT-LM and image-generation integrations where supported, plus an optional OpenAI-compatible server for a locally loaded model. |
| **Validation tools** | Read-only diagnostics, integration smoke, sustained-run and benchmark harnesses, mobile qualification, offline GGUF capacity checks, and runtime-verified performance reports. |

## Application architecture

The [system map](map/AGENTS.md) traces three separate paths. Flutter runs local inference or calls a chosen provider. The browser operates the Linux cluster. GitHub Pages runs the simulation independently.

![UML component and deployment diagram of Compute Kombinat](docs/architecture.svg)

[Open the full-size SVG](docs/architecture.svg). The diagram is a self-contained, editable SVG with no external fonts or scripts.

### From discovery to a response

1. **Discover machines.** Operations groups LAN and Tailscale addresses under one physical identity. A Windows telemetry agent and mobile mDNS records supply observations. Reachability alone does not establish RPC compatibility.
2. **Admit workers.** The [mobile policy](map/objects/mobile-worker-policy.md) checks fresh memory, qualification and canary evidence. Android can report a post-reserve `alloc` budget. Recognized iOS workers report usable process memory. The planner applies remaining safety margins without charging worker overhead twice.
3. **Plan the model.** [Placement](map/processes/load-and-place.md) budgets GGUF weights, KV cache and compute buffers. A CPU and GPU on one machine can occupy two RPC slots. The planner assigns contiguous layer ranges and maps the selected endpoints to launch-local RPC IDs.
4. **Load and observe.** The dashboard starts `llama-server` and records the [load lifecycle](map/objects/load-lifecycle.md). A stage estimate can remain constant during a transfer. Diagnostics use process, socket and memory observations to distinguish a slow load from a stall.
5. **Serve and verify.** Radio Room streams answers through the dashboard. The proxy separates [reasoning](map/objects/reasoning-disclosure.md) from answer text. [Placement evidence](map/objects/placement-evidence.md) distinguishes planned layers, observed buffers and verified layer assignments.

The native phone-cluster flow uses Flutter's `ClusterService` and native llama.cpp plugin, with Android able to act as a master for paired workers. There is no implicit Flutter-to-dashboard control connection. A phone becomes eligible for active placement after its device, memory, inference, and recovery checks pass.

### Code map

| Location | Responsibility |
| --- | --- |
| [lib/views](lib/views), [lib/controllers](lib/controllers) | Flutter screens and GetX controllers |
| [lib/services](lib/services) | Inference, cloud APIs, cluster controls, downloads, storage, and credentials |
| [local_plugins](local_plugins) | Native llama.cpp, LiteRT-LM, and Stable Diffusion integrations |
| [cluster-dashboard/server.py](cluster-dashboard/server.py), [index.html](cluster-dashboard/index.html) | Dashboard HTTP API, discovery, streaming proxy, browser UI, telemetry freshness, and placement status |
| [distributed.py](cluster-dashboard/distributed.py), [placement_evidence.py](cluster-dashboard/placement_evidence.py), [core_profile.py](cluster-dashboard/core_profile.py) | Coordinator launch, runtime placement evidence, configuration identity, and endpoint membership |
| [layer_split.py](cluster-dashboard/layer_split.py), [capacity.py](cluster-dashboard/capacity.py), [model_profile.py](cluster-dashboard/model_profile.py) | Scheduling, memory budgets, and GGUF profiling |
| [watchdog.py](cluster-dashboard/watchdog.py), [worker_states.py](cluster-dashboard/worker_states.py), [recovery.py](cluster-dashboard/recovery.py) | Worker state and recovery lifecycle |
| [transport.py](cluster-dashboard/transport.py), [worker_registry.py](cluster-dashboard/worker_registry.py) | Stable LAN/Tailscale identity and authenticated worker lifecycle |
| [mobile_worker.py](cluster-dashboard/mobile_worker.py), [windows_worker_agent.py](tools/windows_worker_agent.py) | Mobile lifecycle policy and opt-in Windows telemetry agent |
| [deploy/systemd](deploy/systemd) | Linux service templates and LAN migration runbook |
| [tools](tools) | Cluster operations, validation, benchmarks, qualification, and offline performance comparison |
| [map](map) | ICM System Map, change-impact routing, and architecture validation |
| [INFERENCE_PLAN.md](INFERENCE_PLAN.md) | Validation gates and performance roadmap, including historical progress notes |

## Run the dashboard and cluster

On the Linux host, `compute-kombinat.target` starts the dashboard and local RPC service. The dashboard owns the coordinator process for each deployment. The Windows PC runs a remote RPC worker. Android and iOS workers can join the collective profile individually. Keep LAN endpoints explicit and retain Tailscale for management and rollback. See the [systemd templates](deploy/systemd) and [migration runbook](deploy/systemd/LAN_MIGRATION_RUNBOOK.md).

You will need Python (CI uses 3.12), compatible RPC-enabled llama.cpp binaries, a local GGUF model, and connectivity between the coordinator and workers. For the supplied remote-management flow, configure SSH key access and Tailscale. Keep RPC endpoints on a trusted private network.

### 1. Configure your machines

Addresses, machine names and paths in this repository are examples. Keep the real inventory in the ignored `.env` or the Linux service environment. Set `PC_ENDPOINT`, `SERVER_ENDPOINT`, `LAN_RPC_ENDPOINTS`, `RPC_ENDPOINTS` and `LAN_PEERS` before starting workers. The deployment templates use the example service operator `ckoperator`. Adapt the user, source directory and sudoers entry together before installing them. Keep existing installations on their configured account.

The secure-access installer requires `CK_LAN_IP`, `CK_LAN_CIDR`, `CK_LAN_INTERFACE`, `CK_TAILSCALE_IP`, `CK_HOSTNAME_SHORT` and `CK_HOSTNAME_FQDN` in its environment. Pass the trusted subnet explicitly with `-LanNetworks` to the Windows firewall helper. PowerShell helpers read process environment variables. Set `SSH_HOST` for the legacy launcher and the relevant `CK_S10_HOST`, `CK_S23_HOST`, `CK_IPHONE_HOST` or `CK_SERVER_HOST` for mobile probes.

For systemd installations, review `/etc/compute-kombinat/compute-kombinat.env`. For a development checkout on Windows, copy the example only if `.env` is absent.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit the values for your installation. In particular:

| Settings | What to configure |
| --- | --- |
| `LOCAL_LLAMA_CLI`, `LOCAL_LLAMA_SERVER` | Absolute paths to your local RPC-enabled llama.cpp executables |
| `MODELS_DIR` | Directory containing local GGUF files |
| `PC_ENDPOINT`, `SERVER_ENDPOINT` | The two core RPC endpoints, including ports |
| `RPC_ENDPOINTS` | Endpoints used for discovery; keep it consistent with your intended topology |
| `TRANSPORT_MODE` | `lan` on Linux, `tailscale` on Windows unless explicitly changed |
| `LAN_RPC_ENDPOINTS`, `TAILSCALE_RPC_ENDPOINTS` | Optional transport-specific ordered endpoint lists |
| `LAN_PEERS` | Explicit `name,ip,os;...` LAN inventory merged with Tailscale discovery; inventory does not grant inference membership |
| `COMPUTE_KOMBINAT_BIND_HOST`, `COMPUTE_KOMBINAT_AUTH_TOKEN` | Dashboard bind and bearer token when exposing it beyond localhost |
| `COMPUTE_KOMBINAT_TRUSTED_NETWORKS` | Optional CIDR list that can access the Dashboard without a bearer token, such as `192.168.250.0/24` |
| `COMPUTE_KOMBINAT_TLS_CERT`, `COMPUTE_KOMBINAT_TLS_KEY` | TLS certificate and private key required for a LAN bind |
| `COMPUTE_KOMBINAT_CA_CERT` | CA certificate path used by HTTPS-aware diagnostics and qualification tools |
| `COMPUTE_KOMBINAT_DIAGNOSTICS_DIR` | Portable output directory for benchmark and qualification artifacts |
| `COMPUTE_KOMBINAT_AUTOLOAD_MODEL` | Optional catalog model id loaded after Linux startup |
| `COMPUTE_KOMBINAT_API_URL` | Dashboard API base URL used by local tooling |
| `SSH_HOST`, `LLAMA_CLI` | SSH user/host and remote CLI path |
| `PC_NAME`, `SERVER_NAME`, `SERVER_HOSTS`, probe settings | Machine labels, host classification, and reachability checks |
| `SCHEDULE_MODE` | Placement strategy; the default is `fastest` |
| `COMPUTE_KOMBINAT_LOAD_TIMEOUT` | Maximum time for one coordinator load before cleanup (default `600`) |
| `COMPUTE_KOMBINAT_LOAD_INACTIVITY_TIMEOUT_S` (alias `LOAD_INACTIVITY_TIMEOUT_S`) | Positive finite inactivity window in seconds before a non-progressing load is classified as stalled (default `180`; invalid values ignored) |
| `COMPUTE_KOMBINAT_STALL_REPLAN_RETRIES` (alias `STALL_REPLAN_RETRIES`) | Bounded automatic stall replans per load on remaining verified workers (default `1`, `0` disables retries) |
| `COMPUTE_KOMBINAT_STALL_RECOVERY_ENABLED` (alias `STALL_RECOVERY_ENABLED`) | Set `0` to disable automatic stalled-load cleanup/replan recovery; diagnostics remain visible (default enabled) |

`.env` is gitignored. SSH uses keys with `BatchMode`; a password is not stored in the repository. If `cluster-dashboard/.env` exists, it takes precedence over the root file. Existing process environment variables take precedence over either file.

#### Stalled-load diagnostics and bounded recovery

The coordinator exposes a live JSON-safe `load_progress` snapshot at `/api/state`
(top-level and mirrored at `state.job.load_progress`; the same shape is included
in `llama.load_progress` and `llama.load_diagnostics` history evidence). It
reports only observed values: loader phase/log tail, optional observed
transfer bytes/buffers (otherwise `null`), labeled stage-estimate progress
(`progress_source: "stage_estimate"`), a bounded recent log tail, per-RPC
endpoint TCP socket state mapped from local `/proc/net/tcp`/`tcp6`
(tx/rx queue bytes, explicit non-draining `send_queue_stuck`, connection state,
observed worker RSS/memory pressure/reachability; `null` when unavailable),
coordinator process RSS/HWM/IO/health from `process_probe`, memory-pressure
signals, and a pure `classification` object (`category`, `label`, `reason`,
`stalled_endpoint`, `evidence`, `at`). Source/quality fields mark every
unavailable value as unavailable; no byte totals, transfer rates, ETAs or
progress from `tensor_split` are invented.

A pure classifier distinguishes `active_slow_transfer`,
`stale_dashboard_progress`, `stalled_rpc_endpoint` (exact endpoint only from
deterministic observed per-endpoint evidence; otherwise non-attributed
`stalled_unattributed` with `stalled_endpoint: null`), `memory_pressure`,
`disk_io_bottleneck`, `coordinator_failure`, and preserves existing
`timeout`/`cancelled`/`worker_connection` categories. `active_slow_transfer`
and `stale_dashboard_progress` never trigger destructive recovery.

When a load exceeds the inactivity window with a real stall classification, the
coordinator captures `stall_diagnostics` for the attempt, terminates/waits the
owned llama-server child through the existing cleanup, quarantines only the
attributed failed RPC endpoint (core or mobile) with reason/code/phase, and
builds a fresh placement plan excluding it. A bounded automatic replan runs on
remaining verified workers up to `COMPUTE_KOMBINAT_STALL_REPLAN_RETRIES`; if
capacity is insufficient the failure reports the precise capacity/placement
reason without a same-placement retry. Operator cancellation remains a clean
manual cancellation with no automatic replan. Load diagnostics and Deployment
History `extra` record top-level `stall_diagnostics`, `failed_endpoint`,
`failure_category`, `failed_phase`, `last_progress`, `retry_result`, and
`final_placement`, plus attempt-level `stall_diagnostics`, `excluded_endpoint`,
`retry`, `final_placement`, `cleanup`, and `failure_category`.

### 2. Start compatible RPC workers

For the reference backends, start a worker on each host using your actual binary paths and device names:

```powershell
# Windows PC, example CUDA + CPU worker
& "C:/path/to/llama.cpp/ggml-rpc-server.exe" -H 0.0.0.0 -p 50052 -t 4 -c -d CUDA0,CPU
```

```bash
# Linux server, example Vulkan + CPU worker
/path/to/llama.cpp/ggml-rpc-server -H 0.0.0.0 -p 50053 -t 4 -c -d Vulkan0,CPU
```

Restrict these listening ports to your private network. Use compatible coordinator/worker builds and adjust the backend names to those exposed by your binaries. The [Windows bring-up helper](tools/start_cluster.ps1) automates the reference installation, but currently contains machine-specific paths and addresses; review those before using it on another system.

For the server-owned layout, start only the Windows worker with
`tools/start_windows_rpc.ps1`. To make it persistent for the current Windows
user, run `tools/install_windows_rpc_task.ps1` once. It registers the RPC worker
at logon and does not start a second dashboard. Configure stable DHCP leases
for the addresses listed in `LAN_PEERS`; phones remain visible as LAN peers but
must pass their individual qualification and recovery gates before joining the
mandatory model RPC list.

### 3. Launch and deploy

On a configured Linux installation, open the dashboard at `https://<server-hostname>:8787` using the hostname covered by its certificate. Check the existing services with `systemctl is-active compute-kombinat.target compute-kombinat-dashboard.service compute-kombinat-rpc.service`. Run only one dashboard per installation.

For a standalone development session, start the dashboard from the repository root.

```powershell
python cluster-dashboard/server.py
```

For local development, open [http://127.0.0.1:8787](http://127.0.0.1:8787). Inspect the workers, choose a local model and placement mode in Model Factory, and deploy it. The coordinator uses `127.0.0.1:8080` by default; its port is separate from the dashboard and the RPC worker ports.

The dashboard exposes backend metadata and telemetry freshness through `/api/state`. If it displays **BACKEND RELEASE CHECK FAILED**, check that the running process serves the current source and API schema v2. Dashboard chat uses the loaded cluster model; vision and other multimodal features depend on the selected model and backend.

When the Linux dashboard uses the private LAN CA, set
`COMPUTE_KOMBINAT_CA_CERT` to the copied `compute-kombinat-ca.crt` before
running diagnostics or qualification tools against an `https://` dashboard URL.

### Server-side model management

On Linux, models are managed by the dashboard rather than copied from the
operator workstation. `GET /api/models` lists the catalog and local files;
`POST /api/models/download` starts a catalog download. Downloads resume from a
`.part` file, report progress through `/api/state` and `/api/models`, verify the
catalogued size and optional SHA256, then atomically rename the GGUF into
`MODELS_DIR`. The model-manager thread runs as the dashboard service account,
so grant that account write access to the configured model directory once.

Optional dashboard music is documented in [music/README.md](music/README.md).

## Validate a deployment

Read-only diagnostics:

```powershell
python tools/diagnose_cluster.py --dashboard-url http://127.0.0.1:8787 --rpc "127.0.0.1:50052,server.example:50053" --output-dir audit_current
```

Replace the example RPC list with your configured endpoints. The Stage A/A+ harnesses target the repository's reference Qwen2.5-14B Q4_K_M configuration; review their expected model, endpoints, and runtime flags before using them on a different cluster.

To preview the two-minute integration smoke, then explicitly run inference against an already loaded coordinator:

```powershell
python tools/stage_a_plus_sustained.py --smoke --dry-run
python tools/stage_a_plus_sustained.py --smoke --allow-live-inference --out-dir audit_current
```

The smoke verifies the reported coordinator identity and placement, performs a warmup, and streams completions. It does not load or restart the coordinator. `SMOKE_HEALTHY` is an integration result, not a 30- or 60-minute sustained-load qualification.

For an offline capacity estimate, first export observed memory pools from the local dashboard, then compare a local model with that snapshot:

```powershell
python tools/stage_e_memory_snapshot.py --output audit_current/memory-pools.json
python cluster-dashboard/stage_e_preflight.py --gguf "D:/models/your-model.gguf" --pools-json audit_current/memory-pools.json --context-tokens 2048
```

The snapshot exporter validates observation age and pool identity. The preflight reads the GGUF and snapshot without loading the model. A capacity estimate does not establish inference speed.

### Current evidence and limits

The reported Qwen3.5-35B-A3B Q3_K_M integration run used five machines and seven RPC slots. The Linux and Windows hosts each contributed CPU and GPU slots. Two Android phones and one iPhone contributed one slot each. Loading took about 845 seconds and a two-token canary succeeded. The run used a deployment-specific 1,800-second timeout and a 5% minimum mobile layer share. Check those settings before reproducing it.

The runtime reported model buffers on all seven slots (`runtime_memory_observed`). Exact layer counts remain unverified. Benchmark promotion requires fresh `runtime_verified` evidence matching the plan. See the [validation plan](INFERENCE_PLAN.md) for sustained runs and worker-loss tests and the locally archived 14B smoke report for a separate baseline.

## Research roadmap

The next two experiments address different costs. Keep the model, context, prompts and worker set fixed when comparing network links. Then hold the network fixed when comparing engines.

1. **Move the PCs from Wi-Fi to wired Ethernet on the same LAN.** Connect the Linux server and Windows PC over Gigabit Ethernet, update endpoint reservations and confirm that RPC traffic uses the wired interfaces. Keep phones on Wi-Fi. Measure round-trip latency, throughput, cold load time, time to first token and sustained decode separately. Test 2.5 GbE if the wired link still limits performance.
2. **Stage the migration from llama.cpp to [Strata](https://github.com/Niko1221/Strata).** Check model-pack support and host RAM/VRAM requirements first. Compatibility with the current 35B quantization and mobile workers remains open. Compare equivalent workloads on an eligible host, including cold and warm starts, output quality, streaming, peak memory and recovery. Introduce a separate engine adapter only after a measurable win. Keep llama.cpp RPC available for phones and rollback until those paths are validated.

Further [distributed computing research](docs/DISTRIBUTED_COMPUTING_RESEARCH.md) starts with a hardware inventory of PCIe lanes, M.2 slots and cooling. If network overhead remains significant, compare RDMA remote buffers with wired TCP. Explore task scheduling with Ray or MPI and shared memory with UCX in isolated trials. Reserve Popcorn Linux, Stretch and PCIe NTB for lab experiments measuring migration cost and remote memory latency. The [research map](map/objects/distributed-computing-research.md) separates these proposals from deployed components.

## Build the Flutter client

The Flutter app remains available alongside the Python dashboard. Android and iOS native builds provide GGUF inference and worker controls; Android additionally supports phone-cluster master mode. The web build uses provider APIs for LLM chat because its native GGUF engine is a stub. Image-generation support follows a separate platform-dependent path.

Use a Flutter SDK compatible with [pubspec.yaml](pubspec.yaml) and the repository's [CI configuration](.github/workflows/ci.yml). Android requires SDK/NDK tooling and JDK 17 (minimum Android API 28). iOS builds require macOS, Xcode, CocoaPods, and signing for installation.

```bash
git submodule update --init --recursive
flutter pub get
flutter build apk --debug
flutter build web --release
```

For a release APK, configure `android/key.properties` from [the signing example](android/key.properties.example), then run `flutter build apk --release --split-per-abi`. Keep the same signing key for upgrades and increase the build number in `pubspec.yaml`.

For iOS, install pods in `ios/`, return to the repository root, and run `flutter build ios`. The [iOS workflow](.github/workflows/build-ios.yml) also offers `worker` and `full` build profiles; the worker profile is intended for RPC participation and does not include all full-build runtimes. Use a bundle ID and signing setup appropriate to your account.

Chats and settings use Hive. Provider credentials use the OS secure-storage backend on native platforms and memory-only storage in a web tab. Cloud requests go to the selected provider; diagnostics reporting is opt-in.

## Development checks

Install Gitleaks 8.30.1 and enable the repository hook with `git config --local core.hooksPath .githooks` in new clones. Use a GitHub noreply email. Keep live diagnostics outside version control. The checked-in Gitleaks exceptions identify individual historical findings in vendored C++ and a synthetic redaction test.

Run the Python unit suites from the repository root:

```powershell
python -m unittest discover -s cluster-dashboard -p "test_*.py"
python -m unittest discover -s tools -p "test_*.py"
```

For the Flutter client:

```bash
flutter analyze --no-fatal-infos
flutter test
```

These checks cover software behavior. Hardware qualification uses the separate live workflows described above.

For the architecture map, run:

```powershell
python -I map/_tools/schema_check.py
python -I map/_tools/links.py
```

The offline performance report compares saved benchmark evidence without probing workers or changing hardware:

```powershell
python tools/performance_report.py audit_current/benchmark-evidence.json --now 2026-12-17T00:00:00Z
```

## License and credits

[MIT License](LICENSE). Compute Kombinat retains the PrivateLM foundation and contributor credits. Native integrations include llama.cpp, Stable Diffusion, and LiteRT-LM; their dependencies retain their respective licenses.
