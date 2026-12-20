# Compute Kombinat migration from llama.cpp RPC to Strata

## Decision

Keep Compute Kombinat as the Linux control plane. Introduce Strata as a selectable, single-host inference engine behind the existing dashboard API. Retain llama.cpp b13501 for LAN layer distribution and rollback. Make Strata the default only for hardware and model combinations that pass qualification. Retiring RPC12 requires a separate distributed execution milestone.

**First decision point:** can one available host serve the exact Qwen3.5-35B-A3B Q3_K_M file within its own memory budget? If offering this model on all five devices is the only objective, do the feasibility checks below before investing in a new UI or rewriting workers.

## Findings and constraints

Reviewed [Strata revision 1503ce9](https://github.com/Niko1221/Strata/tree/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2). This is a source review and implementation plan. No Strata build, hardware compatibility or performance result is claimed.

| Upstream evidence | Consequence for Kombinat |
|---|---|
| [Engine design](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/HOW_IT_WORKS.md) uses host memory and GPU expert caching, with components from ggml/llama.cpp | Test whether reducing network transfers offsets local memory and disk pressure. Never add remote RAM to a single-host budget. |
| [Multi-GPU](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/MULTI_GPU.md), [split engine](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/SPLIT_ENGINE.md) and [split serving](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/SPLIT_SERVE.md) describe one PC | No supported cross-host RPC12 worker interface was identified. The Linux GPU and Windows GPU cannot be treated as one local GPU group. Apple desktop support does not establish iOS worker support. |
| [Older GPUs](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/OLDER_GPUS.md) describes experimental Maxwell and Pascal paths | Verify the exact GTX 960M compute capability before selecting any build. A desktop Maxwell example does not validate the mobile SKU. Test the GTX 1050 separately. Both have about 2 GiB VRAM. |
| [Models](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/MODELS.md), [Qwen3.6](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/QWEN36.md) and [engine code](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/src/qwen35/q36_engine.cu) | The documented 35B path targets Qwen3.6 with MTP. The qwen35 directory and Q3_K decoding for some tensors do not prove Qwen3.5 Q3_K_M expert support. The documented Qwen3.6 RAM range starts at 32 GB. Each current host has about 16 GiB. |
| [HTTP server](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/terminal/serve/server.py) and [management protocol](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/MANAGEMENT_PROTOCOL.md) | Use HTTP for inference. Keep owner-local management private. Verify streaming, cancellation and queue behavior against the pinned version. |

The Windows checkout inspected at 35a8b75 predates the protocol-aware dashboard history including 43f1633 and 4f7914e. Start from the actual deployed Linux revision and reconcile uncommitted mobile changes in an isolated worktree. Record source hashes, effective runtime flags and service paths. Do not replace the deployed backend with this older checkout.

## Proposed structure

```text
Browser / Flutter
        |
Linux dashboard :8787   TLS, authorization, jobs, model catalog
        |
cluster-dashboard/inference/
    contracts.py         ModelRef, HostSnapshot, Plan, Job, Evidence
    router.py            explicit engine selection and admission
    lifecycle.py         state transitions, deadlines, cleanup
    engines/
        llama_rpc.py     wraps distributed.py and existing LAN workers
        strata.py        local profile, process ownership and HTTP client
    evidence.py          normalized observations with source and timestamp
deploy/systemd/           optional isolated Strata service and limits
tools/                    capability check, contract tests, comparison runner
```

Keep upstream binaries, profiles and caches outside the repository. Pin upstream commit, package hashes, license notices, build flags and driver requirements in a release manifest. Give Strata a separate writable state directory and read-only access to approved model files. A separate systemd unit should own the process if adopted. Avoid two supervisors for the same PID.

## Implementation sequence

### 0. Establish feasibility before refactoring

1. Capture Linux and Windows CPU features, GPU architecture, driver compatibility, free RAM/VRAM under normal work, disk throughput and swap. Check existing service and port usage. Keep LAN for inference and Tailscale for administration or telemetry.
2. Inspect the exact 17,117,951,808-byte GGUF with model_profile.py and the pinned Strata loader. Compare architecture, tensor types per expert, tokenizer, chat template, recurrent state, prediction block and MTP requirements. Preserve the original GGUF. Do not rename or silently substitute another model.
3. Build or unpack into an isolated test directory on a compatible host. Start with the smallest documented supported profile that fits. Stories15M and Qwen2.5-14B remain llama.cpp controls until Strata support is established. If neither host fits, record the blocker and required test hardware.
4. Estimate peak resident weights, expert cache, staging buffers, context, runtime overhead and OS reserve separately. Include HDD page faults. Only attempt the target after admission. Bound runtime memory and stop on sustained swap pressure, worker failure or loss of progress.

**Exit:** publish a host × model × quantization matrix with supported, rejected or untested status and evidence. A working substitute validates the adapter only. If the target fails and no other profile is useful, stop the rollout here.

### 1. Extract the existing engine boundary

- Wrap existing launch, health, stream, cancel, unload and diagnostics in engines/llama_rpc.py. Initially leave distributed.py, core_profile.py, layer_split.py, transport.py and recovery.py in place.
- Route server.py through a common interface with capabilities, inspect, plan, start, health, stream, cancel, stop and observations. Preserve existing API paths and default missing engine to llama_rpc.
- Bind preview and launch to engine revision, host identity, model hash, context, profile and resource snapshot. Revalidate before launch. Return a visible replan reason on drift. Serialize competing loads and protect active model state.
- Add contract tests for current dashboard requests, SSE framing, errors, cancellation, repeated unload and recovery. Update map/objects/cluster-dashboard.md and map/processes/run-inference.md when the interface lands.

**Exit:** existing tests and a live Stories15M LAN load, chat and unload pass with Strata absent. No changes to phone binaries or worker membership.

### 2. Integrate Strata on one host

- Follow the pinned [headless serving example](https://github.com/Niko1221/Strata/blob/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/docs/LLAMA_SWAP.md). Use a reviewed local profile and an unused loopback port, provisionally 18081. Verify actual listener binding. Keep the dashboard as the only public-facing application entry point.
- Probe GET /health and GET /v1/models, verify the intended model, then run POST /v1/chat/completions in streaming and non-streaming modes. Require valid generated content. Check that cancellation releases the queue and the following request succeeds.
- Restrict launch inputs to approved profiles. Never forward arbitrary shell arguments or expose the management bridge. Keep credentials out of logs. Disable upstream auto-updates during qualification.
- Do not forward --rpc, RPC device IDs, --tensor-split or llama-specific log parsers. Report unsupported operations explicitly. On failure clean up only the owned process, retain the failed job record and clear active evidence.

**Exit:** prove cold start, warm chat, cancellation, timeout, crash recovery, clean unload and port reuse. Confirm no unintended LAN listener or impact on the existing dashboard.

### 3. Make scheduling and the dashboard engine-aware

- In model_manager.py add per-engine compatibility and rejection reasons. Separate downloaded, compatible, fits now and serving. Keep the same model ID across engines only for identical artifacts.
- In index.html add an engine selector in Model Factory. Show the execution host, usable memory, reserve, context, estimated peak and excluded devices before deployment. For Strata label phones and Windows as outside the selected host. Keep them visible in inventory.
- Show Radio Room as a full-page chat using the same streaming API. Display model, engine, queue position when known, time to first visible text, stop and retry. Preserve drafts across state refreshes.
- Extend placement_evidence.py and benchmark_db.py with engine version, host, profile, model hash, observed buffers and evidence level. Preserve historical rows as legacy where unknown. Never infer exact layers from requested splits or memory. Keep unverified results diagnostic.
- Independently repair the existing phone path. Expire stale probe failures, re-probe each changed endpoint, distinguish protocol equality from handshake and qualification, and use fresh allocatable budgets. For iOS cap the budget by both process headroom and remaining Metal working set before reserve. Never add unified pools or deduct the reserve twice.

**Exit:** preview and launch agree, unsupported models give an actionable reason, failed jobs clear active placement, and a phone is never shown serving without current execution evidence.

### 4. Qualify and roll out

1. Compare identical artifacts on the same host first, then compare against the existing LAN configuration separately. Fix prompt set, context 2048 where supported, seed, sampling, output length and concurrency. Separate cold and warm cache runs. Use at least five measured repetitions per case and a 30-minute soak.
2. Record startup, first visible token, prefill, decode, end-to-end latency, peak RAM/VRAM, swap, HDD reads, network bytes, errors and output quality. The historical 14B result near 1.5 tok/s is context only. A different model or quantization cannot establish a speedup.
3. Extend tools/bench_matrix.py and tools/stage_a_plus_sustained.py with engine-specific evidence checks. Keep the existing RPC placement gate intact. Require observed execution on the intended host for local results. Mark missing placement detail explicitly.
4. Proposed promotion criteria are zero crashes, OOMs and wrong-host executions, successful recovery, maintained quality and a reproducible latency or capacity benefit. Test service restart and Linux reboot in an approved window.
5. Enable Strata for one approved profile at a time. Roll back by draining requests, stopping its service, restoring the previous engine/profile and verifying Stories15M health plus a real chat. Keep the prior release, catalog and RPC workers available. Never silently switch engines mid-request.

### 5. Decide whether a complete replacement is viable

Independent Strata instances can serve separate requests if each host fits a complete model. They cannot pool memory for a single 35B request through HTTP routing.

For one model across Linux, Windows, S10, S23 and iPhone, retain the RPC path until upstream provides verified remote execution or a separately scoped prototype proves it. The prototype must handle activation transfer, recurrent state and KV ownership, expert routing, device memory limits, authenticated transport, disconnect cleanup and per-host evidence. First prove two hosts, then each phone independently, then all five together. Repeat ten load/disconnect cycles on the new mobile builds and verify memory stabilizes within budget. Require a real 35B canary and sustained run before retiring llama.cpp RPC.

**Recommended next deliverable:** the Phase 0 compatibility matrix and a recorded go/no-go decision. No production changes are required to produce it.
