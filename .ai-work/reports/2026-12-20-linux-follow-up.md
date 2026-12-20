# Compute Kombinat qualification plan, 20 December 2026

Scope is the Linux checkout at `7756d84` and release `20261219T230443Z-7f8af016`. Times below are UTC on 19 December. This is a review and proposed work queue. No services, deployments, model selections or credentials were changed.

## Evidence

- Compared the deployed scheduler, coordinator, API, lifecycle and dashboard files with the Linux source and release. All five match. The systemd target is enabled and active, both services are active. Stories15M was healthy with a completed HTTP 200 canary in 862 ms. Five machines were online, with only Windows and Linux in inference. Some state responses were flagged stale, up to 49.6 seconds old. The iPhone had no RAM sample during the audit.
- In `models/diagnostics/load-20261219-225132-qwen2-5-14b-instruct-q4_k_m/`, compare `launch_command.txt`, `workers.json` and `stdout-20261219.log` with deployment history. Build 13501 reported buffers at 22.09 s, context construction at 195.18 s and model loaded at 205.66 s after process start. This agrees with about 210 s from job start and 231.08 s through completion. The second request recorded 8.14 s prompt evaluation and 1.65 tok/s on only two output tokens. This run predates the 23:04 release. Repeat it on that release.
- The command requested `1,20,8,19`. History records `runtime_memory_observed` and no exact layer counts. KV allocations were 16, 160, 64 and 144 MiB in Windows GPU, Windows CPU, Linux GPU and Linux CPU order. Do not infer verified counts from weights or KV. The old split and new timeout changed together. Neither the old split as the sole cause nor a specific disk bottleneck has been isolated. Current cgroup counters cannot certify the previous service instance's peak.
- Offline replay with the successful run's saved free-memory values, real GGUF, balanced mode and context 2048 produced identical preview and estimate for identical ordering. Swapping host groups changed device assignments as shown below. The new scheduler test uses uniform layer sizes.

| Replay | PC GPU | PC CPU | Linux GPU | Linux CPU |
|---|---:|---:|---:|---:|
| PC first | 1 | 20 | 8 | 19 |
| Linux first | 4 | 16 | 5 | 23 |
| All rows reversed | excluded | 16 | 8 | 24 |

- In `load-20261219-171401-qwen3-5-35b-a3b-q3_k_m`, the planner intended PC CPU, Linux GPU and Linux CPU. The process selected RPC0, RPC1 and RPC2, corresponding to PC GPU, PC CPU and Linux GPU. The Linux GPU failed a 987.95 MiB allocation. This predates the identity fix. Regression-test this exact subset before assuming it still fails or is solved. A fresh offline replay on the 14B snapshot found no contiguous 35B partition despite 17,113 MiB aggregate usable and 16,314 MiB tensor weights. This is a snapshot, not a current capacity guarantee.
- In an isolated archive of the Linux commit, 27 deploy tests passed. Of 614 dashboard tests, 612 passed with an empty configuration and all 614 passed with the two endpoints specified. Setting only PC_ENDPOINT fixed the two failing tests in isolation. The service defaults to 600 seconds in source. Diagnostics confirm zero retries and a null split override in the successful 14B run. The code still defaults to one retry when unspecified.

## Ordered implementation and gates

| ID | Owner and scope | Depends on | Acceptance |
|---|---|---|---|
| P0-A | Test worker, `test_layer_split.py`, `test_server_wave1_integration.py` | None | Supply endpoint fixtures inside tests. Both suites pass with and without a developer environment. Add a redacted fixture for the historical three-device subset. |
| P0-B | Coordinator owner, `distributed.py`, `layer_split.py`, `server.py` | P0-A fixture | Freeze the same ordered membership, persistent endpoint + local device keys, model identity, context and budgets for preview and launch. Use full enumeration to translate to runtime IDs. Test all 24 input permutations with realistic uneven blocks. Unchanged inputs produce the same physical plan. Changed inputs force a refreshed preview before unloading a healthy model. |
| P0-C | Memory planner owner, `gguf_inspect.py`, `memory_admission.py`, scheduler and coordinator integration | P0-B | Account for the 417.66 MiB 14B CPU-mapped embedding on the coordinator exactly once, including shared Linux host headroom. Model output, KV, compute buffers and prediction tensors separately. Validate runtime split rounding with the actual build. For 35B, reconcile 40 main blocks, one prediction block and the output unit. Do not blindly add one to all 41 GGUF blocks. Reject any over-budget device with a specific deficit. |
| P0-D | Lifecycle owner, `distributed.py`, `server.py`, `index.html`, `placement_evidence.py` | P0-B before integration | Bind active evidence to a live deployment ID, PID and model. Move failed logs to attempt history, preserve any healthy previous deployment. Test timeout, failed replacement, cancellation, crash, unload, restart. Require explicit runtime assignments for `runtime_verified`. |
| P1-A | Telemetry owner, `load_lifecycle.py`, `server_diagnostics.py`, coordinator and UI | P0-D | Derive phases from actual log events. Sample RSS, disk reads, swap, worker memory and socket byte deltas every 5 s. Distinguish cache age from per-device observation age. Recheck stale measurements before admission. Keep inference on LAN, allow telemetry over Tailscale. No active RPC enumeration during generation. |
| P1-B | Validation owner, `tools/` and saved diagnostics | P0-C, P0-D, P1-A | Run the controlled experiments and qualification below. Publish the full manifest and raw timing records, including failures. |

Use a 30 s connection budget and retain one 600 s 14B attempt initially. Warn after 120 s without observed progress. A 240 s quiet log with changing counters must continue. Distinguish missing counters from zero progress. Keep a hard deadline, cancellation and a specific timeout reason. Set retries explicitly in the deployment template so a clean install cannot silently halve the first attempt.

## Live validation sequence

1. Preserve the current Stories baseline and record the release, endpoints and free memory. Confirm exact per-layer logging or add instrumentation for build 13501. Run one 14B control under the current release. Record first health success, canary completion and sustained generation separately.
2. Compare `mmap`, `dio` and `none` at identical placement, context 2048 and cache setting. Confirm the effective mode in logs. Then vary only local RPC caching on/off using a separate test worker and cache path. Both the model and 21.77 GB RPC cache are on the same HDD. Never delete the existing cache or drop system-wide page caches. Use Linux-only RPC separately as a diagnostic control with a feasible split. Record first and repeat loads separately and repeat promising variants at least three times.
3. Require three successful 14B loads, exact runtime placement, 10 short and three long completions, then 30 minutes of continuous generation. Require no invalid responses, restarts or peer losses and final health. Investigate over 10% median decode degradation between comparable first and last ten-minute windows. Repeat for 60 minutes before production promotion.
4. Recheck fresh per-device budgets for Qwen3.5-35B-A3B Q3_K_M. Verify the proposed runtime command against full enumeration before disturbing Stories. If it fits, perform one bounded load, health check, canary and real chat. If it fails, retain the full diagnostic record and restore Stories. If admission fails, show the limiting pool or missing contiguous placement and leave the working model running. A successful 35B smoke test still requires its own sustained qualification.
