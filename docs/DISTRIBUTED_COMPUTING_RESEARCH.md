# Distributed Computing Research Notes

**Status:** research backlog / reference only — not implemented in Compute Kombinat  
**Updated:** 2026-12-21  
**Primary source:** `Distributed Computing Connections.pdf` (39-page ChatGPT conversation export, created 2026-12-21)  
**Added analysis:** Popcorn Linux and other distributed-OS alternatives; Strata as a possible inference engine alongside or instead of llama.cpp

> Scope note: The source PDF is a research conversation, not a peer-reviewed paper. Prices, product availability, hardware compatibility, and performance figures below are planning information and must be verified before purchase or deployment. Performance numbers from Strata are reported by the project or third parties, not measured on this cluster.

---

## 0. Executive summary

1. **The goal is a Single System Image (SSI):** several physical laptops look like one logical computer with pooled CPU, RAM, storage, and GPUs. The hard parts are latency, memory coherence, process/thread migration, GPU coordination, and OS software — not just raw link bandwidth.
2. **Immediate practical network step:** use the existing Gigabit Ethernet ports with a direct cable (or cheap switch) to establish a wired baseline. The next affordable step is USB 3.0 → 2.5 GbE adapters plus a 2.5 GbE switch.
3. **Serious hardware experiment:** repurpose the ASUS laptop's M.2 NVMe slot for a second-hand Mellanox ConnectX-4 Lx 25 GbE RDMA card. The ASUS M.2 slot is confirmed at **PCIe 2.0 x4 (~2 GB/s per direction, ~16 Gbps)**, so it caps a 25 GbE card before overhead; a used 10 GbE RDMA card may be more economical. PCIe NTB (Dolphin MXH918) is the more ambitious research path and requires an academic quotation.
4. **The existing laptops are limited:** both have 16 GB RAM, old GPUs (GTX 960M / GTX 1050 reported), Gigabit Ethernet, and no evidence of Thunderbolt/USB4. Neither can host Strata's large MoE models comfortably today without upgrades, and neither is a good target for a kernel-level distributed OS on the daily-driver installation.
5. **Distributed OS direction:** do **not** migrate Compute Kombinat to Popcorn Linux as a product step. Use Popcorn Linux, its Stretch DSM work, Barrelfish, Plan 9, and historical SSI systems as design references. Prototype userspace options (RDMA/UCX, CRIU + Stretch-style DSM, Ray/MPI/task runtimes) before touching kernels. Popcorn/Stretch experiments belong in QEMU VMs or spare hardware.
6. **Strata direction:** evaluate Strata as a **separate single-host “fat node” inference backend**, not as a drop-in replacement for llama.cpp RPC across heterogeneous PCs and phones. Strata is strong for large MoE models on one desktop with enough RAM and a modern GPU; it lacks a general multi-host RPC worker protocol and does not support the current mobile worker path. Keep llama.cpp RPC as the portable cluster baseline and benchmark Strata where supported.
7. **Compatibility warning:** the current cluster model `Qwen3.5-35B-A3B-Q3_K_M` is not listed among the model families currently documented by Strata (which include Qwen3.6-35B-A3B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, and others). Switching engines implies switching to a supported model pack or verifying compatibility first.

### At-a-glance recommendations

| Track | Near-term action | Later / experimental | Avoid for now |
| --- | --- | --- | --- |
| Interconnect | Direct GbE baseline; then 2.5 GbE USB adapters | M.2 + used ConnectX-4 Lx RDMA on two nodes; measure before third node | Buying Dolphin NTB before diagnostics and academic quote |
| Distributed OS | Study Stretch / H-Container / Popcorn designs; test in QEMU | Userspace DSM/UCX prototype on spare Linux nodes | Replacing daily-driver kernels with research SSI systems |
| Inference engine | Keep llama.cpp RPC for heterogeneous cluster/mobile | Strata backend prototype on a modern NVIDIA/AMD desktop node | Treating Strata multi-host MPI as a general LAN cluster today |
| Hardware | Run exact model/slot/PCIe diagnostics; verify boot disk | Free ASUS NVMe slot only after confirming Ubuntu boot dependencies | GPU x16 repurposing (soldered GTX 960M) |

---

## 1. Source summary: “Distributed Computing Connections”

### 1.1 Problem statement and SSI vision

The conversation starts from a simple question: connect three laptops (illustratively 8 CPU cores, 16 GB RAM, one GPU each) so they behave like one machine with 24 CPU cores, 48 GB RAM, 3 GPUs, combined storage, one desktop, and automatic workload distribution.

That concept is a **Single System Image (SSI)** — a real distributed-systems research area. The source proposes that full transparency for existing applications and games is research-level, while application-specific distribution (such as Compute Kombinat's llama.cpp GGML RPC) is a practical first generation.

### 1.2 Latency and bandwidth reality

The source stresses that distributing individual arithmetic operations is impractical: a 100 µs network round trip at 3 GHz is roughly 300,000 CPU cycles. Work must be distributed in larger units, with frequently accessed data kept close to execution.

Approximate orders of magnitude from the source (illustrative, not identical benchmark classes):

| Operation / link | Approximate latency / bandwidth |
| --- | --- |
| CPU L1 / L2 / L3 cache | 1 ns / 3–5 ns / 10–30 ns |
| Local RAM | 60–120 ns |
| Optimised RDMA network | 1–5 µs |
| Local Ethernet round trip | 50–500 µs |
| Wi-Fi round trip | 1–10 ms |
| DDR4-3200 dual-channel / DDR5-5600 dual-channel | 51.2 / 89.6 GB/s (local reference) |
| PCIe 4.0 x16 | 31.5 GB/s (local reference) |

### 1.3 What would be needed at the OS level

The source outlines four major components:

| Component | What it would do | Main difficulty |
| --- | --- | --- |
| Distributed CPU scheduler | Choose which machine runs a process/thread using CPU availability, performance, latency, memory location, thermal state, dependencies, migration cost | Keeping tightly coupled threads together; migration cost |
| Distributed shared memory (DSM) | Present a virtual address space backed by multiple machines' RAM, with remote page fetch and caching | Memory coherence without hardware cache-coherent interconnects |
| Process/thread migration | Move register state, memory pages, execution context, file descriptors, communication channels | Active GPU contexts, network connections, device-specific resources |
| Distributed GPU runtime | Manage multiple independent GPUs across the network (Vulkan, CUDA, OpenCL, DirectX layers, GGML) | No universal transparent virtual GPU; existing multi-GPU APIs require explicit application/driver support |

### 1.4 Workload suitability from the source

| Workload | Distribution potential |
| --- | --- |
| Independent AI agents | Excellent |
| Multiple LLM requests | Excellent |
| Distributed compilation | Excellent |
| Blender frame rendering | Excellent |
| Data processing | Excellent |
| Video encoding in segments | Excellent |
| LLM layer distribution | Good, capacity-dependent |
| Browser processes | Good with integration |
| Shared application memory | Difficult |
| Existing real-time games | Very difficult |
| Individual CPU instructions | Impractical |

For browsers, the source suggests a split such as interface/active tab/JS workers/compositing across machines; for games, a specially designed engine could split rendering, physics, and AI, but existing games such as WoW would not benefit automatically, and a 60 FPS frame has only 16.67 ms total budget.

### 1.5 Interconnect comparison (from the PDF)

Nominal figures before protocol overhead; Thunderbolt and PCIe networking can deliver substantially less than advertised link speed.

| Connection | Max bandwidth per direction (approx.) | Latency / suitability |
| --- | --- | --- |
| Wi-Fi | Variable | 1–10 ms; poor |
| Gigabit Ethernet | 125 MB/s | Basic experiments; 50–500 µs |
| 2.5 GbE | 312 MB/s | Entry-level cluster; 30–300 µs |
| 5 GbE | 625 MB/s | Moderate; 30–300 µs |
| 10 GbE | 1.25 GB/s | Good starting point; 10–100 µs |
| Thunderbolt 3/4 | 5 GB/s nominal | Very interesting for laptops; implementation-dependent |
| Thunderbolt 5 | 10 GB/s nominal | Excellent potential |
| 25 GbE RDMA | 3.125 GB/s | 1–5 µs; excellent |
| M.2 PCIe 3.0 x4 | 3.94 GB/s | Sub-µs latency possible with NTB |
| M.2 PCIe 4.0 x4 | 7.88 GB/s | Sub-µs latency possible with NTB |
| M.2 PCIe 5.0 x4 | 15.75 GB/s | Hardware-dependent/experimental |
| 100 GbE | 12.5 GB/s | Professional cluster |
| InfiniBand NDR 400 | 50 GB/s | Supercomputing |
| PCIe 4.0 x16 | 31.5 GB/s | Motherboard internal reference |
| DDR4-3200 / DDR5-5600 dual channel | 51.2 / 89.6 GB/s | Local RAM reference |

### 1.6 Existing hardware findings from the PDF

The source includes diagnostics run on two laptops. Personal identifiers and private IP addresses are omitted here.

| Specification | Windows laptop (HP OMEN) | Linux laptop (ASUS G771JW, Ubuntu) |
| --- | --- | --- |
| Motherboard | HP 8259 | ASUS G771JW |
| GPU | GTX 1050 (previously reported; verify exact SKU) | GTX 960M |
| RAM | 16 GB | 16 GB |
| Storage | Samsung 970 EVO Plus 2 TB NVMe | Samsung 512 GB NVMe + 2 TB SATA HDD |
| M.2 / PCIe | Generation and width unconfirmed | PCIe 2.0 x4 confirmed (SSD supports PCIe 3.0 but link downgraded) |
| Ethernet | Gigabit | Gigabit |
| USB 3.0 | Likely; verify Type-A ports | Yes |
| Thunderbolt / USB4 | No evidence | No evidence |
| Wi-Fi | Intel Dual Band Wireless-AC 7265 | Qualcomm Atheros AR9462 (PCIe x1 detected) |

Important consequences:

- **ASUS G771JW:** M.2 slot provides about **2,000 MB/s** (~16 Gbps) despite the SSD supporting PCIe 3.0. It also has a 2 TB SATA HDD; if Ubuntu is stored there, the 512 GB NVMe slot might be repurposed after verifying boot dependencies.
- **GTX 960M** is likely soldered; there is no accessible desktop x16 slot. Repurposing GPU lanes would require board-level engineering and is not economically justified.
- **Wi-Fi slots** are an additional experimental PCIe x1 path (~250–500 MB/s theoretical depending on generation), but physical keying/connectors and driver support must be verified.
- **Windows laptop** needs the exact HP model/SKU, GPU, M.2 slot generation/width, and USB topology before buying hardware.

### 1.7 Connection options and budget estimates from the PDF

All prices are **planning estimates in CHF** from the source conversation. Verify current listings and compatibility.

| Option | Components in source | Estimated budget (3 laptops unless noted) | Notes |
| --- | --- | --- | --- |
| A. Existing Gigabit Ethernet | Cat5e/Cat6 cable; switch only if needed | ~CHF 0–30 | First baseline measure; no special hardware |
| B. USB 3.0 → 2.5 GbE | Club 3D USB-A 2.5GbE adapters (~CHF 30.95 each), TL-SG105-M2 switch (~CHF 43), Cat6 cables | 2 laptops: CHF 66.90–71.90; 3 laptops: CHF 150.85–165.85 | Confirm HP USB 3.0 Type-A ports |
| C. USB-C → 5 GbE | Ugreen UGCM848 5GbE (CHF 45.50 each), TL-SX105 switch (CHF 196), Cat6a | CHF 347.50–377.50 | Needs USB 10 Gbps ports for best performance |
| D. 10 GbE | TL-SX105 switch (CHF 196), 3× OWC Thunderbolt 4 10GbE adapters, Cat6a | CHF 805–835 | Expensive for older laptops; adapters require Thunderbolt/USB4 |
| E. Thunderbolt 4 direct cables | 3× 0.8 m Thunderbolt 4 cables (~CHF 27.95 each) | CHF 83.85 (2 cables: CHF 55.90) | Not applicable unless laptops actually have TB4/USB4 controllers and two suitable ports for full mesh |
| F. M.2 + 25 GbE RDMA | ADT-Link K43SG/R43SG risers, 3× Mellanox ConnectX-4 Lx MCX4121A-ACAT, 3× SFP28 DAC, PSUs, cooling | CHF 315–765 (3 laptops); CHF 230–525 for 2-laptop plan with optional SATA SSD | Experimental; verify x4 M.2 operation, BIOS support, Windows RDMA driver support |
| G. M.2 + PCIe NTB | 3× ADT-Link K43SG (CHF 120–240), 3× Dolphin MXH918 (quotation), 3× Dolphin PCIe4L-1M cables (quotation), PSUs, cooling/mounts, optional boot storage | ~CHF 285–660 excluding Dolphin hardware | Most ambitious/expensive; request academic quote; validate riser/NTB/BIOS/cooling |

#### PCIe / NTB specifics from the source

- Direct M.2-to-M.2 passive cable does **not** work: both machines are PCIe hosts; a **Non-Transparent Bridge (NTB)** is needed.
- Proposed NTB hardware: **ADT-Link K43SG** M.2-to-PCIe x16 riser, **Dolphin MXH918** PCIe 4.0 NTB (x8 host interface, external 2× SFF-8644, vendor documents three-node direct connection), **Dolphin PCIe4L-1M** SFF-8644 cables (do not substitute generic Mini-SAS), external PSUs (Dell DA-2 or ATX), active cooling (MXH918 manual specifies 350 LFM airflow), mounts/enclosures.
- Both external links share the laptop's single upstream x4 M.2 connection.
- What NTB would enable: remote memory windows, direct memory transfers, cross-machine interrupts/notifications, shared command queues, distributed kernel communication, process migration, remote page retrieval, distributed memory allocation, low-latency synchronization experiments.
- What NTB does **not** provide: hardware-coherent CPU caches, single physical RAM controller, transparent execution of every CPU instruction remotely, a unified GPU with combined VRAM, automatic acceleration of existing applications. Software must still coordinate memory ownership and consistency.

#### RDMA specifics from the source

- Mellanox **ConnectX-4 Lx MCX4121A-ACAT** is dual-port 25 GbE with native PCIe x8; operating through x4 M.2 riser needs verification.
- ASUS PCIe 2.0 x4 limits total link to about 16 Gbps before transaction overhead, below a 25 Gbps NIC; a used 10 GbE RDMA card may be a better fit.
- Two-node direct RDMA prototype can be built before adding the third node; use one SFP28 DAC cable for a direct link.

### 1.8 Model-transfer illustration from the source

For a hypothetical ~15.94 GiB Qwen 35B model transferred in full over one link:

| Connection | Theoretical minimum transfer time |
| --- | ---: |
| Current Wi-Fi (~390 Mbps effective) | 351 s |
| Gigabit Ethernet | 137 s |
| 2.5 GbE | 55 s |
| 5 GbE | 27 s |
| 10 GbE | 13.7 s |
| PCIe 2.0 x4 | 8.6 s |
| PCIe 3.0 x4 | 4.3 s |

Actual transfers take longer, and the cluster normally distributes only portions of the model. This also explains why a wired link could reduce the previous 600-second model-loading timeout, though S23/mobile memory pressure and Wi-Fi bottlenecks remain separate issues.

### 1.9 Staged plan and diagnostics from the source

**Stages proposed in the PDF:**

1. **Wired baseline (CHF 0–125):** connect three laptops over Ethernet; measure bandwidth, latency, CPU overhead; benchmark Qwen 14B/35B; separate model-load throughput from inference.
2. **RDMA experiment (~CHF 200–500 for two prototype nodes):** two powered M.2 adapters, two Mellanox cards, one DAC; verify PCIe enumeration/link width; benchmark RDMA operations; implement remote memory buffers; add third node after validation.
3. **PCIe NTB experiment:** request Dolphin academic pricing, verify laptop BIOS compatibility, implement direct memory windows and kernel-level communication, compare with RDMA.
4. **Distributed OS:** unified resource discovery, distributed process scheduling, remote memory paging, process migration, browser workload distribution, experimental GPU virtualisation.

**Pre-purchase diagnostics:** identify exact laptop model/SKU, CPU, GPU, USB host controllers, NVMe slots, PCIe link capabilities (`lspci -vv` LnkCap/LnkSta), storage boot layout (`lsblk`, `findmnt`), Thunderbolt devices (`boltctl list`), slots (`dmidecode -t slot`), and Windows adapter/PCIe details. Some diagnostics were still missing for the HP model and whether Ubuntu boots from the HDD vs NVMe.

---

## 2. Added analysis: Popcorn Linux and distributed OS alternatives

### 2.1 Design-space taxonomy

“Distributed OS” can mean very different things. For Compute Kombinat it helps to separate:

- **Replicated-kernel / multikernel OS:** multiple kernels cooperate via message passing (Popcorn Linux, Barrelfish).
- **Cluster SSI extensions:** kernel modules add global PID/IPC/filesystem/process migration on top of Linux (Kerrighed, OpenSSI, MOSIX/openMosix).
- **Distributed namespace OS:** remote resources exposed as files/namespaces rather than one shared memory image (Plan 9 / 9P / 9front).
- **Userspace distributed runtimes:** RDMA/UCX, MPI, Ray/Dask/Slurm/Kubernetes, CRIU-based migration, userfaultfd DSM (Stretch). Lower risk and easier to integrate into Compute Kombinat.
- **Hardware-coherent scale-up:** CXL memory pooling, PCIe NTB, RDMA, NVLink/P2P; still limited on commodity laptops.

### 2.2 Popcorn Linux

**What it is (official site, accessed 2026-12-21):**

- A long-running research program at Virginia Tech (with collaborators) exploring a **replicated-kernel Linux** OS: multiple Linux kernel instances cooperate using message passing to present a single POSIX system image across cores/NUMA islands and across ISA-diverse machines.
- Its distinguishing feature is **cross-ISA execution migration** with an LLVM-based compiler/runtime: threads/apps can migrate mid-execution across **x86-64, ARM64, and RISC-V** by transforming register/stack state.
- Research thrusts include NetPopcorn (distributed network stack), FT-Linux (fault tolerance), **Stretch** (fault-driven DSM runtime for multithreaded apps, ISMM 2026), **H-Container** (native container migration across ISA-diverse nodes), HEXO (offloading unikernel VMs to low-power boards), HeterSec/Dapper (security/migration tooling), and Xar-Trek (stateful CPU↔FPGA migration).
- The project describes GPUs and FPGAs as outside the CPU SSI image, with research on runtime migration to/from accelerators.

**How it could be useful to Compute Kombinat:**

- **Architecture reference** for a future distributed scheduler and thread/process migration, especially if combining x86 PCs with ARM phones.
- **Stretch** is more directly relevant than the full kernel: it is a userspace page-granularity DSM runtime using `userfaultfd`, centralized MSI coherence, and CRIU-based selective thread placement, aiming to run conventional multithreaded software across machines without kernel modifications. A future Linux-node DSM prototype could borrow this pattern.
- **H-Container** demonstrates container-level migration across x86/ARM without kernel changes; relevant for moving whole inference/support processes rather than arbitrary threads.
- QEMU-based Popcorn experiments (x86 + ARM VMs over TAP networking) are the safe way to evaluate the designs on spare hardware.

**Why not deploy it as the Compute Kombinat OS now:**

- Research OS/toolchain requiring custom kernels, toolchain, message-layer kernel module, and careful hardware/network setup; documentation and quick-start materials lag current mainline Linux versions.
- Not a turnkey production platform for daily laptops or heterogeneous mobile GPU inference.
- Popcorn's fine-grained shared-memory/thread migration model does **not** replace llama.cpp RPC's coarse-grained layer/device offload for LLM inference; LLM inference is naturally process/task-level distribution, not transparent per-thread DSM.
- External evaluations note documentation/instability issues for homogeneous production use; treat it as a research prototype (and keep production on mainline Linux).

**Potential experiments:**

1. Build/run Popcorn x86+ARM QEMU tutorial VMs; measure thread migration overhead and SSI behavior.
2. Study Stretch's userfaultfd/CRIU design; prototype a simple distributed page cache or worker process migration between two Linux laptops.
3. Evaluate H-Container for cross-ISA container migration only if ARM servers/phones become Linux container workers.

### 2.3 Other distributed OS / SSI alternatives

| System | Model / strengths | Status and caveats | Relevance to Compute Kombinat |
| --- | --- | --- | --- |
| **Popcorn Linux** | Replicated-kernel Linux SSI; cross-ISA migration; Stretch DSM, H-Container, FT-Linux research | Active research program; custom kernel/compiler; not production; GPU/mobile support limited | High as design reference and VM research; low as immediate product base |
| **Kerrighed** | Linux cluster SSI; global scheduler, DSM, process/thread migration, checkpointing, container-like distributed file/IPC | Research project ended around 2011–2012; targets old Linux 2.6; unmaintained | Historical/algorithmic reference only |
| **OpenSSI** | Full Linux cluster SSI: single PID/IPC/filesystem, process migration, cluster IP | Last mainline releases old (Linux 2.6 era); unmaintained | Historical reference; not compatible with modern Ubuntu/GPUs |
| **MOSIX / openMosix** | Transparent/preemptive process migration and load balancing on Linux clusters; MOSIX-4 later user-mode/proprietary | openMosix ended 2008; MOSIX became commercial/closed; migrated programs restricted (started via `mosrun`, shared-memory limitations) | Historical lesson: process migration works for loose parallel jobs, not transparent shared-memory/GPU workloads |
| **Barrelfish** | ETH Zurich multikernel research OS; per-core kernels, message-passing OS services, heterogeneous cores | Project no longer active; not Linux/POSIX app compatible | Strong architectural reference for future multikernel designs |
| **Plan 9 / 9front** | Per-process namespaces and uniform 9P file protocol for distributed resources | Plan 9 historical; 9front community maintained fork | Good model for exposing remote models/GPUs/files through a simple protocol; not an SSI memory OS |
| **Stretch (Popcorn project)** | Userspace DSM + CRIU selective thread placement; conventional multithreaded software across machines | New research (ISMM 2026); not production; Linux-specific | Best modern prototype reference for userspace DSM without kernel fork |
| **H-Container** | Native container migration across x86/ARM using CRIU extensions; no OS/hypervisor changes | Research/Linux + Docker, toolchain-limited | Useful if containerized worker relocation across ARM/x86 is ever needed |
| **openEuler SuperPoD OS** | Linux 6.6 distribution/kernel extensions + UnifiedBus; unified address space, memory pooling, distributed KV cache, fault isolation, NPU partitioning | New 2025–2026; tightly coupled to UnifiedBus/Huawei-associated hardware ecosystem; datacenter-focused, not homelab laptops | Watch item for where Linux SSI/CXL-style pooling is heading; not applicable without UB hardware |
| **One Cluster, One OS (Stanford 2025 concept)** | Treat RDMA cluster as large NUMA machine; unified virtual address space; page-fault-driven remote paging/migration | Research paper/prototype; RDMA required | Useful architecture blueprint for a userspace RDMA/SVM prototype on our RDMA nodes |
| **Historical SSI systems (Amoeba, Sprite, Helios, LOCUS, Chorus, Solaris MC, Genesis/Plurix/Clondike)** | Various distributed capabilities, global process/memory/file models | Inactive/legacy | Lessons on complexity and maintenance cost; avoid reimplementing from scratch |

### 2.4 Pragmatic software alternatives and building blocks

Before writing a kernel or adopting a research OS, evaluate these userspace layers:

- **UCX / libfabric / RDMA verbs:** transport abstraction over TCP, shared memory, InfiniBand/RoCE, CUDA/ROCm; good basis for remote buffers and low-latency messaging.
- **MPI:** process-level distributed compute; appropriate for batch/scientific workloads, not transparent desktop apps.
- **Ray / Dask / Kubernetes / Slurm:** task/process scheduling and distributed execution; complements Compute Kombinat's existing HTTP worker registry more realistically than an SSI kernel.
- **CRIU + userfaultfd (Stretch-style):** checkpoint/restore and distributed page management in userspace.
- **CXL memory pooling / PCIe NTB / RDMA:** hardware paths to remote memory; CXL is datacenter/server-class and not available on these laptops.
- **llama.cpp RPC:** already an application-specific distributed computing layer; keep it as the proven path while evaluating general-purpose frameworks.

### 2.5 Recommendation

Use **mainline Linux + userspace control plane** for Compute Kombinat. Treat Popcorn/Barrelfish as research references; watch **Stretch** for userspace DSM ideas and **H-Container** for container migration. Only consider kernel-level or hardware-coherent SSI after a concrete workload demonstrates a bottleneck that userspace RDMA/UCX/DSM cannot solve.

---

## 3. Added analysis: Strata inference instead of llama.cpp

### 3.1 What Strata is

Strata is an MIT-licensed local LLM inference engine + desktop/terminal app (GitHub: `Niko1221/Strata`; version 0.2.36 documented as of 2026-12-21). It targets large mixture-of-experts (MoE) models on consumer hardware by tiering model state across GPU VRAM, system RAM, and SSD, and serves OpenAI-compatible and Anthropic-compatible HTTP APIs.

Current official documentation lists support for model families including:

- Qwen3.8-Flash-Next (including Coder, Swift, Unsloth, Gyro, NVFP4 variants)
- Qwen4-35B-A3B
- Qwen3.6-35B-A3B / Ornith-1.5-35B-A3B
- Tencent Hy4-Flash
- Ling 3.2 Air
- Inkling 2 Mini
- Mistral 5 NemoChonk Nano

The model list changes rapidly; verify against the installed Strata release. Strata uses model-specific/native packs and GGUF packs for supported architectures, not the full arbitrary GGUF model universe llama.cpp supports.

### 3.2 How Strata works

From official `HOW_IT_WORKS.md` / `DETAILS.md` / `MULTI_GPU.md`:

- **GPU VRAM:** attention/DeltaNet mixers, gated-residual weights, routers, shared experts, output head, MTP draft layer, KV cache (from 64K only the most-read portion; rest streams from RAM), and an adaptive **expert cache** that fills remaining VRAM with the most-used routed experts. More VRAM generally matters more than a faster GPU: roughly +700 experts per extra GB in cited Qwen3.8 examples.
- **System RAM:** holds all routed experts (pinned in the normal mode); CPU computes experts not cached on GPU in place, concurrently with GPU work, using AVX-512/AVX2 kernels. Low-RAM modes include:
  - `--resident-experts`: copy only non-GPU residents into RAM
  - `--resident-budget-gib N`: copy hottest missing experts up to N GiB
  - `--mmap-experts`: map experts from `experts.bin` or GGUF shards and use OS page cache/SSD
- **SSD:** n-gram/embedding table and/or mapped experts; Linux has zero-copy/page-cache/prefetch features; direct SSD tier is much slower than RAM.
- **Speculation:** model's MTP draft layer plus prompt-lookup/suffix drafting; answers verified in batches; can improve decode significantly but is workload-dependent.
- **Batching:** `--parallel N`/`--batch N` keeps multiple conversations and decodes together (opt-in, not default).
- **KV options:** int8 default, q4_0, k8v4, KV streaming/resident windows, KV grow; long context can consume significant RAM/VRAM.
- **Multi-GPU on one PC:** contiguous **pipeline layer split** across 2–4 GPUs of the same vendor (`--layer-split auto`, Main/Helper/Off roles); not tensor parallelism; each card keeps its own expert cache and KV/session state; each extra card needs ~2 GB of own buffers; mixed NVIDIA/AMD or Intel split not supported; cards under 8 GB with bigger cards start Off.
- **Server/API:** `http://127.0.0.1:8080`; OpenAI Chat Completions, OpenAI Responses, Anthropic Messages; `/health`, `/props`, `/v1/models`, `/metrics` (JSON + Prometheus vLLM-compatible names), `/slots`, load/unload endpoints; streamed reasoning in `reasoning_content` (Anthropic `thinking` blocks) — directly relevant to our recent reasoning-disclosure work.
- **Windows/Linux/macOS:** Windows and Linux x86-64 supported for NVIDIA/AMD/Intel Arc; macOS 15+ Apple Silicon; Linux ARM64 DGX Spark experimental/terminal only. Older NVIDIA GTX 10/Pascal/Tesla V100 use the experimental CUDA 12 engine; Maxwell sm_52 is source-build/experimental.
- **Current release packaging:** MIT license; Windows installer, Linux AppImage, macOS dmg; terminal `strata launch`; source builds via CMake/CUDA/HIP/SYCL; rapid release cadence and fast-changing flags/config keys.

### 3.3 Multi-host and remote-expert status

Strata is **primarily a single-machine engine**. Current multi-host work is experimental and narrow:

- **PR #6263 / #6261:** `STRATA_SPLIT_DISTRIBUTED=ON` CUDA split engine for **exactly two Linux DGX Spark hosts** over MPI/NCCL; each rank owns part of attention heads and routed expert feed-forward width. Reported measured example: 33,280-token cold prefill 19.85 s on one Spark vs 15.01 s on two; short-prompt decode also faster. Tested scope explicitly excludes HIP, Windows, >2 hosts, and same-host discrete GPU pair; scope decision still open.
- **PR #7005:** inkling-native experts sharded across **two Linux DGX Spark hosts** with `STRATA_INKLING_DISTRIBUTED=ON --serve --mpi-experts`; coordinator owns routing/attention/KV/drafting; each rank holds alternate experts. In one matched test, a single GB10 host was faster than the pair (1.408 s vs 1.759 s for 2048 input/96 output tokens); memory-saving mode, scope pending.
- **Issues #6938/#7071:** community feature requests for general **LAN cluster mode**; static analysis notes the existing cross-host path is hard-limited to two ranks, one visible GPU per host, Linux/CUDA, with no general CLI/HTTP wrapper, node registry, discovery, authentication, or cross-PC session handover transport. Not a llama.cpp-RPC replacement today.
- **Issue #127 reference design:** independent Strata engine per GPU lane with shared read-only expert arena over Linux `MAP_SHARED`, request-level routing; complementary to layer split for concurrent requests.

### 3.4 Reported performance vs llama.cpp (external/reported, not verified here)

Do not treat these as universal; they illustrate why benchmarking is mandatory:

- **Project docs:** RTX 5070 12 GB + Ryzen 5 7600 + 64 GB RAM, Qwen3.8-Flash-Next with MTP; decode ~52–93 tok/s depending pack/context, prompt processing ~0.4–2.2k tok/s depending prompt length/pack.
- **Issue #8421 (Qwen4-35B-A3B UD-IQ4_XS, RTX 5070 12 GB + 32 GB RAM, Strata 0.2.28 vs llama.cpp b12977):** reported Strata decode ~136–147 tok/s vs llama.cpp ~48–53; prefill ~4.6k vs ~433 tok/s; caveat: different engine configs, MTP enabled in Strata, benchmark issue report, 32 GB RAM can fall back to mmap and lose ~3× prompt speed if background apps consume RAM.
- **Issue #7953 (Qwen4-35B-A3B Balanced, RTX 3070 Ti 16 GB + 24 GB RAM, 128K context, Strata 0.2.27 vs llama.cpp b12973):** Strata ~10 tok/s vs llama.cpp ~48–63 tok/s; shows a case where Strata's configuration/VRAM footprint/static profile path was much slower. Therefore Strata is not automatically faster on all hardware/models.
- **Third-party reports:** 3× V100, 6× RTX 3060, 4× P100, etc. show strong long-prompt/concurrent throughput in tuned setups, but source project and reporters vary; verify with our own model/hardware.
- **General tradeoff:** Strata is optimized for a narrow set of large MoE models and memory-tiering; llama.cpp is optimized for broad GGUF model/hardware support, mature backends, and its existing RPC layer split across heterogeneous devices.

### 3.5 Fit with Compute Kombinat

**Potential uses:**

1. **Single-host “fat node” backend:** on a future upgraded desktop (e.g., NVIDIA RTX 20+/AMD RDNA2+/Apple Silicon with ≥12–16 GB VRAM and 32–64 GB RAM), Strata could serve a supported large MoE much faster than llama.cpp CPU/offload, using its OpenAI-compatible endpoint as a backend behind the dashboard/Flutter.
2. **Model/task routing:** use Strata when the selected model is a supported Strata pack and fits one Strata-capable host; use llama.cpp RPC when the model must be split across heterogeneous PCs/phones or when using arbitrary GGUF models.
3. **Reasoning compatibility:** Strata already streams `reasoning_content` / Anthropic thinking blocks, matching our backend/dashboard/Flutter reasoning separation work; adapt the NDJSON proxy to carry `message.thinking` the same way.
4. **Future distributed ideas:** watch Strata multi-GPU layer split and two-host MPI/NCCL work; if upstream adds a real LAN cluster layer, Strata could potentially replace llama.cpp RPC for supported MoE models on modern NVIDIA hardware. Do not design around it until stable and generally available.
5. **Independent lanes:** request-level multi-process lanes with shared expert arena could inspire our scheduler for concurrent local models on multi-GPU hosts.

**Gaps / blockers for replacing llama.cpp now:**

- **Current cluster model mismatch:** `Qwen3.5-35B-A3B-Q3_K_M` is not listed in current Strata model families; migration requires a supported Qwen3.6/Qwen4/other pack or explicit compatibility confirmation.
- **Hardware:** existing GTX 960M (2 GB) and GTX 1050 (reported; likely low VRAM) with 16 GB RAM are far below Strata's comfortable target; Strata docs recommend 12 GB+ VRAM and substantial RAM for large MoE, including SSD fallback which is slower. Phones have no Strata backend.
- **Heterogeneous cluster:** no Android/iOS support; no general llama.cpp-style layer-by-layer RPC worker protocol; multi-host only experimental two-node NVIDIA DGX Spark Linux CUDA paths.
- **Model breadth:** narrow supported model list and model-specific packs; llama.cpp remains the generic GGUF path.
- **Maturity/operational:** fast-moving releases, many tuning switches, Windows WDDM pinning limits (multi-GPU pins only ~8 GiB expert arena; Linux pins whole arena), regression reports, version-specific behavior; benchmark and pin versions.
- **Windows RDMA / PCIe interconnects:** Strata supports Windows inference, but experimental multi-host paths are Linux CUDA only; our M.2 RDMA/NTB research would remain a separate transport layer.

### 3.6 Strata evaluation plan (future)

1. Pick one supported model pack and one host meeting documented VRAM/RAM requirements (Linux preferred for full pinned arena; test Windows too if that is the target).
2. Run the same prompts at 4K/32K/128K context, 1 and 4 concurrent requests, cold/warm cache, measuring TTFT, prefill tok/s, decode tok/s, peak VRAM/RAM/SSD, load time, stability, and reasoning stream format.
3. Compare against llama.cpp on equivalent hardware/model/quantization where possible (document quant/config differences honestly; no cross-model claims).
4. Measure against Compute Kombinat acceptance gates: model support, first-token latency, sustained throughput, memory headroom, recovery, API compatibility, and Operational complexity.
5. Only add a `strata` engine adapter if it wins on a supported host/model and remains isolated from the llama.cpp RPC/mobile path; preserve rollback to llama.cpp.

---

## 4. Prioritized research backlog

| Priority | Task | Cost / prerequisites | Output / acceptance |
| --- | --- | --- | --- |
| P0 | Wired Gigabit baseline between laptops; measure bandwidth/latency; benchmark llama.cpp RPC with existing models; separate load vs inference | 1 cable/switch; no special hardware | Measured baseline report; identify whether load timeout/throughput is network, RAM, or CPU bottleneck |
| P0 | Complete hardware diagnostics: exact HP model/SKU, GPU, M.2 generation/width/slots, USB3 ports, BIOS; ASUS boot disk layout, NVMe slot, Wi-Fi slot keying, PCIe lane sharing, thermal/cooling | Free | Sanitized hardware inventory and go/no-go for RDMA/NTB |
| P1 | USB 3.0 2.5 GbE adapters + switch experiment | ~CHF 110–170 | Measured improvement vs GbE; stable wired RPC path |
| P1 | Strata paper evaluation on an eligible host (official current version, supported model pack) | Requires adequate GPU/RAM; may need borrowed/upgraded machine | Benchmark report vs llama.cpp; decision on separate engine adapter |
| P2 | Two-node M.2 + Mellanox ConnectX-4 Lx RDMA prototype | ~CHF 230–525; PCIe 2.0 x4 cap understood | Verified enumeration/link width; RDMA bandwidth/latency; remote-buffer prototype; compare with 2.5 GbE |
| P2 | Userspace DSMs/task runtime spike: UCX/RDMA or Stretch-style userfaultfd/CRIU; or Ray/MPI job scheduling | Spare Linux nodes/VM | Proof-of-concept; measure feasibility for Compute Kombinat workloads |
| P3 | Popcorn Linux / Stretch QEMU x86+ARM lab | Spare host; research software | Reproducible VM lab; migration/DSM notes; go/no-go for any kernel work |
| P3 | PCIe NTB (Dolphin MXH918) academic quote and feasibility | Academic pricing/BIOS/permission | Quote + compatibility matrix; only proceed if RDMA/OS prototype justifies it |
| P4 | General distributed OS / GPU virtualisation / unified memory | Research-level hardware/software | Long-term vision only; not on current roadmap |

### Decision gates and metrics to capture

- Network: link speed/width, TCP/RDMA bandwidth, round-trip latency, CPU overhead, stability under sustained load.
- Inference: model load time, TTFT, prefill tok/s, decode tok/s, context scaling, concurrency, peak RAM/VRAM/SSD I/O, temperature/power/thermal throttling, recovery after worker loss.
- Distributed OS experiments: migration downtime, remote page fault latency, coherence overhead, workload speedup/penalty, operational complexity.
- Strata: supported model list snapshot/version, GPU/CPU/RAM requirements, VRAM/RAM usage, output correctness/reasoning stream, Windows/Linux behavior.

---

## 5. Risks and open questions

- **Source reliability:** ChatGPT conversation may contain outdated links, approximate bandwidths, planning prices, or unverified vendor capabilities (e.g., MXH918 through M.2 riser on these BIOSes). Verify all purchases experimentally.
- **No hardware cache coherence:** neither Ethernet, Thunderbolt, RDMA nor PCIe NTB turns laptops into a cache-coherent motherboard; software must handle ownership/consistency, and transparent acceleration of existing apps/games is research-level.
- **Physical/thermal constraints:** external M.2 risers, PSUs, cooling (350 LFM for MXH918), card dimensions, port sharing, and boot-from-SATA/NVMe changes can invalidate a seemingly cheap upgrade.
- **Security:** RDMA/PCIe NTB expose memory/DMA paths; keep cluster control on trusted LAN/VPN, maintain authentication/TLS for dashboard/workers, and do not expose raw RDMA/memory windows to untrusted networks.
- **Maintenance:** Kerrighed/OpenSSI/openMosix are effectively dead; Barrelfish inactive; Popcorn is research; Strata changes rapidly; any adoption needs a versioned, revertible integration with CI tests.
- **Mobile devices remain separate:** Android/iOS workers rely on llama.cpp RPC plugin and qualification gates in the current architecture; neither Popcorn nor Strata offers a path for them today.
- **Open questions:** What is the actual HP OMEN GPU/VRAM and M.2 link? Is Ubuntu on the ASUS SATA HDD (freeing NVMe)? Do the current phones/PCs have enough memory for a supported model after switching engines? Does Strata support our chosen quantization/model family in the current release? Does RDMA or 2.5 GbE actually reduce model-load time versus S23 memory pressure?

---

## 6. References

### Source document

- **Distributed Computing Connections** — 39-page ChatGPT conversation export, created 2026-12-21, supplied as `Distributed Computing Connections.pdf`. Contains the three-laptop SSI discussion, bandwidth/latency tables, OS component requirements, workload matrix, M.2/PCIe/RDMA/NTB options, hardware diagnostics, shopping lists, and staged plan.

### Links cited in the source PDF

- Popcorn Linux: https://popcornlinux.org/ ; overview: https://popcornlinux.org/overview/index.html
- Linux Thunderbolt networking: https://docs.kernel.org/5.17/admin-guide/thunderbolt.html
- Linux NTB driver API: https://docs.kernel.org/driver-api/ntb.html
- llama.cpp RPC README: https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md
- Direct3D 12 multi-engine: https://learn.microsoft.com/en-us/windows/win32/direct3d12/multi-engine
- Chromium multi-process architecture: https://www.chromium.org/developers/design-documents/multi-process-architecture/
- ADT-Link K43SG: https://www.adtlink.cn/en/product/K43SG.html
- Dolphin MXH918: https://www.dolphinics.com/products/MXH918.html ; user guide: https://www.dolphinics.com/download/MX/OPEN_DOC/MXH918_users_guide.pdf
- Dolphin PCIe Gen4 SFF-8644 cables: https://www.dolphinics.com/products/PCI_Express_Gen4_SFF-8644_cables.html
- Mellanox ConnectX-4 Lx manual: https://docs.nvidia.com/nvidia-connectx-4-lx-ethernet-adapter-cards-user-manual.pdf
- ASUS G771JW manual: https://dlcdnets.asus.com/pub/ASUS/nb/G771JW/0409_E9330_A.pdf

### Added research sources (accessed 2026-12-21)

- Popcorn Linux overview/downloads/publications: https://popcornlinux.org/overview/index.html ; https://popcornlinux.org/downloads/index.html ; https://popcornlinux.org/publications/index.html
- Popcorn kernel repository and wiki: https://github.com/ssrg-vt/popcorn-kernel
- Stretch: A Fault-Driven DSM Runtime for Distributed Multithreaded Applications (ISMM 2026): https://xiaoguang.wang/files/ismm26-stretch.pdf
- H-Container: https://popcornlinux.org/h-container
- Kerrighed (INRIA): https://team.inria.fr/myriads/software-and-platforms/old-software/kerrighed
- MOSIX white paper: https://mosix.cs.huji.ac.il/pub/MOSIX_wp.pdf
- Barrelfish: https://barrelfish.org/
- Single System Image survey: https://cora.ucc.ie/server/api/core/bitstreams/4b38c7e4-499d-438c-bf7d-3d00c2bfde29/content
- openEuler SuperPoD white paper/news: https://www.openeuler.org/whitepaper/en/openEuler%2024.03%20LTS%20SP4%20Technical%20White%20Paper.pdf ; https://www.openeuler.org/en/projects/ub-service-core
- UCX: https://github.com/openucx/ucx ; CRIU: https://criu.org/
- Strata repository: https://github.com/Niko1221/Strata
- Strata README / engine reference / multi-GPU / older GPUs:
  - https://github.com/Niko1221/Strata/blob/main/README.md
  - https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md
  - https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md
  - https://github.com/Niko1221/Strata/blob/main/docs/OLDER_GPUS.md
  - https://github.com/Niko1221/Strata/blob/main/docs/SOURCE_INSTALL.md
- Strata distributed experiments/issues:
  - https://github.com/Niko1221/Strata/pull/6263 (two-host DGX Spark MPI/NCCL split)
  - https://github.com/Niko1221/Strata/pull/7005 (two-host Inkling native experts)
  - https://github.com/Niko1221/Strata/issues/6938 and https://github.com/Niko1221/Strata/issues/7071 (LAN cluster mode request)
  - https://github.com/Niko1221/Strata/issues/8421 and https://github.com/Niko1221/Strata/issues/7953 (reported benchmark comparisons; mixed results)
