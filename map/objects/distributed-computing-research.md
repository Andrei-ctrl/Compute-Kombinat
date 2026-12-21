---
type: object
cluster: research
universe: ghost
status: verified
verified_at: 2026-12-21
entity: ../../docs/DISTRIBUTED_COMPUTING_RESEARCH.md
---

# Distributed computing research

Research roadmap and reference notes for future multi-machine interconnect, distributed OS/SSI alternatives, and Strata inference as a possible supplement or alternative to llama.cpp.

## Why this shape

Future direction spans hardware links, OS architecture, and inference engines that are not implemented in Compute Kombinat. Keeping the research in one explicit document and map card prevents exploratory ideas from being mistaken for wired runtime behavior.

## Shape

- Source summary of the attached `Distributed Computing Connections.pdf` (39-page ChatGPT research conversation): Single System Image vision, latency/bandwidth reality, required OS components, workload suitability, M.2/PCIe/RDMA/NTB options, existing HP OMEN / ASUS G771JW hardware findings, CHF planning estimates, and staged research plan.
- Added analysis: Popcorn Linux replicated-kernel/heterogeneous-ISA research and Stretch/H-Container; comparison with Kerrighed, OpenSSI, MOSIX/openMosix, Barrelfish, Plan 9/9front, openEuler SuperPoD, CRIU/UCX and other userspace alternatives.
- Added analysis: Strata inference engine architecture (GPU expert cache, RAM/SSD expert tiers, MTP, multi-GPU layer split, OpenAI/Anthropic APIs), hardware/model scope, experimental two-host MPI/NCCL paths (PR #6263, PR #7005), gaps versus llama.cpp RPC/mobile workers, and a benchmark/evaluation plan.
- Current hardware and model caveats are recorded: both existing laptops are below Strata's comfortable target, and the current `Qwen3.5-35B-A3B-Q3_K_M` model is not listed among current Strata model families.
- Prioritized P0-P4 research backlog, acceptance gates, risks, open questions, and source links live in the document; no runtime code or configuration implements these experiments yet.

Citations: `docs/DISTRIBUTED_COMPUTING_RESEARCH.md:1`, `docs/DISTRIBUTED_COMPUTING_RESEARCH.md:12`, `docs/DISTRIBUTED_COMPUTING_RESEARCH.md:188`, `docs/DISTRIBUTED_COMPUTING_RESEARCH.md:262`, `docs/DISTRIBUTED_COMPUTING_RESEARCH.md:346`

## Connected to

- **owns:** future research backlog and reference evaluation of Popcorn/distributed OS alternatives and Strata inference
- **owned-by:** docs/research notes and future experiment owners; no runtime owner
- **joins:** cluster dashboard and inference validation only through future experiments; llama.cpp remains the current production baseline
- **looks-like-but-is-not:** implemented Popcorn/Strata support, a measured benchmark report, or the public GitHub Pages demo; this is a research note

## If you change this

- **Hits:** research backlog/decision gates, future experiment plans, and references for hardware/OS/inference-engine investigations.
- **Does not hit:** current dashboard APIs, llama.cpp placement, mobile worker policy, Flutter chat behavior, or GitHub Pages demo assets.

## Surfaces

| Surface | Role |
| --- | --- |
| `docs/DISTRIBUTED_COMPUTING_RESEARCH.md` | research notes and roadmap |
| `map/objects/distributed-computing-research.md` | map routing card |

## See

- Source: `../../docs/DISTRIBUTED_COMPUTING_RESEARCH.md`
