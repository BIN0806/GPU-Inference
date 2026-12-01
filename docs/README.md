# Documentation

The [project README](../README.md) introduces the goal, available capabilities,
limitations, and quick start. This directory holds component contracts,
reproduction details, and engineering records. Planned architecture is distinct
from implemented behavior and measured results.

## Setup and component guides

| Guide | Use it for |
|---|---|
| [Dependencies](DEPENDENCIES.md) | Compiler/build requirements, pinned dependencies, offline setup, and optional Python environments. |
| [Development guide](development/README.md) | Source-code map, allocator ownership rules, examples, and the implementation sequence. |
| [Next steps after L4 validation](development/NEXT_STEPS.md) | GPU KV storage and append, milestone checks, and portfolio scope. |
| [Fused online attention](ONLINE_ATTENTION.md) | Fixed-width tiled recurrence, correctness witnesses, and combined validation. |
| [Attention reference](ATTENTION.md) | Math, supported inputs, serialized ownership, contiguous/paged paths, and combined validation. |
| [GPU KV storage](KV_CACHE.md) | Layout, append publication, sharing, failure semantics, and native validation. |
| [Residual + RMSNorm](RMSNORM.md) | Supported inputs, rounding semantics, reference setup, and numerical correctness results. |
| [CUDA RMSNorm implementations](CUDA_RMSNORM.md) | Native buffer/stream contract, optional CUDA build, and host versus device validation. |
| [Native CUDA validation](CUDA_VALIDATION.md) | Fresh-build correctness/sanitizer session, bounded commands, retained evidence, and cancellation. |
| [First Modal session](MODAL.md) | Run the native numerical and sanitizer checks on one L4 and retrieve the report locally. |
| [GPU preflight](GPU_PREFLIGHT.md) | Toolchain and profiling checks on an existing GPU host, with inventory kept separate from successful execution. |
| [CPU benchmarks](BENCHMARKS.md) | Workload configuration, measurement boundaries, output schemas, and interpretation. |
| [Validation](VALIDATION.md) | Test/sanitizer modes, executed local and hosted checks, and known environment limitations. |

## Architecture and plans

- [Engineering roadmap](../ROADMAP.md): target architecture, prerequisites, phases, experiments, and decision gates. It is a design baseline, not evidence of completed work.
- [System scope and lifetime](decisions/0001-scope-and-lifetime.md): CPU/GPU responsibilities and the intended system boundary.
- Allocator decisions: [page-pool contract](decisions/0002-first-page-pool-contract.md), [sealed pages and leases](decisions/0003-sealed-pages-and-leases.md), [request transactions](decisions/0004-request-transactions.md), and [request-table growth](decisions/0007-request-table-growth.md).
- [Unfused CUDA control](decisions/0009-unfused-cuda-control.md): standalone kernels, shared reduction, and compile-only CI boundaries.
- [Attention reference](decisions/0013-attention-reference.md) records the three-stage calculation and independent oracle.
- [Serialized KV storage](decisions/0012-serialized-kv-storage.md) records the FP32 layout and completion boundary.
- [Fused row decision](decisions/0011-fused-row.md) documents the rounding witness, work mapping, and alternatives.
- [Native validation gate](decisions/0010-native-validation-gate.md): separate kernel correctness from framework readiness and retain complete evidence.
- Numerical and validation decisions: [RMSNorm contract](decisions/0008-rmsnorm-contract.md), [CPU measurement](decisions/0005-cpu-workload-measurement.md), and [sanitizer validation](decisions/0006-sanitizer-validation.md).

## Experiments and evidence

- [CPU allocator screening](experiments/0002-cpu-allocator-screening.md): page-size and sharing experiments, raw-data provenance, and measurement limits.
- [Request-table growth comparison](experiments/0003-request-table-growth.md): paired allocation, retained-memory, and timing results, including a regression.
- [RMSNorm CPU case records](validation/0007-rmsnorm-cpu.json) and [Linux validation summary](validation/0007-linux-ci.json): numerical and execution evidence.
- [Fused RMSNorm experiment](experiments/0004-l4-fused-rmsnorm.md) includes raw samples, timings, regressions, and numerical evidence.
- [First native L4 results](validation/0010-modal-l4.json) record the hardware, both numerical matrices, sanitizer summaries, and source and binary hashes.
- [Native session Linux summary](validation/0009-linux-ci.json): fresh-build host validation and CPU orchestration evidence; no device execution.
- [Experiment template](templates/EXPERIMENT.md): record hypotheses, configurations, baselines, measurements, and conclusions.

- [Attention compiler/CPU validation](validation/0013-linux-ci.json): all seven Linux jobs, both CUDA architectures, and the retained initial compiler failure; that record contains no device execution.

- [Combined L4 validation](validation/0014-modal-l4.json): first hardware acceptance of storage, reference attention, and fused D=32 attention; [full cases](validation/0014-native-cases.jsonl).

## Development records

- [Implementation history](COMMIT_HISTORY.md): chunk-by-chunk commits and revision reproduction.
- [Engineering log](ENGINEERING_LOG.md): design choices, code changes, encountered problems, diagnosis, and executed checks.
- [Budget ledger](BUDGET.md): infrastructure spending, resource cleanup, and spending checkpoints.
- [Research notes](RESEARCH_NOTES.md): dated external sources and infrastructure observations.
- [Team workflow](TEAM_WORKFLOW.md) and [contributing conventions](../CONTRIBUTING.md): ownership, review, integration, and documentation practices.

Keep changing test counts, run links, spending totals, and implementation history
in these records. The main README summarizes the project without reproducing its
development journal.
