# Development plan after the native fusion benchmark

The C++ allocator owns page metadata and shared immutable prefixes. The native
CUDA library now has two validated residual + RMSNorm implementations. On one
L4, warm FP16 fusion won at widths 128 and 1024 and lost at 4096. The experiment
records both timing boundaries and retains the two-kernel control.
[Allocator code map](README.md) · [Native comparison](../experiments/0004-l4-fused-rmsnorm.md).

## KV storage implementation

Chunk 12 adds FP32 arenas, checked page-table export, blocking append, logical
gather, and complete physical snapshots. The native scenarios exercise shared
prefixes, exhaustion and generation-changing reuse with real allocator handles.
The new layout and orchestration tests passed locally. CUDA compilation and
linked host checks passed for sm_86 and sm_89. The December 1 combined L4
run passed the storage numerical/lifecycle and all three sanitizer gates.
[Cache contract](../KV_CACHE.md).

## Attention reference implementation

Chunk 13 implements the independent FP64 oracle and three-stage FP32 CUDA
attention over contiguous or paged K/V. Calls complete serially; mixed request
lengths use consecutive calls. The native matrix checks output and LSE, page
and reduction boundaries, shared prefixes, and generation-changing reuse.
[Attention contract](../ATTENTION.md).

## Online-softmax implementation

Chunk 14 adds an explicit D=32 fused decoder using 16-token tiles. It retains
the reference, completion rules, and numerical bounds. The combined hardware
runner validates storage first, then the reference, then the online variant.
The December 1 L4 session passed all three components and their sanitizer
gates, closing the pending dependency checks.
[Hardware evidence](../validation/0014-modal-l4.json). [Online contract](../ONLINE_ATTENTION.md).

The next implementation chunk is a paired
resident-input attention benchmark. Separate kernel execution from host
allocation, metadata/query upload, output copies, and completion. Alternate
sample order and retain negative results. Only then use evidence to choose
between changing the work mapping, expanding dimensions, or adding event
retirement and workload replay. The RMSNorm width-4096 regression remains
a separate optional investigation.
[Attention roadmap](../../ROADMAP.md#phase-3--paged-attention-decoding).

## Milestones and evidence

| Increment | Working artifact | Evidence that closes it |
|---|---|---|
| Fused RMSNorm | Native fused and unfused variants with the same public contract | Both match the oracle. The fused smoke matrix passes the three sanitizer modes on the L4. |
| RMSNorm experiment | Reproducible native comparison, followed by eager PyTorch, Triton, and `torch.compile` where the environment supports them | Warm each variant, compare the same inputs and outputs on one device, save raw timings, and explain which shapes benefit or regress. Record framework readiness separately. |
| KV storage and append | CPU address oracle, persistent GPU K/V arenas, and allocator-derived page tables | Shuffled page IDs and poisoned unused slots expose wrong mappings. Appends cross `P-1→P→P+1` and the gather result matches the CPU oracle. |
| Single-layer paged decode | Contiguous reference, paged decode, and a serialized driver using real allocator mappings | Outputs agree on variable lengths and shared-prefix cases. Same-stream append, decode, and release work under cancellation and pool pressure. Trace teardown recovers all pages. |
| Lifecycle and systems experiments | CUDA event-based retirement, a synthetic workload replay, and a reproducible report | Delayed-reader tests prove page reuse waits for the event. Compare contiguous and paged paths at matched work and, separately, under a fixed memory budget. Record latency, throughput, page waste, queueing, and metadata transfer cost. |

The first FP16 timing sweep is complete. A comparison with eager PyTorch,
Triton, and `torch.compile` will need a framework-ready GPU environment and
the same rounded two-output contract. Counter access remains unverified.
[Benchmark protocol](../../ROADMAP.md#7-benchmarking-and-profiling-methodology).

For paging, get the address translation, append, and simple attention reference
working before fusing decode or overlapping streams. Start with one layout,
one page size, and matching query/KV head counts. Add a second page size once
the baseline is stable. Keep the allocator responsible for logical ownership
and use a GPU completion event to decide when physical storage can be reused.
Preserve the serialized path for comparison. [Paged decode roadmap](../../ROADMAP.md#phase-3--paged-attention-decoding).

## Expected end result

**Minimum portfolio release.** A clean clone builds and tests the CPU allocator.
A documented GPU command reproduces the validated fused/unfused normalization
comparison. A small synthetic, single-layer decode driver uses the allocator's
actual page tables and matches contiguous attention across page boundaries and
varying request lengths. A compact report and raw artifacts let a reviewer
trace those claims to a revision, hardware configuration, and command.

**Strong portfolio release.** Add the delayed-reader demonstration, integrated
workload replay, and plots that show how page size and prefix reuse change
capacity, latency, and throughput. Explain one confirmed bottleneck or a
well-controlled optimization that failed to pay off. The demo should let you
walk a reviewer through an append, a page-boundary decode, and safe page reuse.
The core release uses synthetic Q/K/V tensors. Loading a real model is an
optional follow-up with its own correctness and budget decision.

Use the existing $20 initial checkpoint for the normalization work and keep
the project within the $100 total ceiling. Plan GPU calls around a concrete
experiment, export the evidence, and reconcile the stopped resource and cost.
The first L4 session's workspace snapshot showed about one cent metered and
$0.00 billed. Estimates for later jobs depend on measured usage and available
credits. [Budget ledger](../BUDGET.md) · [Experiment template](../templates/EXPERIMENT.md).
