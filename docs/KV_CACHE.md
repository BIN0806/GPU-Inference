# Serialized GPU KV storage

The cache stores one layer of FP32 K/V data in two persistent arenas. It uses
the existing PagePool and RequestState objects for physical allocation and
logical sequence ownership. One blocking append publishes new tokens only
after its CUDA stream completes. A gather exposes committed tokens in logical
order for correctness checking.

## Address contract

Each arena has physical shape `[pages, tokens_per_page, KV_heads, head_dim]`.
The channel dimension is contiguous. The CPU layout checks every dimension
product, both arena sizes, and signed-int32 page-ID capacity before allocation.
For token t, table entry `t / P` identifies a physical page. The token's slot
within that page is `t % P`.

With P=4 and table [7,2], token 5 occupies page 2, slot 1. With three heads and
seven channels per head, channel 6 of head 2 has float offset 209. The CPU
oracle sums dimension strides. The CUDA kernel independently flattens the
head/channel pair and translates the logical token.

`kv_page_table` copies IDs from a RequestState after checking pool identity
and live generations. It includes reserved pages. The IDs are borrowed
addresses whose validity depends on the request retaining its leases.

## Ownership and publication

`GpuKvCache` binds the construction device and one PagePool. The caller keeps
that pool alive through all requests and the cache. Use one cache per pool
and materialize request contents through its append API. CPU-only
`commit_length` calls still represent a caller assertion that data exists.

The runtime owns K, V, two packed transfer buffers, an int32 table buffer,
and a nonblocking CUDA stream. It allocates them once. Transfer buffers each
hold `max_request_tokens × heads × head_dim` floats. The table holds one ID
per physical page. Total persistent storage is:

```text
2 × arena_bytes
+ 2 × max_request_tokens × heads × head_dim × sizeof(float)
+ pages × sizeof(int32)
```

An append validates the packed host vectors, reserves pages, snapshots the
table, and checks that every touched page is writable. It uploads table and
payloads, scatters K/V, and waits on the private stream. Only successful
completion permits `commit_length`, which seals newly completed pages.
The host vectors and table snapshot remain alive through the wait, including
the exception path. Pageable copies may synchronize internally. The explicit
completion point establishes the public lifetime guarantee.
[NVIDIA copy synchronization](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-runtime-api/api-sync-behavior.html).

After a successful call returns, the caller can reset requests or share
completed full pages. Appending to a request with a shared prefix allocates
an independent suffix. A serialized gather returns exactly the committed
length and waits before exposing host values. Normal destruction drains the
stream, frees GPU buffers, and restores a caller-selected device if needed.

## Failure behavior

| Condition | Result |
|---|---|
| Mismatched K/V sizes, incomplete token, wrong pool, or transfer limit exceeded | Throws invalid_argument before reserving or enqueueing |
| No free pages for growth | Returns PoolExhausted with existing request state preserved |
| Host allocation failure after reservation | Propagates exception, retains any reservation, preserves committed length |
| Touched page is sealed/shared | Returns NotWritable before enqueueing |
| CUDA error | Throws runtime_error, attempts to drain, and marks the cache unusable |
| Failed commit after completed GPU transfer | Throws logic_error and marks the cache unusable |

Discard a cache after a CUDA error. A fatal device/context failure can prevent
cleanup and requires terminating the failed run. This increment uses one CPU
thread and serial completion. Multi-stream retirement, cancellation during an
in-flight operation, and asynchronous recovery require later lifetime work.

Fresh arenas contain the diagnostic bit pattern 0xffffffff. Recycled slots
retain their old bits until overwritten. The request length controls which
tokens can be gathered. Snapshot copies both entire arenas for validation.

## Build and verify

On a Linux CUDA 12.8+ host, use the existing optional CUDA build. Architecture
89 is the L4 example.

```sh
python3 scripts/check_kv_cache_cuda.py --host-only --cuda-arch 89 \
  --output artifacts/kv-host-001
python3 scripts/check_kv_cache_cuda.py --run-gpu --cuda-arch 89 \
  --output artifacts/kv-gpu-001 --max-seconds 600
```

Both commands need fresh output paths. The host-only mode compiles and links
without initializing a CUDA device. The GPU mode runs two smoke scenarios,
then memcheck, racecheck and synccheck on those scenarios, then six full
scenarios. The report includes source/binary hashes, commands, complete JSON
case results, and sanitizer logs. It reuses the bounded subprocess cleanup
from the native normalization runner.

All scenarios use P=4. Head counts and dimensions include (1,3), (2,33),
(1,1), (3,7), (2,128), and (4,129). Every scenario performs eight appends,
compares all physical bytes against an independent CPU update, gathers three
requests, checks shared prefixes, forces pool exhaustion, recycles IDs with
new generations, and returns every page at teardown. The native checks use
bitwise equality. They exercise lengths 0, 1, 3, 4, and 5 with reserved
capacity up to 8 tokens. CPU layout tests cover product overflow and invalid
coordinates. FP16 storage remains future work. The [attention reference](ATTENTION.md) consumes
this storage and extends the validation runner with `--attention`.

For an authorized Modal session, publish the intended revision and run:

```sh
KVLAB_KV_REVISION="$(git rev-parse HEAD)" modal run infra/modal/native_check.py::main \
  --output artifacts/modal-kv-001
```

Set only one candidate variable for the adapter. The image build fetches the
specified public revision and the local caller verifies the component and
returned SHA. [Modal setup and cleanup](MODAL.md).

## Source map

| Module | Responsibility |
|---|---|
| [KvLayout](../include/kvlab/kv_layout.hpp) and [CPU implementation](../src/allocator/kv_layout.cpp) | Checked byte dimensions, physical address oracle, allocator table snapshot |
| [GpuKvCache](../include/kvlab/gpu_kv_cache.hpp) and [CUDA implementation](../src/runtime/gpu_kv_cache.cu) | Persistent storage, scatter/gather, serialized publication and cleanup |
| [CPU tests](../tests/kv_layout_test.cpp) | Physical enumeration, overflow, invalid coordinates, real shuffled tables |
| [Native scenarios](../tests/cuda/kv_cache_cuda_check.cu) | Entire-arena oracle, logical gather, sharing, exhaustion and reuse |
| [Validation runner](../scripts/check_kv_cache_cuda.py) | Fresh build, case completeness, sanitizers and retained evidence |

## Executed validation

At source `fc12040`, local Debug passed 89 CTest checks. All seven Linux
jobs passed, including Debug/Release, three sanitizer configurations, the
existing Python reference, and CUDA compilation plus host-only checks.
The new native target compiled for sm_86 and sm_89 with the pinned CUDA
12.8.1 redistributables. That run contains no GPU execution. [CI evidence](validation/0012-linux-ci.json).

On December 1, source `f3bd663` passed the 2 smoke and 6 full storage
scenarios on L4, plus memcheck, racecheck, and synccheck. This was the first
stage of the combined reference/online attention session. Complete physical
and logical comparisons, exhaustion, sharing, and reuse all passed.
[Hardware evidence](validation/0014-modal-l4.json).
