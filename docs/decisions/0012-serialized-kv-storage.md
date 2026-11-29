# ADR 0012 — Give allocator pages serialized FP32 GPU storage

Accepted for implementation on November 28, 2026.

A page ID becomes useful to the decoder when it addresses materialized K/V
values. Choose one layer, separate K and V arenas, and physical order
`[page, token, head, channel]`. Keep the allocator CPU-only. A separate CUDA
runtime owns the arenas and consumes int32 tables derived from real requests.

FP32 makes the first check about exact storage and addresses. A later FP16
variant can preserve the same coordinate model with an explicit element-size
contract. Separate K and V arenas simplify the initial scalar transfers and
give the attention kernel a contiguous channel vector. An interleaved K/V
layout or a layout specialized for vector loads should follow a measured
attention access pattern.

The runtime accepts packed host K/V and completes on its private stream
before committing length. This explicit synchronization permits immediate
request reset or prefix sharing after return. Asynchronous submission would
need request/table/input ownership retained through a completion event.
The first implementation will provide a working serialized comparison for
that later change.

Persistent scratch is bounded by a constructor-supplied request length.
This increases device memory by two packed buffers and a page table. It avoids
a per-append CUDA allocation and makes small multi-token prefill and single-token
decode appends use the same path. Host result vectors and table snapshots can
allocate. This API is a correctness baseline for memory ownership.

Reservation succeeds before a host table snapshot or a CUDA enqueue. An error
can therefore leave reserved pages while committed length stays unchanged.
The caller may retry after a host allocation failure. A CUDA failure poisons
the cache, because partially written payloads and a failing context require
explicit teardown. Full transactional rollback across CUDA errors is deferred.

Address correctness has two independent checks. Gather must match logical
input records. A full physical snapshot must match CPU updates and retain
untouched poison/old bytes. The second check catches scatter and gather
agreeing on the same wrong physical address. Whole-page sharing, an
exhausted pool, and ID reuse belong in that same scenario.

Revisit this decision when the paged attention reference works and an
integrated measurement identifies transfer, layout, or serialization costs.
[API and commands](../KV_CACHE.md).
