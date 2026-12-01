# ADR 0014 — Introduce a fixed-width online-softmax decoder

Accepted for implementation on December 1, 2026; hardware acceptance is pending
at the implementation commit.

Add an explicit `decode_paged_online` operation for FP32, D=32, equal query/KV
heads, and the reference's existing sequence and value bounds. Keep the
three-stage reference as the default and as a per-case comparison. One warp
per head owns one output channel per lane and processes 16-token tiles.

The running state is a maximum m, denominator l, and unnormalized output A.
When the next tile changes the maximum to m', multiply both l and A by
exp(m-m') before adding that tile's contributions. Storing normalized output
between tiles is possible but introduces extra divisions and complicates the
first implementation. Accumulating the unnormalized numerator makes the
invariant explicit and requires only one final division.

A token-at-a-time recurrence would avoid shared tile storage but update the
normalization state for every token. A larger multi-warp tile could expose
more parallelism but adds another reduction/lifetime boundary. The selected
one-warp tile provides coalesced channel loads, a visible warp dot-product
reduction, and a small shared score/weight buffer. It traverses tokens
serially and may be slower at long contexts or low head counts. Fusion is
an experimental variant, not a claimed speedup.

The fused launch does not read or write the reference's full score/probability
arrays. The common owner still allocates those arrays so both variants remain
callable; total persistent memory allocation is therefore unchanged. A later
ownership split can remove those allocations after measurements justify it.

Share the reference wrapper's validation, upload, stream, output copy, failure
poisoning, and completion logic. Reject D other than 32 before any enqueue.
Keep the cache alive through attention destruction. No asynchronous page
retirement, GQA, mixed precision, or automatic dispatch is introduced.

Validate storage first, then the retained attention reference, then the online
variant in the same bounded session. This closes the pending dependency gates
before the candidate is treated as trusted. A multi-tile moving-maximum witness
must distinguish a missing numerator factor from a missing denominator factor.
Keep nonidentity page tables, unused poison, prefix sharing, private-tail reuse,
and post-rejection valid calls in the test matrix.

Revisit the mapping after a paired benchmark with resident inputs on both
paths. Report host transport separately. Expand dimensions or tile sizes one
at a time with evidence. [Online contract](../ONLINE_ATTENTION.md).
