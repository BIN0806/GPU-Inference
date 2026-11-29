# ADR 0013 — Preserve visible stages in the first paged attention implementation

Accepted for implementation on November 29, 2026; device validation pending.

The cache has physical storage and committed logical lengths. Its next
consumer needs an independently checkable calculation before optimizing
traffic or scheduling. Implement a single-query FP32 reference with separate
score, stable-softmax, and weighted-value kernels. Keep identical arithmetic
for contiguous and paged addressing, and compare both with a dense FP64 CPU
oracle that never uses the device page translation.

An immediately fused online-softmax kernel would reduce intermediate traffic
but would combine addressing, rescaling, and reduction changes in the first
correctness investigation. A gather followed by a framework operation would
be useful as another oracle; it would not establish that attention itself
consumes physical pages. The chosen reference reads through the real table
and keeps the scratch arrays visible for debugging.

Use equal query/KV head counts, positive contexts up to 4096, up to 32 heads,
and up to 256 channels. Bound input magnitudes and preserve FP32 arithmetic
without fast math. The oracle returns LSE as well as output to help separate
normalization from value errors. Hardware cases establish a specific test
matrix, not an accuracy proof for all possible data within the bounds.

Borrow the cache's private stream and scratch through one friend class.
A public mutable device-view API would expose lifetime obligations that no
other consumer currently needs. Extra independent buffers/streams would
increase memory and require cross-stream ownership before there is evidence
that overlap is useful. Keep every call synchronous and single-threaded.
The cache must outlive attention, and any observed CUDA failure poisons their
shared execution state. Paged K/V numerical validation is a caller precondition;
checking the complete resident cache on every decode would add hidden work.

The combined validation runner must finish storage correctness and sanitizer
gates before beginning attention. Code can be built and reviewed locally
while hardware validation is pending, but it cannot be reported as a trusted
GPU baseline until that combined gate passes.

Revisit the work mapping after correctness on hardware, starting with one
fixed head dimension and a fused online-softmax variant. Add asynchronous
retirement only with a delayed-reader test and explicit event ownership.
Keep this reference available for comparisons. [Contract and tests](../ATTENTION.md).
