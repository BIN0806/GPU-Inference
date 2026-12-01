# Serialized paged attention reference

This component computes one query token against one request's committed K/V
for a single synthetic layer. The CPU oracle uses FP64 arithmetic on FP32
inputs. Two CUDA paths use the same three FP32 kernels: one reads contiguous
K/V, and the other translates each token through the allocator's physical
page IDs. The paged path never gathers a contiguous copy.

## Contract and equations

Q has shape `[H,D]`; logical K and V have shape `[S,H,D]`. Query and KV head
counts match. The interface accepts 1–4096 committed tokens, 1–32 heads, and
1–256 channels per head. All inputs must be finite with magnitude at most 16.
The CPU oracle and contiguous wrapper validate every host value. The paged
wrapper validates Q; the caller must validate K/V before materialization.
`GpuKvCache::append` is a bit-preserving storage operation and does not enforce
this attention-specific numerical restriction. A caller can use
`validate_attention_inputs` with each host K/V batch before appending it.

For each head, compute:

```text
score[t] = dot(Q, K[t]) / sqrt(D)
m = max(score)
w[t] = exp(score[t] - m)
z = sum(w)
O[d] = sum(w[t] * V[t,d]) / z
LSE = m + log(z)
```

The query sees every token in `[0,S)`, including a newly committed token.
There is no additional triangular mask: applying a top-left mask for one
query would incorrectly hide the later keys. Empty contexts are rejected.
Output O is `[H,D]` and log-sum-exp is `[H]`. LSE helps diagnose score and
normalization errors independently of the weighted values.

The native checker requires each output and LSE coordinate to satisfy
`abs(actual - oracle) <= 1e-5 + 1e-4 * abs(oracle)`. This is a test threshold
for the declared matrix, not a proven uniform error bound for arbitrary
bounded inputs. It must not be widened to conceal structured errors.

## Implementation and ownership

The score kernel assigns one thread to a `(head,token)` dot product. A
128-thread block per head reduces the maximum, writes exponentials, reduces
the sum, and normalizes. Every lane participates in every barrier, including
lanes with no valid token. The value kernel assigns one thread to each output
coordinate and traverses the valid context. This deliberately simple work
mapping exposes each intermediate result; it is not a throughput target.

Physical float offsets are computed directly:

```text
page = table[t / P]
offset = ((page * P + t % P) * H + h) * D + d
```

Scores and probabilities each occupy `[H,max_tokens]` floats. Additional
persistent storage is `(2*H*max_tokens + 2*H*D + H) * sizeof(float)`.
The contiguous wrapper reuses the cache's packed transfer buffers. The paged
wrapper uploads a fresh allocator-derived table and Q, then reads the arenas.
Host result vectors and table snapshots may allocate.

`GpuAttention` borrows the cache device, stream, table, and transfer scratch
through a narrow friend relationship. It owns its query, scores,
probabilities, output, and LSE buffers. The cache must outlive attention;
the pool must outlive the cache and requests. One CPU thread controls all of
them. Every public operation completes on the private stream before return.
Resetting a request after decode is therefore safe. Mixed request lengths
are exercised by consecutive calls; there is no multi-request batch kernel.

Input errors throw before enqueue and permit subsequent valid calls. A CUDA
error poisons the shared cache and requires teardown of both objects.
The exception path drains the stream while host inputs, output, and table
storage are still alive. CUDA allocation failure also conservatively poisons
the cache. Destructors attempt cleanup without throwing; a fatal context
failure may require process termination. See [the storage contract](KV_CACHE.md).

## Validation and reproduction

The six CPU tests cover hand-computed rows, independent head values, scale,
equal scores, stable large scores, shift invariance, and invalid inputs.
Run them through the normal CPU CMake/CTest workflow.

On an existing CUDA host, use fresh output paths:

```sh
python3 scripts/check_kv_cache_cuda.py --host-only --attention --cuda-arch 89 \
  --output artifacts/attention-host-001
python3 scripts/check_kv_cache_cuda.py --run-gpu --attention --cuda-arch 89 \
  --output artifacts/attention-gpu-001 --max-seconds 600
```

The runner first completes every storage gate. Only then does it execute
attention host checks, 18 smoke cases, memcheck/racecheck/synccheck on smoke,
and 162 full cases. A failure stops subsequent stages and preserves the
report. Source and both binary hashes are checked again at the end.
Host-only mode compiles both components and runs no device operations.

All device cases use P=4, shuffled physical pages with a nonzero first page,
and varying, equal, or sharply peaked scores. Full coverage uses S in
`{1,3,4,5,9,127,128,129,4096}` and `(H,D)` in
`{(1,1),(1,3),(2,33),(3,129),(1,256),(32,3)}`. These exercise page and
reduction boundaries, odd dimensions, long contexts, and the head limit.
Each case compares both CUDA paths to independently constructed logical K/V
and checks that the entire physical cache remains bitwise unchanged.

A lifecycle scenario shares one full prefix, grows distinct tails, alternates
requests of lengths 5 and 9, releases one request, reuses its private tail
with a new generation, and verifies the surviving child and new request.
Invalid input checks are followed by a valid decode. Teardown recovers all
12 pages. Storage's own gate separately checks pool exhaustion.

For a separately authorized Modal call, publish the revision first:

```sh
KVLAB_ATTENTION_REVISION="$(git rev-parse HEAD)" \
  modal run infra/modal/native_check.py::main --output artifacts/modal-attention-001
```

Unset the fused and KV candidate variables. This selects the combined storage
and attention gates on one L4, with no retries, a 600-second runner deadline,
and a 720-second function timeout. Follow [Modal cleanup](MODAL.md) and the
[budget ledger](BUDGET.md). Source publication and successful compilation do
not establish device correctness. Executed evidence belongs in the
[engineering log](ENGINEERING_LOG.md).

## Executed compiler and CPU evidence

At `a1d4f56`, local Debug passed 95 checks and all seven Linux CI jobs passed.
The CUDA targets compiled for sm_86 and sm_89 and ran linked host-only checks.
The initial test-driver initializer compile error and correction are preserved
in the engineering log. That CI run contains no device execution. [CI record](validation/0013-linux-ci.json).

On December 1, source `f3bd663` passed the 18 smoke and 162 full reference
cases on L4 after storage passed its own gates. All three sanitizer modes,
physical arena preservation, and lifecycle checks passed. The online matrix
also compared both reference paths across its 168 D=32 cases.
[First hardware evidence](validation/0014-modal-l4.json).

## Limits and next experiment

No timings are claimed here. Contiguous calls upload all K/V; paged calls
reuse resident K/V. Timing those wrappers directly would conflate transport
with computation. A later benchmark must measure equivalent resident inputs
and separately report complete host-to-result work.

The [D=32 online-softmax variant](ONLINE_ATTENTION.md) retains this reference.
FP16/BF16, GQA, multiple page sizes, asynchronous
retirement, PyTorch SDPA comparisons, and real model integration are future
work. Retain this validated reference as the baseline for subsequent
optimized implementations. [Design decision](decisions/0013-attention-reference.md).

## Source map

- [CPU oracle](../src/reference/attention_reference.cpp) and [contract](../include/kvlab/attention_reference.hpp).
- [CUDA stages](../src/kernels/attention_reference.cu) and [wrapper](../include/kvlab/gpu_attention.hpp).
- [CPU witnesses](../tests/attention_reference_test.cpp) and [device matrix](../tests/cuda/attention_cuda_check.cu).
- [Evidence runner](../scripts/check_kv_cache_cuda.py) and [runner regression tests](../tests/python/test_kv_cuda_validation.py).
