# Fused paged attention with online softmax

`GpuAttention::decode_paged_online(request, query)` adds a one-kernel FP32
paged decoder for head dimension 32. The existing three-stage paged and
contiguous references remain callable. All methods return output and
log-sum-exp and complete before returning. This is one query per request,
one synthetic layer, and equal query/KV head counts.

## Streaming equation

After consuming some tokens, keep these quantities relative to their maximum m:

```text
l = sum(exp(score[t] - m))
A[d] = sum(exp(score[t] - m) * V[t,d])
```

For a nonempty new tile:

```text
m_new = max(m, max(tile_scores))
alpha = exp(m - m_new)
w[t] = exp(tile_score[t] - m_new)
l = alpha * l + sum(w)
A[d] = alpha * A[d] + sum(w[t] * V[t,d])
m = m_new
```

Initialize m to negative infinity and l/A to zero. The first tile has a
finite maximum, so alpha is zero. At completion, output is A/l and LSE is
m+log(l). Positive lengths ensure at least one valid token; no all-invalid
tile is submitted. The rescaling is necessary for both l and A.
The [FlashAttention paper](https://arxiv.org/abs/2205.14135) develops tiled
attention and its memory-traffic rationale; this implementation is a small
single-query learning kernel with its own mapping and limits.

## Mapping, bounds, and ownership

A block contains one 32-lane warp for one head. Lane d holds Q[d] and A[d]
in registers. For each of up to 16 valid tokens, lanes load adjacent key
channels and reduce their products through warp shuffles. The tile's scores
and weights use two 16-float shared arrays. Invalid lanes contribute negative
infinity to maxima and zero to sums. All lanes participate in every shuffle
and barrier. Barriers publish scores, publish weights, and finish shared-buffer
reads before reuse. Every load translates the token through the real page
table; no contiguous gather is performed.

The public operation rejects D other than 32. Other bounds remain S=1..4096,
H=1..32, finite FP32 Q/K/V of magnitude at most 16, with the same K/V caller
precondition as the [reference](ATTENTION.md). The query sees every committed
token. The tile tail uses only valid tokens, independent of page capacity.
Hardware cases currently use P=4. No GQA, dtype dispatch, multi-request grid,
or tensor-core path is included.

The wrapper shares validation, uploads, synchronous stream completion,
exception drains, and cache poisoning with the reference. Invalid dimensions
are rejected before enqueue, and a subsequent supported reference call can
still succeed. No new device allocation occurs per decode. Host result/table
vectors can allocate. The pool and cache lifetime requirements are unchanged.

The fused launch removes full-context score/probability traffic from its own
execution. The common GpuAttention owner retains those arrays for the callable
reference: allocated device memory is unchanged. Its numerical accumulation
order differs from the reference's serial dot product, so both must compare
against the independent FP64 oracle. The per-coordinate test threshold remains
`1e-5 + 1e-4 * abs(expected)` for output and LSE.

## Tests and reproduction

Two added CPU tests establish the D=32 boundary and a two-tile rescaling
witness. Its first 16 tokens have score zero and V=2; the next 16 have
score sqrt(32)/4 and V=-1. With alpha=exp(-sqrt(32)/4), the expected output is
`(2*alpha-1)/(alpha+1)`. Omitting either rescaling factor changes it by more
than 0.1, far above the numerical threshold.

The online native mode compares contiguous reference, paged reference, and
fused output/LSE to the CPU oracle. It checks complete physical storage is
unchanged, uses shuffled pages, and reuses the serialized lifecycle scenario
at D=32. A D=31 candidate call must fail without breaking reference decoding.

Smoke has 32 cases: S in `{1,4,5,16,17,33,65}` at H=1 plus S=17/H=3,
all with four patterns. Full has 168 cases: H in `{1,3,32}` and S in
`{1,3,4,5,9,15,16,17,31,32,33,65,129,4096}`, each with varying, equal,
sharp, and rescaling patterns. The rescaling pattern cycles tile key values
`{0,.25,.5,-.25,.75}` and distinct values, so the maximum rises, stays fixed,
and rises again. The 65-token case ends in a one-token tile.

```sh
# Compile and run linked host checks without launching CUDA work.
python3 scripts/check_kv_cache_cuda.py --host-only --online --cuda-arch 89 \
  --output artifacts/online-host-001

# Existing GPU host: storage -> reference attention -> online attention.
python3 scripts/check_kv_cache_cuda.py --run-gpu --online --cuda-arch 89 \
  --output artifacts/online-gpu-001 --max-seconds 600

# Published clean revision, one bounded Modal session.
KVLAB_ONLINE_REVISION="$(git rev-parse HEAD)" \
  modal run infra/modal/native_check.py::main --output artifacts/modal-online-001
```

Use fresh output paths and only one candidate environment variable. `--online`
implies `--attention`. Each component must pass smoke, memcheck, racecheck,
synccheck, and full checks before the next component starts. The report labels
the online mode separately, requires its complete unique matrix and lifecycle,
and rechecks source/binary hashes. Eight CPU runner tests include malformed
reports and failures that must prevent later GPU stages. Synthetic report
fixtures provide runner evidence only.

## Executed validation — December 1, 2026

Source `f3bd663` passed 97 local Debug checks and all seven Linux jobs,
including 98 combined ASan/UBSan checks and both CUDA compilation targets.
The online kernel compiled with 34 registers/thread, 128 bytes static shared
memory, and no spills. [Compiler evidence](validation/0014-linux-ci.json).

One L4 session passed the dependency gates and then the online matrix:

| Component | Smoke cases | Full cases | Device sanitizers |
|---|---:|---:|---|
| Storage | 2 | 6 | memcheck, racecheck, synccheck passed |
| Three-stage reference | 18 | 162 | All three passed |
| Online D=32 | 32 | 168 | All three passed |

All lifecycle and unchanged-arena checks passed. The online full matrix's
maximum absolute output error was 2.68276e-5 and maximum LSE error was
2.47841e-5. Every coordinate satisfied the declared absolute-plus-relative
threshold. These maxima summarize this specific matrix, not arbitrary input
accuracy. [Hardware summary](validation/0014-modal-l4.json) ·
[All full-case records](validation/0014-native-cases.jsonl).

The app stopped with zero active containers after its single call. Its
25.09-second execution includes native compilation and validation. It is
not an attention latency measurement. [Infrastructure receipt](BUDGET.md).

## Experimental question and limits

The hypothesis is that removing two launches and intermediate score/probability
traffic may help some shapes. One warp per head and serial token traversal can
also limit throughput. There is no attention timing result in this increment.
A follow-up must compare both paged kernels with the same resident inputs,
cache state, completion boundary, warmup, and alternating sample order.
The current wrappers include host allocation, table/query upload, and output
copy, so their wall time cannot be called kernel-only latency.

[Implementation](../src/kernels/attention_online.cu) ·
[Owner and dispatch](../src/kernels/attention_reference.cu) ·
[Decision](decisions/0014-online-attention.md) ·
[Engineering evidence](ENGINEERING_LOG.md).
