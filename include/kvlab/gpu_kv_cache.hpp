#pragma once

#include "kvlab/kv_layout.hpp"
#include <cuda_runtime_api.h>

namespace kvlab {

// Serialized FP32 cache bound to one pool and the construction device.
// Pool outlives this cache and every request. Use one cache per pool. Materialize
// request data through append here before sharing or reading it.
// Successful public transfers finish on the private stream before returning. The caller
// may then mutate/release requests. Single-threaded; no concurrent pool mutation.
class GpuKvCache {
 public:
  GpuKvCache(PagePool& pool, std::size_t heads, std::size_t head_dim,
             std::size_t max_request_tokens);
  ~GpuKvCache() noexcept;
  GpuKvCache(const GpuKvCache&) = delete;
  GpuKvCache& operator=(const GpuKvCache&) = delete;

  const KvLayout& layout() const noexcept { return layout_; }
  // Append packed [token, head, channel] K/V with equal, whole-token sizes.
  // Metadata OOM returns PoolExhausted. Shape/pool errors throw invalid_argument.
  // Reserve -> upload -> scatter -> complete -> commit. Failure preserves length,
  // but an acquired reservation can remain. CUDA errors poison this cache and
  // throw runtime_error after a best-effort drain. Discard the cache on error.
  RequestStatus append(RequestState& request, const KvValues& input);
  // Returns exactly the committed tokens in contiguous logical order.
  KvValues gather(const RequestState& request);
  // Diagnostic copy of both complete physical arenas, including unused slots.
  // Fresh arenas contain the float bit pattern 0xffffffff. Reuse keeps old bytes.
  KvValues snapshot();

 private:
  friend class GpuAttention;  // Shares this owner's private stream and bounded K/V scratch.
  void ensure_device() const;
  void check(cudaError_t status);
  void cleanup() noexcept;
  PagePool& pool_;
  KvLayout layout_;
  std::size_t max_tokens_;
  int device_ = -1;
  bool healthy_ = true;
  cudaStream_t stream_ = nullptr;
  float *keys_ = nullptr, *values_ = nullptr, *transfer_keys_ = nullptr, *transfer_values_ = nullptr;
  std::int32_t* table_ = nullptr;
};

}  // namespace kvlab
