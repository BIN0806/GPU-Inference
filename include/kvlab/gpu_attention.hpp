#pragma once

#include "kvlab/attention_reference.hpp"
#include "kvlab/gpu_kv_cache.hpp"

namespace kvlab {
struct AttentionOutput {
  std::vector<float> values;
  std::vector<float> logsumexp;
};

// Serialized single-query, single-layer FP32 attention. The cache must outlive
// this object. All calls share the cache's device/stream and finish before return.
// One CPU thread controls both objects and their requests.
class GpuAttention {
 public:
  explicit GpuAttention(GpuKvCache& cache);
  ~GpuAttention() noexcept;
  GpuAttention(const GpuAttention&) = delete;
  GpuAttention& operator=(const GpuAttention&) = delete;

  // Reads committed K/V directly through the request's physical page table.
  // Cached K/V must satisfy the attention finite/magnitude contract. They are
  // caller-validated at materialization; the GPU path does not scan them.
  AttentionOutput decode_paged(const RequestState& request, const std::vector<float>& query);
  // Opt-in tiled online softmax, D=32 only. Same numerical/lifetime contract.
  AttentionOutput decode_paged_online(const RequestState& request, const std::vector<float>& query);
  // Independent contiguous baseline with caller-supplied logical K/V.
  AttentionOutput decode_contiguous(const KvValues& kv, const std::vector<float>& query);

 private:
  AttentionOutput decode_paged_impl(const RequestState& request, const std::vector<float>& query, bool online);
  void execute(std::size_t tokens, bool paged, AttentionOutput& output, bool online = false);
  void cleanup() noexcept;
  GpuKvCache& cache_;
  float *query_ = nullptr, *scores_ = nullptr, *probabilities_ = nullptr;
  float *output_ = nullptr, *logsumexp_ = nullptr;
};
}  // namespace kvlab
