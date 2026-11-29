#pragma once

#include "kvlab/request_state.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kvlab {

// One layer of FP32 storage. K and V have separate, identically shaped arenas.
// Physical order is [page, token within page, KV head, channel].
class KvLayout {
 public:
  KvLayout(std::size_t pages, std::size_t page_tokens,
           std::size_t heads, std::size_t head_dim);

  std::size_t pages() const noexcept { return pages_; }
  std::size_t page_tokens() const noexcept { return page_tokens_; }
  std::size_t heads() const noexcept { return heads_; }
  std::size_t head_dim() const noexcept { return head_dim_; }
  std::size_t token_elements() const noexcept { return token_elements_; }
  std::size_t token_capacity() const noexcept { return token_capacity_; }
  std::size_t arena_elements() const noexcept { return arena_elements_; }
  std::size_t arena_bytes() const noexcept { return arena_elements_ * sizeof(float); }
  std::size_t total_bytes() const noexcept { return 2 * arena_bytes(); }
  // Independent CPU address oracle. Throws out_of_range for invalid coordinates.
  std::size_t element_offset(std::size_t page, std::size_t token,
                            std::size_t head, std::size_t channel) const;

 private:
  std::size_t pages_, page_tokens_, heads_, head_dim_;
  std::size_t token_elements_, token_capacity_, arena_elements_;
};

// Snapshot of all reserved pages. Validates pool identity and live generations.
// IDs convey no ownership. Keep the request unchanged through their device use.
std::vector<std::int32_t> kv_page_table(const RequestState& request, const PagePool& pool);

struct KvValues {
  // Packed [token, KV head, channel], with identical K and V sizes.
  std::vector<float> keys;
  std::vector<float> values;
};

}  // namespace kvlab
