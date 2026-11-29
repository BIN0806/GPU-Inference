#include "kvlab/kv_layout.hpp"

#include <limits>
#include <stdexcept>

namespace kvlab {
namespace {
std::size_t product(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::length_error("KV dimensions overflow addressable storage");
  return a * b;
}
}  // namespace

KvLayout::KvLayout(std::size_t pages, std::size_t page_tokens,
                   std::size_t heads, std::size_t head_dim)
    : pages_(pages), page_tokens_(page_tokens), heads_(heads), head_dim_(head_dim) {
  if (page_tokens == 0 || heads == 0 || head_dim == 0)
    throw std::invalid_argument("KV page size, heads, and head dimension must be positive");
  if (pages > PagePool::max_capacity())
    throw std::length_error("KV page IDs must fit signed int32");
  token_elements_ = product(heads, head_dim);
  token_capacity_ = product(pages, page_tokens);
  arena_elements_ = product(token_capacity_, token_elements_);
  // Bound both arenas together, including the element size.
  product(arena_elements_, 2 * sizeof(float));
}

std::size_t KvLayout::element_offset(std::size_t page, std::size_t token,
                                    std::size_t head, std::size_t channel) const {
  if (page >= pages_ || token >= page_tokens_ || head >= heads_ || channel >= head_dim_)
    throw std::out_of_range("KV coordinate outside the arena");
  const auto page_stride = page_tokens_ * token_elements_;
  return page * page_stride + token * token_elements_ + head * head_dim_ + channel;
}

std::vector<std::int32_t> kv_page_table(const RequestState& request, const PagePool& pool) {
  if (!request.belongs_to(pool))
    throw std::invalid_argument("KV request belongs to a different pool");
  std::vector<std::int32_t> result(request.page_count());
  for (std::size_t i = 0; i < result.size(); ++i) {
    const auto handle = request.page_handle(i);
    if (!handle || !pool.inspect(*handle))
      throw std::logic_error("KV table contains an invalid generation");
    result[i] = static_cast<std::int32_t>(handle->id);
  }
  return result;
}
}  // namespace kvlab
