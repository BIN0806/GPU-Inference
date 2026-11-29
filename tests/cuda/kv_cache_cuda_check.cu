#include "kvlab/gpu_kv_cache.hpp"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void ok(kvlab::RequestStatus status) {
  require(status == kvlab::RequestStatus::Ok, "request operation failed");
}
template <typename F> void invalid(F call) {
  try { call(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("invalid argument accepted");
}
void equal(const kvlab::KvValues& actual, const kvlab::KvValues& expected) {
  require(actual.keys.size() == expected.keys.size() &&
          actual.values.size() == expected.values.size(), "KV output sizes differ");
  const auto bytes = actual.keys.size() * sizeof(float);
  if (bytes) {
    require(std::memcmp(actual.keys.data(), expected.keys.data(), bytes) == 0, "K bits differ");
    require(std::memcmp(actual.values.data(), expected.values.data(), bytes) == 0, "V bits differ");
  }
}

kvlab::KvValues values(int owner, std::size_t start, std::size_t count,
                       std::size_t heads, std::size_t dim) {
  kvlab::KvValues result;
  for (auto token = start; token < start + count; ++token)
    for (std::size_t head = 0; head < heads; ++head)
      for (std::size_t channel = 0; channel < dim; ++channel) {
        const float code = static_cast<float>(owner * 100000 + token * 1000 + head * 200 + channel);
        result.keys.push_back(code);
        result.values.push_back(-2.0F * code);
      }
  return result;
}

void host_checks() {
  kvlab::KvLayout layout(8, 4, 2, 3);
  require(layout.element_offset(2, 1, 1, 2) == 59, "host address witness failed");
  kvlab::PagePool pool(8, 4);
  invalid([&] { kvlab::GpuKvCache cache(pool, 0, 3, 8); });
  invalid([&] { kvlab::GpuKvCache cache(pool, 2, 3, 0); });
  invalid([&] { kvlab::GpuKvCache cache(pool, 2, 3, 33); });
  std::cout << "{\"host_checks\":\"passed\",\"device_execution\":false}\n";
}

void scenario(std::size_t heads, std::size_t dim) {
  std::cerr << "KV scenario H=" << heads << " D=" << dim << '\n';
  constexpr std::size_t page_tokens = 4;
  kvlab::PagePool pool(8, page_tokens);
  kvlab::GpuKvCache cache(pool, heads, dim, 8);
  const auto& layout = cache.layout();
  kvlab::KvValues physical{std::vector<float>(layout.arena_elements()),
                          std::vector<float>(layout.arena_elements())};
  std::memset(physical.keys.data(), 0xff, layout.arena_bytes());
  std::memset(physical.values.data(), 0xff, layout.arena_bytes());
  equal(cache.snapshot(), physical);

  std::vector<kvlab::PageLease> held;
  for (int i = 0; i < 8; ++i) held.push_back(std::move(*kvlab::PageLease::try_allocate(pool)));
  held[2].reset();
  held[7].reset();
  kvlab::RequestState a(pool), b(pool), child(pool);
  kvlab::KvValues expected_a, expected_b, expected_child;
  std::size_t appends = 0;
  const auto verify = [&] {
    equal(cache.snapshot(), physical);  // Every untouched physical slot is checked too.
    equal(cache.gather(a), expected_a);
    equal(cache.gather(b), expected_b);
    equal(cache.gather(child), expected_child);
    pool.validate_invariants();
    a.validate_invariants(); b.validate_invariants(); child.validate_invariants();
  };
  const auto append = [&](kvlab::RequestState& request, kvlab::KvValues& expected,
                          int owner, std::size_t count) {
    const auto first = request.length();
    auto input = values(owner, first, count, heads, dim);
    ok(cache.append(request, input));
    require(request.length() == first + count, "append did not publish length");
    std::size_t source = 0;
    for (auto token = first; token < first + count; ++token) {
      const auto page = request.page_handle(token / page_tokens);
      require(page.has_value(), "missing allocator page");
      for (std::size_t head = 0; head < heads; ++head)
        for (std::size_t channel = 0; channel < dim; ++channel) {
          const auto dest = layout.element_offset(page->id, token % page_tokens, head, channel);
          physical.keys[dest] = input.keys[source];
          physical.values[dest] = input.values[source++];
        }
    }
    expected.keys.insert(expected.keys.end(), input.keys.begin(), input.keys.end());
    expected.values.insert(expected.values.end(), input.values.begin(), input.values.end());
    ++appends;
    verify();
  };

  verify(); // Empty gather.
  append(a, expected_a, 1, 3); // P-1.
  held[4].reset();
  append(b, expected_b, 2, 1);
  append(a, expected_a, 1, 1); // P, seals page.
  append(a, expected_a, 1, 1); // P+1, needs a second page.
  require(kvlab::kv_page_table(a, pool) == std::vector<std::int32_t>{7, 2}, "mapping was not shuffled");
  require(kvlab::kv_page_table(b, pool) == std::vector<std::int32_t>{4}, "requests overlapped");
  ok(child.share_prefix_from(a, 1));
  const auto prefix_elements = page_tokens * layout.token_elements();
  expected_child.keys.assign(expected_a.keys.begin(), expected_a.keys.begin() + prefix_elements);
  expected_child.values.assign(expected_a.values.begin(), expected_a.values.begin() + prefix_elements);
  verify();
  held[5].reset();
  append(child, expected_child, 3, 1); // Shared full page, independent tail.
  append(b, expected_b, 2, 3); // Complete B's first page.
  const auto before_oom = kvlab::kv_page_table(b, pool);
  require(cache.append(b, values(2, b.length(), 1, heads, dim)) == kvlab::RequestStatus::PoolExhausted,
          "pool exhaustion was not reported");
  require(b.length() == 4 && kvlab::kv_page_table(b, pool) == before_oom, "OOM changed request");
  verify();

  const auto retired_tail = *a.page_handle(1);
  a.reset(); expected_a = {};
  verify(); // Child retains the prefix.
  append(b, expected_b, 2, 1); // Reuse A's tail after synchronous completion.
  const auto recycled = *b.page_handle(1);
  require(recycled.id == retired_tail.id && recycled.generation != retired_tail.generation,
          "physical tail was not recycled with a new generation");

  kvlab::PagePool other(8, 4);
  kvlab::RequestState foreign(other);
  invalid([&] { cache.append(foreign, {}); });
  invalid([&] { cache.gather(foreign); });
  invalid([&] { cache.append(b, {{1.0F}, {}}); });
  invalid([&] { cache.append(b, values(2, 5, 4, heads, dim)); });
  if (layout.token_elements() > 1)
    invalid([&] { cache.append(b, {{1.0F}, {2.0F}}); });
  ok(cache.append(b, {}));
  verify();

  // Release shared ownership and prove a fresh request cannot read the old tail.
  child.reset(); expected_child = {};
  append(a, expected_a, 4, 5); // One upload scatters across two recycled pages.
  verify();
  a.reset(); b.reset(); child.reset(); held.clear();
  pool.validate_invariants();
  require(pool.stats().free_pages == 8, "teardown leaked pages");
  std::cout << "{\"heads\":" << heads << ",\"head_dim\":" << dim
            << ",\"page_tokens\":4,\"appends\":" << appends
            << ",\"bitwise_equal\":true,\"recovered_pages\":8}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode != "--host-only" && mode != "--smoke" && mode != "--full") {
      std::cerr << "usage: kv_cache_cuda_check --host-only|--smoke|--full\n";
      return 2;
    }
    host_checks();
    if (mode == "--host-only") return 0;
    scenario(1, 3);
    scenario(2, 33);
    if (mode == "--full") {
      scenario(1, 1); scenario(3, 7); scenario(2, 128); scenario(4, 129);
    }
    std::cout << "{\"status\":\"passed\",\"device_execution\":true,\"cases\":"
              << (mode == "--full" ? 6 : 2) << "}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "KV validation failed: " << error.what() << '\n';
    return 1;
  }
}
