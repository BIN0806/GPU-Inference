#include "kvlab/gpu_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
void require(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
void append(kvlab::GpuKvCache& cache, kvlab::RequestState& request, const kvlab::KvValues& kv) {
  require(cache.append(request, kv) == kvlab::RequestStatus::Ok, "KV append failed");
}
template <typename F> void invalid(F call) {
  try { call(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("invalid attention input accepted");
}

double error(const std::vector<float>& actual, const std::vector<double>& expected) {
  require(actual.size() == expected.size(), "attention output size differs");
  double maximum = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double difference = std::abs(static_cast<double>(actual[i]) - expected[i]);
    if (!std::isfinite(actual[i]) || difference > 1e-5 + 1e-4 * std::abs(expected[i]))
      throw std::runtime_error("attention error exceeds tolerance at coordinate " + std::to_string(i) +
                               ": actual=" + std::to_string(actual[i]) +
                               ", expected=" + std::to_string(expected[i]));
    maximum = std::max(maximum, difference);
  }
  return maximum;
}

std::vector<float> query(std::size_t heads, std::size_t dim, const std::string& pattern) {
  std::vector<float> q(heads * dim);
  for (std::size_t i = 0; i < q.size(); ++i)
    q[i] = pattern == "equal" ? 0 : pattern == "sharp" ? 16 : (static_cast<int>(i % 11) - 5) / 8.0F;
  return q;
}

kvlab::KvValues data(std::size_t tokens, std::size_t heads, std::size_t dim,
                     const std::string& pattern, int seed = 0) {
  kvlab::KvValues kv;
  for (std::size_t t = 0; t < tokens; ++t)
    for (std::size_t h = 0; h < heads; ++h)
      for (std::size_t d = 0; d < dim; ++d) {
        const int k = static_cast<int>((t * 7 + h * 3 + d * 5 + seed) % 17);
        const int v = static_cast<int>((t * 11 + h * 7 + d * 3 + seed) % 23);
        kv.keys.push_back(pattern == "sharp" ? (t + 1 == tokens ? 16.0F : 15.0F) : (k - 8) / 8.0F);
        kv.values.push_back((v - 11) / 16.0F);
      }
  return kv;
}

void unchanged(const kvlab::KvValues& a, const kvlab::KvValues& b) {
  require(a.keys.size() == b.keys.size() && a.values.size() == b.values.size(), "snapshot sizes differ");
  require(std::memcmp(a.keys.data(), b.keys.data(), a.keys.size() * sizeof(float)) == 0,
          "attention changed K storage");
  require(std::memcmp(a.values.data(), b.values.data(), a.values.size() * sizeof(float)) == 0,
          "attention changed V storage");
}

void host_checks() {
  const auto out = kvlab::attention_reference({0}, {{1, 2, 3}, {2, 4, 9}}, 1, 1);
  require(out.values[0] == 5 && std::abs(out.logsumexp[0] - std::log(3.0)) < 1e-12,
          "host attention witness failed");
  invalid([] { kvlab::attention_reference({0}, {{}, {}}, 1, 1); });
  std::cout << "{\"host_checks\":\"passed\",\"component\":\"attention\",\"device_execution\":false}\n";
}

void run_case(std::size_t tokens, std::size_t heads, std::size_t dim, const std::string& pattern) {
  std::cerr << "Attention S=" << tokens << " H=" << heads << " D=" << dim << " " << pattern << '\n';
  const auto page_count = (tokens + 3) / 4 + 3;
  kvlab::PagePool pool(page_count, 4);
  kvlab::GpuKvCache cache(pool, heads, dim, tokens);
  kvlab::GpuAttention attention(cache);
  std::vector<kvlab::PageLease> held;
  for (std::size_t i = 0; i < page_count; ++i)
    held.push_back(std::move(*kvlab::PageLease::try_allocate(pool)));
  std::vector<std::size_t> order(page_count - 1);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(13);
  std::shuffle(order.begin(), order.end(), rng);
  for (auto i : order) held[i].reset();
  held.back().reset(); // Force a nonzero first physical page even for a single token.
  kvlab::RequestState request(pool);
  const auto kv = data(tokens, heads, dim, pattern);
  const auto q = query(heads, dim, pattern);
  append(cache, request, kv);
  require(request.page_handle(0)->id != 0, "page table accidentally starts at physical zero");
  const auto before = cache.snapshot();
  const auto expected = kvlab::attention_reference(q, kv, heads, dim);
  const auto contiguous = attention.decode_contiguous(kv, q);
  const auto paged = attention.decode_paged(request, q);
  const auto ce = error(contiguous.values, expected.values), pe = error(paged.values, expected.values);
  const auto cl = error(contiguous.logsumexp, expected.logsumexp);
  const auto pl = error(paged.logsumexp, expected.logsumexp);
  unchanged(before, cache.snapshot());
  request.reset();
  require(pool.stats().free_pages == page_count, "attention case leaked request pages");
  std::cout << std::setprecision(17) << "{\"tokens\":" << tokens << ",\"heads\":" << heads
            << ",\"head_dim\":" << dim << ",\"pattern\":\"" << pattern
            << "\",\"contiguous_max_abs_error\":" << ce << ",\"paged_max_abs_error\":" << pe
            << ",\"contiguous_max_lse_error\":" << cl << ",\"paged_max_lse_error\":" << pl
            << ",\"storage_unchanged\":true}\n";
}

void lifecycle() {
  kvlab::PagePool pool(12, 4), other(12, 4);
  kvlab::GpuKvCache cache(pool, 2, 3, 9);
  kvlab::GpuAttention attention(cache);
  kvlab::RequestState source(pool), child(pool), fresh(pool), foreign(other);
  const auto q = query(2, 3, "varying");
  auto original = data(4, 2, 3, "varying");
  append(cache, source, original);
  require(child.share_prefix_from(source, 1) == kvlab::RequestStatus::Ok, "prefix retain failed");
  auto inherited = original;
  const auto grow = [&](kvlab::RequestState& r, kvlab::KvValues& logical, std::size_t n, int seed) {
    const auto suffix = data(n, 2, 3, "varying", seed);
    append(cache, r, suffix);
    logical.keys.insert(logical.keys.end(), suffix.keys.begin(), suffix.keys.end());
    logical.values.insert(logical.values.end(), suffix.values.begin(), suffix.values.end());
  };
  const auto verify = [&](const kvlab::RequestState& r, const kvlab::KvValues& logical) {
    const auto expected = kvlab::attention_reference(q, logical, 2, 3);
    const auto actual = attention.decode_paged(r, q);
    error(actual.values, expected.values);
    error(actual.logsumexp, expected.logsumexp);
  };
  verify(child, inherited); // Exactly one complete shared page.
  grow(source, original, 1, 1);
  grow(child, inherited, 5, 2);
  verify(source, original); verify(child, inherited); verify(source, original);
  const auto released = *source.page_handle(1);
  source.reset();
  const auto replacement = data(3, 2, 3, "varying", 3);
  append(cache, fresh, replacement);
  const auto reused = *fresh.page_handle(0);
  require(reused.id == released.id && reused.generation != released.generation,
          "attention lifecycle did not recycle the released tail");
  verify(fresh, replacement); verify(child, inherited);
  invalid([&] { attention.decode_paged(source, q); });
  invalid([&] { attention.decode_paged(foreign, q); });
  invalid([&] { attention.decode_paged(child, {}); });
  auto bad_q = q; bad_q[0] = std::numeric_limits<float>::quiet_NaN();
  invalid([&] { attention.decode_paged(child, bad_q); });
  invalid([&] { attention.decode_contiguous({{1}, {}}, q); });
  verify(child, inherited);
  child.reset(); fresh.reset();
  pool.validate_invariants();
  require(pool.stats().free_pages == 12, "attention lifecycle leaked pages");
  std::cout << "{\"lifecycle\":\"passed\",\"recovered_pages\":12}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode != "--host-only" && mode != "--smoke" && mode != "--full") {
      std::cerr << "usage: attention_cuda_check --host-only|--smoke|--full\n";
      return 2;
    }
    host_checks();
    if (mode == "--host-only") return 0;
    std::size_t cases = 0;
    const auto emit = [&](std::size_t s, std::size_t h, std::size_t d) {
      for (const char* pattern : {"varying", "equal", "sharp"}) {
        run_case(s, h, d, pattern);
        ++cases;
      }
    };
    if (mode == "--smoke") {
      for (auto tokens : {1, 3, 4, 5, 9}) emit(tokens, 1, 3);
      emit(5, 2, 33);
    } else {
      constexpr std::pair<int, int> shapes[] = {{1, 1}, {1, 3}, {2, 33}, {3, 129}, {1, 256}, {32, 3}};
      for (const auto& shape : shapes)
        for (auto tokens : {1, 3, 4, 5, 9, 127, 128, 129, 4096})
          emit(tokens, shape.first, shape.second);
    }
    lifecycle();
    std::cout << "{\"status\":\"passed\",\"component\":\"attention\",\"device_execution\":true,\"cases\":"
              << cases << "}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Attention correctness failed: " << error.what() << '\n';
    return 1;
  }
}
