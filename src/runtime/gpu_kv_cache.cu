#include "kvlab/gpu_kv_cache.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace kvlab {
namespace {
constexpr unsigned kThreads = 128;

template <bool Scatter>
__global__ void transfer_kv(float* keys, float* values, float* packed_keys,
                           float* packed_values, const std::int32_t* table,
                           std::size_t first_token, std::size_t elements,
                           std::size_t page_tokens, std::size_t token_elements) {
  const auto step = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elements; i += step) {
    const auto token = first_token + i / token_elements;
    const auto page = static_cast<std::size_t>(table[token / page_tokens]);
    const auto physical = (page * page_tokens + token % page_tokens) * token_elements
                          + i % token_elements;
    if constexpr (Scatter) {
      keys[physical] = packed_keys[i];
      values[physical] = packed_values[i];
    } else {
      packed_keys[i] = keys[physical];
      packed_values[i] = values[physical];
    }
  }
}

unsigned grid(std::size_t elements) {
  return static_cast<unsigned>(std::min<std::size_t>(
      elements / kThreads + (elements % kThreads != 0), 65535));
}
}  // namespace

GpuKvCache::GpuKvCache(PagePool& pool, std::size_t heads, std::size_t head_dim,
                       std::size_t max_request_tokens)
    : pool_(pool), layout_(pool.stats().capacity, pool.tokens_per_page(), heads, head_dim),
      max_tokens_(max_request_tokens) {
  if (max_tokens_ == 0 || max_tokens_ > layout_.token_capacity())
    throw std::invalid_argument("KV transfer capacity must fit the pool");
  // Construction binds the device and allocates persistent arenas and scratch.
  try {
    check(cudaGetDevice(&device_));
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    check(cudaMalloc(reinterpret_cast<void**>(&keys_), layout_.arena_bytes()));
    check(cudaMalloc(reinterpret_cast<void**>(&values_), layout_.arena_bytes()));
    const auto transfer_bytes = max_tokens_ * layout_.token_elements() * sizeof(float);
    check(cudaMalloc(reinterpret_cast<void**>(&transfer_keys_), transfer_bytes));
    check(cudaMalloc(reinterpret_cast<void**>(&transfer_values_), transfer_bytes));
    check(cudaMalloc(reinterpret_cast<void**>(&table_), layout_.pages() * sizeof(std::int32_t)));
    check(cudaMemsetAsync(keys_, 0xff, layout_.arena_bytes(), stream_));
    check(cudaMemsetAsync(values_, 0xff, layout_.arena_bytes(), stream_));
    check(cudaStreamSynchronize(stream_));
  } catch (...) {
    cleanup();
    throw;
  }
}

void GpuKvCache::check(cudaError_t status) {
  if (status != cudaSuccess) {
    healthy_ = false;
    throw std::runtime_error(std::string("KV CUDA failure: ") + cudaGetErrorString(status));
  }
}

void GpuKvCache::ensure_device() const {
  if (!healthy_) throw std::runtime_error("KV cache is unusable after a CUDA failure");
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != device_)
    throw std::runtime_error("KV cache requires its construction device");
}

void GpuKvCache::cleanup() noexcept {
  // Also handles partially constructed objects. A fatal context error can prevent
  // cleanup; normal transfer failures are observed at the public completion point.
  int previous = -1;
  cudaGetDevice(&previous);
  if (device_ >= 0) cudaSetDevice(device_);
  if (stream_) cudaStreamSynchronize(stream_);
  if (table_) cudaFree(table_);
  if (transfer_values_) cudaFree(transfer_values_);
  if (transfer_keys_) cudaFree(transfer_keys_);
  if (values_) cudaFree(values_);
  if (keys_) cudaFree(keys_);
  if (stream_) cudaStreamDestroy(stream_);
  if (previous >= 0 && previous != device_) cudaSetDevice(previous);
}

GpuKvCache::~GpuKvCache() noexcept { cleanup(); }

RequestStatus GpuKvCache::append(RequestState& request, const KvValues& input) {
  ensure_device();
  if (!request.belongs_to(pool_))
    throw std::invalid_argument("KV request belongs to a different pool");
  if (input.keys.size() != input.values.size() ||
      input.keys.size() % layout_.token_elements() != 0)
    throw std::invalid_argument("KV append requires matching whole-token buffers");
  const auto count = input.keys.size() / layout_.token_elements();
  if (request.length() > max_tokens_ || count > max_tokens_ - request.length())
    throw std::invalid_argument("KV append exceeds request transfer capacity");
  if (count == 0) return RequestStatus::Ok;
  const auto first = request.length();
  const auto target = first + count;
  const auto status = request.reserve_for_length(target);
  if (status != RequestStatus::Ok) return status;
  const auto table = kv_page_table(request, pool_);
  const auto last_page = (target - 1) / layout_.page_tokens();
  for (auto i = first / layout_.page_tokens(); i <= last_page; ++i) {
    const auto info = pool_.inspect(*request.page_handle(i));
    if (!info || !info->writable()) return RequestStatus::NotWritable;
  }
  try {
    check(cudaMemcpyAsync(table_, table.data(), table.size() * sizeof(table[0]),
                          cudaMemcpyHostToDevice, stream_));
    const auto bytes = input.keys.size() * sizeof(float);
    check(cudaMemcpyAsync(transfer_keys_, input.keys.data(), bytes, cudaMemcpyHostToDevice, stream_));
    check(cudaMemcpyAsync(transfer_values_, input.values.data(), bytes, cudaMemcpyHostToDevice, stream_));
    transfer_kv<true><<<grid(input.keys.size()), kThreads, 0, stream_>>>(
        keys_, values_, transfer_keys_, transfer_values_, table_, first,
        input.keys.size(), layout_.page_tokens(), layout_.token_elements());
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream_));
  } catch (...) {
    // table and input storage remain alive during this drain.
    cudaStreamSynchronize(stream_);
    throw;
  }
  // Single-threaded pool access plus writable preflight guarantees commit success.
  const auto committed = request.commit_length(target);
  if (committed != RequestStatus::Ok) {
    healthy_ = false;
    throw std::logic_error("KV commit failed after completed payload transfer");
  }
  return committed;
}

KvValues GpuKvCache::gather(const RequestState& request) {
  ensure_device();
  if (!request.belongs_to(pool_) || request.length() > max_tokens_)
    throw std::invalid_argument("KV gather requires a bounded request from this pool");
  const auto count = request.length() * layout_.token_elements();
  KvValues output{std::vector<float>(count), std::vector<float>(count)};
  if (count == 0) return output;
  const auto table = kv_page_table(request, pool_);
  try {
    check(cudaMemcpyAsync(table_, table.data(), table.size() * sizeof(table[0]),
                          cudaMemcpyHostToDevice, stream_));
    transfer_kv<false><<<grid(count), kThreads, 0, stream_>>>(
        keys_, values_, transfer_keys_, transfer_values_, table_, 0, count,
        layout_.page_tokens(), layout_.token_elements());
    check(cudaGetLastError());
    check(cudaMemcpyAsync(output.keys.data(), transfer_keys_, count * sizeof(float),
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaMemcpyAsync(output.values.data(), transfer_values_, count * sizeof(float),
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
  } catch (...) {
    cudaStreamSynchronize(stream_);
    throw;
  }
  return output;
}

KvValues GpuKvCache::snapshot() {
  ensure_device();
  KvValues output{std::vector<float>(layout_.arena_elements()),
                  std::vector<float>(layout_.arena_elements())};
  try {
    check(cudaMemcpyAsync(output.keys.data(), keys_, layout_.arena_bytes(),
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaMemcpyAsync(output.values.data(), values_, layout_.arena_bytes(),
                          cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
  } catch (...) {
    cudaStreamSynchronize(stream_);
    throw;
  }
  return output;
}
}  // namespace kvlab
