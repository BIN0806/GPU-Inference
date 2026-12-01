#include "kvlab/gpu_attention.hpp"
#include "attention_online.cuh"

#include <math_constants.h>
#include <cmath>
#include <stdexcept>

namespace kvlab {
namespace {
constexpr unsigned kThreads = 128;
struct DeviceAttention {
  const float *query, *keys, *values;
  const std::int32_t* table;  // Null selects contiguous [token, head, channel].
  float *scores, *probabilities, *output, *logsumexp;
  std::size_t tokens, heads, dim, page_tokens;
};

__device__ std::size_t kv_base(const DeviceAttention& a, std::size_t token, std::size_t head) {
  const auto physical = a.table
      ? static_cast<std::size_t>(a.table[token / a.page_tokens]) * a.page_tokens + token % a.page_tokens
      : token;
  return (physical * a.heads + head) * a.dim;
}

__global__ void attention_scores(DeviceAttention a) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= a.heads * a.tokens) return;
  const auto head = i / a.tokens, token = i % a.tokens;
  const auto base = kv_base(a, token, head);
  float dot = 0.0F;
  for (std::size_t channel = 0; channel < a.dim; ++channel)
    dot = __fadd_rn(dot, __fmul_rn(a.query[head * a.dim + channel], a.keys[base + channel]));
  a.scores[i] = dot / sqrtf(static_cast<float>(a.dim));
}

__global__ void attention_softmax(DeviceAttention a) {
  __shared__ float partial[kThreads];
  const auto base = static_cast<std::size_t>(blockIdx.x) * a.tokens;
  float maximum = -CUDART_INF_F;
  for (std::size_t token = threadIdx.x; token < a.tokens; token += kThreads)
    maximum = fmaxf(maximum, a.scores[base + token]);
  partial[threadIdx.x] = maximum;
  __syncthreads();
  for (unsigned offset = kThreads / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset)
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + offset]);
    __syncthreads();
  }
  maximum = partial[0];
  // Every lane must read the maximum before lane zero reuses partial[0].
  __syncthreads();
  float sum = 0.0F;
  for (std::size_t token = threadIdx.x; token < a.tokens; token += kThreads) {
    const float p = expf(a.scores[base + token] - maximum);
    a.probabilities[base + token] = p;
    sum = __fadd_rn(sum, p);
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned offset = kThreads / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset)
      partial[threadIdx.x] = __fadd_rn(partial[threadIdx.x], partial[threadIdx.x + offset]);
    __syncthreads();
  }
  const float denominator = partial[0];
  for (std::size_t token = threadIdx.x; token < a.tokens; token += kThreads)
    a.probabilities[base + token] /= denominator;
  if (threadIdx.x == 0)
    a.logsumexp[blockIdx.x] = maximum + logf(denominator);
}

__global__ void attention_values(DeviceAttention a) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= a.heads * a.dim) return;
  const auto head = i / a.dim, channel = i % a.dim;
  float sum = 0.0F;
  for (std::size_t token = 0; token < a.tokens; ++token)
    sum = __fadd_rn(sum, __fmul_rn(a.probabilities[head * a.tokens + token],
                                  a.values[kv_base(a, token, head) + channel]));
  a.output[i] = sum;
}

unsigned grid(std::size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }
}  // namespace

GpuAttention::GpuAttention(GpuKvCache& cache) : cache_(cache) {
  const auto& layout = cache_.layout_;
  validate_attention_shape(cache_.max_tokens_, layout.heads(), layout.head_dim());
  cache_.ensure_device();
  try {
    const auto vector_bytes = layout.token_elements() * sizeof(float);
    const auto score_bytes = cache_.max_tokens_ * layout.heads() * sizeof(float);
    cache_.check(cudaMalloc(reinterpret_cast<void**>(&query_), vector_bytes));
    cache_.check(cudaMalloc(reinterpret_cast<void**>(&output_), vector_bytes));
    cache_.check(cudaMalloc(reinterpret_cast<void**>(&scores_), score_bytes));
    cache_.check(cudaMalloc(reinterpret_cast<void**>(&probabilities_), score_bytes));
    cache_.check(cudaMalloc(reinterpret_cast<void**>(&logsumexp_), layout.heads() * sizeof(float)));
  } catch (...) {
    cleanup();
    throw;
  }
}

void GpuAttention::cleanup() noexcept {
  int previous = -1;
  cudaGetDevice(&previous);
  cudaSetDevice(cache_.device_);
  cudaStreamSynchronize(cache_.stream_);
  if (logsumexp_) cudaFree(logsumexp_);
  if (probabilities_) cudaFree(probabilities_);
  if (scores_) cudaFree(scores_);
  if (output_) cudaFree(output_);
  if (query_) cudaFree(query_);
  if (previous >= 0 && previous != cache_.device_) cudaSetDevice(previous);
}
GpuAttention::~GpuAttention() noexcept { cleanup(); }

void GpuAttention::execute(std::size_t tokens, bool paged, AttentionOutput& output, bool online) {
  const auto& l = cache_.layout_;
  DeviceAttention a{query_, paged ? cache_.keys_ : cache_.transfer_keys_,
                    paged ? cache_.values_ : cache_.transfer_values_, paged ? cache_.table_ : nullptr,
                    scores_, probabilities_, output_, logsumexp_,
                    tokens, l.heads(), l.head_dim(), l.page_tokens()};
  if (online) {
    cache_.check(detail::launch_attention_online(query_, cache_.keys_, cache_.values_, cache_.table_,
        output_, logsumexp_, tokens, l.heads(), l.page_tokens(), cache_.stream_));
  } else {
    attention_scores<<<grid(l.heads() * tokens), kThreads, 0, cache_.stream_>>>(a);
    cache_.check(cudaGetLastError());
    attention_softmax<<<static_cast<unsigned>(l.heads()), kThreads, 0, cache_.stream_>>>(a);
    cache_.check(cudaGetLastError());
    attention_values<<<grid(l.token_elements()), kThreads, 0, cache_.stream_>>>(a);
    cache_.check(cudaGetLastError());
  }
  cache_.check(cudaMemcpyAsync(output.values.data(), output_, output.values.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, cache_.stream_));
  cache_.check(cudaMemcpyAsync(output.logsumexp.data(), logsumexp_, l.heads() * sizeof(float),
                               cudaMemcpyDeviceToHost, cache_.stream_));
  cache_.check(cudaStreamSynchronize(cache_.stream_));
}

AttentionOutput GpuAttention::decode_paged(const RequestState& request,
                                          const std::vector<float>& query) {
  return decode_paged_impl(request, query, false);
}

AttentionOutput GpuAttention::decode_paged_online(const RequestState& request,
                                                 const std::vector<float>& query) {
  return decode_paged_impl(request, query, true);
}

AttentionOutput GpuAttention::decode_paged_impl(const RequestState& request,
                                               const std::vector<float>& query, bool online) {
  cache_.ensure_device();
  const auto& l = cache_.layout_;
  if (!request.belongs_to(cache_.pool_) || request.length() > cache_.max_tokens_)
    throw std::invalid_argument("Paged attention requires a bounded request from this cache");
  validate_attention_query(query, request.length(), l.heads(), l.head_dim());
  if (online) validate_attention_online_shape(request.length(), l.heads(), l.head_dim());
  const auto table = kv_page_table(request, cache_.pool_);
  AttentionOutput output{std::vector<float>(query.size()), std::vector<float>(l.heads())};
  try {
    cache_.check(cudaMemcpyAsync(cache_.table_, table.data(), table.size() * sizeof(table[0]),
                                 cudaMemcpyHostToDevice, cache_.stream_));
    cache_.check(cudaMemcpyAsync(query_, query.data(), query.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, cache_.stream_));
    execute(request.length(), true, output, online);
  } catch (...) {
    cudaStreamSynchronize(cache_.stream_);
    throw;
  }
  return output;
}

AttentionOutput GpuAttention::decode_contiguous(const KvValues& kv,
                                               const std::vector<float>& query) {
  cache_.ensure_device();
  const auto& l = cache_.layout_;
  const auto tokens = validate_attention_inputs(query, kv, l.heads(), l.head_dim());
  if (tokens > cache_.max_tokens_)
    throw std::invalid_argument("Contiguous attention exceeds cache transfer capacity");
  AttentionOutput output{std::vector<float>(query.size()), std::vector<float>(l.heads())};
  try {
    cache_.check(cudaMemcpyAsync(cache_.transfer_keys_, kv.keys.data(), kv.keys.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, cache_.stream_));
    cache_.check(cudaMemcpyAsync(cache_.transfer_values_, kv.values.data(), kv.values.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, cache_.stream_));
    cache_.check(cudaMemcpyAsync(query_, query.data(), query.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, cache_.stream_));
    execute(tokens, false, output);
  } catch (...) {
    cudaStreamSynchronize(cache_.stream_);
    throw;
  }
  return output;
}
}  // namespace kvlab
