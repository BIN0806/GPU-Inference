#include "attention_online.cuh"
#include <math_constants.h>

namespace kvlab::detail {
namespace {
constexpr unsigned kDim = 32, kTile = 16, kMask = 0xffffffffU;

__device__ float warp_sum(float x) {
  for (int offset = 16; offset > 0; offset /= 2)
    x = __fadd_rn(x, __shfl_down_sync(kMask, x, offset));
  return __shfl_sync(kMask, x, 0);
}
__device__ float warp_max(float x) {
  for (int offset = 16; offset > 0; offset /= 2)
    x = fmaxf(x, __shfl_down_sync(kMask, x, offset));
  return __shfl_sync(kMask, x, 0);
}
__device__ std::size_t address(const std::int32_t* table, std::size_t token,
                               std::size_t head, std::size_t heads, std::size_t page_tokens) {
  const auto physical = static_cast<std::size_t>(table[token / page_tokens]) * page_tokens
                        + token % page_tokens;
  return (physical * heads + head) * kDim;
}

// One warp/CTA per head; lane d owns Q[d] and the unnormalized output A[d].
// K/V channel loads are coalesced. Tokens within each tile are traversed serially.
__global__ void attention_online(const float* query, const float* keys, const float* values,
                                 const std::int32_t* table, float* output, float* logsumexp,
                                 std::size_t tokens, std::size_t heads, std::size_t page_tokens) {
  __shared__ float scores[kTile], weights[kTile];
  const unsigned lane = threadIdx.x;
  const auto head = static_cast<std::size_t>(blockIdx.x);
  const float q = query[head * kDim + lane];
  float maximum = -CUDART_INF_F, denominator = 0.0F, accumulator = 0.0F;
  for (std::size_t first = 0; first < tokens; first += kTile) {
    const unsigned count = static_cast<unsigned>(tokens - first < kTile ? tokens - first : kTile);
    for (unsigned t = 0; t < count; ++t) {
      const auto base = address(table, first + t, head, heads, page_tokens);
      const float score = warp_sum(__fmul_rn(q, keys[base + lane])) / sqrtf(static_cast<float>(kDim));
      if (lane == 0) scores[t] = score;
    }
    __syncthreads();  // Publish every valid score before any lane reads its slot.
    const float tile_max = warp_max(lane < count ? scores[lane] : -CUDART_INF_F);
    const float next_max = fmaxf(maximum, tile_max);
    const float alpha = expf(maximum - next_max);  // First nonempty tile gives alpha=0.
    const float weight = lane < count ? expf(scores[lane] - next_max) : 0.0F;
    const float tile_sum = warp_sum(weight);
    if (lane < count) weights[lane] = weight;
    __syncthreads();  // Every channel consumes all valid tile weights below.
    denominator = __fadd_rn(__fmul_rn(alpha, denominator), tile_sum);
    accumulator = __fmul_rn(alpha, accumulator);
    for (unsigned t = 0; t < count; ++t) {
      const auto base = address(table, first + t, head, heads, page_tokens);
      accumulator = __fadd_rn(accumulator, __fmul_rn(weights[t], values[base + lane]));
    }
    maximum = next_max;
    __syncthreads();  // Finish all reads before reusing scores/weights for the next tile.
  }
  output[head * kDim + lane] = accumulator / denominator;
  if (lane == 0) logsumexp[head] = maximum + logf(denominator);
}
}  // namespace

cudaError_t launch_attention_online(const float* query, const float* keys, const float* values,
                                    const std::int32_t* table, float* output, float* logsumexp,
                                    std::size_t tokens, std::size_t heads,
                                    std::size_t page_tokens, cudaStream_t stream) {
  attention_online<<<static_cast<unsigned>(heads), kDim, 0, stream>>>(
      query, keys, values, table, output, logsumexp, tokens, heads, page_tokens);
  return cudaGetLastError();
}
}  // namespace kvlab::detail
