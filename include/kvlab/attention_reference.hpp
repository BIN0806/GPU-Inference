#pragma once

#include "kvlab/kv_layout.hpp"

namespace kvlab {

// One FP32 query [head, channel], K/V [token, head, channel].
// Matching query/KV heads, 1..32 heads, 1..256 channels, 1..4096 valid tokens.
// Inputs are finite and |value| <= 16. Every committed token is visible.
std::size_t validate_attention_shape(std::size_t tokens, std::size_t heads,
                                     std::size_t head_dim);
// Same bounds, restricted to D=32 for the first online-softmax kernel.
void validate_attention_online_shape(std::size_t tokens, std::size_t heads, std::size_t head_dim);
void validate_attention_query(const std::vector<float>& query, std::size_t tokens,
                              std::size_t heads, std::size_t head_dim);
// Validates all host Q/K/V values and returns the context length.
std::size_t validate_attention_inputs(const std::vector<float>& query, const KvValues& kv,
                                     std::size_t heads, std::size_t head_dim);

struct AttentionOracle {
  std::vector<double> values;     // [head, channel]
  std::vector<double> logsumexp;  // [head]
};

// Independent dense FP64 equation using already-quantized float inputs.
AttentionOracle attention_reference(const std::vector<float>& query, const KvValues& kv,
                                     std::size_t heads, std::size_t head_dim);
}  // namespace kvlab
