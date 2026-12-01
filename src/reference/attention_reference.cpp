#include "kvlab/attention_reference.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace kvlab {
namespace {
void check_values(const std::vector<float>& values) {
  for (const float value : values)
    if (!std::isfinite(value) || std::abs(value) > 16.0F)
      throw std::invalid_argument("Attention inputs must be finite with magnitude <= 16");
}
}  // namespace

std::size_t validate_attention_shape(std::size_t tokens, std::size_t heads,
                                     std::size_t head_dim) {
  if (tokens == 0 || tokens > 4096 || heads == 0 || heads > 32 ||
      head_dim == 0 || head_dim > 256)
    throw std::invalid_argument("Unsupported attention shape");
  return heads * head_dim;  // The checked limits also bound every scratch allocation.
}

void validate_attention_online_shape(std::size_t tokens, std::size_t heads, std::size_t head_dim) {
  validate_attention_shape(tokens, heads, head_dim);
  if (head_dim != 32) throw std::invalid_argument("Online attention requires head_dim=32");
}

void validate_attention_query(const std::vector<float>& query, std::size_t tokens,
                              std::size_t heads, std::size_t head_dim) {
  if (query.size() != validate_attention_shape(tokens, heads, head_dim))
    throw std::invalid_argument("Attention query size differs from heads * head_dim");
  check_values(query);
}

std::size_t validate_attention_inputs(const std::vector<float>& query, const KvValues& kv,
                                     std::size_t heads, std::size_t head_dim) {
  const auto token_elements = validate_attention_shape(1, heads, head_dim);
  if (kv.keys.size() != kv.values.size() || kv.keys.size() % token_elements != 0)
    throw std::invalid_argument("Attention requires matching whole-token K/V");
  const auto tokens = kv.keys.size() / token_elements;
  validate_attention_query(query, tokens, heads, head_dim);
  check_values(kv.keys);
  check_values(kv.values);
  return tokens;
}

AttentionOracle attention_reference(const std::vector<float>& query, const KvValues& kv,
                                     std::size_t heads, std::size_t head_dim) {
  const auto tokens = validate_attention_inputs(query, kv, heads, head_dim);
  AttentionOracle result{std::vector<double>(query.size()), std::vector<double>(heads)};
  std::vector<double> scores(tokens);
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  for (std::size_t head = 0; head < heads; ++head) {
    for (std::size_t token = 0; token < tokens; ++token) {
      double dot = 0.0;
      for (std::size_t channel = 0; channel < head_dim; ++channel) {
        const auto column = head * head_dim + channel;
        dot += static_cast<double>(query[column]) * kv.keys[token * query.size() + column];
      }
      scores[token] = dot * scale;
    }
    const double maximum = *std::max_element(scores.begin(), scores.end());
    double denominator = 0.0;
    for (double& score : scores) {
      score = std::exp(score - maximum);
      denominator += score;
    }
    result.logsumexp[head] = maximum + std::log(denominator);
    for (std::size_t channel = 0; channel < head_dim; ++channel) {
      const auto column = head * head_dim + channel;
      double numerator = 0.0;
      for (std::size_t token = 0; token < tokens; ++token)
        numerator += scores[token] * static_cast<double>(kv.values[token * query.size() + column]);
      result.values[column] = numerator / denominator;
    }
  }
  return result;
}
}  // namespace kvlab
