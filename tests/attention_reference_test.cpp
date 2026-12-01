#include "kvlab/attention_reference.hpp"
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
TEST(AttentionReference, OneTokenReturnsEachHeadsValue) {
  const kvlab::KvValues kv{{1, 2, 3, 4, 5, 6}, {6, 5, 4, 3, 2, 1}};
  const auto out = kvlab::attention_reference({1, 0, -1, 2, 1, 0}, kv, 2, 3);
  EXPECT_EQ(out.values, (std::vector<double>{6, 5, 4, 3, 2, 1}));
  EXPECT_NEAR(out.logsumexp[0], -2 / std::sqrt(3.0), 1e-12);
  EXPECT_NEAR(out.logsumexp[1], 13 / std::sqrt(3.0), 1e-12);
}

TEST(AttentionReference, EqualScoresAverageAllValidTokens) {
  const kvlab::KvValues kv{{1, 2, 3, 4, 5, 6}, {2, 4, 6, 8, 10, 12}};
  const auto out = kvlab::attention_reference({0, 0}, kv, 1, 2);
  EXPECT_DOUBLE_EQ(out.values[0], 6);
  EXPECT_DOUBLE_EQ(out.values[1], 8);
  EXPECT_NEAR(out.logsumexp[0], std::log(3.0), 1e-12);
}

TEST(AttentionReference, UsesInverseSquareRootOfHeadDimension) {
  const kvlab::KvValues kv{{0, 0, 0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 2, 4, 6, 8}};
  const auto out = kvlab::attention_reference({2, 0, 0, 0}, kv, 1, 4);
  const double probability = std::exp(1.0) / (1.0 + std::exp(1.0));
  for (int i = 0; i < 4; ++i) EXPECT_NEAR(out.values[i], 2 * (i + 1) * probability, 1e-12);
  EXPECT_NEAR(out.logsumexp[0], std::log1p(std::exp(1.0)), 1e-12);
}

TEST(AttentionReference, LargePositiveScoresRemainFinite) {
  kvlab::KvValues kv{std::vector<float>(32, 15), std::vector<float>(32, -3)};
  for (int i = 0; i < 16; ++i) { kv.keys[i] = 16; kv.values[i] = 7; }
  const auto out = kvlab::attention_reference(std::vector<float>(16, 16), kv, 1, 16);
  for (double value : out.values) EXPECT_NEAR(value, 7, 1e-12);
  EXPECT_NEAR(out.logsumexp[0], 1024, 1e-12);
}

TEST(AttentionReference, CommonScoreShiftPreservesProbabilities) {
  const auto a = kvlab::attention_reference({1}, {{1, 2}, {3, 7}}, 1, 1);
  const auto b = kvlab::attention_reference({1}, {{11, 12}, {3, 7}}, 1, 1);
  EXPECT_DOUBLE_EQ(a.values[0], b.values[0]);
  EXPECT_NEAR(b.logsumexp[0] - a.logsumexp[0], 10, 1e-12);
}

TEST(AttentionReference, RejectsEmptyContextBadShapesAndValues) {
  EXPECT_THROW(kvlab::attention_reference({1}, {{}, {}}, 1, 1), std::invalid_argument);
  EXPECT_THROW(kvlab::attention_reference({1}, {{1}, {}}, 1, 1), std::invalid_argument);
  EXPECT_THROW(kvlab::attention_reference({1}, {{1, 2}, {1, 2}}, 1, 2), std::invalid_argument);
  EXPECT_THROW(kvlab::validate_attention_shape(4097, 1, 1), std::invalid_argument);
  EXPECT_THROW(kvlab::validate_attention_shape(1, 33, 1), std::invalid_argument);
  EXPECT_THROW(kvlab::validate_attention_shape(1, 1, 257), std::invalid_argument);
  EXPECT_THROW(kvlab::validate_attention_shape(1, 0, 1), std::invalid_argument);
  EXPECT_THROW(kvlab::validate_attention_shape(1, 1, 0), std::invalid_argument);
  EXPECT_EQ(kvlab::validate_attention_shape(4096, 32, 256), 8192);
  for (float bad : {17.0F, std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_THROW(kvlab::attention_reference({bad}, {{1}, {1}}, 1, 1), std::invalid_argument);
    EXPECT_THROW(kvlab::attention_reference({1}, {{bad}, {1}}, 1, 1), std::invalid_argument);
    EXPECT_THROW(kvlab::attention_reference({1}, {{1}, {bad}}, 1, 1), std::invalid_argument);
  }
}
TEST(AttentionReference, MovingMaximumRequiresBothRescalingFactors) {
  // Two complete 16-token tiles. The later tile has higher scores and different V.
  kvlab::KvValues kv{std::vector<float>(32 * 32, 0), std::vector<float>(32 * 32, 2)};
  for (std::size_t i = 16 * 32; i < kv.keys.size(); ++i) {
    kv.keys[i] = 0.25F;
    kv.values[i] = -1.0F;
  }
  const auto out = kvlab::attention_reference(std::vector<float>(32, 1), kv, 1, 32);
  const double maximum = std::sqrt(32.0) / 4;
  const double alpha = std::exp(-maximum);
  const double expected = (2 * alpha - 1) / (alpha + 1);
  for (auto value : out.values) EXPECT_NEAR(value, expected, 1e-12);
  EXPECT_NEAR(out.logsumexp[0], maximum + std::log(16 * (alpha + 1)), 1e-12);
  EXPECT_GT(std::abs(1 / (alpha + 1) - expected), 0.1); // Missing numerator rescale.
  EXPECT_GT(std::abs((2 * alpha - 1) / 2 - expected), 0.1); // Missing denominator rescale.
}

TEST(AttentionReference, OnlineVariantRejectsUnsupportedDimensions) {
  EXPECT_NO_THROW(kvlab::validate_attention_online_shape(4096, 32, 32));
  for (auto dim : {1, 31, 33, 128})
    EXPECT_THROW(kvlab::validate_attention_online_shape(17, 1, dim), std::invalid_argument);
  EXPECT_THROW(kvlab::validate_attention_online_shape(0, 1, 32), std::invalid_argument);
  EXPECT_THROW(kvlab::validate_attention_online_shape(4097, 1, 32), std::invalid_argument);
  EXPECT_THROW(kvlab::validate_attention_online_shape(17, 33, 32), std::invalid_argument);
}
}  // namespace
