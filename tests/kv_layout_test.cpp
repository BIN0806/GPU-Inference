#include "kvlab/kv_layout.hpp"
#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

namespace {
TEST(KvLayout, MatchesIndependentPhysicalEnumeration) {
  kvlab::KvLayout layout(8, 4, 3, 7);
  std::size_t flat = 0;
  for (std::size_t page = 0; page < 8; ++page)
    for (std::size_t token = 0; token < 4; ++token)
      for (std::size_t head = 0; head < 3; ++head)
        for (std::size_t channel = 0; channel < 7; ++channel)
          EXPECT_EQ(layout.element_offset(page, token, head, channel), flat++);
  EXPECT_EQ(layout.arena_elements(), flat);
  EXPECT_EQ(layout.arena_bytes(), flat * sizeof(float));
  EXPECT_EQ(layout.total_bytes(), 2 * flat * sizeof(float));
}

TEST(KvLayout, RejectsEachOutOfBoundsCoordinate) {
  kvlab::KvLayout layout(8, 4, 3, 7);
  EXPECT_THROW(layout.element_offset(8, 0, 0, 0), std::out_of_range);
  EXPECT_THROW(layout.element_offset(0, 4, 0, 0), std::out_of_range);
  EXPECT_THROW(layout.element_offset(0, 0, 3, 0), std::out_of_range);
  EXPECT_THROW(layout.element_offset(0, 0, 0, 7), std::out_of_range);
}

TEST(KvLayout, ChecksShapeAndWideProductsBeforeAllocation) {
  const auto max = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW((kvlab::KvLayout(1, 0, 1, 1)), std::invalid_argument);
  EXPECT_THROW((kvlab::KvLayout(1, 4, 0, 1)), std::invalid_argument);
  EXPECT_THROW((kvlab::KvLayout(1, 4, 1, 0)), std::invalid_argument);
  EXPECT_THROW((kvlab::KvLayout(kvlab::PagePool::max_capacity() + 1, 4, 1, 1)),
               std::length_error);
  EXPECT_THROW((kvlab::KvLayout(1, 1, max, 2)), std::length_error);
  EXPECT_THROW((kvlab::KvLayout(2, max, 1, 1)), std::length_error);
  EXPECT_THROW((kvlab::KvLayout(1, 1, 1, max / 4)), std::length_error);
}

TEST(KvLayout, ZeroPagesHaveZeroBytesAndNoValidCoordinate) {
  kvlab::KvLayout empty(0, 4, 2, 33);
  EXPECT_EQ(empty.total_bytes(), 0);
  EXPECT_THROW(empty.element_offset(0, 0, 0, 0), std::out_of_range);
}

TEST(KvTable, PreservesShuffledAllocatorMapping) {
  kvlab::PagePool pool(8, 4);
  std::vector<kvlab::PageLease> held;
  for (int i = 0; i < 8; ++i) held.push_back(std::move(*kvlab::PageLease::try_allocate(pool)));
  held[2].reset();
  held[7].reset();
  kvlab::RequestState request(pool);
  ASSERT_EQ(request.reserve_for_length(6), kvlab::RequestStatus::Ok);
  const auto table = kvlab::kv_page_table(request, pool);
  ASSERT_EQ(table, (std::vector<std::int32_t>{7, 2}));
  kvlab::KvLayout layout(8, 4, 3, 7);
  // Logical token 5, head 2, channel 6 is physical page 2, slot 1.
  EXPECT_EQ(layout.element_offset(table[5 / 4], 5 % 4, 2, 6), 209);
  EXPECT_EQ(request.length(), 0);  // Reservation exposes addresses without publishing data.
}

TEST(KvTable, SharesSealedPrefixAndRejectsWrongPool) {
  kvlab::PagePool pool(4, 4), other(4, 4);
  kvlab::RequestState source(pool), child(pool), wrong(other);
  ASSERT_EQ(source.reserve_for_length(5), kvlab::RequestStatus::Ok);
  ASSERT_EQ(source.commit_length(5), kvlab::RequestStatus::Ok);
  ASSERT_EQ(child.share_prefix_from(source, 1), kvlab::RequestStatus::Ok);
  EXPECT_EQ(kvlab::kv_page_table(child, pool)[0], kvlab::kv_page_table(source, pool)[0]);
  EXPECT_THROW(kvlab::kv_page_table(wrong, pool), std::invalid_argument);
  kvlab::RequestState moved(std::move(source));
  EXPECT_THROW(kvlab::kv_page_table(source, pool), std::invalid_argument);
}
}  // namespace
