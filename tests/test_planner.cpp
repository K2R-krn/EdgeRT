#include <gtest/gtest.h>

#include <random>

#include "edgert/planner.h"

using namespace edgert;

TEST(Planner, ChainReusesMemory) {
  // A simple chain a -> b -> c -> d: each buffer is only alive for two steps,
  // so a and c can share memory, as can b and d.
  std::vector<BufferUse> bufs = {{1024, 0, 1}, {1024, 1, 2}, {1024, 2, 3}, {1024, 3, 4}};
  MemoryPlan p = plan_memory(bufs);
  EXPECT_TRUE(plan_is_valid(bufs, p));
  EXPECT_EQ(p.naive_bytes, 4096u);
  EXPECT_EQ(p.arena_bytes, 2048u);
  EXPECT_EQ(p.lower_bound, 2048u);  // optimal here
}

TEST(Planner, OverlappingLifetimesNeverShare) {
  std::vector<BufferUse> bufs = {{100, 0, 5}, {100, 2, 3}};
  MemoryPlan p = plan_memory(bufs);
  EXPECT_TRUE(plan_is_valid(bufs, p));
  EXPECT_NE(p.offsets[0], p.offsets[1]);
}

TEST(Planner, SmallBufferFillsGapLeftByLargeOnes) {
  // Two big buffers alive at different times, and a small one alive alongside
  // the second: it must go after the second, and the arena is big + small.
  std::vector<BufferUse> bufs = {{4096, 0, 1}, {4096, 2, 3}, {64, 3, 3}};
  MemoryPlan p = plan_memory(bufs);
  EXPECT_TRUE(plan_is_valid(bufs, p));
  EXPECT_EQ(p.arena_bytes, 4096u + 64u);
}

TEST(Planner, RandomGraphsAreAlwaysValidAndBounded) {
  std::mt19937 rng(123);
  for (int trial = 0; trial < 200; ++trial) {
    std::vector<BufferUse> bufs;
    const int n = 1 + static_cast<int>(rng() % 40);
    for (int i = 0; i < n; ++i) {
      const int first = static_cast<int>(rng() % 30);
      bufs.push_back({1 + rng() % 100000, first, first + static_cast<int>(rng() % 6)});
    }
    MemoryPlan p = plan_memory(bufs);
    ASSERT_TRUE(plan_is_valid(bufs, p)) << "trial " << trial;
    ASSERT_GE(p.arena_bytes, p.lower_bound);
    ASSERT_LE(p.arena_bytes, p.naive_bytes);
  }
}
