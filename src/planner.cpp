#include "edgert/planner.h"

#include <algorithm>
#include <numeric>

#include "edgert/common.h"

namespace edgert {

namespace {
bool lifetimes_overlap(const BufferUse& a, const BufferUse& b) {
  return a.first <= b.last && b.first <= a.last;
}
}  // namespace

MemoryPlan plan_memory(const std::vector<BufferUse>& buffers) {
  const std::size_t n = buffers.size();
  MemoryPlan plan;
  plan.offsets.assign(n, 0);

  // Largest first: big buffers are the hardest to fit, small ones fill the gaps.
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return buffers[a].size > buffers[b].size; });

  struct Placed {
    std::size_t offset, end;
  };
  std::vector<std::size_t> placed_ids;
  for (std::size_t id : order) {
    const std::size_t size = align_up(buffers[id].size);
    plan.naive_bytes += size;
    // Collect the already-placed buffers that are alive at the same time...
    std::vector<Placed> conflicts;
    for (std::size_t other : placed_ids)
      if (lifetimes_overlap(buffers[id], buffers[other]))
        conflicts.push_back({plan.offsets[other], plan.offsets[other] + align_up(buffers[other].size)});
    std::sort(conflicts.begin(), conflicts.end(),
              [](const Placed& a, const Placed& b) { return a.offset < b.offset; });
    // ...and slide up through them until we find a gap big enough.
    std::size_t candidate = 0;
    for (const Placed& c : conflicts) {
      if (candidate + size <= c.offset) break;  // fits in the gap below c
      candidate = std::max(candidate, c.end);
    }
    plan.offsets[id] = candidate;
    plan.arena_bytes = std::max(plan.arena_bytes, candidate + size);
    placed_ids.push_back(id);
  }

  // Lower bound: at each step, sum the sizes of everything alive.
  int max_step = 0;
  for (const auto& b : buffers) max_step = std::max(max_step, b.last);
  for (int t = 0; t <= max_step; ++t) {
    std::size_t live = 0;
    for (const auto& b : buffers)
      if (b.first <= t && t <= b.last) live += align_up(b.size);
    plan.lower_bound = std::max(plan.lower_bound, live);
  }
  return plan;
}

bool plan_is_valid(const std::vector<BufferUse>& buffers, const MemoryPlan& plan) {
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (plan.offsets[i] % kAlignment != 0) return false;
    if (plan.offsets[i] + buffers[i].size > plan.arena_bytes) return false;
    for (std::size_t j = i + 1; j < buffers.size(); ++j) {
      if (!lifetimes_overlap(buffers[i], buffers[j])) continue;
      const bool disjoint = plan.offsets[i] + buffers[i].size <= plan.offsets[j] ||
                            plan.offsets[j] + buffers[j].size <= plan.offsets[i];
      if (!disjoint && buffers[i].size > 0 && buffers[j].size > 0) return false;
    }
  }
  return true;
}

}  // namespace edgert
