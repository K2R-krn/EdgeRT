// planner.h - static memory planning for activations.
//
// The problem: a network produces dozens of intermediate tensors, but each one
// is only needed from the step that writes it until the last step that reads
// it. Two tensors whose lifetimes never overlap can share the same bytes.
//
// We know every shape before running, so we solve this once, ahead of time:
// give every buffer an offset inside one big arena such that buffers that are
// alive at the same time never overlap. Then inference does zero mallocs.
//
// Finding the smallest arena is NP-hard (it is a 2-D bin-packing variant), so
// we use the greedy-by-size heuristic TensorFlow Lite uses: place the largest
// buffers first, each at the lowest offset that does not collide with an
// already-placed buffer whose lifetime overlaps.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace edgert {

struct BufferUse {
  std::size_t size = 0;  // bytes
  int first = 0;         // index of the step that writes it (inclusive)
  int last = 0;          // index of the last step that reads it (inclusive)
};

struct MemoryPlan {
  std::vector<std::size_t> offsets;  // one per buffer, 64-byte aligned
  std::size_t arena_bytes = 0;       // what we allocate
  std::size_t naive_bytes = 0;       // sum of all buffers (no sharing)
  std::size_t lower_bound = 0;       // max bytes simultaneously alive: no plan can beat this
};

MemoryPlan plan_memory(const std::vector<BufferUse>& buffers);

// Checks the invariant the whole design rests on; used by tests and debug builds.
bool plan_is_valid(const std::vector<BufferUse>& buffers, const MemoryPlan& plan);

}  // namespace edgert
