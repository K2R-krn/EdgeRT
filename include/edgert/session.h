// session.h - load a model once, run it many times.
//
// Constructing a Session does all the expensive work up front:
//   1. optimise the graph (passes.h)
//   2. plan activation memory (planner.h) and allocate ONE arena
//   3. pick a kernel for every node and pre-pack its weights
// After that, run() performs no heap allocation at all: it copies the inputs
// into the arena, executes the kernels in order and copies the outputs out.
//
// The same Session class runs float32 graphs and int8 graphs produced by
// quantize_model() (quantizer.h) - kernels are chosen by tensor dtype.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "edgert/graph.h"
#include "edgert/passes.h"
#include "edgert/planner.h"

namespace edgert {

struct SessionOptions {
  int num_threads = 1;
  bool optimize = true;
};

struct NodeProfile {
  std::string name, op, kernel;
  double total_us = 0;
  std::int64_t calls = 0;
};

// Called after every node with its output tensors (calibration uses this).
using Observer = std::function<void(int node_index, const Node& node,
                                    const std::vector<const Tensor*>& outputs)>;

class Session {
 public:
  explicit Session(Graph graph, SessionOptions options = {});
  static Session from_file(const std::string& path, SessionOptions options = {});
  ~Session();
  Session(Session&&) noexcept;
  Session& operator=(Session&&) noexcept;

  // Inputs are float32 in the model's input shapes; outputs are float32 copies.
  std::vector<Tensor> run(const std::vector<Tensor>& inputs);

  const Graph& graph() const;
  const PassReport& pass_report() const;
  const MemoryPlan& memory_plan() const;
  std::vector<Shape> input_shapes() const;

  void set_observer(Observer observer);
  void enable_profiling(bool on);
  std::vector<NodeProfile> profile() const;
  std::string describe() const;  // human-readable plan: kernels and memory

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace edgert
