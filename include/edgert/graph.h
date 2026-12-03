// graph.h - the in-memory intermediate representation (IR) of a model.
//
// A model is a directed acyclic graph:
//   * Values are the edges: named tensors with a dtype and shape. A value is
//     either a *constant* (weights, biases - its bytes live in `data`) or an
//     *activation* produced at run time by exactly one node (or fed in as a
//     graph input).
//   * Nodes are operators ("Conv", "Relu", ...) that read input values and
//     write output values. Nodes refer to values by integer index, never by
//     pointer, so the vectors can grow without invalidating anything.
//
// Optimisation passes (passes.h) rewrite this structure; the Session
// (session.h) turns it into an executable plan.
#pragma once

#include <map>
#include <string>
#include <variant>
#include <vector>

#include "edgert/tensor.h"

namespace edgert {

using AttrValue =
    std::variant<std::int64_t, float, std::vector<std::int64_t>, std::vector<float>, std::string>;

class Attributes {
 public:
  bool has(const std::string& k) const { return map_.count(k) != 0; }
  void set(const std::string& k, AttrValue v) { map_[k] = std::move(v); }
  void erase(const std::string& k) { map_.erase(k); }

  std::int64_t get_int(const std::string& k, std::int64_t def) const;
  float get_float(const std::string& k, float def) const;
  std::vector<std::int64_t> get_ints(const std::string& k, std::vector<std::int64_t> def) const;
  std::string get_string(const std::string& k, std::string def) const;

  const std::map<std::string, AttrValue>& items() const { return map_; }

 private:
  std::map<std::string, AttrValue> map_;  // ordered -> deterministic file output
};

struct Value {
  std::string name;
  DType dtype = DType::kFloat32;
  Shape shape;
  QuantParams quant;   // empty for float values
  bool constant = false;
  Tensor data;         // only for constants
};

struct Node {
  std::string op;
  std::string name;
  std::vector<int> inputs;   // value indices; -1 = optional input not provided
  std::vector<int> outputs;  // value indices
  Attributes attrs;
};

class Graph {
 public:
  std::vector<Value> values;
  std::vector<Node> nodes;
  std::vector<int> inputs;   // graph inputs (activations the user provides)
  std::vector<int> outputs;  // graph outputs

  int add_value(Value v);
  int add_constant(std::string name, Tensor data);
  int add_node(Node n);
  int find_value(const std::string& name) const;  // -1 if absent

  // producer[v] = node writing value v (or -1); consumers[v] = nodes reading v.
  std::vector<int> producers() const;
  std::vector<std::vector<int>> consumers() const;
  bool is_graph_output(int v) const;

  // Order nodes so every node comes after the producers of its inputs
  // (Kahn's algorithm). Throws if the graph has a cycle.
  void topological_sort();
  // Drop values no node or graph input/output refers to, and re-number.
  void remove_unused_values();
  // Sanity checks: indices in range, one producer per value, inputs defined.
  void validate() const;

  std::size_t constant_bytes() const;
  std::string summary() const;  // op histogram, for logs
};

}  // namespace edgert
