#include "edgert/graph.h"

#include <queue>
#include <sstream>

namespace edgert {

std::int64_t Attributes::get_int(const std::string& k, std::int64_t def) const {
  auto it = map_.find(k);
  if (it == map_.end()) return def;
  if (auto* p = std::get_if<std::int64_t>(&it->second)) return *p;
  EDGERT_CHECK(false, "attribute '" << k << "' is not an int");
}

float Attributes::get_float(const std::string& k, float def) const {
  auto it = map_.find(k);
  if (it == map_.end()) return def;
  if (auto* p = std::get_if<float>(&it->second)) return *p;
  if (auto* p = std::get_if<std::int64_t>(&it->second)) return static_cast<float>(*p);
  EDGERT_CHECK(false, "attribute '" << k << "' is not a float");
}

std::vector<std::int64_t> Attributes::get_ints(const std::string& k,
                                               std::vector<std::int64_t> def) const {
  auto it = map_.find(k);
  if (it == map_.end()) return def;
  if (auto* p = std::get_if<std::vector<std::int64_t>>(&it->second)) return *p;
  EDGERT_CHECK(false, "attribute '" << k << "' is not an int list");
}

std::string Attributes::get_string(const std::string& k, std::string def) const {
  auto it = map_.find(k);
  if (it == map_.end()) return def;
  if (auto* p = std::get_if<std::string>(&it->second)) return *p;
  EDGERT_CHECK(false, "attribute '" << k << "' is not a string");
}

int Graph::add_value(Value v) {
  values.push_back(std::move(v));
  return static_cast<int>(values.size()) - 1;
}

int Graph::add_constant(std::string name, Tensor data) {
  Value v;
  v.name = std::move(name);
  v.dtype = data.dtype();
  v.shape = data.shape();
  v.constant = true;
  v.data = std::move(data);
  return add_value(std::move(v));
}

int Graph::add_node(Node n) {
  nodes.push_back(std::move(n));
  return static_cast<int>(nodes.size()) - 1;
}

int Graph::find_value(const std::string& name) const {
  for (std::size_t i = 0; i < values.size(); ++i)
    if (values[i].name == name) return static_cast<int>(i);
  return -1;
}

std::vector<int> Graph::producers() const {
  std::vector<int> prod(values.size(), -1);
  for (std::size_t n = 0; n < nodes.size(); ++n)
    for (int o : nodes[n].outputs) prod[o] = static_cast<int>(n);
  return prod;
}

std::vector<std::vector<int>> Graph::consumers() const {
  std::vector<std::vector<int>> cons(values.size());
  for (std::size_t n = 0; n < nodes.size(); ++n)
    for (int i : nodes[n].inputs)
      if (i >= 0) cons[i].push_back(static_cast<int>(n));
  return cons;
}

bool Graph::is_graph_output(int v) const {
  for (int o : outputs)
    if (o == v) return true;
  return false;
}

void Graph::topological_sort() {
  const auto prod = producers();
  std::vector<int> indegree(nodes.size(), 0);
  std::vector<std::vector<int>> next(nodes.size());
  for (std::size_t n = 0; n < nodes.size(); ++n)
    for (int i : nodes[n].inputs)
      if (i >= 0 && prod[i] >= 0) {
        ++indegree[n];
        next[prod[i]].push_back(static_cast<int>(n));
      }
  // A min-heap keeps the original order among "ready" nodes, so a graph that is
  // already sorted comes out unchanged (stable, deterministic).
  std::priority_queue<int, std::vector<int>, std::greater<>> ready;
  for (std::size_t n = 0; n < nodes.size(); ++n)
    if (indegree[n] == 0) ready.push(static_cast<int>(n));
  std::vector<Node> sorted;
  sorted.reserve(nodes.size());
  while (!ready.empty()) {
    int n = ready.top();
    ready.pop();
    sorted.push_back(std::move(nodes[n]));
    for (int m : next[n])
      if (--indegree[m] == 0) ready.push(m);
  }
  EDGERT_CHECK(sorted.size() == nodes.size(), "graph contains a cycle");
  nodes = std::move(sorted);
}

void Graph::remove_unused_values() {
  std::vector<bool> used(values.size(), false);
  for (const auto& n : nodes) {
    for (int i : n.inputs)
      if (i >= 0) used[i] = true;
    for (int o : n.outputs) used[o] = true;
  }
  for (int i : inputs) used[i] = true;
  for (int o : outputs) used[o] = true;

  std::vector<int> remap(values.size(), -1);
  std::vector<Value> kept;
  for (std::size_t v = 0; v < values.size(); ++v)
    if (used[v]) {
      remap[v] = static_cast<int>(kept.size());
      kept.push_back(std::move(values[v]));
    }
  values = std::move(kept);
  auto fix = [&](std::vector<int>& ids) {
    for (int& i : ids)
      if (i >= 0) i = remap[i];
  };
  for (auto& n : nodes) {
    fix(n.inputs);
    fix(n.outputs);
  }
  fix(inputs);
  fix(outputs);
}

void Graph::validate() const {
  const int nv = static_cast<int>(values.size());
  std::vector<int> writers(values.size(), 0);
  for (int i : inputs) {
    EDGERT_CHECK(i >= 0 && i < nv, "graph input index out of range");
    ++writers[i];
  }
  for (const auto& n : nodes) {
    for (int i : n.inputs) EDGERT_CHECK(i >= -1 && i < nv, n.name << ": bad input index " << i);
    for (int o : n.outputs) {
      EDGERT_CHECK(o >= 0 && o < nv, n.name << ": bad output index " << o);
      EDGERT_CHECK(!values[o].constant, n.name << " writes to constant " << values[o].name);
      ++writers[o];
    }
  }
  for (int v = 0; v < nv; ++v) {
    if (values[v].constant) {
      EDGERT_CHECK(values[v].data.defined(), "constant " << values[v].name << " has no data");
      continue;
    }
    EDGERT_CHECK(writers[v] <= 1, "value " << values[v].name << " has " << writers[v]
                                           << " producers");
  }
  for (int o : outputs) EDGERT_CHECK(o >= 0 && o < nv, "graph output index out of range");
}

std::size_t Graph::constant_bytes() const {
  std::size_t b = 0;
  for (const auto& v : values)
    if (v.constant) b += v.data.nbytes();
  return b;
}

std::string Graph::summary() const {
  std::map<std::string, int> hist;
  for (const auto& n : nodes) ++hist[n.op];
  std::ostringstream oss;
  oss << nodes.size() << " nodes (";
  bool first = true;
  for (const auto& [op, count] : hist) {
    oss << (first ? "" : ", ") << op << " x" << count;
    first = false;
  }
  oss << "), " << values.size() << " values, " << constant_bytes() / 1024 << " KiB of weights";
  return oss.str();
}

}  // namespace edgert
