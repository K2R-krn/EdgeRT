#include "edgert/quantizer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <sstream>

#include "edgert/quantize.h"
#include "edgert/session.h"

namespace edgert {

namespace {

struct Range {
  float min = std::numeric_limits<float>::infinity();
  float max = -std::numeric_limits<float>::infinity();
  void update(const Tensor& t) {
    const float* p = t.data<float>();
    for (std::int64_t i = 0; i < t.numel(); ++i) {
      min = std::min(min, p[i]);
      max = std::max(max, p[i]);
    }
  }
};

const std::set<std::string> kInt8Ops = {"Conv", "Gemm", "Add", "MaxPool", "GlobalAveragePool", "Clamp", "Reshape"};
// Ops whose output can reuse the input's quantisation exactly (no rescale needed).
const std::set<std::string> kPassThroughOps = {"MaxPool", "Reshape", "Clamp"};

QuantParams per_tensor(float min, float max) {
  QuantParams q;
  float s;
  std::int32_t z;
  choose_activation_qparams(min, max, &s, &z);
  q.scales = {s};
  q.zero_points = {z};
  return q;
}

// Symmetric per-output-channel int8 weights: w_q = round(w / s_c), s_c = max|w_c| / 127.
Tensor quantize_weights(const Tensor& w, QuantParams* q) {
  const auto OC = w.dim(0);
  const auto per = w.numel() / OC;
  Tensor out = Tensor::allocate(DType::kInt8, w.shape());
  q->scales.resize(static_cast<std::size_t>(OC));
  q->zero_points.assign(static_cast<std::size_t>(OC), 0);
  q->axis = 0;
  for (std::int64_t c = 0; c < OC; ++c) {
    const float* src = w.data<float>() + c * per;
    float amax = 0;
    for (std::int64_t i = 0; i < per; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float s = amax > 0 ? amax / 127.0f : 1.0f;
    q->scales[c] = s;
    for (std::int64_t i = 0; i < per; ++i)
      out.data<std::int8_t>()[c * per + i] = saturate_s8(static_cast<std::int32_t>(std::lround(src[i] / s)), -127, 127);
  }
  return out;
}

// int32 bias in the accumulator's scale s_x * s_w[c], so it can be added directly.
Tensor quantize_bias(const Tensor& b, float sx, const QuantParams& wq, QuantParams* q) {
  Tensor out = Tensor::allocate(DType::kInt32, b.shape());
  q->scales.resize(static_cast<std::size_t>(b.numel()));
  q->zero_points.assign(static_cast<std::size_t>(b.numel()), 0);
  q->axis = 0;
  for (std::int64_t c = 0; c < b.numel(); ++c) {
    const float s = sx * wq.scales[c];
    q->scales[c] = s;
    out.data<std::int32_t>()[c] = static_cast<std::int32_t>(std::lround(double(b.data<float>()[c]) / s));
  }
  return out;
}

}  // namespace

std::string QuantizeReport::str() const {
  std::ostringstream o;
  o << int8_nodes << " int8 nodes, " << float_nodes << " float nodes, " << quantize_nodes << " Quantize + "
    << dequantize_nodes << " Dequantize inserted; weights " << weight_bytes_before / 1024 << " KiB -> "
    << weight_bytes_after / 1024 << " KiB";
  return o.str();
}

Graph quantize_model(const Graph& graph, const std::vector<std::vector<Tensor>>& calibration_inputs,
                     QuantizeReport* report) {
  EDGERT_CHECK(!calibration_inputs.empty(), "quantisation needs at least one calibration input");

  // ---- 1. calibration: observe every activation's range
  std::vector<Range> ranges(graph.values.size());
  {
    Session s(graph, {1, /*optimize=*/false});
    s.set_observer([&](int, const Node& n, const std::vector<const Tensor*>& outs) {
      for (std::size_t i = 0; i < outs.size(); ++i)
        if (outs[i]->dtype() == DType::kFloat32) ranges[n.outputs[i]].update(*outs[i]);
    });
    for (const auto& inputs : calibration_inputs) {
      for (std::size_t i = 0; i < inputs.size(); ++i) ranges[graph.inputs[i]].update(inputs[i]);
      (void)s.run(inputs);
    }
  }

  // ---- 2. rewrite
  Graph q;
  QuantizeReport rep;
  rep.weight_bytes_before = graph.constant_bytes();
  std::vector<int> map(graph.values.size(), -1);   // original value -> its value in q
  std::map<int, int> as_int8, as_float;            // conversion caches (keys: q indices)
  std::vector<QuantParams> act_q(graph.values.size());

  const auto prod = graph.producers();
  auto is_int8_node = [&](int node) { return node >= 0 && kInt8Ops.count(graph.nodes[node].op) != 0; };

  // Copy activation values (dtype decided by who produces them) and constants
  // that float nodes still need; int8 nodes get freshly quantised constants.
  for (std::size_t v = 0; v < graph.values.size(); ++v) {
    const Value& src = graph.values[v];
    if (src.constant) continue;
    Value nv = src;
    if (is_int8_node(prod[v])) nv.dtype = DType::kInt8;
    map[v] = q.add_value(nv);
  }
  for (int v : graph.inputs) q.inputs.push_back(map[v]);

  auto constant = [&](int v) {
    if (map[v] < 0) map[v] = q.add_constant(graph.values[v].name, graph.values[v].data);
    return map[v];
  };

  // Activation quantisation, in topological order so pass-through ops can copy.
  for (std::size_t v = 0; v < graph.values.size(); ++v)
    if (!graph.values[v].constant && ranges[v].min <= ranges[v].max)
      act_q[v] = per_tensor(ranges[v].min, ranges[v].max);
  for (const Node& n : graph.nodes)
    if (kPassThroughOps.count(n.op) && !act_q[n.inputs[0]].empty()) act_q[n.outputs[0]] = act_q[n.inputs[0]];

  auto to_int8 = [&](int orig) {  // q-index of an int8 version of original value `orig`
    const int qi = map[orig];
    if (q.values[qi].dtype == DType::kInt8) return qi;
    if (auto it = as_int8.find(qi); it != as_int8.end()) return it->second;
    Value nv;
    nv.name = q.values[qi].name + "/int8";
    nv.dtype = DType::kInt8;
    nv.shape = q.values[qi].shape;
    nv.quant = act_q[orig];
    const int out = q.add_value(nv);
    q.add_node({"Quantize", nv.name, {qi}, {out}, {}});
    ++rep.quantize_nodes;
    return as_int8[qi] = out;
  };
  auto to_float = [&](int orig) {
    const int qi = map[orig];
    if (q.values[qi].dtype == DType::kFloat32) return qi;
    if (auto it = as_float.find(qi); it != as_float.end()) return it->second;
    Value nv;
    nv.name = q.values[qi].name + "/float";
    nv.dtype = DType::kFloat32;
    nv.shape = q.values[qi].shape;
    const int out = q.add_value(nv);
    q.add_node({"Dequantize", nv.name, {qi}, {out}, {}});
    ++rep.dequantize_nodes;
    return as_float[qi] = out;
  };

  for (std::size_t ni = 0; ni < graph.nodes.size(); ++ni) {
    const Node& n = graph.nodes[ni];
    Node out = n;
    const bool int8 = is_int8_node(static_cast<int>(ni));
    if (!int8) {
      for (auto& i : out.inputs)
        if (i >= 0) i = graph.values[i].constant ? constant(i) : to_float(i);
      for (auto& o : out.outputs) o = map[o];
      q.add_node(out);
      ++rep.float_nodes;
      continue;
    }
    // Activation inputs become int8 (input 0 always; input 1 for Add).
    for (std::size_t k = 0; k < n.inputs.size(); ++k) {
      const int i = n.inputs[k];
      if (i < 0 || graph.values[i].constant) continue;
      EDGERT_CHECK(!act_q[i].empty(), n.name << ": input " << graph.values[i].name << " was never observed");
      out.inputs[k] = to_int8(i);
    }
    for (auto& o : out.outputs) {
      q.values[map[o]].quant = act_q[o];
      o = map[o];
    }
    if (n.op == "Conv" || n.op == "Gemm") {
      QuantParams wq;
      Tensor wt = quantize_weights(graph.values[n.inputs[1]].data, &wq);
      const int wi = q.add_constant(graph.values[n.inputs[1]].name + "/int8", std::move(wt));
      q.values[wi].quant = wq;
      out.inputs[1] = wi;
      if (n.inputs.size() > 2 && n.inputs[2] >= 0) {
        QuantParams bq;
        Tensor bt = quantize_bias(graph.values[n.inputs[2]].data, act_q[n.inputs[0]].scales[0], wq, &bq);
        const int bi = q.add_constant(graph.values[n.inputs[2]].name + "/int32", std::move(bt));
        q.values[bi].quant = bq;
        out.inputs[2] = bi;
      }
    }
    q.add_node(out);
    ++rep.int8_nodes;
  }
  // Callers expect float outputs.
  for (int o : graph.outputs) q.outputs.push_back(graph.values[o].constant ? constant(o) : to_float(o));

  q.remove_unused_values();
  q.topological_sort();
  q.validate();
  rep.weight_bytes_after = q.constant_bytes();
  if (report) *report = rep;
  return q;
}

}  // namespace edgert
