#include "edgert/passes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace edgert {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

bool is_const(const Graph& g, int v) { return v >= 0 && g.values[v].constant; }

float scalar_of(const Graph& g, int v) {
  EDGERT_CHECK(is_const(g, v) && g.values[v].data.numel() == 1,
               "expected a scalar constant for " << (v >= 0 ? g.values[v].name : "<none>"));
  return g.values[v].data.data<float>()[0];
}

// The node is removed by clearing its op name; remove_dead_nodes() and the
// compaction at the end of optimize() sweep these away.
void kill(Node& n) {
  n.op.clear();
  n.inputs.clear();
  n.outputs.clear();
}

void compact(Graph& g) {
  g.nodes.erase(std::remove_if(g.nodes.begin(), g.nodes.end(),
                               [](const Node& n) { return n.op.empty(); }),
                g.nodes.end());
}

Tensor transpose_2d(const Tensor& t) {
  const auto R = t.dim(0), C = t.dim(1);
  Tensor out = Tensor::allocate(DType::kFloat32, {C, R});
  const float* s = t.data<float>();
  float* d = out.data<float>();
  for (std::int64_t r = 0; r < R; ++r)
    for (std::int64_t c = 0; c < C; ++c) d[c * R + r] = s[r * C + c];
  return out;
}

// ONNX pads are [top, left, bottom, right] for 2-D; auto_pad=SAME_* is
// resolved here so later code only ever sees explicit pads.
void normalise_spatial(Graph& g, Node& n, std::int64_t kh, std::int64_t kw) {
  auto& a = n.attrs;
  const auto strides = a.get_ints("strides", {1, 1});
  const auto dil = a.get_ints("dilations", {1, 1});
  std::vector<std::int64_t> pads = a.get_ints("pads", {0, 0, 0, 0});
  const std::string auto_pad = a.get_string("auto_pad", "NOTSET");
  if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
    const Shape& in = g.values[n.inputs[0]].shape;
    const std::int64_t k[2] = {kh, kw};
    for (int i = 0; i < 2; ++i) {
      const auto size = in[2 + i];
      const auto out = (size + strides[i] - 1) / strides[i];
      const auto total =
          std::max<std::int64_t>(0, (out - 1) * strides[i] + dil[i] * (k[i] - 1) + 1 - size);
      const auto small = total / 2, big = total - small;
      pads[i] = auto_pad == "SAME_UPPER" ? small : big;
      pads[i + 2] = auto_pad == "SAME_UPPER" ? big : small;
    }
  } else {
    EDGERT_CHECK(auto_pad == "NOTSET" || auto_pad == "VALID",
                 n.name << ": unsupported auto_pad " << auto_pad);
  }
  a.erase("auto_pad");
  a.set("pads", pads);
  a.set("strides", strides);
  a.set("dilations", dil);
  a.set("kernel_shape", std::vector<std::int64_t>{kh, kw});
}

}  // namespace

std::string PassReport::str() const {
  std::ostringstream oss;
  oss << "lowered " << lowered << " ops, removed " << removed_identity << " identity ops, folded "
      << folded_batch_norm << " batch-norms, fused " << fused_activations
      << " activations, removed " << removed_dead << " dead nodes";
  return oss.str();
}

void replace_all_uses(Graph& g, int from, int to) {
  for (auto& n : g.nodes)
    for (int& i : n.inputs)
      if (i == from) i = to;
  for (int& o : g.outputs)
    if (o == from) o = to;
}

int lower_onnx(Graph& g, int* removed_identity) {
  int changed = 0, identities = 0;
  for (std::size_t idx = 0; idx < g.nodes.size(); ++idx) {
    Node& n = g.nodes[idx];
    const std::string op = n.op;
    if (op == "Identity" || op == "Dropout") {
      // Dropout does nothing at inference time.
      const int in = n.inputs[0], out = n.outputs[0];
      kill(n);
      replace_all_uses(g, out, in);
      ++identities;
    } else if (op == "Relu") {
      n.op = "Clamp";
      n.attrs = {};
      n.attrs.set("min", 0.0f);
      n.attrs.set("max", kInf);
      ++changed;
    } else if (op == "Clip") {
      // opset >= 11 passes min/max as (optional) inputs, older opsets as attributes.
      float lo = n.attrs.get_float("min", -kInf), hi = n.attrs.get_float("max", kInf);
      if (n.inputs.size() > 1 && n.inputs[1] >= 0) lo = scalar_of(g, n.inputs[1]);
      if (n.inputs.size() > 2 && n.inputs[2] >= 0) hi = scalar_of(g, n.inputs[2]);
      n.op = "Clamp";
      n.inputs.resize(1);
      n.attrs = {};
      n.attrs.set("min", lo);
      n.attrs.set("max", hi);
      ++changed;
    } else if (op == "Flatten" || op == "Reshape" || op == "Squeeze" || op == "Unsqueeze") {
      // Shape inference already told us the output shape, and the bytes do not
      // move, so all four become one zero-cost Reshape.
      EDGERT_CHECK(!g.values[n.outputs[0]].shape.empty() ||
                       g.values[n.inputs[0]].shape.empty(),
                   n.name << ": output shape unknown; run ONNX shape inference");
      n.op = "Reshape";
      n.inputs.resize(1);
      n.attrs = {};
      ++changed;
    } else if (op == "MatMul" && is_const(g, n.inputs[1]) && g.values[n.inputs[1]].shape.size() == 2) {
      // x[B,K] @ W[K,N]  ==  Gemm with weights stored [N,K].
      const int wt = g.add_constant(g.values[n.inputs[1]].name + ".T",
                                    transpose_2d(g.values[n.inputs[1]].data));
      Node& m = g.nodes[idx];  // add_constant may not move nodes, but be explicit
      m.op = "Gemm";
      m.inputs = {m.inputs[0], wt};
      m.attrs = {};
      ++changed;
    } else if (op == "Gemm") {
      EDGERT_CHECK(n.attrs.get_int("transA", 0) == 0, n.name << ": transA=1 is not supported");
      EDGERT_CHECK(n.attrs.get_float("alpha", 1.0f) == 1.0f && n.attrs.get_float("beta", 1.0f) == 1.0f,
                   n.name << ": alpha/beta != 1 is not supported");
      EDGERT_CHECK(is_const(g, n.inputs[1]), n.name << ": Gemm weights must be constant");
      if (n.attrs.get_int("transB", 0) == 0) {
        // EdgeRT always stores FC weights as [out, in] (each output's weights contiguous).
        const int wt = g.add_constant(g.values[n.inputs[1]].name + ".T",
                                      transpose_2d(g.values[n.inputs[1]].data));
        g.nodes[idx].inputs[1] = wt;
      }
      Node& m = g.nodes[idx];
      // Keep only the fused-activation attributes; record transB=1 so running
      // the lowering again (e.g. on a saved, already-optimised model) is a no-op.
      Attributes kept;
      if (m.attrs.has("act_min")) kept.set("act_min", m.attrs.get_float("act_min", -kInf));
      if (m.attrs.has("act_max")) kept.set("act_max", m.attrs.get_float("act_max", kInf));
      kept.set("transB", std::int64_t{1});
      m.attrs = kept;
      if (m.inputs.size() > 2 && m.inputs[2] >= 0)
        EDGERT_CHECK(g.values[m.inputs[2]].data.numel() == g.values[m.inputs[1]].shape[0],
                     m.name << ": only per-output-channel Gemm bias is supported");
      ++changed;
    } else if (op == "Conv") {
      EDGERT_CHECK(is_const(g, n.inputs[1]), n.name << ": Conv weights must be constant");
      const Shape& w = g.values[n.inputs[1]].shape;
      EDGERT_CHECK(w.size() == 4, n.name << ": only 2-D convolution is supported");
      normalise_spatial(g, n, w[2], w[3]);
      ++changed;
    } else if (op == "MaxPool" || op == "AveragePool") {
      EDGERT_CHECK(op == "MaxPool", n.name << ": AveragePool is not supported yet");
      EDGERT_CHECK(n.attrs.get_int("ceil_mode", 0) == 0, n.name << ": ceil_mode not supported");
      const auto k = n.attrs.get_ints("kernel_shape", {});
      EDGERT_CHECK(k.size() == 2, n.name << ": only 2-D pooling is supported");
      normalise_spatial(g, n, k[0], k[1]);
      n.outputs.resize(1);  // optional Indices output is never used at inference
      ++changed;
    } else if (op == "Softmax") {
      const auto rank = static_cast<std::int64_t>(g.values[n.inputs[0]].shape.size());
      auto axis = n.attrs.get_int("axis", -1);
      if (axis < 0) axis += rank;
      EDGERT_CHECK(axis == rank - 1, n.name << ": softmax is only supported on the last axis");
    } else if (op == "Add" || op == "GlobalAveragePool" || op == "BatchNormalization" ||
               op == "Clamp" || op == "Quantize" || op == "Dequantize" || op.empty()) {
      // already canonical
    } else {
      EDGERT_CHECK(false, "unsupported operator '" << op << "' (node " << n.name << ")");
    }
  }
  compact(g);
  if (removed_identity) *removed_identity = identities;
  return changed;
}

int fold_batch_norm(Graph& g) {
  // conv(x, W, b) followed by BN:  y = (conv - mean) / sqrt(var + eps) * gamma + beta
  // is itself a conv with   W'[oc] = W[oc] * s[oc]   and   b'[oc] = (b[oc] - mean) * s + beta,
  // where s = gamma / sqrt(var + eps). The BN node disappears entirely.
  int folded = 0;
  auto prod = g.producers();
  auto cons = g.consumers();
  for (auto& bn : g.nodes) {
    if (bn.op != "BatchNormalization") continue;
    const int x = bn.inputs[0];
    const int conv_idx = prod[x];
    if (conv_idx < 0 || g.nodes[conv_idx].op != "Conv" || cons[x].size() != 1 ||
        g.is_graph_output(x))
      continue;
    bool consts = true;
    for (int i = 1; i <= 4; ++i) consts = consts && is_const(g, bn.inputs[i]);
    if (!consts) continue;

    Node& conv = g.nodes[conv_idx];
    const Tensor& w = g.values[conv.inputs[1]].data;
    const auto OC = w.dim(0);
    const auto per_oc = w.numel() / OC;
    const float eps = bn.attrs.get_float("epsilon", 1e-5f);
    const float* gamma = g.values[bn.inputs[1]].data.data<float>();
    const float* beta = g.values[bn.inputs[2]].data.data<float>();
    const float* mean = g.values[bn.inputs[3]].data.data<float>();
    const float* var = g.values[bn.inputs[4]].data.data<float>();
    const bool has_bias = conv.inputs.size() > 2 && conv.inputs[2] >= 0;

    Tensor nw = Tensor::allocate(DType::kFloat32, w.shape());
    Tensor nb = Tensor::allocate(DType::kFloat32, {OC});
    for (std::int64_t oc = 0; oc < OC; ++oc) {
      const float s = gamma[oc] / std::sqrt(var[oc] + eps);
      for (std::int64_t i = 0; i < per_oc; ++i)
        nw.data<float>()[oc * per_oc + i] = w.data<float>()[oc * per_oc + i] * s;
      const float b = has_bias ? g.values[conv.inputs[2]].data.data<float>()[oc] : 0.0f;
      nb.data<float>()[oc] = (b - mean[oc]) * s + beta[oc];
    }
    const std::string base = conv.name.empty() ? "conv" : conv.name;
    const int wi = g.add_constant(base + ".w_bnfold", std::move(nw));
    const int bi = g.add_constant(base + ".b_bnfold", std::move(nb));
    Node& c = g.nodes[conv_idx];  // re-fetch: references stay valid, values vector grew
    c.inputs = {c.inputs[0], wi, bi};
    c.outputs = {bn.outputs[0]};  // the conv now produces what the BN produced
    kill(bn);
    ++folded;
    prod = g.producers();
    cons = g.consumers();
  }
  compact(g);
  return folded;
}

int fuse_activations(Graph& g) {
  // op -> Clamp  becomes  op(act_min, act_max): the clamp is applied while the
  // result is still in registers, saving one full read + write of the tensor.
  int fused = 0;
  auto prod = g.producers();
  auto cons = g.consumers();
  for (auto& cl : g.nodes) {
    if (cl.op != "Clamp") continue;
    const int x = cl.inputs[0];
    const int p = prod[x];
    if (p < 0 || cons[x].size() != 1 || g.is_graph_output(x)) continue;
    Node& src = g.nodes[p];
    if (src.op != "Conv" && src.op != "Gemm" && src.op != "Add") continue;
    // Clamps compose by intersecting their ranges.
    const float lo = std::max(src.attrs.get_float("act_min", -kInf), cl.attrs.get_float("min", -kInf));
    const float hi = std::min(src.attrs.get_float("act_max", kInf), cl.attrs.get_float("max", kInf));
    src.attrs.set("act_min", lo);
    src.attrs.set("act_max", hi);
    src.outputs = {cl.outputs[0]};
    kill(cl);
    ++fused;
    prod = g.producers();
    cons = g.consumers();
  }
  compact(g);
  return fused;
}

int remove_dead_nodes(Graph& g) {
  int removed = 0;
  bool again = true;
  while (again) {  // removing one node can make its producer dead too
    again = false;
    const auto cons = g.consumers();
    for (auto& n : g.nodes) {
      bool used = false;
      for (int o : n.outputs) used = used || !cons[o].empty() || g.is_graph_output(o);
      if (!used) {
        kill(n);
        ++removed;
        again = true;
      }
    }
    compact(g);
  }
  return removed;
}

PassReport optimize(Graph& g) {
  PassReport r;
  r.lowered = lower_onnx(g, &r.removed_identity);
  r.folded_batch_norm = fold_batch_norm(g);
  r.fused_activations = fuse_activations(g);
  r.removed_dead = remove_dead_nodes(g);
  g.remove_unused_values();
  g.topological_sort();
  g.validate();
  return r;
}

}  // namespace edgert
