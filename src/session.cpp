#include "edgert/session.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>

#include "edgert/format.h"
#include "edgert/kernels/conv.h"
#include "edgert/kernels/gemm.h"
#include "edgert/kernels/reference.h"
#include "edgert/quantize.h"
#include "edgert/thread_pool.h"

namespace edgert {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

struct ExecContext {
  ThreadPool* pool = nullptr;
  std::byte* scratch = nullptr;
};

// One executable step. Ops hold pointers into Session::Impl::bound, which is
// never resized after construction, so the pointers stay valid.
class Op {
 public:
  virtual ~Op() = default;
  virtual void run(const ExecContext& ctx) = 0;
  virtual std::size_t scratch_bytes() const { return 0; }
  virtual std::string kernel() const = 0;
};

// ---------------------------------------------------------------- helpers
Conv2DParams conv_params(const Node& n) {
  Conv2DParams p;
  const auto s = n.attrs.get_ints("strides", {1, 1});
  const auto d = n.attrs.get_ints("dilations", {1, 1});
  const auto pads = n.attrs.get_ints("pads", {0, 0, 0, 0});
  p.stride_h = static_cast<int>(s[0]);
  p.stride_w = static_cast<int>(s[1]);
  p.dilation_h = static_cast<int>(d[0]);
  p.dilation_w = static_cast<int>(d[1]);
  p.pad_top = static_cast<int>(pads[0]);
  p.pad_left = static_cast<int>(pads[1]);
  p.pad_bottom = static_cast<int>(pads[2]);
  p.pad_right = static_cast<int>(pads[3]);
  p.group = static_cast<int>(n.attrs.get_int("group", 1));
  p.act = {n.attrs.get_float("act_min", -kInf), n.attrs.get_float("act_max", kInf)};
  return p;
}

Pool2DParams pool_params(const Node& n) {
  Pool2DParams p;
  const auto k = n.attrs.get_ints("kernel_shape", {1, 1});
  const auto s = n.attrs.get_ints("strides", {1, 1});
  const auto pads = n.attrs.get_ints("pads", {0, 0, 0, 0});
  p.kernel_h = static_cast<int>(k[0]);
  p.kernel_w = static_cast<int>(k[1]);
  p.stride_h = static_cast<int>(s[0]);
  p.stride_w = static_cast<int>(s[1]);
  p.pad_top = static_cast<int>(pads[0]);
  p.pad_left = static_cast<int>(pads[1]);
  p.pad_bottom = static_cast<int>(pads[2]);
  p.pad_right = static_cast<int>(pads[3]);
  return p;
}

Clamp node_act(const Node& n) {
  return {n.attrs.get_float("act_min", -kInf), n.attrs.get_float("act_max", kInf)};
}

float qscale(const Value& v) {
  EDGERT_CHECK(v.quant.scales.size() == 1, v.name << " needs per-tensor quantisation");
  return v.quant.scales[0];
}
std::int32_t qzero(const Value& v) { return v.quant.zero_points.at(0); }

// A real-valued clamp [lo, hi] expressed in the output's int8 domain.
void quantized_clamp(Clamp act, const Value& out, std::int32_t* lo, std::int32_t* hi) {
  const float s = qscale(out);
  const std::int32_t z = qzero(out);
  *lo = -128;
  *hi = 127;
  if (act.min > -kInf) *lo = std::max(*lo, z + static_cast<std::int32_t>(std::lround(act.min / s)));
  if (act.max < kInf) *hi = std::min(*hi, z + static_cast<std::int32_t>(std::lround(act.max / s)));
}

void check_shape(const Node& n, const Shape& got, const Shape& want) {
  EDGERT_CHECK(got == want, n.name << " (" << n.op << "): computed output shape " << shape_str(want)
                                   << " but the model says " << shape_str(got));
}

// ================================================================ float ops
class ConvF32 : public Op {
 public:
  ConvF32(const Node& n, const Tensor* x, const Tensor* w, const Tensor* b, Tensor* y)
      : x_(x), b_(b), y_(y), p_(conv_params(n)) {
    check_shape(n, y->shape(), ref::conv2d_output_shape(x->shape(), w->shape(), p_));
    C_ = x->dim(1), H_ = x->dim(2), W_ = x->dim(3);
    OC_ = w->dim(0), KH_ = w->dim(2), KW_ = w->dim(3), OH_ = y->dim(2), OW_ = y->dim(3);
    if (p_.group == C_ && OC_ == C_ && w->dim(1) == 1) {
      mode_ = kDepthwise;
      w_ = w;
      return;
    }
    const bool one_by_one = KH_ == 1 && KW_ == 1 && p_.stride_h == 1 && p_.stride_w == 1 &&
                            p_.pad_top + p_.pad_left + p_.pad_bottom + p_.pad_right == 0;
    mode_ = one_by_one ? kPointwise : kIm2col;
    // Pre-pack each group's weights once; at run time the GEMM just streams them.
    const auto OCg = OC_ / p_.group, Kg = w->dim(1) * KH_ * KW_;
    for (int g = 0; g < p_.group; ++g)
      packed_.push_back(pack_weights_f32(w->data<float>() + g * OCg * Kg, OCg, Kg));
  }

  std::size_t scratch_bytes() const override {
    if (mode_ != kIm2col) return 0;
    return static_cast<std::size_t>(C_ / p_.group * KH_ * KW_ * OH_ * OW_) * sizeof(float);
  }
  std::string kernel() const override {
    return mode_ == kDepthwise ? "depthwise_f32" : mode_ == kPointwise ? "gemm_f32(1x1)" : "im2col+gemm_f32";
  }

  void run(const ExecContext& ctx) override {
    const float* bias = b_ ? b_->data<float>() : nullptr;
    for (std::int64_t n = 0; n < x_->dim(0); ++n) {
      const float* x = x_->data<float>() + n * C_ * H_ * W_;
      float* y = y_->data<float>() + n * OC_ * OH_ * OW_;
      if (mode_ == kDepthwise) {
        depthwise_conv_f32(x, w_->data<float>(), bias, C_, H_, W_, KH_, KW_, p_, OH_, OW_, y, ctx.pool);
        continue;
      }
      const auto Cg = C_ / p_.group, OCg = OC_ / p_.group;
      for (int g = 0; g < p_.group; ++g) {
        const float* xg = x + g * Cg * H_ * W_;
        float* yg = y + g * OCg * OH_ * OW_;
        const float* bg = bias ? bias + g * OCg : nullptr;
        if (mode_ == kPointwise) {
          // Input [C, H*W] is already the B matrix in [K, N] layout.
          gemm_f32(packed_[g], H_ * W_, xg, 1, H_ * W_, bg, p_.act, yg, OH_ * OW_, ctx.pool);
        } else {
          auto* col = reinterpret_cast<float*>(ctx.scratch);
          im2col<float>(xg, Cg, H_, W_, KH_, KW_, p_, OH_, OW_, 0.0f, col, ctx.pool);
          gemm_f32(packed_[g], OH_ * OW_, col, 1, OH_ * OW_, bg, p_.act, yg, OH_ * OW_, ctx.pool);
        }
      }
    }
  }

 private:
  enum Mode { kDepthwise, kPointwise, kIm2col } mode_;
  const Tensor *x_, *w_ = nullptr, *b_;
  Tensor* y_;
  Conv2DParams p_;
  std::vector<PackedWeightsF32> packed_;
  std::int64_t C_, H_, W_, OC_, KH_, KW_, OH_, OW_;
};

class GemmF32 : public Op {
 public:
  GemmF32(const Node& n, const Tensor* x, const Tensor* w, const Tensor* b, Tensor* y)
      : x_(x), b_(b), y_(y), act_(node_act(n)) {
    batch_ = x->dim(0);
    K_ = x->numel() / batch_;
    EDGERT_CHECK(w->dim(1) == K_, n.name << ": weights " << shape_str(w->shape()) << " vs " << K_
                                         << " input features");
    check_shape(n, y->shape(), {batch_, w->dim(0)});
    packed_ = pack_weights_f32(w->data<float>(), w->dim(0), K_);
  }
  std::size_t scratch_bytes() const override {
    return batch_ > 1 ? static_cast<std::size_t>(batch_ * packed_.M) * sizeof(float) : 0;
  }
  std::string kernel() const override { return "gemm_f32(fc)"; }
  void run(const ExecContext& ctx) override {
    // Computes y^T [out, batch]; for batch 1 that is already y's memory layout.
    const auto O = packed_.M;
    float* out = batch_ == 1 ? y_->data<float>() : reinterpret_cast<float*>(ctx.scratch);
    gemm_f32(packed_, batch_, x_->data<float>(), K_, 1, b_ ? b_->data<float>() : nullptr, act_, out,
             batch_, ctx.pool);
    if (batch_ > 1)
      for (std::int64_t o = 0; o < O; ++o)
        for (std::int64_t bi = 0; bi < batch_; ++bi) y_->data<float>()[bi * O + o] = out[o * batch_ + bi];
  }

 private:
  const Tensor *x_, *b_;
  Tensor* y_;
  Clamp act_;
  PackedWeightsF32 packed_;
  std::int64_t batch_, K_;
};

// Small ops reuse the reference kernels: they are memory-bound and cheap.
class SimpleF32 : public Op {
 public:
  using Fn = std::function<void()>;
  SimpleF32(std::string name, Fn fn) : name_(std::move(name)), fn_(std::move(fn)) {}
  void run(const ExecContext&) override { fn_(); }
  std::string kernel() const override { return name_; }

 private:
  std::string name_;
  Fn fn_;
};

class NoOp : public Op {
 public:
  void run(const ExecContext&) override {}
  std::string kernel() const override { return "alias (no copy)"; }
};

// ================================================================ int8 ops
// Precomputed per-output-channel requantisation for conv / FC.
struct ChannelRequant {
  std::vector<std::int32_t> bias, mult, shift;
  Requant rq;

  ChannelRequant(const Value& x, const Value& w, const Value* b, const Value& y, Clamp act,
                 const std::vector<std::int32_t>* row_sums) {
    const auto OC = w.shape[0];
    const float sx = qscale(x), sy = qscale(y);
    const std::int32_t zx = qzero(x);
    bias.resize(static_cast<std::size_t>(OC));
    mult.resize(bias.size());
    shift.resize(bias.size());
    for (std::int64_t c = 0; c < OC; ++c) {
      const float sw = w.quant.scales.size() == 1 ? w.quant.scales[0] : w.quant.scales[c];
      quantize_multiplier(double(sx) * double(sw) / double(sy), &mult[c], &shift[c]);
      std::int32_t bq = b ? b->data.data<std::int32_t>()[c] : 0;
      // Fold the input zero-point term (zx * sum_k w) into the bias - see quantize.h.
      if (row_sums) bq -= zx * (*row_sums)[c];
      bias[c] = bq;
    }
    rq.bias = bias.data();
    rq.multiplier = mult.data();
    rq.shift = shift.data();
    rq.zp_out = qzero(y);
    quantized_clamp(act, y, &rq.out_min, &rq.out_max);
  }
};

class ConvS8 : public Op {
 public:
  ConvS8(const Node& n, const Graph& g, const Tensor* x, const Tensor* w, Tensor* y)
      : x_(x), y_(y), p_(conv_params(n)) {
    const Value& xv = g.values[n.inputs[0]];
    const Value& wv = g.values[n.inputs[1]];
    const Value* bv = n.inputs.size() > 2 && n.inputs[2] >= 0 ? &g.values[n.inputs[2]] : nullptr;
    const Value& yv = g.values[n.outputs[0]];
    check_shape(n, y->shape(), ref::conv2d_output_shape(x->shape(), w->shape(), p_));
    EDGERT_CHECK(p_.group == 1 || p_.group == x->dim(1), n.name << ": int8 grouped conv only supports depthwise");
    C_ = x->dim(1), H_ = x->dim(2), W_ = x->dim(3);
    OC_ = w->dim(0), KH_ = w->dim(2), KW_ = w->dim(3), OH_ = y->dim(2), OW_ = y->dim(3);
    zx_ = qzero(xv);
    if (p_.group == C_ && C_ > 1) {
      mode_ = kDepthwise;
      w_ = w;
      rq_ = std::make_unique<ChannelRequant>(xv, wv, bv, yv, p_.act, nullptr);
      return;
    }
    const bool one_by_one = KH_ == 1 && KW_ == 1 && p_.stride_h == 1 && p_.stride_w == 1 &&
                            p_.pad_top + p_.pad_left + p_.pad_bottom + p_.pad_right == 0;
    mode_ = one_by_one ? kPointwise : kIm2col;
    packed_ = pack_weights_s8(w->data<std::int8_t>(), OC_, C_ * KH_ * KW_);
    rq_ = std::make_unique<ChannelRequant>(xv, wv, bv, yv, p_.act, &packed_.row_sums);
  }
  std::size_t scratch_bytes() const override {
    return mode_ == kIm2col ? static_cast<std::size_t>(C_ * KH_ * KW_ * OH_ * OW_) : 0;
  }
  std::string kernel() const override {
    return mode_ == kDepthwise ? "depthwise_s8" : mode_ == kPointwise ? "gemm_s8(1x1)" : "im2col+gemm_s8";
  }
  void run(const ExecContext& ctx) override {
    for (std::int64_t n = 0; n < x_->dim(0); ++n) {
      const std::int8_t* x = x_->data<std::int8_t>() + n * C_ * H_ * W_;
      std::int8_t* y = y_->data<std::int8_t>() + n * OC_ * OH_ * OW_;
      if (mode_ == kDepthwise) {
        depthwise_conv_s8(x, zx_, w_->data<std::int8_t>(), rq_->rq, C_, H_, W_, KH_, KW_, p_, OH_, OW_, y, ctx.pool);
      } else if (mode_ == kPointwise) {
        gemm_s8(packed_, H_ * W_, x, 1, H_ * W_, rq_->rq, y, OH_ * OW_, ctx.pool);
      } else {
        auto* col = reinterpret_cast<std::int8_t*>(ctx.scratch);
        // Pad with the zero-point: the integer that means real 0.0.
        im2col<std::int8_t>(x, C_, H_, W_, KH_, KW_, p_, OH_, OW_, static_cast<std::int8_t>(zx_), col, ctx.pool);
        gemm_s8(packed_, OH_ * OW_, col, 1, OH_ * OW_, rq_->rq, y, OH_ * OW_, ctx.pool);
      }
    }
  }

 private:
  enum Mode { kDepthwise, kPointwise, kIm2col } mode_;
  const Tensor *x_, *w_ = nullptr;
  Tensor* y_;
  Conv2DParams p_;
  PackedWeightsS8 packed_;
  std::unique_ptr<ChannelRequant> rq_;
  std::int32_t zx_;
  std::int64_t C_, H_, W_, OC_, KH_, KW_, OH_, OW_;
};

class GemmS8 : public Op {
 public:
  GemmS8(const Node& n, const Graph& g, const Tensor* x, const Tensor* w, Tensor* y) : x_(x), y_(y) {
    batch_ = x->dim(0);
    K_ = x->numel() / batch_;
    check_shape(n, y->shape(), {batch_, w->dim(0)});
    packed_ = pack_weights_s8(w->data<std::int8_t>(), w->dim(0), K_);
    const Value* bv = n.inputs.size() > 2 && n.inputs[2] >= 0 ? &g.values[n.inputs[2]] : nullptr;
    rq_ = std::make_unique<ChannelRequant>(g.values[n.inputs[0]], g.values[n.inputs[1]], bv,
                                           g.values[n.outputs[0]], node_act(n), &packed_.row_sums);
  }
  std::size_t scratch_bytes() const override {
    return batch_ > 1 ? static_cast<std::size_t>(batch_ * packed_.M) : 0;
  }
  std::string kernel() const override { return "gemm_s8(fc)"; }
  void run(const ExecContext& ctx) override {
    const auto O = packed_.M;
    std::int8_t* out = batch_ == 1 ? y_->data<std::int8_t>() : reinterpret_cast<std::int8_t*>(ctx.scratch);
    gemm_s8(packed_, batch_, x_->data<std::int8_t>(), K_, 1, rq_->rq, out, batch_, ctx.pool);
    if (batch_ > 1)
      for (std::int64_t o = 0; o < O; ++o)
        for (std::int64_t b = 0; b < batch_; ++b) y_->data<std::int8_t>()[b * O + o] = out[o * batch_ + b];
  }

 private:
  const Tensor* x_;
  Tensor* y_;
  PackedWeightsS8 packed_;
  std::unique_ptr<ChannelRequant> rq_;
  std::int64_t batch_, K_;
};

// ================================================================ factory
std::unique_ptr<Op> make_op(const Node& n, const Graph& g, std::vector<Tensor>& bound) {
  auto in = [&](std::size_t i) -> const Tensor* {
    return i < n.inputs.size() && n.inputs[i] >= 0 ? &bound[n.inputs[i]] : nullptr;
  };
  Tensor* out = &bound[n.outputs[0]];
  const Tensor* x = in(0);
  const bool s8 = x->dtype() == DType::kInt8;
  auto simple = [](std::string name, SimpleF32::Fn fn) {
    return std::make_unique<SimpleF32>(std::move(name), std::move(fn));
  };

  if (n.op == "Reshape") {
    EDGERT_CHECK(out->numel() == x->numel(), n.name << ": reshape changes element count");
    return std::make_unique<NoOp>();
  }
  if (n.op == "Quantize") {
    const Value& yv = g.values[n.outputs[0]];
    const float s = qscale(yv);
    const std::int32_t z = qzero(yv);
    return simple("quantize", [=] { quantize_f32_s8(x->data<float>(), x->numel(), s, z, out->data<std::int8_t>()); });
  }
  if (n.op == "Dequantize") {
    const Value& xv = g.values[n.inputs[0]];
    const float s = qscale(xv);
    const std::int32_t z = qzero(xv);
    return simple("dequantize", [=] { dequantize_s8_f32(x->data<std::int8_t>(), x->numel(), s, z, out->data<float>()); });
  }
  if (n.op == "Conv") {
    if (s8) return std::make_unique<ConvS8>(n, g, x, in(1), out);
    return std::make_unique<ConvF32>(n, x, in(1), in(2), out);
  }
  if (n.op == "Gemm") {
    if (s8) return std::make_unique<GemmS8>(n, g, x, in(1), out);
    return std::make_unique<GemmF32>(n, x, in(1), in(2), out);
  }
  if (n.op == "Add") {
    const Tensor* b = in(1);
    EDGERT_CHECK(b->numel() == x->numel(), n.name << ": Add only supports equal shapes (no broadcasting)");
    if (s8) {
      const Value &av = g.values[n.inputs[0]], &bv = g.values[n.inputs[1]], &yv = g.values[n.outputs[0]];
      std::int32_t lo, hi;
      quantized_clamp(node_act(n), yv, &lo, &hi);
      const AddQuant q = make_add_quant(qscale(av), qzero(av), qscale(bv), qzero(bv), qscale(yv), qzero(yv), lo, hi);
      return simple("add_s8", [=] { add_s8(x->data<std::int8_t>(), b->data<std::int8_t>(), x->numel(), q, out->data<std::int8_t>()); });
    }
    const Clamp act = node_act(n);
    return simple("add_f32", [=] { ref::add(*x, *b, act, *out); });
  }
  if (n.op == "Clamp") {
    const Clamp act{n.attrs.get_float("min", -kInf), n.attrs.get_float("max", kInf)};
    if (s8) {
      std::int32_t lo, hi;
      quantized_clamp(act, g.values[n.outputs[0]], &lo, &hi);
      return simple("clamp_s8", [=] {
        const std::int8_t* xp = x->data<std::int8_t>();
        std::int8_t* yp = out->data<std::int8_t>();
        for (std::int64_t i = 0; i < x->numel(); ++i) yp[i] = saturate_s8(xp[i], lo, hi);
      });
    }
    return simple("clamp_f32", [=] { ref::clamp(*x, act, *out); });
  }
  if (n.op == "MaxPool") {
    const Pool2DParams p = pool_params(n);
    check_shape(n, out->shape(), ref::pool2d_output_shape(x->shape(), p));
    if (s8)
      return simple("max_pool_s8", [=] {
        max_pool_s8(x->data<std::int8_t>(), x->dim(0) * x->dim(1), x->dim(2), x->dim(3), p, out->dim(2), out->dim(3), out->data<std::int8_t>());
      });
    return simple("max_pool_f32", [=] { ref::max_pool2d(*x, p, *out); });
  }
  if (n.op == "GlobalAveragePool") {
    check_shape(n, out->shape(), {x->dim(0), x->dim(1), 1, 1});
    if (s8) {
      const Value &xv = g.values[n.inputs[0]], &yv = g.values[n.outputs[0]];
      const std::int64_t HW = x->dim(2) * x->dim(3);
      std::int32_t m, sh;
      quantize_multiplier(double(qscale(xv)) / (double(qscale(yv)) * double(HW)), &m, &sh);
      const std::int32_t zi = qzero(xv), zo = qzero(yv);
      return simple("global_avg_pool_s8", [=] {
        global_avg_pool_s8(x->data<std::int8_t>(), x->dim(0) * x->dim(1), HW, zi, m, sh, zo, out->data<std::int8_t>());
      });
    }
    return simple("global_avg_pool_f32", [=] { ref::global_avg_pool(*x, *out); });
  }
  if (n.op == "Softmax") {
    EDGERT_CHECK(!s8, n.name << ": softmax runs in float (the quantiser dequantises before it)");
    return simple("softmax_f32", [=] { ref::softmax(*x, *out); });
  }
  if (n.op == "BatchNormalization") {
    const Tensor *s = in(1), *b = in(2), *m = in(3), *v = in(4);
    const float eps = n.attrs.get_float("epsilon", 1e-5f);
    return simple("batch_norm_f32", [=] { ref::batch_norm(*x, *s, *b, *m, *v, eps, *out); });
  }
  EDGERT_CHECK(false, "no kernel for op '" << n.op << "' (node " << n.name << ")");
}

}  // namespace

// ==================================================================== Impl
struct Session::Impl {
  Graph graph;
  SessionOptions options;
  PassReport report;
  MemoryPlan plan;
  std::unique_ptr<ThreadPool> pool;
  AlignedBuffer arena, scratch;
  std::vector<Tensor> bound;  // one tensor per graph value
  std::vector<std::unique_ptr<Op>> ops;
  Observer observer;
  bool profiling = false;
  std::vector<double> op_us;
  std::vector<std::int64_t> op_calls;

  void build() {
    if (options.optimize) report = optimize(graph);
    graph.validate();
    const int nn = static_cast<int>(graph.nodes.size());
    const int nv = static_cast<int>(graph.values.size());
    const auto prod = graph.producers();

    // Reshape outputs alias their input: follow the chain to the buffer owner.
    std::vector<int> root(static_cast<std::size_t>(nv));
    std::iota(root.begin(), root.end(), 0);
    for (const Node& n : graph.nodes)
      if (n.op == "Reshape") root[n.outputs[0]] = root[n.inputs[0]];

    // Lifetimes in "step" units. Graph inputs are live from step 0, graph
    // outputs until the end (the caller reads them after the last step).
    std::vector<int> first(static_cast<std::size_t>(nv), std::numeric_limits<int>::max());
    std::vector<int> last(static_cast<std::size_t>(nv), -1);
    auto touch = [&](int v, int step) {
      const int r = root[v];
      first[r] = std::min(first[r], step);
      last[r] = std::max(last[r], step);
    };
    for (int v : graph.inputs) touch(v, 0);
    for (int i = 0; i < nn; ++i) {
      for (int v : graph.nodes[i].inputs)
        if (v >= 0 && !graph.values[v].constant) touch(v, i);
      for (int v : graph.nodes[i].outputs) touch(v, i);
    }
    for (int v : graph.outputs) touch(v, nn);

    std::vector<BufferUse> uses;
    std::vector<int> buffer_of(static_cast<std::size_t>(nv), -1);
    for (int v = 0; v < nv; ++v) {
      if (graph.values[v].constant || root[v] != v || last[v] < 0) continue;
      buffer_of[v] = static_cast<int>(uses.size());
      const Value& val = graph.values[v];
      uses.push_back({static_cast<std::size_t>(num_elements(val.shape)) * dtype_size(val.dtype), first[v], last[v]});
    }
    plan = plan_memory(uses);
    arena = AlignedBuffer(std::max<std::size_t>(plan.arena_bytes, 1));

    bound.resize(static_cast<std::size_t>(nv));
    for (int v = 0; v < nv; ++v) {
      const Value& val = graph.values[v];
      if (val.constant) {
        bound[v] = val.data;
      } else if (buffer_of[root[v]] >= 0) {
        bound[v] = Tensor::view(val.dtype, val.shape, arena.data() + plan.offsets[buffer_of[root[v]]]);
      }
    }
    std::size_t scratch_bytes = 0;
    for (const Node& n : graph.nodes) {
      ops.push_back(make_op(n, graph, bound));
      scratch_bytes = std::max(scratch_bytes, ops.back()->scratch_bytes());
    }
    scratch = AlignedBuffer(std::max<std::size_t>(scratch_bytes, 1));
    if (options.num_threads > 1) pool = std::make_unique<ThreadPool>(options.num_threads);
    op_us.assign(ops.size(), 0.0);
    op_calls.assign(ops.size(), 0);
    (void)prod;
  }
};

Session::Session(Graph graph, SessionOptions options) : impl_(std::make_unique<Impl>()) {
  impl_->graph = std::move(graph);
  impl_->options = options;
  impl_->build();
}

Session Session::from_file(const std::string& path, SessionOptions options) {
  return Session(load_model(path), options);
}

Session::~Session() = default;
Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;

std::vector<Tensor> Session::run(const std::vector<Tensor>& inputs) {
  Impl& s = *impl_;
  EDGERT_CHECK(inputs.size() == s.graph.inputs.size(),
               "model has " << s.graph.inputs.size() << " inputs, got " << inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    Tensor& dst = s.bound[s.graph.inputs[i]];
    EDGERT_CHECK(inputs[i].shape() == dst.shape() && inputs[i].dtype() == dst.dtype(),
                 "input " << i << " should be " << dtype_name(dst.dtype()) << shape_str(dst.shape())
                          << ", got " << dtype_name(inputs[i].dtype()) << shape_str(inputs[i].shape()));
    std::memcpy(dst.raw(), inputs[i].raw(), dst.nbytes());
  }
  const ExecContext ctx{s.pool.get(), s.scratch.data()};
  std::vector<const Tensor*> outs;
  for (std::size_t i = 0; i < s.ops.size(); ++i) {
    if (s.profiling) {
      const auto t0 = std::chrono::steady_clock::now();
      s.ops[i]->run(ctx);
      s.op_us[i] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      ++s.op_calls[i];
    } else {
      s.ops[i]->run(ctx);
    }
    if (s.observer) {
      outs.clear();
      for (int v : s.graph.nodes[i].outputs) outs.push_back(&s.bound[v]);
      s.observer(static_cast<int>(i), s.graph.nodes[i], outs);
    }
  }
  std::vector<Tensor> results;
  for (int v : s.graph.outputs) {
    const Tensor& src = s.bound[v];
    Tensor t = Tensor::allocate(src.dtype(), src.shape());
    std::memcpy(t.raw(), src.raw(), src.nbytes());
    results.push_back(std::move(t));
  }
  return results;
}

const Graph& Session::graph() const { return impl_->graph; }
const PassReport& Session::pass_report() const { return impl_->report; }
const MemoryPlan& Session::memory_plan() const { return impl_->plan; }
std::vector<Shape> Session::input_shapes() const {
  std::vector<Shape> s;
  for (int v : impl_->graph.inputs) s.push_back(impl_->graph.values[v].shape);
  return s;
}
void Session::set_observer(Observer observer) { impl_->observer = std::move(observer); }
void Session::enable_profiling(bool on) { impl_->profiling = on; }

std::vector<NodeProfile> Session::profile() const {
  std::vector<NodeProfile> p;
  for (std::size_t i = 0; i < impl_->ops.size(); ++i)
    p.push_back({impl_->graph.nodes[i].name, impl_->graph.nodes[i].op, impl_->ops[i]->kernel(),
                 impl_->op_us[i], impl_->op_calls[i]});
  return p;
}

std::string Session::describe() const {
  const Impl& s = *impl_;
  std::ostringstream o;
  o << "graph:   " << s.graph.summary() << "\n";
  if (s.options.optimize) o << "passes:  " << s.report.str() << "\n";
  auto kib = [](std::size_t b) {
    std::ostringstream k;
    k.setf(std::ios::fixed);
    k.precision(1);
    k << double(b) / 1024.0 << " KiB";
    return k.str();
  };
  o << "memory:  arena " << kib(s.plan.arena_bytes) << " (naive " << kib(s.plan.naive_bytes)
    << ", lower bound " << kib(s.plan.lower_bound) << "), scratch " << kib(s.scratch.size()) << "\n";
  o << "threads: " << s.options.num_threads << ", gemm backend: " << gemm_backend_name() << "\n";
  return o.str();
}

}  // namespace edgert
