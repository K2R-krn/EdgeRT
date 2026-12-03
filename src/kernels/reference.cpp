// reference.cpp - the slow, obviously-correct float32 kernels.
//
// Read these first: every fast kernel in EdgeRT computes exactly the same
// thing, just with better memory access patterns, SIMD and threads.
#include "edgert/kernels/reference.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace edgert::ref {

namespace {
inline float apply(Clamp c, float v) { return std::min(std::max(v, c.min), c.max); }
}  // namespace

Shape conv2d_output_shape(const Shape& x, const Shape& w, const Conv2DParams& p) {
  EDGERT_CHECK(x.size() == 4 && w.size() == 4, "conv2d expects 4-D input and weight");
  EDGERT_CHECK(x[1] == w[1] * p.group,
               "input channels " << x[1] << " != weight in-channels " << w[1] << " * group "
                                 << p.group);
  const auto oh = conv_out_dim(x[2], w[2], p.stride_h, p.pad_top, p.pad_bottom, p.dilation_h);
  const auto ow = conv_out_dim(x[3], w[3], p.stride_w, p.pad_left, p.pad_right, p.dilation_w);
  return {x[0], w[0], oh, ow};
}

Shape pool2d_output_shape(const Shape& x, const Pool2DParams& p) {
  EDGERT_CHECK(x.size() == 4, "pool expects 4-D input");
  const auto oh = conv_out_dim(x[2], p.kernel_h, p.stride_h, p.pad_top, p.pad_bottom);
  const auto ow = conv_out_dim(x[3], p.kernel_w, p.stride_w, p.pad_left, p.pad_right);
  return {x[0], x[1], oh, ow};
}

void gemm_nt(std::int64_t M, std::int64_t N, std::int64_t K, const float* A, const float* B,
             float* C) {
  for (std::int64_t m = 0; m < M; ++m)
    for (std::int64_t n = 0; n < N; ++n) {
      // Accumulate in double so the reference is as exact as we can make it.
      double acc = 0.0;
      for (std::int64_t k = 0; k < K; ++k) acc += double(A[m * K + k]) * double(B[n * K + k]);
      C[m * N + n] = static_cast<float>(acc);
    }
}

void fully_connected(const Tensor& x, const Tensor& w, const Tensor* bias, Clamp act, Tensor& y) {
  const auto batch = x.dim(0);
  const auto in = x.numel() / batch;
  const auto out = w.dim(0);
  EDGERT_CHECK(w.dim(1) == in, "FC weight is " << shape_str(w.shape()) << " but input has " << in
                                                << " features");
  gemm_nt(batch, out, in, x.data<float>(), w.data<float>(), y.data<float>());
  float* yp = y.data<float>();
  for (std::int64_t b = 0; b < batch; ++b)
    for (std::int64_t o = 0; o < out; ++o) {
      float v = yp[b * out + o] + (bias ? bias->data<float>()[o] : 0.0f);
      yp[b * out + o] = apply(act, v);
    }
}

void conv2d(const Tensor& x, const Tensor& w, const Tensor* bias, const Conv2DParams& p,
            Tensor& y) {
  const auto N = x.dim(0), C = x.dim(1), H = x.dim(2), W = x.dim(3);
  const auto OC = w.dim(0), ICg = w.dim(1), KH = w.dim(2), KW = w.dim(3);
  const auto OH = y.dim(2), OW = y.dim(3);
  const auto OCg = OC / p.group;
  const float* xp = x.data<float>();
  const float* wp = w.data<float>();
  float* yp = y.data<float>();

  for (std::int64_t n = 0; n < N; ++n)
    for (std::int64_t oc = 0; oc < OC; ++oc) {
      const std::int64_t g = oc / OCg;  // which group this output channel belongs to
      for (std::int64_t oh = 0; oh < OH; ++oh)
        for (std::int64_t ow = 0; ow < OW; ++ow) {
          double acc = bias ? bias->data<float>()[oc] : 0.0;
          for (std::int64_t icg = 0; icg < ICg; ++icg) {
            const std::int64_t ic = g * ICg + icg;
            for (std::int64_t kh = 0; kh < KH; ++kh) {
              const std::int64_t ih = oh * p.stride_h - p.pad_top + kh * p.dilation_h;
              if (ih < 0 || ih >= H) continue;  // zero padding
              for (std::int64_t kw = 0; kw < KW; ++kw) {
                const std::int64_t iw = ow * p.stride_w - p.pad_left + kw * p.dilation_w;
                if (iw < 0 || iw >= W) continue;
                acc += double(xp[((n * C + ic) * H + ih) * W + iw]) *
                       double(wp[((oc * ICg + icg) * KH + kh) * KW + kw]);
              }
            }
          }
          yp[((n * OC + oc) * OH + oh) * OW + ow] = apply(p.act, static_cast<float>(acc));
        }
    }
}

void max_pool2d(const Tensor& x, const Pool2DParams& p, Tensor& y) {
  const auto N = x.dim(0), C = x.dim(1), H = x.dim(2), W = x.dim(3);
  const auto OH = y.dim(2), OW = y.dim(3);
  const float* xp = x.data<float>();
  float* yp = y.data<float>();
  for (std::int64_t nc = 0; nc < N * C; ++nc)
    for (std::int64_t oh = 0; oh < OH; ++oh)
      for (std::int64_t ow = 0; ow < OW; ++ow) {
        float best = -std::numeric_limits<float>::infinity();
        for (std::int64_t kh = 0; kh < p.kernel_h; ++kh)
          for (std::int64_t kw = 0; kw < p.kernel_w; ++kw) {
            const auto ih = oh * p.stride_h - p.pad_top + kh;
            const auto iw = ow * p.stride_w - p.pad_left + kw;
            if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;  // padding never wins
            best = std::max(best, xp[(nc * H + ih) * W + iw]);
          }
        yp[(nc * OH + oh) * OW + ow] = best;
      }
}

void global_avg_pool(const Tensor& x, Tensor& y) {
  const auto NC = x.dim(0) * x.dim(1), HW = x.dim(2) * x.dim(3);
  const float* xp = x.data<float>();
  float* yp = y.data<float>();
  for (std::int64_t i = 0; i < NC; ++i) {
    double s = 0;
    for (std::int64_t j = 0; j < HW; ++j) s += xp[i * HW + j];
    yp[i] = static_cast<float>(s / double(HW));
  }
}

void add(const Tensor& a, const Tensor& b, Clamp act, Tensor& y) {
  EDGERT_CHECK(a.numel() == b.numel(), "add expects equal shapes, got "
                                           << shape_str(a.shape()) << " and "
                                           << shape_str(b.shape()));
  const float *ap = a.data<float>(), *bp = b.data<float>();
  float* yp = y.data<float>();
  for (std::int64_t i = 0; i < a.numel(); ++i) yp[i] = apply(act, ap[i] + bp[i]);
}

void clamp(const Tensor& x, Clamp act, Tensor& y) {
  const float* xp = x.data<float>();
  float* yp = y.data<float>();
  for (std::int64_t i = 0; i < x.numel(); ++i) yp[i] = apply(act, xp[i]);
}

void softmax(const Tensor& x, Tensor& y) {
  const auto cols = x.shape().back();
  const auto rows = x.numel() / cols;
  const float* xp = x.data<float>();
  float* yp = y.data<float>();
  for (std::int64_t r = 0; r < rows; ++r) {
    const float* in = xp + r * cols;
    float* out = yp + r * cols;
    // Subtract the max first: exp(1000) overflows, exp(1000 - 1000) does not.
    const float mx = *std::max_element(in, in + cols);
    double sum = 0;
    for (std::int64_t c = 0; c < cols; ++c) {
      out[c] = std::exp(in[c] - mx);
      sum += out[c];
    }
    for (std::int64_t c = 0; c < cols; ++c) out[c] = static_cast<float>(out[c] / sum);
  }
}

void batch_norm(const Tensor& x, const Tensor& scale, const Tensor& bias, const Tensor& mean,
                const Tensor& var, float epsilon, Tensor& y) {
  const auto N = x.dim(0), C = x.dim(1);
  const auto HW = x.numel() / (N * C);
  const float* xp = x.data<float>();
  float* yp = y.data<float>();
  for (std::int64_t n = 0; n < N; ++n)
    for (std::int64_t c = 0; c < C; ++c) {
      const float inv = 1.0f / std::sqrt(var.data<float>()[c] + epsilon);
      const float s = scale.data<float>()[c] * inv;
      const float t = bias.data<float>()[c] - mean.data<float>()[c] * s;
      for (std::int64_t i = 0; i < HW; ++i) {
        const auto idx = (n * C + c) * HW + i;
        yp[idx] = xp[idx] * s + t;
      }
    }
}

}  // namespace edgert::ref
