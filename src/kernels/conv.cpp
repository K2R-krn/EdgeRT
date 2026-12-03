#include "edgert/kernels/conv.h"

#include "edgert/common.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "edgert/quantize.h"
#include "edgert/thread_pool.h"

namespace edgert {

namespace {
constexpr std::int64_t kMaxKernel = 16;

// Per-thread accumulator row for the int8 depthwise kernel: grows once, then
// is reused, so steady-state inference never touches the heap.
std::int32_t* acc_row(std::int64_t n) {
  thread_local std::vector<std::int32_t> buf;
  if (static_cast<std::int64_t>(buf.size()) < n) buf.resize(static_cast<std::size_t>(n));
  return buf.data();
}

// For output row/col o, the input coordinate of tap k is o*stride - pad + k*dil.
// Return the range [lo, hi) of outputs whose tap k lands inside [0, size).
inline void valid_range(std::int64_t size, std::int64_t out, std::int64_t stride,
                        std::int64_t pad, std::int64_t k, std::int64_t dil, std::int64_t* lo,
                        std::int64_t* hi) {
  const std::int64_t off = k * dil - pad;  // input = o*stride + off
  // o*stride + off >= 0        ->  o >= ceil(-off / stride)
  // o*stride + off <= size - 1 ->  o <= floor((size - 1 - off) / stride)
  std::int64_t l = off >= 0 ? 0 : (-off + stride - 1) / stride;
  std::int64_t h = size - 1 - off < 0 ? 0 : (size - 1 - off) / stride + 1;
  *lo = std::min(l, out);
  *hi = std::clamp(h, *lo, out);
}
}  // namespace

template <typename T>
void im2col(const T* x, std::int64_t C, std::int64_t H, std::int64_t W, std::int64_t KH,
            std::int64_t KW, const Conv2DParams& p, std::int64_t OH, std::int64_t OW, T pad, T* col,
            ThreadPool* pool) {
  const std::int64_t rows = C * KH * KW;
  parallel_for(pool, rows, [&](std::int64_t r) {
    const std::int64_t c = r / (KH * KW), kh = (r / KW) % KH, kw = r % KW;
    T* dst = col + r * OH * OW;
    const T* src = x + c * H * W;
    std::int64_t lo, hi;
    valid_range(W, OW, p.stride_w, p.pad_left, kw, p.dilation_w, &lo, &hi);
    for (std::int64_t oh = 0; oh < OH; ++oh, dst += OW) {
      const std::int64_t ih = oh * p.stride_h - p.pad_top + kh * p.dilation_h;
      if (ih < 0 || ih >= H) {
        std::fill(dst, dst + OW, pad);
        continue;
      }
      const T* in_row = src + ih * W + kw * p.dilation_w - p.pad_left;
      std::fill(dst, dst + lo, pad);
      if (p.stride_w == 1) {
        std::copy(in_row + lo, in_row + hi, dst + lo);
      } else {
        for (std::int64_t ow = lo; ow < hi; ++ow) dst[ow] = in_row[ow * p.stride_w];
      }
      std::fill(dst + hi, dst + OW, pad);
    }
  });
}

template void im2col<float>(const float*, std::int64_t, std::int64_t, std::int64_t, std::int64_t,
                            std::int64_t, const Conv2DParams&, std::int64_t, std::int64_t, float,
                            float*, ThreadPool*);
template void im2col<std::int8_t>(const std::int8_t*, std::int64_t, std::int64_t, std::int64_t,
                                  std::int64_t, std::int64_t, const Conv2DParams&, std::int64_t,
                                  std::int64_t, std::int8_t, std::int8_t*, ThreadPool*);

// Depthwise, row-at-a-time: for each output row, for each tap (kh, kw), add
// w[kh][kw] * (a shifted input row) into the whole output row. With stride 1
// the inner loop reads and writes contiguous memory, so the compiler turns it
// into SIMD. Bounds are handled by shrinking the loop range, never by an `if`
// inside the hot loop.
void depthwise_conv_f32(const float* x, const float* w, const float* bias, std::int64_t C,
                        std::int64_t H, std::int64_t W, std::int64_t KH, std::int64_t KW,
                        const Conv2DParams& p, std::int64_t OH, std::int64_t OW, float* y,
                        ThreadPool* pool) {
  EDGERT_CHECK(KW <= kMaxKernel, "depthwise kernel width " << KW << " > " << kMaxKernel);
  std::int64_t lo[kMaxKernel], hi[kMaxKernel];
  for (std::int64_t kw = 0; kw < KW; ++kw)
    valid_range(W, OW, p.stride_w, p.pad_left, kw, p.dilation_w, &lo[kw], &hi[kw]);
  parallel_for(pool, C, [&](std::int64_t c) {
    const float* xc = x + c * H * W;
    const float* wc = w + c * KH * KW;
    float* yc = y + c * OH * OW;
    const float b = bias ? bias[c] : 0.0f;
    for (std::int64_t oh = 0; oh < OH; ++oh) {
      float* out = yc + oh * OW;
      std::fill(out, out + OW, b);
      for (std::int64_t kh = 0; kh < KH; ++kh) {
        const std::int64_t ih = oh * p.stride_h - p.pad_top + kh * p.dilation_h;
        if (ih < 0 || ih >= H) continue;
        for (std::int64_t kw = 0; kw < KW; ++kw) {
          const float wv = wc[kh * KW + kw];
          const float* in = xc + ih * W + kw * p.dilation_w - p.pad_left;
          const std::int64_t s = p.stride_w;
          for (std::int64_t ow = lo[kw]; ow < hi[kw]; ++ow) out[ow] += wv * in[ow * s];
        }
      }
      for (std::int64_t ow = 0; ow < OW; ++ow) out[ow] = std::min(std::max(out[ow], p.act.min), p.act.max);
    }
  });
}

void depthwise_conv_s8(const std::int8_t* x, std::int32_t zp_in, const std::int8_t* w,
                       const Requant& rq, std::int64_t C, std::int64_t H, std::int64_t W,
                       std::int64_t KH, std::int64_t KW, const Conv2DParams& p, std::int64_t OH,
                       std::int64_t OW, std::int8_t* y, ThreadPool* pool) {
  EDGERT_CHECK(KW <= kMaxKernel, "depthwise kernel width " << KW << " > " << kMaxKernel);
  std::int64_t lo[kMaxKernel], hi[kMaxKernel];
  for (std::int64_t kw = 0; kw < KW; ++kw)
    valid_range(W, OW, p.stride_w, p.pad_left, kw, p.dilation_w, &lo[kw], &hi[kw]);
  parallel_for(pool, C, [&](std::int64_t c) {
    // Padding taps are skipped, which is exactly "multiply by (zp_in - zp_in) = 0":
    // here we subtract the zero-point per element instead of via row sums.
    std::int32_t* acc = acc_row(OW);
    const std::int8_t* xc = x + c * H * W;
    const std::int8_t* wc = w + c * KH * KW;
    std::int8_t* yc = y + c * OH * OW;
    for (std::int64_t oh = 0; oh < OH; ++oh) {
      std::fill(acc, acc + OW, rq.bias[c]);
      for (std::int64_t kh = 0; kh < KH; ++kh) {
        const std::int64_t ih = oh * p.stride_h - p.pad_top + kh * p.dilation_h;
        if (ih < 0 || ih >= H) continue;
        for (std::int64_t kw = 0; kw < KW; ++kw) {
          const std::int32_t wv = wc[kh * KW + kw];
          const std::int8_t* in = xc + ih * W + kw * p.dilation_w - p.pad_left;
          const std::int64_t s = p.stride_w;
          for (std::int64_t ow = lo[kw]; ow < hi[kw]; ++ow)
            acc[ow] += wv * (std::int32_t{in[ow * s]} - zp_in);
        }
      }
      for (std::int64_t ow = 0; ow < OW; ++ow) {
        const std::int32_t v = multiply_by_quantized_multiplier(acc[ow], rq.multiplier[c], rq.shift[c]);
        yc[oh * OW + ow] = saturate_s8(v + rq.zp_out, rq.out_min, rq.out_max);
      }
    }
  });
}

AddQuant make_add_quant(float scale_a, std::int32_t za, float scale_b, std::int32_t zb,
                        float scale_y, std::int32_t zy, std::int32_t out_min, std::int32_t out_max) {
  // TFLite's integer add: bring both inputs to a common scale with 20 bits of
  // headroom, add as int32, then rescale to the output's scale.
  AddQuant q{za, zb, zy, 0, 0, 0, 0, 0, 0, out_min, out_max};
  const double twice_max = 2.0 * std::max(scale_a, scale_b);
  quantize_multiplier(scale_a / twice_max, &q.ma, &q.sa);
  quantize_multiplier(scale_b / twice_max, &q.mb, &q.sb);
  quantize_multiplier(twice_max / ((1 << 20) * double(scale_y)), &q.my, &q.sy);
  return q;
}

void add_s8(const std::int8_t* a, const std::int8_t* b, std::int64_t n, const AddQuant& q,
            std::int8_t* y) {
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int32_t sa =
        multiply_by_quantized_multiplier((std::int32_t{a[i]} - q.za) * (1 << 20), q.ma, q.sa);
    const std::int32_t sb =
        multiply_by_quantized_multiplier((std::int32_t{b[i]} - q.zb) * (1 << 20), q.mb, q.sb);
    const std::int32_t v = multiply_by_quantized_multiplier(sa + sb, q.my, q.sy) + q.zy;
    y[i] = saturate_s8(v, q.out_min, q.out_max);
  }
}

void max_pool_s8(const std::int8_t* x, std::int64_t NC, std::int64_t H, std::int64_t W,
                 const Pool2DParams& p, std::int64_t OH, std::int64_t OW, std::int8_t* y) {
  // Max commutes with a monotonic affine map, so pooling the int8 values
  // directly is exact: output uses the input's scale and zero-point.
  for (std::int64_t nc = 0; nc < NC; ++nc)
    for (std::int64_t oh = 0; oh < OH; ++oh)
      for (std::int64_t ow = 0; ow < OW; ++ow) {
        std::int8_t best = -128;
        for (std::int64_t kh = 0; kh < p.kernel_h; ++kh)
          for (std::int64_t kw = 0; kw < p.kernel_w; ++kw) {
            const auto ih = oh * p.stride_h - p.pad_top + kh, iw = ow * p.stride_w - p.pad_left + kw;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) best = std::max(best, x[(nc * H + ih) * W + iw]);
          }
        y[(nc * OH + oh) * OW + ow] = best;
      }
}

void global_avg_pool_s8(const std::int8_t* x, std::int64_t NC, std::int64_t HW, std::int32_t zp_in,
                        std::int32_t multiplier, std::int32_t shift, std::int32_t zp_out,
                        std::int8_t* y) {
  for (std::int64_t i = 0; i < NC; ++i) {
    std::int32_t sum = 0;
    for (std::int64_t j = 0; j < HW; ++j) sum += std::int32_t{x[i * HW + j]} - zp_in;
    // multiplier encodes s_in / (s_out * HW): the division by HW is folded in.
    y[i] = saturate_s8(multiply_by_quantized_multiplier(sum, multiplier, shift) + zp_out);
  }
}

void quantize_f32_s8(const float* x, std::int64_t n, float scale, std::int32_t zp, std::int8_t* y) {
  const float inv = 1.0f / scale;
  for (std::int64_t i = 0; i < n; ++i)
    y[i] = saturate_s8(static_cast<std::int32_t>(std::lround(x[i] * inv)) + zp);
}

void dequantize_s8_f32(const std::int8_t* x, std::int64_t n, float scale, std::int32_t zp, float* y) {
  for (std::int64_t i = 0; i < n; ++i) y[i] = scale * static_cast<float>(std::int32_t{x[i]} - zp);
}

}  // namespace edgert
