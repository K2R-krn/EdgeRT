// params.h - plain-data parameter structs shared by kernels and the graph.
#pragma once

#include <cstdint>
#include <limits>

#include "edgert/common.h"

namespace edgert {

// A fused activation is just a clamp: ReLU = [0, +inf), ReLU6 = [0, 6].
// Representing every activation as (min, max) lets one code path handle all of
// them, in float *and* in int8 (where the bounds become quantized integers).
struct Clamp {
  float min = -std::numeric_limits<float>::infinity();
  float max = std::numeric_limits<float>::infinity();

  static Clamp none() { return {}; }
  static Clamp relu() { return {0.0f, std::numeric_limits<float>::infinity()}; }
  static Clamp relu6() { return {0.0f, 6.0f}; }
  bool is_none() const {
    return min == -std::numeric_limits<float>::infinity() &&
           max == std::numeric_limits<float>::infinity();
  }
};

struct Conv2DParams {
  int stride_h = 1, stride_w = 1;
  int pad_top = 0, pad_left = 0, pad_bottom = 0, pad_right = 0;
  int dilation_h = 1, dilation_w = 1;
  int group = 1;
  Clamp act;
};

struct Pool2DParams {
  int kernel_h = 1, kernel_w = 1;
  int stride_h = 1, stride_w = 1;
  int pad_top = 0, pad_left = 0, pad_bottom = 0, pad_right = 0;
};

// Output size of a convolution/pool along one spatial dimension.
inline std::int64_t conv_out_dim(std::int64_t in, std::int64_t kernel, std::int64_t stride,
                                 std::int64_t pad_begin, std::int64_t pad_end,
                                 std::int64_t dilation = 1) {
  const std::int64_t effective_k = dilation * (kernel - 1) + 1;
  const std::int64_t out = (in + pad_begin + pad_end - effective_k) / stride + 1;
  EDGERT_CHECK(out > 0, "convolution output dimension would be " << out);
  return out;
}

}  // namespace edgert
