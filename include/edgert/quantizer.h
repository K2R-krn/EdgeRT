// quantizer.h - post-training static quantisation (float32 graph -> int8 graph).
//
//   1. Calibrate: run the float model on a few representative inputs and
//      record the min/max of every activation tensor.
//   2. Choose per-tensor (scale, zero_point) for every activation from its
//      range, and per-output-channel symmetric scales for every weight tensor.
//      Per-channel matters: in a depthwise conv one channel's weights can be
//      100x larger than another's, and a single shared scale would crush the
//      small ones to zero.
//   3. Rewrite the graph: Conv / Gemm / Add / MaxPool / GlobalAveragePool /
//      Clamp / Reshape run on int8; anything else (e.g. Softmax) stays float.
//      Quantize / Dequantize nodes are inserted only where the two meet -
//      typically one at the input and one at the output.
//
// The result is an ordinary Graph that can be saved with save_model() (about
// 4x smaller) and executed by a normal Session.
#pragma once

#include <string>
#include <vector>

#include "edgert/graph.h"

namespace edgert {

struct QuantizeReport {
  int int8_nodes = 0, float_nodes = 0, quantize_nodes = 0, dequantize_nodes = 0;
  std::size_t weight_bytes_before = 0, weight_bytes_after = 0;
  std::string str() const;
};

// `graph` must already be optimised (e.g. Session(...).graph()).
Graph quantize_model(const Graph& graph, const std::vector<std::vector<Tensor>>& calibration_inputs,
                     QuantizeReport* report = nullptr);

}  // namespace edgert
