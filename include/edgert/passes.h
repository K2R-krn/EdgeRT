// passes.h - graph optimisation passes.
//
// Each pass rewrites the Graph in place and returns how many changes it made,
// so the Session can log e.g. "folded 52 batch-norms, fused 35 activations".
//
// Pipeline (optimize() runs them in this order):
//   1. lower_onnx         ONNX ops -> EdgeRT's small canonical op set
//   2. fold_batch_norm    Conv + BatchNormalization -> Conv with new weights
//   3. fuse_activations   Conv/Gemm/Add + Clamp -> one op with a fused clamp
//   4. remove_dead_nodes  drop nodes whose results nobody reads
//
// Canonical ops after lowering:
//   Conv (+ act_min/act_max), Gemm (weights [out,in], + act), Add (+ act),
//   Clamp, MaxPool, GlobalAveragePool, Reshape (no data movement), Softmax,
//   BatchNormalization (only if it could not be folded)
#pragma once

#include <string>

#include "edgert/graph.h"

namespace edgert {

struct PassReport {
  int lowered = 0;
  int removed_identity = 0;
  int folded_batch_norm = 0;
  int fused_activations = 0;
  int removed_dead = 0;
  std::string str() const;
};

int lower_onnx(Graph& g, int* removed_identity = nullptr);
int fold_batch_norm(Graph& g);
int fuse_activations(Graph& g);
int remove_dead_nodes(Graph& g);

PassReport optimize(Graph& g);

// Every use of value `from` (node inputs and graph outputs) now uses `to`.
void replace_all_uses(Graph& g, int from, int to);

}  // namespace edgert
