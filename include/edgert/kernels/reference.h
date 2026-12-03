// reference.h - slow, obviously-correct float32 kernels.
//
// These are the "ground truth". Every optimised kernel (blocked, threaded,
// int8, NEON) is tested by comparing its output against these. They are
// written for readability, not speed: plain nested loops, no tricks.
//
// Layout convention everywhere in EdgeRT: NCHW (batch, channel, height, width),
// which is what ONNX uses.
#pragma once

#include "edgert/kernels/params.h"
#include "edgert/tensor.h"

namespace edgert::ref {

// C[M x N] = A[M x K] * B[N x K]^T.  Both A and B are row-major with K
// contiguous, so every output element is a dot product of two contiguous rows.
void gemm_nt(std::int64_t M, std::int64_t N, std::int64_t K, const float* A, const float* B,
             float* C);

// Fully connected layer: y[b][o] = act( sum_k x[b][k] * w[o][k] + bias[o] ).
void fully_connected(const Tensor& x, const Tensor& w, const Tensor* bias, Clamp act, Tensor& y);

// Direct convolution. w: [OC, IC/group, KH, KW], bias: [OC] or nullptr.
void conv2d(const Tensor& x, const Tensor& w, const Tensor* bias, const Conv2DParams& p,
            Tensor& y);

void max_pool2d(const Tensor& x, const Pool2DParams& p, Tensor& y);
void global_avg_pool(const Tensor& x, Tensor& y);  // [N,C,H,W] -> [N,C,1,1]
void add(const Tensor& a, const Tensor& b, Clamp act, Tensor& y);  // same shape
void clamp(const Tensor& x, Clamp act, Tensor& y);
void softmax(const Tensor& x, Tensor& y);  // over the last axis
void batch_norm(const Tensor& x, const Tensor& scale, const Tensor& bias, const Tensor& mean,
                const Tensor& var, float epsilon, Tensor& y);

// Shape helpers shared with the optimised kernels.
Shape conv2d_output_shape(const Shape& x, const Shape& w, const Conv2DParams& p);
Shape pool2d_output_shape(const Shape& x, const Pool2DParams& p);

}  // namespace edgert::ref
