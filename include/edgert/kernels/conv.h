// conv.h - convolution building blocks and the small int8 operators.
//
// A regular convolution is turned into a GEMM:
//   * 1x1 / stride 1 / no padding: the input [C, H*W] already *is* the GEMM's
//     B matrix - no copy at all (this is ~95% of MobileNetV2's FLOPs).
//   * anything else: im2col copies every receptive field into a column of a
//     [C*KH*KW, OH*OW] matrix, then one GEMM computes all outputs.
// Depthwise convolution (one filter per channel) has too little work per
// channel for GEMM to pay off, so it has its own direct kernel.
#pragma once

#include <cstdint>

#include "edgert/kernels/gemm.h"
#include "edgert/kernels/params.h"

namespace edgert {

class ThreadPool;

// x: one image's channels [C, H, W]. col: [C*KH*KW, OH*OW]. Out-of-bounds
// taps are filled with `pad` (0.0f for float, the zero-point for int8).
template <typename T>
void im2col(const T* x, std::int64_t C, std::int64_t H, std::int64_t W, std::int64_t KH,
            std::int64_t KW, const Conv2DParams& p, std::int64_t OH, std::int64_t OW, T pad, T* col,
            ThreadPool* pool);

// Depthwise: x [C,H,W], w [C,KH,KW], y [C,OH,OW] for one image.
void depthwise_conv_f32(const float* x, const float* w, const float* bias, std::int64_t C,
                        std::int64_t H, std::int64_t W, std::int64_t KH, std::int64_t KW,
                        const Conv2DParams& p, std::int64_t OH, std::int64_t OW, float* y,
                        ThreadPool* pool);

void depthwise_conv_s8(const std::int8_t* x, std::int32_t zp_in, const std::int8_t* w,
                       const Requant& rq, std::int64_t C, std::int64_t H, std::int64_t W,
                       std::int64_t KH, std::int64_t KW, const Conv2DParams& p, std::int64_t OH,
                       std::int64_t OW, std::int8_t* y, ThreadPool* pool);

// ---- small int8 operators (integer-only arithmetic) ----
struct AddQuant {
  std::int32_t za, zb, zy;
  std::int32_t ma, sa, mb, sb, my, sy;  // multipliers/shifts for the TFLite-style add
  std::int32_t out_min, out_max;
};
AddQuant make_add_quant(float scale_a, std::int32_t za, float scale_b, std::int32_t zb,
                        float scale_y, std::int32_t zy, std::int32_t out_min, std::int32_t out_max);
void add_s8(const std::int8_t* a, const std::int8_t* b, std::int64_t n, const AddQuant& q,
            std::int8_t* y);

void max_pool_s8(const std::int8_t* x, std::int64_t NC, std::int64_t H, std::int64_t W,
                 const Pool2DParams& p, std::int64_t OH, std::int64_t OW, std::int8_t* y);

// mean over H*W, rescaled from the input's scale to the output's.
void global_avg_pool_s8(const std::int8_t* x, std::int64_t NC, std::int64_t HW, std::int32_t zp_in,
                        std::int32_t multiplier, std::int32_t shift, std::int32_t zp_out,
                        std::int8_t* y);

void quantize_f32_s8(const float* x, std::int64_t n, float scale, std::int32_t zp, std::int8_t* y);
void dequantize_s8_f32(const std::int8_t* x, std::int64_t n, float scale, std::int32_t zp, float* y);

}  // namespace edgert
