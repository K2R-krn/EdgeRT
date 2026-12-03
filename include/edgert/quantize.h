// quantize.h - the integer arithmetic behind int8 inference.
//
// Affine quantisation maps a real number r to an 8-bit integer q:
//
//     r = scale * (q - zero_point)          q in [-128, 127]
//
// A conv/FC output is  sum_k x[k] * w[k]  in real numbers. Substituting:
//
//     y_real = s_x * s_w * sum_k (qx[k] - zx) * qw[k]       (weights have zw = 0)
//            = s_x * s_w * ( sum qx*qw  -  zx * sum qw )
//
// so the expensive part is a pure int8 x int8 -> int32 dot product, and the
// zero-point correction (zx * sum qw) is a per-channel constant we fold into
// the bias at load time. Converting the int32 result to the output's scale:
//
//     qy = zy + (s_x * s_w / s_y) * acc
//
// The factor M = s_x*s_w/s_y is a real number, but integer-only hardware (and
// the Hexagon DSP / NPUs on phones) cannot multiply by it directly. We write
// M = M0 * 2^shift with M0 in [0.5, 1) stored as a Q31 fixed-point int32, and
// compute with one 64-bit multiply and a rounding shift - bit-exact with
// TensorFlow Lite / gemmlowp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace edgert {

// real_multiplier = multiplier / 2^31 * 2^shift
void quantize_multiplier(double real_multiplier, std::int32_t* multiplier, std::int32_t* shift);

// round(a * b / 2^31), saturating the single overflow case (INT32_MIN * INT32_MIN).
inline std::int32_t saturating_rounding_doubling_high_mul(std::int32_t a, std::int32_t b) {
  if (a == std::numeric_limits<std::int32_t>::min() && b == a)
    return std::numeric_limits<std::int32_t>::max();
  const std::int64_t ab = std::int64_t{a} * std::int64_t{b};
  const std::int64_t nudge = ab >= 0 ? (1ll << 30) : (1 - (1ll << 30));
  return static_cast<std::int32_t>((ab + nudge) / (1ll << 31));
}

// x / 2^exponent, rounding to nearest (ties away from zero).
inline std::int32_t rounding_divide_by_pot(std::int32_t x, int exponent) {
  if (exponent == 0) return x;
  const std::int32_t mask = static_cast<std::int32_t>((1ll << exponent) - 1);
  const std::int32_t remainder = x & mask;
  const std::int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

inline std::int32_t multiply_by_quantized_multiplier(std::int32_t x, std::int32_t multiplier,
                                                     std::int32_t shift) {
  const int left = shift > 0 ? shift : 0;
  const int right = shift > 0 ? 0 : -shift;
  return rounding_divide_by_pot(
      saturating_rounding_doubling_high_mul(x * (std::int32_t{1} << left), multiplier), right);
}

inline std::int8_t saturate_s8(std::int32_t v, std::int32_t lo = -128, std::int32_t hi = 127) {
  return static_cast<std::int8_t>(std::clamp(v, lo, hi));
}

inline std::int8_t quantize_value(float r, float scale, std::int32_t zero_point) {
  return saturate_s8(static_cast<std::int32_t>(std::lround(r / scale)) + zero_point);
}

inline float dequantize_value(std::int8_t q, float scale, std::int32_t zero_point) {
  return scale * static_cast<float>(std::int32_t{q} - zero_point);
}

// Pick scale/zero-point so [min, max] (widened to include 0, so that zero
// padding is exactly representable) maps onto [-128, 127].
void choose_activation_qparams(float min, float max, float* scale, std::int32_t* zero_point);

}  // namespace edgert
