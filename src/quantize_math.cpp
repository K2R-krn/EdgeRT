#include <cmath>

#include "edgert/common.h"
#include "edgert/quantize.h"

namespace edgert {

void quantize_multiplier(double real, std::int32_t* multiplier, std::int32_t* shift) {
  EDGERT_CHECK(real >= 0.0, "negative requantisation multiplier " << real);
  if (real == 0.0) {
    *multiplier = 0;
    *shift = 0;
    return;
  }
  int exp = 0;
  const double q = std::frexp(real, &exp);  // real = q * 2^exp, q in [0.5, 1)
  auto q_fixed = static_cast<std::int64_t>(std::llround(q * double(1ll << 31)));
  if (q_fixed == (1ll << 31)) {  // rounding pushed q up to exactly 1.0
    q_fixed /= 2;
    ++exp;
  }
  if (exp < -31) {  // too small to represent: the product is effectively zero
    *multiplier = 0;
    *shift = 0;
    return;
  }
  EDGERT_CHECK(exp <= 30, "requantisation multiplier " << real << " is too large");
  *multiplier = static_cast<std::int32_t>(q_fixed);
  *shift = exp;
}

void choose_activation_qparams(float min, float max, float* scale, std::int32_t* zero_point) {
  min = std::min(min, 0.0f);
  max = std::max(max, 0.0f);
  if (max - min < 1e-8f) max = min + 1e-8f;  // constant tensor: avoid scale 0
  *scale = (max - min) / 255.0f;
  // zero_point is the integer that represents real 0.0: -128 + (0 - min) / scale
  const float zp = -128.0f - min / *scale;
  *zero_point = static_cast<std::int32_t>(std::clamp(std::lround(zp), -128l, 127l));
}

}  // namespace edgert
