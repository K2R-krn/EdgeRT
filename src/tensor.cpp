#include "edgert/tensor.h"

#include <algorithm>
#include <sstream>

namespace edgert {

std::size_t dtype_size(DType t) {
  switch (t) {
    case DType::kFloat32: return 4;
    case DType::kInt8: return 1;
    case DType::kInt32: return 4;
    case DType::kUInt8: return 1;
    case DType::kInt64: return 8;
  }
  EDGERT_CHECK(false, "unknown dtype " << static_cast<int>(t));
}

const char* dtype_name(DType t) {
  switch (t) {
    case DType::kFloat32: return "float32";
    case DType::kInt8: return "int8";
    case DType::kInt32: return "int32";
    case DType::kUInt8: return "uint8";
    case DType::kInt64: return "int64";
  }
  return "unknown";
}

std::int64_t num_elements(const Shape& s) {
  std::int64_t n = 1;
  for (auto d : s) {
    EDGERT_CHECK(d >= 0, "negative dimension in shape " << shape_str(s));
    n *= d;
  }
  return n;
}

std::string shape_str(const Shape& s) {
  std::ostringstream oss;
  oss << "[";
  for (std::size_t i = 0; i < s.size(); ++i) oss << (i ? ", " : "") << s[i];
  oss << "]";
  return oss.str();
}

Tensor Tensor::allocate(DType dtype, Shape shape) {
  Tensor t;
  t.dtype_ = dtype;
  t.shape_ = std::move(shape);
  auto buf = std::make_shared<AlignedBuffer>(std::max<std::size_t>(t.nbytes(), 1), /*zero=*/true);
  t.data_ = buf->data();
  t.owner_ = std::move(buf);
  return t;
}

Tensor Tensor::view(DType dtype, Shape shape, void* data) {
  Tensor t;
  t.dtype_ = dtype;
  t.shape_ = std::move(shape);
  t.data_ = data;
  return t;
}

Tensor Tensor::view(DType dtype, Shape shape, void* data, std::shared_ptr<void> keep_alive) {
  Tensor t = view(dtype, std::move(shape), data);
  t.owner_ = std::move(keep_alive);
  return t;
}

Tensor Tensor::reshaped(Shape new_shape) const {
  EDGERT_CHECK(num_elements(new_shape) == numel(),
               "cannot reshape " << shape_str(shape_) << " to " << shape_str(new_shape));
  Tensor t = *this;
  t.shape_ = std::move(new_shape);
  return t;
}

}  // namespace edgert
