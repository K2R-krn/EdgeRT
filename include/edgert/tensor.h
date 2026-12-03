// tensor.h - the n-dimensional array that flows between operators.
//
// A Tensor is a *descriptor* (dtype + shape + quantization info) plus a pointer.
// It may own its memory (Tensor::allocate) or merely view memory owned by
// someone else (Tensor::view) - e.g. a slice of the activation arena, or
// weights inside a memory-mapped model file. Copying a Tensor is cheap: it
// copies the descriptor and shares ownership, never the bytes.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "edgert/aligned_buffer.h"
#include "edgert/common.h"

namespace edgert {

enum class DType : std::uint8_t {
  kFloat32 = 0,
  kInt8 = 1,
  kInt32 = 2,
  kUInt8 = 3,
  kInt64 = 4,
};

std::size_t dtype_size(DType t);
const char* dtype_name(DType t);

template <typename T>
constexpr DType dtype_of() {
  if constexpr (std::is_same_v<T, float>) return DType::kFloat32;
  else if constexpr (std::is_same_v<T, std::int8_t>) return DType::kInt8;
  else if constexpr (std::is_same_v<T, std::int32_t>) return DType::kInt32;
  else if constexpr (std::is_same_v<T, std::uint8_t>) return DType::kUInt8;
  else if constexpr (std::is_same_v<T, std::int64_t>) return DType::kInt64;
  else static_assert(sizeof(T) == 0, "unsupported tensor element type");
}

using Shape = std::vector<std::int64_t>;

std::int64_t num_elements(const Shape& s);
std::string shape_str(const Shape& s);

// Affine quantization: real_value = scale * (int_value - zero_point).
// Per-tensor: one scale/zero_point. Per-channel: one per slice along `axis`
// (used for weights, where each output channel gets its own scale).
struct QuantParams {
  std::vector<float> scales;
  std::vector<std::int32_t> zero_points;
  std::int32_t axis = -1;

  bool empty() const { return scales.empty(); }
  bool per_channel() const { return scales.size() > 1; }
};

class Tensor {
 public:
  Tensor() = default;

  // Owning tensor with fresh 64-byte-aligned storage (zero-filled).
  static Tensor allocate(DType dtype, Shape shape);
  // Non-owning view of memory someone else keeps alive.
  static Tensor view(DType dtype, Shape shape, void* data);
  // View that shares ownership of whatever `keep_alive` points to - e.g. a
  // memory-mapped model file, so weights stay valid as long as any tensor
  // still refers to them.
  static Tensor view(DType dtype, Shape shape, void* data, std::shared_ptr<void> keep_alive);

  DType dtype() const { return dtype_; }
  const Shape& shape() const { return shape_; }
  std::size_t rank() const { return shape_.size(); }
  std::int64_t dim(std::size_t i) const { return shape_.at(i); }
  std::int64_t numel() const { return num_elements(shape_); }
  std::size_t nbytes() const { return static_cast<std::size_t>(numel()) * dtype_size(dtype_); }
  bool defined() const { return data_ != nullptr; }

  void* raw() { return data_; }
  const void* raw() const { return data_; }

  template <typename T>
  T* data() {
    EDGERT_CHECK(dtype_of<T>() == dtype_, "tensor is " << dtype_name(dtype_) << ", requested "
                                                       << dtype_name(dtype_of<T>()));
    return static_cast<T*>(data_);
  }
  template <typename T>
  const T* data() const {
    return const_cast<Tensor*>(this)->data<T>();
  }

  // Same bytes, new shape (element count must match). Used by Flatten/Reshape.
  Tensor reshaped(Shape new_shape) const;

 private:
  DType dtype_ = DType::kFloat32;
  Shape shape_;
  void* data_ = nullptr;
  std::shared_ptr<void> owner_;  // keeps the bytes alive; null for plain views
};

}  // namespace edgert
