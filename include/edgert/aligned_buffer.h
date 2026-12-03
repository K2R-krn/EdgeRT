// aligned_buffer.h - an owning, cache-line-aligned block of raw memory.
//
// Why not std::vector<uint8_t>?
//   1. vector only guarantees alignof(max_align_t) (16 bytes). SIMD code and
//      cache-friendly kernels want 64.
//   2. vector value-initialises (zeroes) every byte on resize, which wastes
//      time for multi-megabyte activation arenas we are about to overwrite.
//
// The class is move-only: copying a 50 MB arena by accident would be a silent
// performance bug, so the copy constructor is deleted and the compiler stops us.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

#include "edgert/common.h"

namespace edgert {

class AlignedBuffer {
 public:
  AlignedBuffer() = default;

  explicit AlignedBuffer(std::size_t bytes, bool zero = false) : size_(bytes) {
    if (bytes == 0) return;
    // std::aligned_alloc requires size to be a multiple of the alignment.
    data_ = static_cast<std::byte*>(std::aligned_alloc(kAlignment, align_up(bytes)));
    if (data_ == nullptr) throw std::bad_alloc();
    if (zero) std::memset(data_, 0, bytes);
  }

  ~AlignedBuffer() { std::free(data_); }

  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  AlignedBuffer(AlignedBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
      std::free(data_);
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  std::byte* data() noexcept { return data_; }
  const std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }

 private:
  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace edgert
