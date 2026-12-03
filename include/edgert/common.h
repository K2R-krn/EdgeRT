// common.h - error handling and small helpers used everywhere in EdgeRT.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

namespace edgert {

// Every recoverable failure (bad model file, shape mismatch, unsupported op)
// is reported as an edgert::Error. We use exceptions at the API boundary
// only; hot kernels never throw.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

namespace detail {
[[noreturn]] void fail(const char* file, int line, const std::string& msg);
}  // namespace detail

// EDGERT_CHECK(cond, "message " << value) - throws edgert::Error with file:line.
#define EDGERT_CHECK(cond, msg)                                       \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::ostringstream edgert_oss_;                                 \
      edgert_oss_ << "check failed: (" #cond "): " << msg;            \
      ::edgert::detail::fail(__FILE__, __LINE__, edgert_oss_.str());  \
    }                                                                 \
  } while (0)

// 64 bytes = one cache line on Apple M-series, Cortex-A and x86 cores.
// Aligning every buffer to it means a SIMD load never straddles two lines.
inline constexpr std::size_t kAlignment = 64;

constexpr std::size_t align_up(std::size_t n, std::size_t a = kAlignment) {
  return (n + a - 1) / a * a;
}

}  // namespace edgert
