// gemm.h - matrix multiplication, the operation that is ~90% of CNN runtime.
//
//   C[M x N] = act( A[M x K] * B^T + bias[M] )
//
// A is always the weights (constant), so it is *packed once* at load time into
// the order the micro-kernel reads it. B is the activation: element (n, k)
// lives at B[n * b_sn + k * b_sk], which lets one routine handle
//   * fully-connected layers   (B = x[N, K], b_sn = K,  b_sk = 1)
//   * 1x1 convolutions         (B = x[K, H*W], b_sn = 1, b_sk = H*W) - no im2col
//   * im2col'd convolutions    (B = cols[K, OH*OW], b_sn = 1, b_sk = OH*OW)
//
// Optimisation ladder (each step is benchmarked in bench/):
//   1. naive triple loop                        ref::gemm_nt
//   2. packing + 8x8 register tile (scalar)     the compiler auto-vectorises it
//   3. same tile with NEON FMA intrinsics       on ARM64
//   4. + thread pool over output tiles
#pragma once

#include <cstdint>
#include <vector>

#include "edgert/aligned_buffer.h"
#include "edgert/kernels/params.h"

namespace edgert {

class ThreadPool;

inline constexpr int kMR = 8;  // micro-tile rows    (output channels)
inline constexpr int kNR = 8;  // micro-tile columns (output pixels)

// ---------------------------------------------------------------- float32
// Weights reorganised as ceil(M / MR) panels; panel p holds rows
// [p*MR, p*MR+MR) interleaved: for each k, MR consecutive floats.
struct PackedWeightsF32 {
  std::int64_t M = 0, K = 0;
  AlignedBuffer data;
  const float* panel(std::int64_t p) const {
    return reinterpret_cast<const float*>(data.data()) + p * K * kMR;
  }
};

PackedWeightsF32 pack_weights_f32(const float* A, std::int64_t M, std::int64_t K);

void gemm_f32(const PackedWeightsF32& A, std::int64_t N, const float* B, std::int64_t b_sn,
              std::int64_t b_sk, const float* bias, Clamp act, float* C, std::int64_t ldc,
              ThreadPool* pool);

// ---------------------------------------------------------------- int8
// int8 x int8 -> int32 accumulation. K is padded to a multiple of 4 because
// the ARM SDOT instruction multiplies groups of 4 int8 values at once.
// Panel layout: for each group of 4 k's, MR rows x 4 bytes.
struct PackedWeightsS8 {
  std::int64_t M = 0, K = 0, Kp = 0;  // Kp = K rounded up to a multiple of 4
  AlignedBuffer data;
  std::vector<std::int32_t> row_sums;  // sum_k A[m][k], needed for zero-point correction
  const std::int8_t* panel(std::int64_t p) const {
    return reinterpret_cast<const std::int8_t*>(data.data()) + p * Kp * kMR;
  }
};

PackedWeightsS8 pack_weights_s8(const std::int8_t* A, std::int64_t M, std::int64_t K);

// How every int32 accumulator becomes an int8 output (see quantize.h):
//   out = clamp( zp_out + requantize(acc + bias[m], multiplier[m], shift[m]) )
struct Requant {
  const std::int32_t* bias = nullptr;        // already includes -zp_in * row_sum
  const std::int32_t* multiplier = nullptr;  // per row (output channel)
  const std::int32_t* shift = nullptr;
  std::int32_t zp_out = 0;
  std::int32_t out_min = -128, out_max = 127;
};

void gemm_s8(const PackedWeightsS8& A, std::int64_t N, const std::int8_t* B, std::int64_t b_sn,
             std::int64_t b_sk, const Requant& rq, std::int8_t* C, std::int64_t ldc,
             ThreadPool* pool);

// Which micro-kernel the build uses - printed by tools so benchmarks are honest.
const char* gemm_backend_name();

}  // namespace edgert
