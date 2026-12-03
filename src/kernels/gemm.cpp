// gemm.cpp - packed, register-tiled, multi-threaded GEMM (float32 and int8).
//
// The idea in one paragraph: a naive GEMM reloads the same numbers from memory
// over and over. We instead (1) repack A and B so the micro-kernel reads both
// strictly sequentially, (2) compute an 8x8 block of C at a time, keeping all
// 64 partial sums in CPU registers for the whole K loop, so each loaded A value
// is used 8 times and each B value 8 times, and (3) hand blocks of C to
// different cores. The micro-kernel is the only code that differs per CPU:
// NEON intrinsics on ARM64, plain loops (auto-vectorised) elsewhere.
#include "edgert/kernels/gemm.h"

#include <algorithm>
#include <cstring>

#include "edgert/quantize.h"
#include "edgert/thread_pool.h"

#if defined(__aarch64__) && !defined(EDGERT_DISABLE_NEON)
#include <arm_neon.h>
#define EDGERT_NEON 1
#if defined(__ARM_FEATURE_DOTPROD)
#define EDGERT_DOTPROD 1
#endif
#endif

namespace edgert {

namespace {

// Output tiles handed to one thread: 4 x 16 micro-tiles = 32 rows x 128 cols.
constexpr std::int64_t kTileMPanels = 4;
constexpr std::int64_t kTileNPanels = 16;

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

// Scratch for packed B, reused across calls so inference does not malloc.
// thread_local: each caller thread (e.g. two Sessions on two threads) gets its own.
std::byte* scratch(std::size_t bytes) {
  thread_local AlignedBuffer buf;
  if (buf.size() < bytes) buf = AlignedBuffer(align_up(bytes * 2));  // grow geometrically
  return buf.data();
}

// ======================================================================
// float32 micro-kernels: acc[MR][NR] = sum_k a[k][0..MR) (x) b[k][0..NR)
// ======================================================================
#if EDGERT_NEON
void ukernel_f32(std::int64_t K, const float* a, const float* b, float acc[kMR][kNR]) {
  // 16 accumulator registers: row r, columns 0-3 and 4-7.
  float32x4_t c00 = vdupq_n_f32(0), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00,
              c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00, c60 = c00,
              c61 = c00, c70 = c00, c71 = c00;
  for (std::int64_t k = 0; k < K; ++k, a += kMR, b += kNR) {
    const float32x4_t a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4);
    const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4);
    // c_r += b * a[r]   (fused multiply-add by one lane of a)
    c00 = vfmaq_laneq_f32(c00, b0, a0, 0); c01 = vfmaq_laneq_f32(c01, b1, a0, 0);
    c10 = vfmaq_laneq_f32(c10, b0, a0, 1); c11 = vfmaq_laneq_f32(c11, b1, a0, 1);
    c20 = vfmaq_laneq_f32(c20, b0, a0, 2); c21 = vfmaq_laneq_f32(c21, b1, a0, 2);
    c30 = vfmaq_laneq_f32(c30, b0, a0, 3); c31 = vfmaq_laneq_f32(c31, b1, a0, 3);
    c40 = vfmaq_laneq_f32(c40, b0, a1, 0); c41 = vfmaq_laneq_f32(c41, b1, a1, 0);
    c50 = vfmaq_laneq_f32(c50, b0, a1, 1); c51 = vfmaq_laneq_f32(c51, b1, a1, 1);
    c60 = vfmaq_laneq_f32(c60, b0, a1, 2); c61 = vfmaq_laneq_f32(c61, b1, a1, 2);
    c70 = vfmaq_laneq_f32(c70, b0, a1, 3); c71 = vfmaq_laneq_f32(c71, b1, a1, 3);
  }
  vst1q_f32(acc[0], c00); vst1q_f32(acc[0] + 4, c01);
  vst1q_f32(acc[1], c10); vst1q_f32(acc[1] + 4, c11);
  vst1q_f32(acc[2], c20); vst1q_f32(acc[2] + 4, c21);
  vst1q_f32(acc[3], c30); vst1q_f32(acc[3] + 4, c31);
  vst1q_f32(acc[4], c40); vst1q_f32(acc[4] + 4, c41);
  vst1q_f32(acc[5], c50); vst1q_f32(acc[5] + 4, c51);
  vst1q_f32(acc[6], c60); vst1q_f32(acc[6] + 4, c61);
  vst1q_f32(acc[7], c70); vst1q_f32(acc[7] + 4, c71);
}
#elif defined(__GNUC__) || defined(__clang__)
// GCC/Clang vector extensions: portable SIMD that lowers to SSE/AVX on x86 (or
// whatever the target has). We spell out the register tile ourselves instead
// of trusting auto-vectorisation: measured on x86, GCC -O3 vectorised the plain
// loop version *badly* (7 GFLOPS) while this form reaches 26 (SSE2) / 61 (AVX2).
#if defined(__AVX__)
typedef float vf __attribute__((vector_size(32)));  // 8 floats = one row of the tile
constexpr int kVecPerRow = 1;
#else
typedef float vf __attribute__((vector_size(16)));  // 4 floats, two per row
constexpr int kVecPerRow = 2;
#endif
constexpr int kVecLen = kNR / kVecPerRow;
void ukernel_f32(std::int64_t K, const float* a, const float* b, float acc[kMR][kNR]) {
  vf c[kMR][kVecPerRow] = {};
  for (std::int64_t k = 0; k < K; ++k, a += kMR, b += kNR) {
    vf bv[kVecPerRow];
    std::memcpy(bv, b, sizeof(bv));  // memcpy = unaligned vector load, no UB
    for (int i = 0; i < kMR; ++i) {
      const float ai = a[i];  // scalar * vector broadcasts ai to every lane
      for (int v = 0; v < kVecPerRow; ++v) c[i][v] += ai * bv[v];
    }
  }
  for (int i = 0; i < kMR; ++i) std::memcpy(acc[i], c[i], sizeof(c[i]));
  static_assert(kVecLen * kVecPerRow == kNR);
}
#else
void ukernel_f32(std::int64_t K, const float* a, const float* b, float acc[kMR][kNR]) {
  float c[kMR][kNR] = {};
  for (std::int64_t k = 0; k < K; ++k, a += kMR, b += kNR)
    for (int i = 0; i < kMR; ++i)
      for (int j = 0; j < kNR; ++j) c[i][j] += a[i] * b[j];
  std::memcpy(acc, c, sizeof(c));
}
#endif

// ======================================================================
// int8 micro-kernels: groups of 4 k's; acc is int32.
// a: [Kp/4][MR][4]   b: [Kp/4][NR][4]
// ======================================================================
#if EDGERT_DOTPROD
void ukernel_s8(std::int64_t Kp, const std::int8_t* a, const std::int8_t* b,
                std::int32_t acc[kMR][kNR]) {
  int32x4_t c00 = vdupq_n_s32(0), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00,
            c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00, c60 = c00,
            c61 = c00, c70 = c00, c71 = c00;
  for (std::int64_t k = 0; k < Kp; k += 4, a += 4 * kMR, b += 4 * kNR) {
    const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);  // rows 0-3, rows 4-7
    const int8x16_t b0 = vld1q_s8(b), b1 = vld1q_s8(b + 16);  // cols 0-3, cols 4-7
    // SDOT: each int32 lane += dot product of 4 int8 pairs. One instruction
    // does 16 multiply-adds; this loop body does 256.
    c00 = vdotq_laneq_s32(c00, b0, a0, 0); c01 = vdotq_laneq_s32(c01, b1, a0, 0);
    c10 = vdotq_laneq_s32(c10, b0, a0, 1); c11 = vdotq_laneq_s32(c11, b1, a0, 1);
    c20 = vdotq_laneq_s32(c20, b0, a0, 2); c21 = vdotq_laneq_s32(c21, b1, a0, 2);
    c30 = vdotq_laneq_s32(c30, b0, a0, 3); c31 = vdotq_laneq_s32(c31, b1, a0, 3);
    c40 = vdotq_laneq_s32(c40, b0, a1, 0); c41 = vdotq_laneq_s32(c41, b1, a1, 0);
    c50 = vdotq_laneq_s32(c50, b0, a1, 1); c51 = vdotq_laneq_s32(c51, b1, a1, 1);
    c60 = vdotq_laneq_s32(c60, b0, a1, 2); c61 = vdotq_laneq_s32(c61, b1, a1, 2);
    c70 = vdotq_laneq_s32(c70, b0, a1, 3); c71 = vdotq_laneq_s32(c71, b1, a1, 3);
  }
  vst1q_s32(acc[0], c00); vst1q_s32(acc[0] + 4, c01);
  vst1q_s32(acc[1], c10); vst1q_s32(acc[1] + 4, c11);
  vst1q_s32(acc[2], c20); vst1q_s32(acc[2] + 4, c21);
  vst1q_s32(acc[3], c30); vst1q_s32(acc[3] + 4, c31);
  vst1q_s32(acc[4], c40); vst1q_s32(acc[4] + 4, c41);
  vst1q_s32(acc[5], c50); vst1q_s32(acc[5] + 4, c51);
  vst1q_s32(acc[6], c60); vst1q_s32(acc[6] + 4, c61);
  vst1q_s32(acc[7], c70); vst1q_s32(acc[7] + 4, c71);
}
#else
void ukernel_s8(std::int64_t Kp, const std::int8_t* a, const std::int8_t* b,
                std::int32_t acc[kMR][kNR]) {
  std::int32_t c[kMR][kNR] = {};
  for (std::int64_t k = 0; k < Kp; k += 4, a += 4 * kMR, b += 4 * kNR)
    for (int i = 0; i < kMR; ++i)
      for (int j = 0; j < kNR; ++j)
        for (int t = 0; t < 4; ++t)
          c[i][j] += std::int32_t{a[i * 4 + t]} * std::int32_t{b[j * 4 + t]};
  std::memcpy(acc, c, sizeof(c));
}
#endif

// ---------------------------------------------------------------- packing B
// Panel j of packed B holds columns [j*NR, j*NR+NR); columns past N are zero.
template <typename T, int KGroup>
void pack_b(std::int64_t N, std::int64_t K, std::int64_t Kp, const T* B, std::int64_t sn,
            std::int64_t sk, T* out, ThreadPool* pool) {
  const std::int64_t panels = ceil_div(N, kNR);
  parallel_for(pool, panels, [&](std::int64_t j) {
    T* dst = out + j * Kp * kNR;
    const std::int64_t n0 = j * kNR;
    const int nvalid = static_cast<int>(std::min<std::int64_t>(kNR, N - n0));
    for (std::int64_t k0 = 0; k0 < Kp; k0 += KGroup)
      for (int c = 0; c < kNR; ++c)
        for (int t = 0; t < KGroup; ++t) {
          const std::int64_t k = k0 + t;
          *dst++ = (c < nvalid && k < K) ? B[(n0 + c) * sn + k * sk] : T{0};
        }
  });
}

#if EDGERT_NEON
// Eight int32 accumulators -> eight int8 outputs, entirely in NEON registers.
// Bit-exact with multiply_by_quantized_multiplier() (tested in test_quantize):
//   vqrdmulhq_s32 is exactly SaturatingRoundingDoublingHighMul, and the
//   "fixup" makes vrshlq's round-half-up behave like round-half-away-from-zero.
inline void requant_row_neon(const std::int32_t* acc, std::int64_t m, const Requant& rq, std::int8_t* out) {
  const std::int32_t shift = rq.shift[m];
  const int32x4_t left = vdupq_n_s32(shift > 0 ? shift : 0);
  const int32x4_t right = vdupq_n_s32(shift > 0 ? 0 : shift);  // negative = shift right
  const int32x4_t mult = vdupq_n_s32(rq.multiplier[m]);
  const int32x4_t bias = vdupq_n_s32(rq.bias[m]);
  int32x4_t v[2] = {vaddq_s32(vld1q_s32(acc), bias), vaddq_s32(vld1q_s32(acc + 4), bias)};
  for (auto& x : v) {
    x = vqrdmulhq_s32(vshlq_s32(x, left), mult);
    const int32x4_t fixup = vshrq_n_s32(vandq_s32(x, right), 31);
    x = vrshlq_s32(vqaddq_s32(x, fixup), right);
    x = vaddq_s32(x, vdupq_n_s32(rq.zp_out));
  }
  // Narrow with saturation: int32 -> int16 -> int8, then the fused activation clamp.
  const int16x8_t h = vcombine_s16(vqmovn_s32(v[0]), vqmovn_s32(v[1]));
  int8x8_t q = vqmovn_s16(h);
  q = vmax_s8(q, vdup_n_s8(static_cast<std::int8_t>(rq.out_min)));
  q = vmin_s8(q, vdup_n_s8(static_cast<std::int8_t>(rq.out_max)));
  vst1_s8(out, q);
}
#endif

}  // namespace

const char* gemm_backend_name() {
#if EDGERT_DOTPROD
  return "NEON (fp32 FMA, int8 SDOT)";
#elif EDGERT_NEON
  return "NEON fp32 + portable int8";
#elif defined(__AVX__)
  return "GCC/Clang vector extensions (AVX) + portable int8";
#elif defined(__GNUC__) || defined(__clang__)
  return "GCC/Clang vector extensions (SSE) + portable int8";
#else
  return "portable C++";
#endif
}

// ====================================================================== fp32
PackedWeightsF32 pack_weights_f32(const float* A, std::int64_t M, std::int64_t K) {
  PackedWeightsF32 p;
  p.M = M;
  p.K = K;
  const std::int64_t panels = ceil_div(M, kMR);
  p.data = AlignedBuffer(static_cast<std::size_t>(panels * K * kMR) * sizeof(float), true);
  auto* dst = reinterpret_cast<float*>(p.data.data());
  for (std::int64_t pi = 0; pi < panels; ++pi)
    for (std::int64_t k = 0; k < K; ++k)
      for (int r = 0; r < kMR; ++r) {
        const std::int64_t m = pi * kMR + r;
        *dst++ = m < M ? A[m * K + k] : 0.0f;
      }
  return p;
}

void gemm_f32(const PackedWeightsF32& A, std::int64_t N, const float* B, std::int64_t b_sn,
              std::int64_t b_sk, const float* bias, Clamp act, float* C, std::int64_t ldc,
              ThreadPool* pool) {
  const std::int64_t M = A.M, K = A.K;
  const std::int64_t mp = ceil_div(M, kMR), np = ceil_div(N, kNR);
  auto* bp = reinterpret_cast<float*>(scratch(static_cast<std::size_t>(np * K * kNR) * sizeof(float)));
  pack_b<float, 1>(N, K, K, B, b_sn, b_sk, bp, pool);

  const std::int64_t tm = ceil_div(mp, kTileMPanels), tn = ceil_div(np, kTileNPanels);
  parallel_for(pool, tm * tn, [&](std::int64_t tile) {
    const std::int64_t ti = tile / tn, tj = tile % tn;
    float acc[kMR][kNR];
    for (std::int64_t pi = ti * kTileMPanels; pi < std::min(mp, (ti + 1) * kTileMPanels); ++pi)
      for (std::int64_t pj = tj * kTileNPanels; pj < std::min(np, (tj + 1) * kTileNPanels); ++pj) {
        ukernel_f32(K, A.panel(pi), bp + pj * K * kNR, acc);
        // Epilogue: bias + fused activation while the values are hot.
        const std::int64_t m0 = pi * kMR, n0 = pj * kNR;
        const int mv = static_cast<int>(std::min<std::int64_t>(kMR, M - m0));
        const int nv = static_cast<int>(std::min<std::int64_t>(kNR, N - n0));
        if (mv == kMR && nv == kNR) {
          // Full tile (the common case): constant trip counts, so the compiler
          // emits straight-line SIMD for the bias add, clamp and store.
          for (int i = 0; i < kMR; ++i) {
            const float b = bias ? bias[m0 + i] : 0.0f;
            float* crow = C + (m0 + i) * ldc + n0;
            for (int j = 0; j < kNR; ++j) crow[j] = std::min(std::max(acc[i][j] + b, act.min), act.max);
          }
        } else {
          for (int i = 0; i < mv; ++i) {
            const float b = bias ? bias[m0 + i] : 0.0f;
            float* crow = C + (m0 + i) * ldc + n0;
            for (int j = 0; j < nv; ++j) crow[j] = std::min(std::max(acc[i][j] + b, act.min), act.max);
          }
        }
      }
  });
}

// ====================================================================== int8
PackedWeightsS8 pack_weights_s8(const std::int8_t* A, std::int64_t M, std::int64_t K) {
  PackedWeightsS8 p;
  p.M = M;
  p.K = K;
  p.Kp = (K + 3) / 4 * 4;
  const std::int64_t panels = ceil_div(M, kMR);
  p.data = AlignedBuffer(static_cast<std::size_t>(panels * p.Kp * kMR), true);
  auto* dst = reinterpret_cast<std::int8_t*>(p.data.data());
  for (std::int64_t pi = 0; pi < panels; ++pi)
    for (std::int64_t k0 = 0; k0 < p.Kp; k0 += 4)
      for (int r = 0; r < kMR; ++r)
        for (int t = 0; t < 4; ++t) {
          const std::int64_t m = pi * kMR + r, k = k0 + t;
          *dst++ = (m < M && k < K) ? A[m * K + k] : std::int8_t{0};
        }
  p.row_sums.assign(static_cast<std::size_t>(M), 0);
  for (std::int64_t m = 0; m < M; ++m)
    for (std::int64_t k = 0; k < K; ++k) p.row_sums[m] += A[m * K + k];
  return p;
}

void gemm_s8(const PackedWeightsS8& A, std::int64_t N, const std::int8_t* B, std::int64_t b_sn,
             std::int64_t b_sk, const Requant& rq, std::int8_t* C, std::int64_t ldc,
             ThreadPool* pool) {
  const std::int64_t M = A.M, Kp = A.Kp;
  const std::int64_t mp = ceil_div(M, kMR), np = ceil_div(N, kNR);
  auto* bp = reinterpret_cast<std::int8_t*>(scratch(static_cast<std::size_t>(np * Kp * kNR)));
  pack_b<std::int8_t, 4>(N, A.K, Kp, B, b_sn, b_sk, bp, pool);

  const std::int64_t tm = ceil_div(mp, kTileMPanels), tn = ceil_div(np, kTileNPanels);
  parallel_for(pool, tm * tn, [&](std::int64_t tile) {
    const std::int64_t ti = tile / tn, tj = tile % tn;
    std::int32_t acc[kMR][kNR];
    for (std::int64_t pi = ti * kTileMPanels; pi < std::min(mp, (ti + 1) * kTileMPanels); ++pi)
      for (std::int64_t pj = tj * kTileNPanels; pj < std::min(np, (tj + 1) * kTileNPanels); ++pj) {
        ukernel_s8(Kp, A.panel(pi), bp + pj * Kp * kNR, acc);
        const std::int64_t m0 = pi * kMR, n0 = pj * kNR;
        const int mv = static_cast<int>(std::min<std::int64_t>(kMR, M - m0));
        const int nv = static_cast<int>(std::min<std::int64_t>(kNR, N - n0));
#if EDGERT_NEON
        if (nv == kNR) {
          for (int i = 0; i < mv; ++i) requant_row_neon(acc[i], m0 + i, rq, C + (m0 + i) * ldc + n0);
          continue;
        }
#endif
        for (int i = 0; i < mv; ++i) {
          const auto m = m0 + i;
          std::int8_t* crow = C + m * ldc + n0;
          for (int j = 0; j < nv; ++j) {
            const std::int32_t v =
                multiply_by_quantized_multiplier(acc[i][j] + rq.bias[m], rq.multiplier[m], rq.shift[m]);
            crow[j] = saturate_s8(v + rq.zp_out, rq.out_min, rq.out_max);
          }
        }
      }
  });
}

}  // namespace edgert
