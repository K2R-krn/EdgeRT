// bench_gemm - the optimisation ladder, measured on real MobileNetV2 shapes.
//
//   ./build/bench/bench_gemm --benchmark_counters_tabular=true
//
// GFLOPS = 2*M*N*K / time (one multiply + one add per term). For int8 it is
// really "GOPS", but the same formula makes the two comparable.
#include <benchmark/benchmark.h>

#include <random>
#include <vector>

#include "edgert/kernels/gemm.h"
#include "edgert/thread_pool.h"

using namespace edgert;

namespace {

struct Shape3 {
  std::int64_t M, N, K;
};
// args index -> a layer of MobileNetV2 (M = out channels, N = pixels, K = in channels * k*k)
const Shape3 kShapes[] = {
    {96, 112 * 112, 16},  // 1x1 expand at 112x112 (memory-bound: tiny K)
    {144, 56 * 56, 24},   // 1x1 expand at 56x56
    {32, 112 * 112, 27},  // the 3x3 stem conv after im2col
    {960, 7 * 7, 160},    // late 1x1 expand: small N, large M
    {256, 256, 256},      // a square reference point
};

void set_counters(benchmark::State& st, const Shape3& s) {
  // "Iteration-invariant rate": (value per iteration) x iterations / seconds.
  st.counters["GFLOPS"] = benchmark::Counter(2.0 * double(s.M * s.N * s.K) / 1e9,
                                             benchmark::Counter::kIsIterationInvariantRate);
  st.SetLabel(std::to_string(s.M) + "x" + std::to_string(s.N) + "x" + std::to_string(s.K));
}

std::vector<float> rand_f(std::int64_t n) {
  std::vector<float> v(static_cast<std::size_t>(n));
  std::mt19937 r(1);
  std::uniform_real_distribution<float> d(-1, 1);
  for (auto& x : v) x = d(r);
  return v;
}

// Step 1: the textbook triple loop, B in [K, N] layout like a 1x1 conv input.
void BM_Naive_f32(benchmark::State& st) {
  const Shape3 s = kShapes[st.range(0)];
  auto A = rand_f(s.M * s.K), B = rand_f(s.K * s.N), C = rand_f(s.M * s.N);
  for (auto _ : st) {
    for (std::int64_t m = 0; m < s.M; ++m)
      for (std::int64_t n = 0; n < s.N; ++n) {
        float acc = 0;
        for (std::int64_t k = 0; k < s.K; ++k) acc += A[m * s.K + k] * B[k * s.N + n];  // strided B
        C[m * s.N + n] = acc;
      }
    benchmark::DoNotOptimize(C.data());
  }
  set_counters(st, s);
}

// Steps 2-4: packed + register-tiled micro-kernel, optionally threaded.
void BM_Packed_f32(benchmark::State& st) {
  const Shape3 s = kShapes[st.range(0)];
  const int threads = static_cast<int>(st.range(1));
  auto A = rand_f(s.M * s.K), B = rand_f(s.K * s.N), C = rand_f(s.M * s.N);
  PackedWeightsF32 pa = pack_weights_f32(A.data(), s.M, s.K);
  ThreadPool pool(threads);
  for (auto _ : st) {
    gemm_f32(pa, s.N, B.data(), 1, s.N, nullptr, Clamp::none(), C.data(), s.N, &pool);
    benchmark::DoNotOptimize(C.data());
  }
  set_counters(st, s);
}

void BM_Packed_s8(benchmark::State& st) {
  const Shape3 s = kShapes[st.range(0)];
  const int threads = static_cast<int>(st.range(1));
  std::vector<std::int8_t> A(static_cast<std::size_t>(s.M * s.K)), B(static_cast<std::size_t>(s.K * s.N)),
      C(static_cast<std::size_t>(s.M * s.N));
  std::mt19937 r(2);
  for (auto& x : A) x = static_cast<std::int8_t>(r() % 255 - 127);
  for (auto& x : B) x = static_cast<std::int8_t>(r() % 255 - 127);
  std::vector<std::int32_t> bias(static_cast<std::size_t>(s.M), 0), mult(bias.size(), 1 << 30), shift(bias.size(), -8);
  Requant rq{bias.data(), mult.data(), shift.data(), 0, -128, 127};
  PackedWeightsS8 pa = pack_weights_s8(A.data(), s.M, s.K);
  ThreadPool pool(threads);
  for (auto _ : st) {
    gemm_s8(pa, s.N, B.data(), 1, s.N, rq, C.data(), s.N, &pool);
    benchmark::DoNotOptimize(C.data());
  }
  set_counters(st, s);
}

}  // namespace

BENCHMARK(BM_Naive_f32)->DenseRange(0, 4)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Packed_f32)->ArgsProduct({{0, 1, 2, 3, 4}, {1, 2, 4}})->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK(BM_Packed_s8)->ArgsProduct({{0, 1, 2, 3, 4}, {1, 2, 4}})->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK_MAIN();
