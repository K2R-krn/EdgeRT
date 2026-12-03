// Every optimised kernel against the reference, over awkward sizes (not
// multiples of 8, K=1, N=1...) and with/without threads - edge tiles are
// where packing bugs hide.
#include <gtest/gtest.h>

#include <tuple>

#include "edgert/kernels/conv.h"
#include "edgert/kernels/gemm.h"
#include "edgert/kernels/reference.h"
#include "edgert/thread_pool.h"
#include "test_util.h"

using namespace edgert;

class GemmF32 : public ::testing::TestWithParam<std::tuple<int, int, int, int>> {};

TEST_P(GemmF32, MatchesReference) {
  const auto [M, N, K, threads] = GetParam();
  Tensor A = test::random_tensor({M, K}, 1), B = test::random_tensor({N, K}, 2);
  Tensor bias = test::random_tensor({M}, 3);
  Tensor want = Tensor::allocate(DType::kFloat32, {M, N});
  ref::gemm_nt(M, N, K, A.data<float>(), B.data<float>(), want.data<float>());
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n)
      want.data<float>()[m * N + n] = std::max(0.0f, want.data<float>()[m * N + n] + bias.data<float>()[m]);

  ThreadPool pool(threads);
  PackedWeightsF32 pa = pack_weights_f32(A.data<float>(), M, K);
  Tensor got = Tensor::allocate(DType::kFloat32, {M, N});
  gemm_f32(pa, N, B.data<float>(), /*b_sn=*/K, /*b_sk=*/1, bias.data<float>(), Clamp::relu(),
           got.data<float>(), N, &pool);
  EXPECT_LT(test::max_abs_diff(got, want), 1e-4f * static_cast<float>(K));

  // Same product with B stored transposed ([K, N]) - the 1x1-conv layout.
  Tensor Bt = Tensor::allocate(DType::kFloat32, {K, N});
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) Bt.data<float>()[k * N + n] = B.data<float>()[n * K + k];
  Tensor got2 = Tensor::allocate(DType::kFloat32, {M, N});
  gemm_f32(pa, N, Bt.data<float>(), 1, N, bias.data<float>(), Clamp::relu(), got2.data<float>(), N, &pool);
  EXPECT_EQ(test::max_abs_diff(got, got2), 0.0f);
}

INSTANTIATE_TEST_SUITE_P(Shapes, GemmF32,
                         ::testing::Values(std::make_tuple(1, 1, 1, 1), std::make_tuple(8, 8, 8, 1),
                                           std::make_tuple(7, 13, 5, 1), std::make_tuple(33, 70, 19, 3),
                                           std::make_tuple(64, 1, 300, 2), std::make_tuple(130, 257, 64, 4)));

struct ConvCase {
  int C, H, W, OC, K, stride, pad, group;
};

class ConvF32 : public ::testing::TestWithParam<ConvCase> {};

TEST_P(ConvF32, Im2colGemmAndDepthwiseMatchReference) {
  const ConvCase c = GetParam();
  Conv2DParams p;
  p.stride_h = p.stride_w = c.stride;
  p.pad_top = p.pad_left = p.pad_bottom = p.pad_right = c.pad;
  p.group = c.group;
  p.act = Clamp::relu6();
  Tensor x = test::random_tensor({1, c.C, c.H, c.W}, 10);
  Tensor w = test::random_tensor({c.OC, c.C / c.group, c.K, c.K}, 11);
  Tensor b = test::random_tensor({c.OC}, 12);
  const Shape ys = ref::conv2d_output_shape(x.shape(), w.shape(), p);
  Tensor want = Tensor::allocate(DType::kFloat32, ys);
  ref::conv2d(x, w, &b, p, want);
  const auto OH = ys[2], OW = ys[3];
  Tensor got = Tensor::allocate(DType::kFloat32, ys);
  ThreadPool pool(2);
  if (c.group == c.C && c.OC == c.C) {
    depthwise_conv_f32(x.data<float>(), w.data<float>(), b.data<float>(), c.C, c.H, c.W, c.K, c.K,
                       p, OH, OW, got.data<float>(), &pool);
  } else {
    ASSERT_EQ(c.group, 1);
    const std::int64_t Kdim = c.C * c.K * c.K;
    Tensor col = Tensor::allocate(DType::kFloat32, {Kdim, OH * OW});
    im2col<float>(x.data<float>(), c.C, c.H, c.W, c.K, c.K, p, OH, OW, 0.0f, col.data<float>(), &pool);
    PackedWeightsF32 pw = pack_weights_f32(w.data<float>(), c.OC, Kdim);
    gemm_f32(pw, OH * OW, col.data<float>(), 1, OH * OW, b.data<float>(), p.act, got.data<float>(),
             OH * OW, &pool);
  }
  EXPECT_LT(test::max_abs_diff(got, want), 1e-4f);
}

INSTANTIATE_TEST_SUITE_P(Shapes, ConvF32,
                         ::testing::Values(ConvCase{3, 9, 9, 8, 3, 2, 1, 1},    // stem-like
                                           ConvCase{5, 7, 6, 3, 3, 1, 1, 1},    // odd sizes
                                           ConvCase{4, 5, 5, 6, 1, 1, 0, 1},    // 1x1
                                           ConvCase{2, 8, 8, 3, 5, 1, 2, 1},    // 5x5
                                           ConvCase{16, 11, 11, 16, 3, 1, 1, 16},   // depthwise s1
                                           ConvCase{24, 12, 13, 24, 3, 2, 1, 24},   // depthwise s2
                                           ConvCase{3, 4, 4, 3, 3, 1, 0, 3}));      // dw, no pad

TEST(ThreadPool, ParallelForVisitsEveryIndexOnce) {
  ThreadPool pool(4);
  for (int round = 0; round < 50; ++round) {  // many jobs back to back: catches lost wake-ups
    std::vector<std::atomic<int>> hits(1000);
    pool.parallel_for(1000, [&](std::int64_t i) { hits[i].fetch_add(1); });
    for (auto& h : hits) ASSERT_EQ(h.load(), 1);
  }
}
