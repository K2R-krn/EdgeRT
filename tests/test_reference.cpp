// Hand-checked cases for the reference kernels. If these are wrong, every
// other test is meaningless, so the numbers here are small enough to verify
// with pen and paper.
#include <gtest/gtest.h>

#include "edgert/kernels/reference.h"
#include "test_util.h"

using namespace edgert;

TEST(Reference, GemmNT) {
  // A = [[1,2],[3,4]], B rows = [[5,6],[7,8]]  ->  C = A * B^T
  float A[] = {1, 2, 3, 4}, B[] = {5, 6, 7, 8}, C[4];
  ref::gemm_nt(2, 2, 2, A, B, C);
  EXPECT_FLOAT_EQ(C[0], 17);  // 1*5 + 2*6
  EXPECT_FLOAT_EQ(C[1], 23);  // 1*7 + 2*8
  EXPECT_FLOAT_EQ(C[2], 39);
  EXPECT_FLOAT_EQ(C[3], 53);
}

TEST(Reference, Conv3x3SamePaddingWithBiasAndRelu) {
  // 1x1x3x3 input of ones, a 3x3 kernel of ones, pad 1: each output counts how
  // many input pixels the kernel covers (4 in corners, 6 on edges, 9 centre).
  Tensor x = Tensor::allocate(DType::kFloat32, {1, 1, 3, 3});
  Tensor w = Tensor::allocate(DType::kFloat32, {1, 1, 3, 3});
  Tensor b = Tensor::allocate(DType::kFloat32, {1});
  std::fill_n(x.data<float>(), 9, 1.0f);
  std::fill_n(w.data<float>(), 9, 1.0f);
  b.data<float>()[0] = -5.0f;
  Conv2DParams p;
  p.pad_top = p.pad_left = p.pad_bottom = p.pad_right = 1;
  p.act = Clamp::relu();
  Tensor y = Tensor::allocate(DType::kFloat32, ref::conv2d_output_shape(x.shape(), w.shape(), p));
  ref::conv2d(x, w, &b, p, y);
  const float expected[] = {0, 1, 0, 1, 4, 1, 0, 1, 0};  // relu(count - 5)
  for (int i = 0; i < 9; ++i) EXPECT_FLOAT_EQ(y.data<float>()[i], expected[i]) << i;
}

TEST(Reference, DepthwiseConvKeepsChannelsSeparate) {
  // group == channels: channel c only ever sees input channel c.
  Tensor x = Tensor::allocate(DType::kFloat32, {1, 2, 2, 2});
  Tensor w = Tensor::allocate(DType::kFloat32, {2, 1, 1, 1});
  for (int i = 0; i < 4; ++i) x.data<float>()[i] = 1.0f, x.data<float>()[4 + i] = 10.0f;
  w.data<float>()[0] = 2.0f;
  w.data<float>()[1] = 3.0f;
  Conv2DParams p;
  p.group = 2;
  Tensor y = Tensor::allocate(DType::kFloat32, ref::conv2d_output_shape(x.shape(), w.shape(), p));
  ref::conv2d(x, w, nullptr, p, y);
  EXPECT_FLOAT_EQ(y.data<float>()[0], 2.0f);
  EXPECT_FLOAT_EQ(y.data<float>()[4], 30.0f);
}

TEST(Reference, StridedConvOutputShape) {
  Conv2DParams p;
  p.stride_h = p.stride_w = 2;
  p.pad_top = p.pad_left = p.pad_bottom = p.pad_right = 1;
  EXPECT_EQ(ref::conv2d_output_shape({1, 3, 224, 224}, {32, 3, 3, 3}, p),
            (Shape{1, 32, 112, 112}));  // MobileNetV2's first layer
}

TEST(Reference, MaxPoolAndGlobalAvgPool) {
  Tensor x = Tensor::allocate(DType::kFloat32, {1, 1, 2, 2});
  float* xp = x.data<float>();
  xp[0] = 1, xp[1] = 5, xp[2] = -2, xp[3] = 4;
  Pool2DParams p;
  p.kernel_h = p.kernel_w = p.stride_h = p.stride_w = 2;
  Tensor mp = Tensor::allocate(DType::kFloat32, ref::pool2d_output_shape(x.shape(), p));
  ref::max_pool2d(x, p, mp);
  EXPECT_FLOAT_EQ(mp.data<float>()[0], 5.0f);
  Tensor gap = Tensor::allocate(DType::kFloat32, {1, 1, 1, 1});
  ref::global_avg_pool(x, gap);
  EXPECT_FLOAT_EQ(gap.data<float>()[0], 2.0f);
}

TEST(Reference, SoftmaxIsStableAndSumsToOne) {
  Tensor x = Tensor::allocate(DType::kFloat32, {1, 3});
  x.data<float>()[0] = 1000.0f;  // would overflow exp() without the max trick
  x.data<float>()[1] = 1000.0f;
  x.data<float>()[2] = -1000.0f;
  Tensor y = Tensor::allocate(DType::kFloat32, {1, 3});
  ref::softmax(x, y);
  EXPECT_NEAR(y.data<float>()[0], 0.5f, 1e-6);
  EXPECT_NEAR(y.data<float>()[1], 0.5f, 1e-6);
  EXPECT_NEAR(y.data<float>()[2], 0.0f, 1e-6);
}

TEST(Reference, BatchNormMatchesFormula) {
  Tensor x = test::random_tensor({1, 2, 3, 3}, 1);
  Tensor s = test::random_tensor({2}, 2, 0.5f, 1.5f), b = test::random_tensor({2}, 3);
  Tensor m = test::random_tensor({2}, 4), v = test::random_tensor({2}, 5, 0.1f, 2.0f);
  Tensor y = Tensor::allocate(DType::kFloat32, x.shape());
  ref::batch_norm(x, s, b, m, v, 1e-5f, y);
  const float* xp = x.data<float>();
  for (int c = 0; c < 2; ++c) {
    const float want = (xp[c * 9] - m.data<float>()[c]) /
                           std::sqrt(v.data<float>()[c] + 1e-5f) * s.data<float>()[c] +
                       b.data<float>()[c];
    EXPECT_NEAR(y.data<float>()[c * 9], want, 1e-5);
  }
}
