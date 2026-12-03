#include <gtest/gtest.h>

#include <filesystem>
#include <random>

#include "edgert/format.h"
#include "edgert/kernels/conv.h"
#include "edgert/kernels/gemm.h"
#include "edgert/quantize.h"
#include "edgert/quantizer.h"
#include "edgert/session.h"
#include "edgert/thread_pool.h"
#include "test_util.h"

using namespace edgert;

TEST(QuantMath, MultiplierRoundTrips) {
  for (double real : {0.75, 0.5, 1e-3, 0.0123456, 1.5, 3.9}) {
    std::int32_t m, s;
    quantize_multiplier(real, &m, &s);
    EXPECT_NEAR(double(m) / double(1ll << 31) * std::pow(2.0, s), real, real * 1e-9);
  }
}

TEST(QuantMath, FixedPointMatchesRealArithmetic) {
  // The integer pipeline must agree with round(x * real) to within 1 unit.
  std::mt19937 rng(5);
  std::uniform_int_distribution<std::int32_t> xs(-2000000, 2000000);
  std::uniform_real_distribution<double> reals(1e-5, 0.99);
  for (int i = 0; i < 20000; ++i) {
    const double real = reals(rng);
    const std::int32_t x = xs(rng);
    std::int32_t m, s;
    quantize_multiplier(real, &m, &s);
    const auto got = multiply_by_quantized_multiplier(x, m, s);
    ASSERT_LE(std::abs(got - std::lround(x * real)), 1) << x << " * " << real;
  }
}

TEST(QuantMath, ZeroIsExactlyRepresentable) {
  float s;
  std::int32_t z;
  choose_activation_qparams(-1.3f, 5.7f, &s, &z);
  EXPECT_EQ(dequantize_value(quantize_value(0.0f, s, z), s, z), 0.0f);
  choose_activation_qparams(0.0f, 6.0f, &s, &z);  // ReLU6 output
  EXPECT_EQ(z, -128);
}

TEST(GemmS8, MatchesIntegerReference) {
  // Exact test: the int8 GEMM + requantisation must equal a straightforward
  // scalar implementation of the same integer formula, bit for bit.
  std::mt19937 rng(9);
  std::uniform_int_distribution<int> d(-128, 127);
  for (auto [M, N, K] : {std::tuple{8, 8, 4}, std::tuple{13, 21, 37}, std::tuple{70, 9, 129}}) {
    std::vector<std::int8_t> A(M * K), B(N * K);
    for (auto& a : A) a = static_cast<std::int8_t>(d(rng));
    for (auto& b : B) b = static_cast<std::int8_t>(d(rng));
    std::vector<std::int32_t> bias(M), mult(M), shift(M);
    for (int m = 0; m < M; ++m) {
      bias[m] = d(rng) * 100;
      quantize_multiplier(0.0005 + 0.0001 * m, &mult[m], &shift[m]);
    }
    Requant rq{bias.data(), mult.data(), shift.data(), 3, -128, 127};
    PackedWeightsS8 pa = pack_weights_s8(A.data(), M, K);
    std::vector<std::int8_t> C(M * N);
    ThreadPool pool(3);
    gemm_s8(pa, N, B.data(), K, 1, rq, C.data(), N, &pool);
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        std::int32_t acc = 0;
        for (int k = 0; k < K; ++k) acc += A[m * K + k] * B[n * K + k];
        const auto want = saturate_s8(multiply_by_quantized_multiplier(acc + bias[m], mult[m], shift[m]) + 3);
        ASSERT_EQ(C[m * N + n], want) << M << "x" << N << "x" << K << " at " << m << "," << n;
      }
  }
}

TEST(AddS8, CloseToFloatAdd) {
  const float sa = 0.05f, sb = 0.11f, sy = 0.13f;
  const AddQuant q = make_add_quant(sa, 3, sb, -7, sy, 1, -128, 127);
  for (int a = -128; a < 128; a += 7)
    for (int b = -128; b < 128; b += 11) {
      const std::int8_t qa = static_cast<std::int8_t>(a), qb = static_cast<std::int8_t>(b);
      std::int8_t y;
      add_s8(&qa, &qb, 1, q, &y);
      const float real = sa * float(a - 3) + sb * float(b + 7);
      const float want = std::clamp(std::round(real / sy) + 1.0f, -128.0f, 127.0f);
      ASSERT_LE(std::fabs(float(y) - want), 1.0f);
    }
}

namespace {
std::string model(const std::string& n) { return std::string(EDGERT_MODELS_DIR) + "/" + n; }

std::vector<Tensor> slice_images(const Tensor& all, std::int64_t count) {
  std::vector<Tensor> out;
  const auto per = all.numel() / all.dim(0);
  for (std::int64_t i = 0; i < count; ++i)
    out.push_back(Tensor::view(DType::kFloat32, {1, all.dim(1), all.dim(2), all.dim(3)},
                               const_cast<float*>(all.data<float>()) + i * per));
  return out;
}

int argmax(const Tensor& t) {
  return static_cast<int>(std::max_element(t.data<float>(), t.data<float>() + t.numel()) - t.data<float>());
}
}  // namespace

TEST(Quantizer, DigitsInt8AccuracyWithinOnePercentOfFloat) {
  if (!std::filesystem::exists(model("digits_calib_images.bin"))) GTEST_SKIP();
  Session fp = Session::from_file(model("digits_cnn.ert"));
  Tensor calib = load_raw_f32(model("digits_calib_images.bin"), {100, 1, 8, 8});
  std::vector<std::vector<Tensor>> calib_set;
  for (auto& t : slice_images(calib, 100)) calib_set.push_back({t});
  QuantizeReport rep;
  Graph qg = quantize_model(fp.graph(), calib_set, &rep);
  EXPECT_EQ(rep.quantize_nodes, 1);    // only at the input
  EXPECT_EQ(rep.dequantize_nodes, 1);  // only at the output
  EXPECT_EQ(rep.float_nodes, 0);

  // Round-trip through a file to prove the int8 model is self-contained.
  const auto path = (std::filesystem::temp_directory_path() / "digits_int8.ert").string();
  save_model(qg, path);
  Session q8 = Session::from_file(path, {2, true});

  Tensor images = load_raw_f32(model("digits_test_images.bin"), {450, 1, 8, 8});
  std::vector<std::int32_t> labels(450);
  {
    std::FILE* f = std::fopen(model("digits_test_labels.bin").c_str(), "rb");
    ASSERT_EQ(std::fread(labels.data(), 4, 450, f), 450u);
    std::fclose(f);
  }
  int ok_fp = 0, ok_q = 0, agree = 0;
  auto imgs = slice_images(images, 450);
  for (int i = 0; i < 450; ++i) {
    const int a = argmax(fp.run({imgs[i]})[0]), b = argmax(q8.run({imgs[i]})[0]);
    ok_fp += a == labels[i];
    ok_q += b == labels[i];
    agree += a == b;
  }
  const double acc_fp = ok_fp / 450.0, acc_q = ok_q / 450.0;
  std::printf("    digits: float32 %.2f%%  int8 %.2f%%  top-1 agreement %.2f%%\n", acc_fp * 100,
              acc_q * 100, agree / 4.5);
  EXPECT_GT(acc_fp, 0.94);
  EXPECT_GT(acc_q, acc_fp - 0.01);
  std::remove(path.c_str());
}

TEST(Quantizer, MobileNetV2Int8StaysCloseToFloat) {
  if (!std::filesystem::exists(model("mobilenetv2.ert"))) GTEST_SKIP();
  Session fp = Session::from_file(model("mobilenetv2.ert"), {4, true});
  std::vector<std::vector<Tensor>> calib;
  for (int i = 0; i < 8; ++i) {
    Tensor x = Tensor::allocate(DType::kFloat32, {1, 3, 224, 224});
    std::mt19937 rng(100 + i);
    std::normal_distribution<float> nd;
    for (std::int64_t j = 0; j < x.numel(); ++j) x.data<float>()[j] = nd(rng);
    calib.push_back({x});
  }
  QuantizeReport rep;
  Session q8(quantize_model(fp.graph(), calib, &rep), {4, true});
  EXPECT_LT(rep.weight_bytes_after * 3, rep.weight_bytes_before);  // ~4x smaller
  Tensor x = load_raw_f32(model("mobilenetv2.input.bin"), {1, 3, 224, 224});
  Tensor a = fp.run({x})[0], b = q8.run({x})[0];
  double dot = 0, na = 0, nb = 0;
  for (std::int64_t i = 0; i < a.numel(); ++i) {
    dot += a.data<float>()[i] * b.data<float>()[i];
    na += a.data<float>()[i] * a.data<float>()[i];
    nb += b.data<float>()[i] * b.data<float>()[i];
  }
  const double cosine = dot / std::sqrt(na * nb);
  std::printf("    mobilenetv2: int8 vs float32 cosine similarity %.4f, top-1 %s\n", cosine,
              argmax(a) == argmax(b) ? "agrees" : "differs");
  EXPECT_GT(cosine, 0.97);
}
