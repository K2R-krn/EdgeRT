// End-to-end: EdgeRT must reproduce ONNX Runtime's output for the same input.
// The expected outputs were written by converter/onnx_to_ert.py --test-vectors.
#include <gtest/gtest.h>

#include <filesystem>

#include "edgert/format.h"
#include "edgert/session.h"
#include "test_util.h"

using namespace edgert;

namespace {
std::string model_path(const std::string& name) { return std::string(EDGERT_MODELS_DIR) + "/" + name; }

void expect_matches_onnxruntime(const std::string& base, int threads, float tol) {
  const auto ert = model_path(base + ".ert");
  if (!std::filesystem::exists(ert)) GTEST_SKIP() << ert << " not generated (see README)";
  Session s = Session::from_file(ert, {threads, true});
  Tensor x = load_raw_f32(model_path(base + ".input.bin"), s.input_shapes()[0]);
  auto y = s.run({x});
  Tensor want = load_raw_f32(model_path(base + ".expected.bin"), y[0].shape());
  const float scale = std::max(1.0f, test::max_abs(want));
  EXPECT_LT(test::max_abs_diff(y[0], want), tol * scale) << base << " with " << threads << " threads";
}
}  // namespace

TEST(Session, DigitsCnnMatchesOnnxRuntime) { expect_matches_onnxruntime("digits_cnn", 1, 1e-5f); }
TEST(Session, DigitsCnnThreaded) { expect_matches_onnxruntime("digits_cnn", 4, 1e-5f); }
TEST(Session, MobileNetV2MatchesOnnxRuntime) { expect_matches_onnxruntime("mobilenetv2", 1, 1e-4f); }
TEST(Session, MobileNetV2Threaded) { expect_matches_onnxruntime("mobilenetv2", 4, 1e-4f); }

TEST(Session, MobileNetV2PassesAndMemoryPlan) {
  const auto ert = model_path("mobilenetv2.ert");
  if (!std::filesystem::exists(ert)) GTEST_SKIP();
  Session s = Session::from_file(ert);
  const PassReport& r = s.pass_report();
  EXPECT_EQ(r.folded_batch_norm, 52);  // every conv in MobileNetV2 has a BN
  EXPECT_EQ(r.fused_activations, 35);  // every ReLU6 lands inside its conv
  for (const Node& n : s.graph().nodes) {
    EXPECT_NE(n.op, "BatchNormalization");
    EXPECT_NE(n.op, "Clamp");
  }
  const MemoryPlan& p = s.memory_plan();
  EXPECT_LT(p.arena_bytes, p.naive_bytes / 4);  // sharing buys us a lot
  EXPECT_GE(p.arena_bytes, p.lower_bound);
}

TEST(Session, RejectsWrongInputShape) {
  const auto ert = model_path("digits_cnn.ert");
  if (!std::filesystem::exists(ert)) GTEST_SKIP();
  Session s = Session::from_file(ert);
  EXPECT_THROW(s.run({Tensor::allocate(DType::kFloat32, {1, 1, 4, 4})}), Error);
}

TEST(Session, RepeatedRunsAreDeterministic) {
  const auto ert = model_path("digits_cnn.ert");
  if (!std::filesystem::exists(ert)) GTEST_SKIP();
  Session s = Session::from_file(ert, {2, true});
  Tensor x = test::random_tensor(s.input_shapes()[0], 99, 0.0f, 1.0f);
  auto a = s.run({x});
  auto b = s.run({x});
  EXPECT_EQ(test::max_abs_diff(a[0], b[0]), 0.0f);
}
