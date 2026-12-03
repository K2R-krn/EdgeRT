#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>

#include "edgert/format.h"
#include "test_util.h"

using namespace edgert;

TEST(Format, SaveThenLoadRoundTrips) {
  Graph g;
  Value in;
  in.name = "x";
  in.shape = {1, 4};
  g.inputs.push_back(g.add_value(in));
  int w = g.add_constant("w", test::random_tensor({3, 4}, 7));
  Value out;
  out.name = "y";
  out.shape = {1, 3};
  out.dtype = DType::kInt8;
  out.quant.scales = {0.5f};
  out.quant.zero_points = {-3};
  int y = g.add_value(out);
  Node n;
  n.op = "Gemm";
  n.name = "fc";
  n.inputs = {g.inputs[0], w, -1};
  n.outputs = {y};
  n.attrs.set("transB", std::int64_t{1});
  n.attrs.set("alpha", 1.0f);
  n.attrs.set("pads", std::vector<std::int64_t>{1, 2, 3, 4});
  n.attrs.set("note", std::string("hello"));
  g.add_node(n);
  g.outputs.push_back(y);

  const auto path = (std::filesystem::temp_directory_path() / "edgert_roundtrip.ert").string();
  save_model(g, path);
  Graph h = load_model(path);

  ASSERT_EQ(h.values.size(), 3u);
  ASSERT_EQ(h.nodes.size(), 1u);
  EXPECT_EQ(h.nodes[0].inputs, (std::vector<int>{0, 1, -1}));
  EXPECT_EQ(h.nodes[0].attrs.get_int("transB", 0), 1);
  EXPECT_EQ(h.nodes[0].attrs.get_ints("pads", {}), (std::vector<std::int64_t>{1, 2, 3, 4}));
  EXPECT_EQ(h.nodes[0].attrs.get_string("note", ""), "hello");
  EXPECT_EQ(h.values[2].quant.zero_points[0], -3);
  // Weights are memory-mapped, 64-byte aligned, and bit-identical.
  const Tensor& wt = h.values[1].data;
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(wt.raw()) % kAlignment, 0u);
  EXPECT_EQ(test::max_abs_diff(wt, g.values[1].data), 0.0f);
  std::remove(path.c_str());
}

TEST(Format, RejectsNonModelFiles) {
  const auto path = (std::filesystem::temp_directory_path() / "edgert_bad.ert").string();
  {
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fputs("definitely not a model file", f);
    std::fclose(f);
  }
  EXPECT_THROW(load_model(path), Error);
  std::remove(path.c_str());
}

TEST(Graph, TopologicalSortReordersNodes) {
  Graph g;
  auto val = [&](const char* name) {
    Value v;
    v.name = name;
    v.shape = {1};
    return g.add_value(v);
  };
  int a = val("a"), b = val("b"), c = val("c");
  g.inputs = {a};
  Node second{"Relu", "second", {b}, {c}, {}};
  Node first{"Relu", "first", {a}, {b}, {}};
  g.add_node(second);  // deliberately out of order
  g.add_node(first);
  g.outputs = {c};
  g.topological_sort();
  EXPECT_EQ(g.nodes[0].name, "first");
  EXPECT_EQ(g.nodes[1].name, "second");
}
