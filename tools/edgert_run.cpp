// edgert_run - command-line front end: inspect, run, benchmark, quantise.
//
//   edgert_run models/mobilenetv2.ert --describe
//   edgert_run models/mobilenetv2.ert --input models/mobilenetv2.input.bin
//              --expect models/mobilenetv2.expected.bin
//   edgert_run models/mobilenetv2.ert --bench 50 --threads 4 --profile
//   edgert_run models/digits_cnn.ert --quantize models/digits_cnn_int8.ert
//              --calib models/digits_calib_images.bin --calib-count 100
//   edgert_run models/digits_cnn_int8.ert --eval models/digits_test_images.bin
//              models/digits_test_labels.bin
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "edgert/format.h"
#include "edgert/kernels/gemm.h"
#include "edgert/quantizer.h"
#include "edgert/session.h"

using namespace edgert;

namespace {

void usage() {
  std::puts(
      "usage: edgert_run MODEL.ert [options]\n"
      "  --describe               print the optimised graph, kernels and memory plan\n"
      "  --threads N              worker threads (default 1)\n"
      "  --input FILE             raw float32 input (default: random normal)\n"
      "  --expect FILE            compare the output with this raw float32 file\n"
      "  --bench N                time N runs after 3 warm-up runs\n"
      "  --profile                per-node timing table (implies --bench 10 if unset)\n"
      "  --quantize OUT.ert       calibrate, quantise to int8 and save\n"
      "  --calib FILE             calibration inputs: K inputs back to back (raw float32)\n"
      "  --calib-count K          how many inputs FILE holds (default 8 random if no FILE)\n"
      "  --eval IMAGES LABELS     top-1 accuracy; LABELS is raw int32\n"
      "  --no-optimize            skip graph passes (to measure what they buy)");
}

Tensor random_input(const Shape& s, unsigned seed) {
  Tensor t = Tensor::allocate(DType::kFloat32, s);
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd;
  for (std::int64_t i = 0; i < t.numel(); ++i) t.data<float>()[i] = nd(rng);
  return t;
}

std::vector<Tensor> load_batch(const std::string& path, const Shape& one, std::int64_t count) {
  Shape all = one;
  all[0] = count;
  Tensor t = load_raw_f32(path, all);
  std::vector<Tensor> out;
  const auto per = t.numel() / count;
  for (std::int64_t i = 0; i < count; ++i) {
    Tensor x = Tensor::allocate(DType::kFloat32, one);
    std::memcpy(x.raw(), t.data<float>() + i * per, x.nbytes());
    out.push_back(std::move(x));
  }
  return out;
}

int argmax(const Tensor& t) {
  return static_cast<int>(std::max_element(t.data<float>(), t.data<float>() + t.numel()) - t.data<float>());
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc < 2 || std::string(argv[1]) == "--help") {
    usage();
    return argc < 2 ? 1 : 0;
  }
  const std::string model = argv[1];
  std::map<std::string, std::vector<std::string>> opt;
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    const int nargs = (k == "--eval") ? 2
                      : (k == "--describe" || k == "--profile" || k == "--no-optimize") ? 0
                                                                                       : 1;
    if (nargs > 0 && i + nargs >= argc) throw Error("missing value for " + k);
    std::vector<std::string> vals;
    for (int j = 0; j < nargs; ++j) vals.push_back(argv[++i]);
    opt[k] = vals;
  }
  auto has = [&](const char* k) { return opt.count(k) != 0; };
  auto get = [&](const char* k, const std::string& def) { return has(k) ? opt[k][0] : def; };

  SessionOptions so;
  so.num_threads = std::stoi(get("--threads", "1"));
  so.optimize = !has("--no-optimize");
  const auto t_load = std::chrono::steady_clock::now();
  Session session = Session::from_file(model, so);
  const double load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load).count();
  const Shape in_shape = session.input_shapes().at(0);
  std::printf("loaded %s in %.1f ms\n", model.c_str(), load_ms);
  if (has("--describe")) {
    std::cout << session.describe();
    session.enable_profiling(true);
    (void)session.run({random_input(in_shape, 0)});
    std::printf("\n%-4s %-28s %-18s %-22s\n", "#", "node", "op", "kernel");
    int i = 0;
    for (const auto& p : session.profile()) std::printf("%-4d %-28.28s %-18s %-22s\n", i++, p.name.c_str(), p.op.c_str(), p.kernel.c_str());
    session.enable_profiling(false);
  }

  if (has("--quantize")) {
    std::vector<std::vector<Tensor>> calib;
    if (has("--calib")) {
      const auto count = std::stoll(get("--calib-count", "8"));
      for (auto& t : load_batch(get("--calib", ""), in_shape, count)) calib.push_back({t});
    } else {
      for (unsigned i = 0; i < 8; ++i) calib.push_back({random_input(in_shape, 1000 + i)});
    }
    QuantizeReport rep;
    Graph q = quantize_model(session.graph(), calib, &rep);
    const std::string out = get("--quantize", "");
    save_model(q, out);
    std::printf("quantised with %zu calibration inputs: %s\nwrote %s (%.2f MB, was %.2f MB)\n", calib.size(),
                rep.str().c_str(), out.c_str(), double(std::filesystem::file_size(out)) / 1e6,
                double(std::filesystem::file_size(model)) / 1e6);
  }

  Tensor x = has("--input") ? load_raw_f32(get("--input", ""), in_shape) : random_input(in_shape, 0);
  std::vector<Tensor> y = session.run({x});
  std::printf("output %s, top-1 class %d\n", shape_str(y[0].shape()).c_str(), argmax(y[0]));

  if (has("--expect")) {
    Tensor want = load_raw_f32(get("--expect", ""), y[0].shape());
    double maxdiff = 0, dot = 0, na = 0, nb = 0;
    for (std::int64_t i = 0; i < want.numel(); ++i) {
      const double a = y[0].data<float>()[i], b = want.data<float>()[i];
      maxdiff = std::max(maxdiff, std::fabs(a - b));
      dot += a * b, na += a * a, nb += b * b;
    }
    std::printf("vs expected: max |diff| %.3g, cosine %.6f, top-1 %s\n", maxdiff, dot / std::sqrt(na * nb),
                argmax(y[0]) == argmax(want) ? "matches" : "DIFFERS");
  }

  if (has("--eval")) {
    const auto& files = opt["--eval"];
    const auto n = static_cast<std::int64_t>(std::filesystem::file_size(files[1]) / 4);
    auto images = load_batch(files[0], in_shape, n);
    std::vector<std::int32_t> labels(static_cast<std::size_t>(n));
    std::FILE* f = std::fopen(files[1].c_str(), "rb");
    if (!f || std::fread(labels.data(), 4, labels.size(), f) != labels.size()) throw Error("cannot read labels");
    std::fclose(f);
    std::int64_t ok = 0;
    for (std::int64_t i = 0; i < n; ++i) ok += argmax(session.run({images[i]})[0]) == labels[i];
    std::printf("accuracy: %lld / %lld = %.2f%%\n", static_cast<long long>(ok), static_cast<long long>(n),
                100.0 * double(ok) / double(n));
  }

  const int iters = has("--bench") ? std::stoi(get("--bench", "10")) : has("--profile") ? 10 : 0;
  if (iters > 0) {
    for (int i = 0; i < 3; ++i) (void)session.run({x});  // warm-up: caches, page-ins, thread wake-up
    session.enable_profiling(has("--profile"));
    std::vector<double> ms;
    for (int i = 0; i < iters; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      (void)session.run({x});
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    double mean = 0;
    for (double v : ms) mean += v;
    mean /= double(ms.size());
    std::printf("latency over %d runs (%d threads, %s): median %.3f ms, min %.3f ms, mean %.3f ms\n", iters,
                so.num_threads, gemm_backend_name(), ms[ms.size() / 2], ms.front(), mean);
    if (has("--profile")) {
      auto prof = session.profile();
      double total = 0;
      for (auto& p : prof) total += p.total_us;
      std::map<std::string, double> by_kernel;
      for (auto& p : prof) by_kernel[p.kernel] += p.total_us;
      std::printf("\n%-24s %10s %7s\n", "kernel", "ms/run", "share");
      std::vector<std::pair<std::string, double>> rows(by_kernel.begin(), by_kernel.end());
      std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.second > b.second; });
      for (auto& [k, us] : rows)
        std::printf("%-24s %10.3f %6.1f%%\n", k.c_str(), us / 1000.0 / iters, 100.0 * us / total);
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
