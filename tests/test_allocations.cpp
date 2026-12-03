// Proves the headline claim: once a Session is built, inference does not
// touch the heap - apart from the output tensors run() returns to the caller.
//
// We replace the global operator new for this test binary and count calls.
#include <gtest/gtest.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <new>

#include "edgert/session.h"
#include "test_util.h"

namespace {
std::atomic<long> g_allocations{0};
}

void* operator new(std::size_t n) {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace edgert;

namespace {
void check(const std::string& name, int threads) {
  const std::string path = std::string(EDGERT_MODELS_DIR) + "/" + name;
  if (!std::filesystem::exists(path)) GTEST_SKIP();
  Session s = Session::from_file(path, {threads, true});
  std::vector<Tensor> in = {test::random_tensor(s.input_shapes()[0], 1)};
  (void)s.run(in);  // warm-up: thread-local scratch buffers grow to size here
  const long before = g_allocations.load();
  std::vector<Tensor> out = s.run(in);
  const long during = g_allocations.load() - before;
  std::printf("    %s, %d thread(s): %ld heap allocations during run()\n", name.c_str(), threads, during);
  // Allowed: the result vector, plus a buffer and a shared_ptr control block
  // per output tensor. Everything else - every kernel - must allocate nothing.
  EXPECT_LE(during, 1 + 2 * static_cast<long>(out.size())) << name << ", " << threads << " threads";
}
}  // namespace

TEST(Allocations, DigitsRunDoesNotAllocate) { check("digits_cnn.ert", 1); }
TEST(Allocations, MobileNetV2RunDoesNotAllocate) { check("mobilenetv2.ert", 1); }
TEST(Allocations, MobileNetV2ThreadedRunDoesNotAllocate) { check("mobilenetv2.ert", 2); }
