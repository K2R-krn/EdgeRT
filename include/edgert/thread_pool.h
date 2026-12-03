// thread_pool.h - a small fixed-size pool for data-parallel loops.
//
// Creating a std::thread costs tens of microseconds - more than many layers
// take to run - so the workers are created once and parked on a condition
// variable between jobs. parallel_for hands out task indices through one
// atomic counter (dynamic scheduling: fast threads simply take more tasks),
// and the calling thread works too instead of sitting idle.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace edgert {

// A non-owning reference to any callable `void(std::int64_t)`.
// std::function would *copy* the lambda and may heap-allocate when its
// captures are large; that is exactly what an inference loop must not do.
// TaskRef is two pointers: the lambda's address and a function that knows how
// to call it. The caller guarantees the lambda outlives the call - true here,
// because parallel_for blocks until every task has finished.
class TaskRef {
 public:
  template <typename F, typename = std::enable_if_t<!std::is_same_v<std::decay_t<F>, TaskRef>>>
  TaskRef(F&& f)  // NOLINT: implicit on purpose, so lambdas convert at the call site
      : obj_(const_cast<void*>(static_cast<const void*>(&f))),
        call_([](void* o, std::int64_t i) { (*static_cast<std::remove_reference_t<F>*>(o))(i); }) {}
  void operator()(std::int64_t i) const { call_(obj_, i); }

 private:
  void* obj_;
  void (*call_)(void*, std::int64_t);
};

class ThreadPool {
 public:
  explicit ThreadPool(int num_threads);  // total threads including the caller
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return static_cast<int>(workers_.size()) + 1; }

  // Calls fn(i) for every i in [0, n), spread over all threads; returns when
  // all calls have finished. fn must be safe to call concurrently for
  // different i (each task writes its own slice of the output).
  void parallel_for(std::int64_t n, TaskRef fn);

 private:
  void worker_loop();
  void drain(TaskRef fn, std::int64_t n);

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable wake_, done_;
  const TaskRef* job_ = nullptr;
  std::int64_t job_size_ = 0;
  std::uint64_t generation_ = 0;   // bumped for every new job
  std::atomic<std::int64_t> next_{0};
  int busy_ = 0;                   // workers still inside the current job
  bool stop_ = false;
};

// Runs inline when pool is null or has one thread - kernels call this so they
// never need to care whether threading is enabled.
template <typename F>
inline void parallel_for(ThreadPool* pool, std::int64_t n, F&& fn) {
  if (pool == nullptr || pool->size() == 1 || n <= 1) {
    for (std::int64_t i = 0; i < n; ++i) fn(i);
  } else {
    pool->parallel_for(n, TaskRef(fn));
  }
}

}  // namespace edgert
