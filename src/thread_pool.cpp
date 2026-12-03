#include "edgert/thread_pool.h"

#include "edgert/common.h"

namespace edgert {

ThreadPool::ThreadPool(int num_threads) {
  EDGERT_CHECK(num_threads >= 1, "thread pool needs at least one thread");
  for (int i = 1; i < num_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  wake_.notify_all();
  for (auto& t : workers_) t.join();
}

void ThreadPool::drain(const std::function<void(std::int64_t)>& fn, std::int64_t n) {
  // fetch_add hands every index to exactly one thread, without a lock.
  for (std::int64_t i = next_.fetch_add(1); i < n; i = next_.fetch_add(1)) fn(i);
}

void ThreadPool::worker_loop() {
  std::uint64_t seen = 0;
  for (;;) {
    const std::function<void(std::int64_t)>* job = nullptr;
    std::int64_t n = 0;
    {
      std::unique_lock<std::mutex> lock(mu_);
      // Re-check the predicate after every wake-up: condition variables can
      // wake spuriously, and we must not run the same job twice.
      wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_) return;
      seen = generation_;
      // Copy the job description while holding the lock, so a job that has
      // already finished (job_ == nullptr) or the next one cannot race with us.
      job = job_;
      n = job_size_;
      if (job == nullptr) continue;
      ++busy_;
    }
    drain(*job, n);
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (--busy_ == 0) done_.notify_one();
    }
  }
}

void ThreadPool::parallel_for(std::int64_t n, const std::function<void(std::int64_t)>& fn) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    job_ = &fn;
    job_size_ = n;
    next_.store(0);
    ++generation_;
  }
  wake_.notify_all();
  drain(fn, n);  // the caller is a worker too
  // Wait until no worker is still executing a task of this job. Workers that
  // never woke up for it are harmless: they will find next_ >= n and do nothing.
  std::unique_lock<std::mutex> lock(mu_);
  done_.wait(lock, [&] { return busy_ == 0; });
  job_ = nullptr;
}

}  // namespace edgert
