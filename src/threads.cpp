#include "lu.hpp"

#include <barrier>
#include <chrono>
#include <climits>
#include <exception>
#include <latch>
#include <semaphore>
#include <thread>
#include <vector>

namespace {

struct SharedData;

struct NextPivot {
  SharedData& shared;
  void operator()() const noexcept;
};

struct SharedData {
  std::span<const double> A;
  std::span<double> L;
  std::span<double> U;
  size_t dim;
  size_t thread_count;
  size_t pivot_idx = 0;
  int status = 0;
  std::counting_semaphore<> ready{0};
  std::latch start{1};
  std::barrier<NextPivot> step_barrier{
      static_cast<std::ptrdiff_t>(thread_count), NextPivot{*this}};
};

// The barrier runs this once after all workers finish the current step.
void NextPivot::operator()() const noexcept {
  ++shared.pivot_idx;
  shared.status = compute_pivot(shared.A, shared.L, shared.U,
                                shared.dim, shared.pivot_idx);
}

void worker(SharedData* shared, size_t idx) {
  if (idx != 0) {
    shared->ready.release();
    shared->start.wait();
  }

  while (shared->status == 0 && shared->pivot_idx + 1 < shared->dim) {
    compute_partition(shared->A, shared->L, shared->U, shared->dim,
                      shared->pivot_idx, idx, shared->thread_count);
    shared->step_barrier.arrive_and_wait();
  }
}

} // namespace

int threaded(std::span<const double> A,
             std::span<double> L, std::span<double> U,
             size_t dim, size_t thread_count) {
  if (thread_count == 0 || thread_count >= INT_MAX ||
      dim == 0 || dim > A.size() / dim ||
      A.size() != dim * dim ||
      L.size() != A.size() || U.size() != A.size()) {
    return 2;
  }

  SharedData shared{A, L, U, dim, thread_count};
  std::vector<std::thread> workers;
  try {
    // Allocate before starting any thread that will wait on the latch.
    workers.reserve(thread_count - 1);
    for (size_t idx = 1; idx < thread_count; ++idx) {
      workers.emplace_back(worker, &shared, idx);
    }
  } catch (const std::exception&) {
    shared.status = 3;
  }

  // Wait for one signal per worker, with a single deadline for the group.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  for (size_t idx = 0; idx < workers.size() && shared.status == 0; ++idx) {
    if (!shared.ready.try_acquire_until(deadline)) {
      shared.status = 4;
    }
  }

  if (shared.status == 0) {
    shared.status = compute_pivot(A, L, U, dim, 0);
  }
  shared.start.count_down();
  worker(&shared, 0);
  for (auto& thread : workers) {
    thread.join();
  }
  return shared.status;
}
