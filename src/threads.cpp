#include "lu.hpp"

#include <barrier>
#include <climits>
#include <functional>
#include <latch>
#include <system_error>
#include <thread>
#include <vector>

namespace {

struct SharedData {
  std::span<const double> a;
  std::span<double> l;
  std::span<double> u;
  size_t n;
  size_t num_threads;
  std::barrier<> barrier{static_cast<std::ptrdiff_t>(num_threads)};
  std::latch start{1};
  bool ready = false;
  int pivot_status = 0;
};

/// Computes the entries assigned to one thread in every step.
/// @param data Matrices and synchronization state shared by all threads.
/// @param thread_id Thread index from 0 to num_threads - 1. Thread 0 computes the pivot.
/// @return No value. Writes entries to L and U and records the pivot status.
void factorize_partition(SharedData& data, size_t thread_id) {
  // A partial group must never enter a barrier that expects the full group.
  data.start.wait();
  if (!data.ready) {
    return;
  }

  for (size_t k = 0; k < data.n; ++k) {
    if (thread_id == 0) {
      data.pivot_status = pivot(data.a, data.l, data.u, data.n, k);
    }

    // Everyone needs the pivot and must agree on whether to continue.
    data.barrier.arrive_and_wait();
    if (data.pivot_status != 0) {
      break;
    }

    for (size_t j = k + 1 + thread_id; j < data.n; j += data.num_threads) {
      compute_row_and_column_entries(data.a, data.l, data.u, data.n, k, j);
    }

    // Even idle workers must wait before the next pivot can be computed.
    data.barrier.arrive_and_wait();
  }
}

} // namespace

int threaded(std::span<const double> a, std::span<double> l,
             std::span<double> u, size_t n, size_t num_threads) {
  if (num_threads == 0 || num_threads >= INT_MAX || n == 0 || n > a.size() / n ||
      a.size() != n * n || l.size() != a.size() || u.size() != a.size()) {
    return 2;
  }

  SharedData shared{a, l, u, n, num_threads};
  std::vector<std::thread> threads;
  threads.reserve(num_threads - 1);
  try {
    for (size_t thread_id = 1; thread_id < num_threads; ++thread_id) {
      threads.emplace_back(factorize_partition, std::ref(shared), thread_id);
    }
    shared.ready = true;
  } catch (const std::system_error&) {
    // Release and join the workers that started successfully.
    shared.ready = false;
  }

  shared.start.count_down();
  if (shared.ready) {
    factorize_partition(shared, 0);
  }
  for (auto& thread : threads) {
    thread.join();
  }
  return shared.ready ? shared.pivot_status : 3;
}
