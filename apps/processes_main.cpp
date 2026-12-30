#include "cli.hpp"
#include "lu.hpp"
#include "matrix.hpp"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <new>
#include <sys/mman.h>

namespace {

/// Times process creation, factorisation and shutdown. Optional verification runs last.
int run(std::span<const double> A, size_t dim, size_t process_count,
        bool check_residual) {
  // A single anonymous mapping provides two zero-filled, shared matrices.
  const size_t entries = dim * dim;
  const size_t bytes = 2 * entries * sizeof(double);
  void* mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (mapping == MAP_FAILED) {
    std::perror("mmap");
    return 1;
  }
  auto* data = static_cast<double*>(mapping);
  std::span<double> L(data, entries);
  std::span<double> U(data + entries, entries);

  const auto start = std::chrono::steady_clock::now();
  const int status = processes(A, L, U, dim, process_count);
  const auto end = std::chrono::steady_clock::now();

  if (status != 0) {
    munmap(mapping, bytes);
    std::fprintf(stderr, "%s\n",
                 status == 1 ? "Zero pivot during factorisation"
                             : "Process or pipe failure");
    return 1;
  }

  const std::chrono::duration<double> elapsed = end - start;
  std::printf("Factorisation time: %.5f s\n", elapsed.count());

  if (!check_residual) {
    munmap(mapping, bytes);
    return 0;
  }

  const double residual_norm = residual(A, L, U, dim);
  munmap(mapping, bytes);
  std::printf("Frobenius residual: %.5e\n", residual_norm);
  return std::isfinite(residual_norm) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
  std::optional<unsigned> seed;
  bool check_residual;
  if (!parse_options(argc, argv, 3, seed, check_residual)) {
    std::fprintf(stderr, "Usage: %s N PROCESSES [--frobenius] [--seed SEED]\n", argv[0]);
    return 1;
  }

  const size_t dim = parse_positive(argv[1]);
  const size_t process_count = parse_positive(argv[2]);
  if (!valid_dimension(dim) || dim * dim > SIZE_MAX / sizeof(double) / 2 ||
      process_count == 0 || process_count >= INT_MAX) {
    std::fprintf(stderr, "Invalid matrix size or process count\n");
    return 1;
  }

  try {
    const auto A = generate(dim, seed);
    return run(A, dim, process_count, check_residual);
  } catch (const std::bad_alloc&) {
    std::fprintf(stderr, "Could not allocate input matrix\n");
    return 1;
  }
}
