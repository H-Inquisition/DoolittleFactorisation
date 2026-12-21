#include "cli.hpp"
#include "lu.hpp"
#include "matrix.hpp"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <vector>

/// Times the threaded factorisation and reports the Frobenius residual.
/// @param argc Argument count including the program name. Must be 3.
/// @param argv Program name, matrix dimension and total thread count.
/// @return 0 for a finite residual norm, or 1 for invalid arguments,
///         factorisation failure or a non-finite result.
int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: %s N THREADS\n", argv[0]);
    return 1;
  }

  const size_t n = parse_positive(argv[1]);
  const size_t num_threads = parse_positive(argv[2]);
  if (!valid_dimension(n) || num_threads == 0 || num_threads >= INT_MAX) {
    std::fprintf(stderr, "Invalid matrix size or thread count\n");
    return 1;
  }

  std::vector<double> a(n * n), l(n * n), u(n * n);
  generate(a, seed);

  const auto start = std::chrono::steady_clock::now();
  int status = threaded(a, l, u, n, num_threads);
  const auto end = std::chrono::steady_clock::now();

  if (status != 0) {
    std::fprintf(stderr, "%s\n", status == 1 ? "Zero pivot during factorisation"
                                           : "Could not start worker group");
    return 1;
  }

  const std::chrono::duration<double> elapsed = end - start;
  std::printf("Factorisation time: %.9f s\n", elapsed.count());

  double error = residual(a, l, u, n);
  std::printf("Frobenius residual: %.17g\n", error);
  return std::isfinite(error) ? 0 : 1;
}
