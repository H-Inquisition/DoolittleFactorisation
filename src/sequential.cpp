#include "cli.hpp"
#include "lu.hpp"
#include "matrix.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

/// Times the sequential factorisation and reports the Frobenius residual.
/// @param argc Argument count including the program name. Must be 2.
/// @param argv Program name in argv[0] and positive matrix dimension in argv[1].
/// @return 0 for a finite residual norm, or 1 for invalid arguments,
///         factorisation failure or a non-finite result.
int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s N\n", argv[0]);
    return 1;
  }

  const size_t n = parse_positive(argv[1]);
  if (!valid_dimension(n)) {
    std::fprintf(stderr, "Invalid matrix size\n");
    return 1;
  }

  std::vector<double> a(n * n), l(n * n), u(n * n);
  generate(a, seed);

  const auto start = std::chrono::steady_clock::now();
  int status = sequential(a, l, u, n);
  const auto end = std::chrono::steady_clock::now();

  if (status != 0) {
    std::fprintf(stderr, "%s\n", status == 1 ? "Zero pivot during factorisation"
                                           : "Invalid matrix dimensions");
    return 1;
  }

  const std::chrono::duration<double> elapsed = end - start;
  std::printf("Factorisation time: %.9f s\n", elapsed.count());

  double error = residual(a, l, u, n);
  std::printf("Frobenius residual: %.17g\n", error);
  return std::isfinite(error) ? 0 : 1;
}
