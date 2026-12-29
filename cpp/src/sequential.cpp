#include "cli.hpp"
#include "lu.hpp"
#include "matrix.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

/// Times sequential factorisation and optionally checks the Frobenius residual.
int main(int argc, char** argv) {
  const bool check_residual = argc == 3 && std::string_view(argv[2]) == "--frobenius";
  if (argc != 2 && !check_residual) {
    std::fprintf(stderr, "Usage: %s N [--frobenius]\n", argv[0]);
    return 1;
  }

  const size_t dim = parse_positive(argv[1]);
  if (!valid_dimension(dim)) {
    std::fprintf(stderr, "Invalid matrix size\n");
    return 1;
  }

  const auto A = generate(dim, matrix_seed());
  std::vector<double> L(dim * dim, 0.0);
  std::vector<double> U(dim * dim, 0.0);

  const auto start = std::chrono::steady_clock::now();
  int status = sequential(A, L, U, dim);
  const auto end = std::chrono::steady_clock::now();

  if (status != 0) {
    std::fprintf(stderr, "%s\n",
                 status == 1 ? "Zero pivot during factorisation"
                             : "Invalid matrix dimensions");
    return 1;
  }

  const std::chrono::duration<double> elapsed = end - start;
  std::printf("Factorisation time: %.5f s\n", elapsed.count());

  if (!check_residual) {
    return 0;
  }

  const double residual_norm = residual(A, L, U, dim);
  std::printf("Frobenius residual: %.5e\n", residual_norm);
  return std::isfinite(residual_norm) ? 0 : 1;
}
