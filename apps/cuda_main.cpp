#include "cli.hpp"
#include "lu_cuda.hpp"
#include "matrix.hpp"

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <new>
#include <vector>

/// Times CUDA GPU factorisation and optionally checks the Frobenius residual.
int main(int argc, char** argv) {
  std::optional<unsigned> seed;
  bool check_residual;
  if (!parse_options(argc, argv, 3, seed, check_residual)) {
    std::fprintf(stderr, "Usage: %s N BLOCKS [--frobenius] [--seed SEED]\n", argv[0]);
    return 1;
  }

  const size_t dim = parse_positive(argv[1]);
  const size_t block_count = parse_positive(argv[2]);
  if (!valid_dimension(dim) || dim * dim > SIZE_MAX / sizeof(double) ||
      block_count == 0 || block_count >= INT_MAX) {
    std::fprintf(stderr, "Invalid matrix size or block count\n");
    return 1;
  }

  if (cuda_warmup() != 0) {
    std::fprintf(stderr, "CUDA runtime initialisation failed\n");
    return 1;
  }

  try {
    const auto A = generate(dim, seed);
    std::vector<double> L(dim * dim, 0.0);
    std::vector<double> U(dim * dim, 0.0);

    const auto start = std::chrono::steady_clock::now();
    const int status = lu_cuda(A, L, U, dim, block_count);
    const auto end = std::chrono::steady_clock::now();

    if (status != 0) {
      std::fprintf(stderr, "%s\n",
                   status == 1 ? "Zero pivot during factorisation"
                               : "CUDA runtime failure");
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
  } catch (const std::bad_alloc&) {
    std::fprintf(stderr, "Could not allocate input matrix\n");
    return 1;
  }
}