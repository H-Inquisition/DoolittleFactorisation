#include "lu.hpp"
#include "matrix.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: %s N SEED\n", argv[0]);
    return 1;
  }

  size_t n = 0;
  unsigned seed = 0;
  const char* n_end = argv[1] + std::strlen(argv[1]);
  const char* seed_end = argv[2] + std::strlen(argv[2]);
  auto dim = std::from_chars(argv[1], n_end, n);
  auto rng = std::from_chars(argv[2], seed_end, seed);
  if (dim.ec != std::errc{} || dim.ptr != n_end ||
      rng.ec != std::errc{} || rng.ptr != seed_end ||
      n == 0 || n > std::vector<double>().max_size() / n) {
    std::fprintf(stderr, "Invalid matrix size or seed\n");
    return 1;
  }

  std::vector<double> a(n * n), l(n * n), u(n * n);
  generate(a, seed);
  if (sequential(a, l, u, n) != 0) {
    std::fprintf(stderr, "Zero pivot during factorisation\n");
    return 1;
  }

  double error = residual(a, l, u, n);
  std::printf("Frobenius residual: %.17g\n", error);
  return std::isfinite(error) ? 0 : 1;
}
