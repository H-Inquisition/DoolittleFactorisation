#include "matrix.hpp"

#include <algorithm>
#include <cmath>
#include <random>

std::vector<double> generate(size_t dim, std::optional<unsigned> seed) {
  std::vector<double> A(dim * dim);
  std::mt19937 rng(seed ? *seed : std::random_device{}());
  std::uniform_real_distribution<double> dist(-100.0, 100.0);

  for (double& entry : A) {
    entry = dist(rng);
  }
  return A;
}

double residual(std::span<const double> A,
                std::span<const double> L,
                std::span<const double> U,
                size_t dim) {
  double squared_error = 0.0;

  for (size_t row = 0; row < dim; ++row) {
    for (size_t col = 0; col < dim; ++col) {
      double dot = 0.0;
      // Beyond this index either L[row, inner] or U[inner, col] is zero.
      const size_t last = std::min(row, col);
      for (size_t inner = 0; inner <= last; ++inner) {
        dot += L[row * dim + inner] * U[inner * dim + col];
      }

      const double diff = dot - A[row * dim + col];
      squared_error += diff * diff;
    }
  }

  return std::sqrt(squared_error);
}
