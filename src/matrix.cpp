#include "matrix.hpp"

#include <cmath>
#include <random>

void generate(std::span<double> a, unsigned seed) {
  std::mt19937 engine(seed);
  std::uniform_real_distribution<double> distribution(-100.0, 100.0);

  for (double& value : a) {
    value = distribution(engine);
  }
}

double residual(std::span<const double> a, std::span<const double> l,
                std::span<const double> u, size_t n) {
  long double sum = 0.0L;

  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      long double product = 0.0L;
      for (size_t k = 0; k < n; ++k) {
        product += static_cast<long double>(l[i * n + k]) * u[k * n + j];
      }

      long double difference = product - a[i * n + j];
      sum += difference * difference;
    }
  }

  return std::sqrt(sum);
}
