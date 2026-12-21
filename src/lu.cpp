#include "lu.hpp"

int pivot(std::span<const double> a, std::span<double> l,
          std::span<double> u, size_t n, size_t k) {
  double sum = 0.0;
  for (size_t m = 0; m < k; ++m) {
    sum += l[k * n + m] * u[m * n + k];
  }

  l[k * n + k] = 1.0;
  u[k * n + k] = a[k * n + k] - sum;

  // The last pivot is never used as a divisor.
  if (k + 1 < n && u[k * n + k] == 0.0) {
    return 1;
  }
  return 0;
}

void compute_row_and_column_entries(std::span<const double> a,
                                    std::span<double> l, std::span<double> u,
                                    size_t n, size_t k, size_t j) {
  double sum_u = 0.0;
  double sum_l = 0.0;
  for (size_t m = 0; m < k; ++m) {
    sum_u += l[k * n + m] * u[m * n + j];
    sum_l += l[j * n + m] * u[m * n + k];
  }

  u[k * n + j] = a[k * n + j] - sum_u;
  l[j * n + k] = (a[j * n + k] - sum_l) / u[k * n + k];
}

int sequential(std::span<const double> a, std::span<double> l,
               std::span<double> u, size_t n) {
  if (n == 0 || n > a.size() / n) {
    return 2;
  }
  if (a.size() != n * n ||
      l.size() != a.size() || u.size() != a.size()) {
    return 2;
  }

  for (size_t k = 0; k < n; ++k) {
    if (pivot(a, l, u, n, k) != 0) {
      return 1;
    }
    for (size_t j = k + 1; j < n; ++j) {
      compute_row_and_column_entries(a, l, u, n, k, j);
    }
  }
  return 0;
}
