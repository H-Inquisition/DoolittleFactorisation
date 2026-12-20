#include "lu.hpp"

void clear_lu(std::span<double> l, std::span<double> u, size_t n) {
  for (size_t i = 0; i < n * n; ++i) {
    l[i] = 0.0;
    u[i] = 0.0;
  }
}

int pivot(std::span<const double> a, std::span<double> l,
          std::span<double> u, size_t n, size_t k) {
  double sum = 0.0;
  for (size_t m = 0; m < k; ++m) {
    sum += l[k * n + m] * u[m * n + k];
  }

  l[k * n + k] = 1.0;
  u[k * n + k] = a[k * n + k] - sum;

  // Pod ostatnim elementem przekątnej nie ma już nic do obliczenia.
  return k + 1 < n && u[k * n + k] == 0.0 ? 1 : 0;
}

void pairs(std::span<const double> a, std::span<double> l,
           std::span<double> u, size_t n, size_t k, size_t rank, size_t p) {
  // Każdy pracownik liczy co p-tą parę U[k,j] i L[j,k].
  for (size_t j = k + 1 + rank; j < n; j += p) {
    double sum_u = 0.0;
    double sum_l = 0.0;
    for (size_t m = 0; m < k; ++m) {
      sum_u += l[k * n + m] * u[m * n + j];
      sum_l += l[j * n + m] * u[m * n + k];
    }

    u[k * n + j] = a[k * n + j] - sum_u;
    l[j * n + k] = (a[j * n + k] - sum_l) / u[k * n + k];
  }
}

int sequential(std::span<const double> a, std::span<double> l,
               std::span<double> u, size_t n, size_t p) {
  if (p != 1 || n == 0 || n > a.size() / n || a.size() != n * n ||
      l.size() != a.size() || u.size() != a.size()) {
    return 2;
  }

  clear_lu(l, u, n);
  for (size_t k = 0; k < n; ++k) {
    if (pivot(a, l, u, n, k) != 0) {
      return 1;
    }
    pairs(a, l, u, n, k, 0, 1);
  }
  return 0;
}
