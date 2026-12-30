#include "lu.hpp"

int compute_pivot(std::span<const double> A,
                  std::span<double> L, std::span<double> U,
                  size_t dim, size_t pivot_idx) {
  const size_t diag_offset = pivot_idx * dim + pivot_idx;
  double diag_sum = 0.0;
  for (size_t inner = 0; inner < pivot_idx; ++inner) {
    diag_sum +=
        L[pivot_idx * dim + inner] *
        U[inner * dim + pivot_idx];
  }

  L[diag_offset] = 1.0;
  U[diag_offset] = A[diag_offset] - diag_sum;

  // The last pivot is never used as a divisor.
  if (pivot_idx + 1 < dim && U[diag_offset] == 0.0) {
    return 1;
  }
  return 0;
}

void compute_row_and_column_entries(std::span<const double> A,
                                    std::span<double> L, std::span<double> U,
                                    size_t dim, size_t pivot_idx,
                                    size_t entry_idx) {
  const size_t diag_offset = pivot_idx * dim + pivot_idx;
  const size_t upper_offset = pivot_idx * dim + entry_idx;
  const size_t lower_offset = entry_idx * dim + pivot_idx;
  double upper_sum = 0.0;
  double lower_sum = 0.0;
  for (size_t inner = 0; inner < pivot_idx; ++inner) {
    upper_sum += L[pivot_idx * dim + inner] * U[inner * dim + entry_idx];
    lower_sum += L[entry_idx * dim + inner] * U[inner * dim + pivot_idx];
  }

  U[upper_offset] = A[upper_offset] - upper_sum;
  L[lower_offset] = (A[lower_offset] - lower_sum) / U[diag_offset];
}

void compute_partition(std::span<const double> A,
                       std::span<double> L, std::span<double> U,
                       size_t dim, size_t pivot_idx,
                       size_t worker_idx, size_t worker_count) {
  for (size_t entry_idx = pivot_idx + 1 + worker_idx;
       entry_idx < dim; entry_idx += worker_count) {
    compute_row_and_column_entries(A, L, U, dim, pivot_idx, entry_idx);
  }
}

int sequential(std::span<const double> A,
               std::span<double> L, std::span<double> U,
               size_t dim) {
  if (dim == 0 || dim > A.size() / dim) {
    return 2;
  }
  if (A.size() != dim * dim ||
      L.size() != A.size() || U.size() != A.size()) {
    return 2;
  }

  for (size_t pivot_idx = 0; pivot_idx < dim; ++pivot_idx) {
    const int pivot_status = compute_pivot(A, L, U, dim, pivot_idx);
    if (pivot_status != 0) {
      return 1;
    }
    for (size_t entry_idx = pivot_idx + 1; entry_idx < dim; ++entry_idx) {
      compute_row_and_column_entries(A, L, U, dim, pivot_idx, entry_idx);
    }
  }
  return 0;
}
