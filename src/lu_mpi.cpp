#include "lu_mpi.hpp"

#include <algorithm>
#include <climits>

namespace {

void gather_lower_rows(std::vector<double>& L, size_t dim, size_t rows_per_rank,
                       int rank, MPI_Comm comm) {
  const int row_length = static_cast<int>(dim);

  if (rank == 0) {
    // Rank 0 already has the first block of L.
    for (size_t i = rows_per_rank; i < dim; ++i) {
      const int owner = static_cast<int>(i / rows_per_rank);
      double* row = &L[i * dim];
      MPI_Recv(row, row_length, MPI_DOUBLE, owner, 0, comm, MPI_STATUS_IGNORE);
    }
  } else {
    const size_t local_rows = L.size() / dim;
    for (size_t i = 0; i < local_rows; ++i) {
      const double* row = &L[i * dim];
      MPI_Send(row, row_length, MPI_DOUBLE, 0, 0, comm);
    }
  }
}

} // namespace

int lu_mpi(std::span<const double> A, std::vector<double>& L,
           std::vector<double>& U, size_t dim, MPI_Comm comm) {
  if (dim == 0 || dim > INT_MAX) {
    return 2;
  }
  if (dim > A.size() / dim || A.size() != dim * dim) {
    return 2;
  }

  int rank;
  int num_ranks;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &num_ranks);

  // Each rank works on a contiguous block of rows, possibly empty.
  const size_t rows_per_rank = (dim + num_ranks - 1) / num_ranks;
  const size_t first_row = std::min(rank * rows_per_rank, dim);
  const size_t end_row = std::min(first_row + rows_per_rank, dim);

  const auto begin = A.begin() + first_row * dim;
  const auto end = A.begin() + end_row * dim;
  std::vector<double> local_matrix(begin, end);

  // Only rank 0 needs space for all of L. Every rank keeps a full U.
  if (rank == 0) {
    L.assign(A.size(), 0.0);
  } else {
    L.assign(local_matrix.size(), 0.0);
  }
  U.assign(A.size(), 0.0);

  for (size_t k = 0; k < dim; ++k) {
    const int owner = static_cast<int>(k / rows_per_rank);
    double* pivot_row = &U[k * dim];

    if (rank == owner) {
      const size_t offset = (k - first_row) * dim;
      L[offset + k] = 1.0;
      for (size_t j = k; j < dim; ++j) {
        pivot_row[j] = local_matrix[offset + j];
      }
    }

    const int count = static_cast<int>(dim - k);
    MPI_Bcast(&pivot_row[k], count, MPI_DOUBLE, owner, comm);

    const double pivot = pivot_row[k];
    if (pivot == 0.0 && k + 1 < dim) {
      return 1;
    }

    // Eliminate entries below the pivot in this rank's rows.
    const size_t first_below_pivot = std::max(first_row, k + 1);
    for (size_t i = first_below_pivot; i < end_row; ++i) {
      const size_t offset = (i - first_row) * dim;
      double* row = &local_matrix[offset];
      const double factor = row[k] / pivot;
      L[offset + k] = factor;

      for (size_t j = k + 1; j < dim; ++j) {
        row[j] -= factor * pivot_row[j];
      }
    }
  }

  gather_lower_rows(L, dim, rows_per_rank, rank, comm);
  return 0;
}
