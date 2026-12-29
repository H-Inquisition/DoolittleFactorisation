#include "cli.hpp"
#include "lu_mpi.hpp"
#include "matrix.hpp"

#include <climits>
#include <cmath>
#include <cstdio>
#include <new>

namespace {

int run(int argc, char** argv, int rank) {
  size_t dim = 0;
  if (argc == 2) {
    dim = parse_positive(argv[1]);
  }
  if (!valid_dimension(dim) || dim > INT_MAX) {
    if (rank == 0) {
      std::fprintf(stderr, "Usage: mpirun -n PROCESSES %s N\n", argv[0]);
    }
    return 1;
  }

  std::vector<double> A;
  if (rank == 0) {
    constexpr unsigned seed = 12;
    A = generate(dim, seed);
  } else {
    A.resize(dim * dim);
  }

  const int row_length = static_cast<int>(dim);
  for (size_t i = 0; i < dim; ++i) {
    double* row = &A[i * dim];
    MPI_Bcast(row, row_length, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  }

  std::vector<double> L;
  std::vector<double> U;

  MPI_Barrier(MPI_COMM_WORLD);
  const double start = MPI_Wtime();
  const int status = lu_mpi(A, L, U, dim, MPI_COMM_WORLD);
  const double elapsed = MPI_Wtime() - start;

  if (rank != 0) {
    return status;
  }

  if (status == 1) {
    std::fprintf(stderr, "Zero pivot during factorisation\n");
    return 1;
  }
  if (status == 2) {
    std::fprintf(stderr, "Invalid matrix size\n");
    return 1;
  }

  std::printf("Factorisation time: %.6f s\n", elapsed);
  const double norm = residual(A, L, U, dim);
  std::printf("Frobenius residual: %.5e\n", norm);
  if (!std::isfinite(norm)) {
    return 1;
  }
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  int status = 1;
  try {
    status = run(argc, argv, rank);
  } catch (const std::bad_alloc&) {
    std::fprintf(stderr, "Rank %d: could not allocate matrix memory\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  MPI_Finalize();
  return status;
}
