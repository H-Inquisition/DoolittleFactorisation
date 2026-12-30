#pragma once

#include <mpi.h>
#include <stddef.h>
#include <span>
#include <vector>

/// All ranks in comm supply the same dim by dim row-major matrix.
/// On success, rank 0 holds the complete L and U. Other ranks retain
/// their own rows of L and a complete copy of U.
/// Returns 0 on success, 1 for a zero divisor, or 2 for invalid dimensions.
int lu_mpi(std::span<const double> A, std::vector<double>& L,
           std::vector<double>& U, size_t dim, MPI_Comm comm);
