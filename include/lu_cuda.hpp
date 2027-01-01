#pragma once

#include <stddef.h>
#ifndef __CUDACC__
#include <span>
#endif

/// Initialises the CUDA runtime context before timing starts.
/// @return 0 on success, or 3 for a CUDA runtime failure.
int cuda_warmup();

/// Factorises a row-major dim by dim matrix A on a CUDA device.
/// @pre Pointers refer to non-overlapping host buffers of dim * dim doubles.
/// @return 0 on success, 1 for a zero divisor, 2 for invalid arguments,
///         or 3 for a CUDA runtime failure.
int cuda_factorise(const double* A, double* L, double* U,
                   size_t dim, size_t block_count);

#ifndef __CUDACC__
/// Factorises A on a CUDA GPU using a fixed number of thread blocks.
/// @pre Matrix layout and initialisation follow sequential().
/// @param[in] A Original matrix A.
/// @param[out] L Unit lower triangular factor.
/// @param[out] U Upper triangular factor.
/// @param dim Dimension of each square matrix.
/// @param block_count Number of GPU thread blocks (256 threads per block).
/// @return 0 on success, 1 for a zero divisor, 2 for invalid arguments,
///         or 3 for a CUDA runtime failure.
inline int lu_cuda(std::span<const double> A,
                   std::span<double> L, std::span<double> U,
                   size_t dim, size_t block_count) {
  if (block_count == 0 || dim == 0 || dim > A.size() / dim ||
      A.size() != dim * dim ||
      L.size() != A.size() || U.size() != A.size()) {
    return 2;
  }
  return cuda_factorise(A.data(), L.data(), U.data(), dim, block_count);
}
#endif