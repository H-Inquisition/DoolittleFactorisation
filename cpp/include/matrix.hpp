#pragma once

#include <stddef.h>
#include <span>
#include <vector>

/// Draws uniformly distributed pseudorandom numbers from [-100, 100).
/// @param dim Number of rows and columns.
/// @pre A square matrix of this dimension fits in a vector.
/// @param seed Seed for reproducing the sequence.
/// @return A dim by dim matrix in row-major order.
std::vector<double> generate(size_t dim, unsigned seed);

/// Checks the factorisation by comparing each entry of L * U with A.
/// @param[in] A Original matrix A.
/// @param[in] L Lower triangular matrix L.
/// @param[in] U Upper triangular matrix U.
/// @param dim Dimension of each square matrix, stored in row-major order.
/// @return Frobenius norm of L * U - A.
double residual(std::span<const double> A,
                std::span<const double> L,
                std::span<const double> U,
                size_t dim);
