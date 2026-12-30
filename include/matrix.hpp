#pragma once

#include <stddef.h>
#include <optional>
#include <span>
#include <vector>

/// Draws uniformly distributed pseudorandom numbers from [-100, 100).
/// @param dim Number of rows and columns.
/// @pre A square matrix of this dimension fits in a vector.
/// @param seed Reproducible seed, or a fresh random seed when omitted.
/// @return A dim by dim matrix in row-major order.
std::vector<double> generate(size_t dim, std::optional<unsigned> seed = std::nullopt);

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
