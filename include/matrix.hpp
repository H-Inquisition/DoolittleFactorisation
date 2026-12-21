#pragma once

#include <stddef.h>
#include <span>

/// Draws uniformly distributed pseudorandom numbers from [-100, 100).
/// @param[out] a Output buffer. Every element is overwritten.
/// @param seed Generator seed for reproducing the sequence.
/// @return No value. Fills a in place.
void generate(std::span<double> a, unsigned seed);

/// Checks the factorisation by comparing each entry of L * U with A.
/// @param[in] a Original matrix A.
/// @param[in] l Lower triangular matrix L.
/// @param[in] u Upper triangular matrix U.
/// @param n Dimension of each square matrix, stored in row-major order.
/// @return Frobenius norm of L * U - A, the square root of the sum of squared differences.
double residual(std::span<const double> a,
                std::span<const double> l,
                std::span<const double> u,
                size_t n);
