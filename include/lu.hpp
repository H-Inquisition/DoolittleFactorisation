#pragma once

#include <stddef.h>
#include <span>

/// Computes A = L * U using Doolittle's method without row swaps.
/// @pre A, L and U are non-overlapping n x n matrices in row-major order.
/// The caller supplies zeros above the diagonal of L and below that of U.
/// These entries are left untouched.
/// @param[in] a Input matrix A.
/// @param[out] l Lower triangular matrix with ones on the diagonal.
/// @param[out] u Upper triangular matrix.
/// @param n Positive number of rows and columns in each matrix.
/// @return 0 on success, 1 for a zero divisor, or 2 for invalid dimensions.
int sequential(std::span<const double> a, std::span<double> l,
               std::span<double> u, size_t n);

/// Computes the diagonal entries at step k using results from earlier steps.
/// @param[in] a Input matrix A.
/// @param[in,out] l Lower triangular matrix. Sets L[k,k] to 1.
/// @param[in,out] u Upper triangular matrix. Computes U[k,k].
/// @param n Dimension of each square matrix.
/// @param k Step index from 0 to n - 1.
/// @return 1 if U[k,k] is zero and needed as a divisor, otherwise 0.
int pivot(std::span<const double> a, std::span<double> l,
          std::span<double> u, size_t n, size_t k);

/// After pivot() succeeds, computes U[k,j] and L[j,k].
/// @param[in] a Input matrix A.
/// @param[in,out] l Lower triangular matrix. Writes L[j,k] below the diagonal.
/// @param[in,out] u Upper triangular matrix. Writes U[k,j] above the diagonal.
/// @param n Dimension of each square matrix.
/// @param k Current step index from 0 to n - 1.
/// @param j Index beyond the diagonal, from k + 1 to n - 1.
/// @return No value. Writes both entries directly to l and u.
void compute_row_and_column_entries(std::span<const double> a,
                                    std::span<double> l, std::span<double> u,
                                    size_t n, size_t k, size_t j);

/// Factorises A using a fixed group of C++20 threads.
/// @pre Same matrix layout and zero-initialization requirements as sequential().
/// @param[in] a Input matrix A.
/// @param[out] l Unit lower triangular factor.
/// @param[out] u Upper triangular factor.
/// @param n Dimension of each square matrix.
/// @param num_threads Total thread count, including the calling thread.
/// @return 0 on success, 1 for a zero divisor, 2 for invalid arguments,
///         or 3 if the worker group could not be created.
int threaded(std::span<const double> a, std::span<double> l,
             std::span<double> u, size_t n, size_t num_threads);
