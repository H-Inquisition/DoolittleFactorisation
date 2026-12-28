#pragma once

#include <stddef.h>
#include <span>

/// Computes A = L * U using Doolittle's method without row swaps.
/// @pre A, L and U are non-overlapping square matrices in row-major order.
/// The caller supplies zeros above the diagonal of L and below that of U.
/// These entries are left untouched.
/// @param[in] A Original matrix A.
/// @param[out] L Lower triangular matrix with ones on the diagonal.
/// @param[out] U Upper triangular matrix.
/// @param dim Positive number of rows and columns in each matrix.
/// @return 0 on success, 1 for a zero divisor, or 2 for invalid dimensions.
int sequential(std::span<const double> A,
               std::span<double> L, std::span<double> U,
               size_t dim);

/// Computes the diagonal entries at step k using results from earlier steps.
/// @param[in] A Original matrix A.
/// @param[in,out] L Lower triangular matrix. Sets L[k,k] to 1.
/// @param[in,out] U Upper triangular matrix. Computes U[k,k].
/// @param dim Dimension of each square matrix.
/// @param pivot_idx Step k, from 0 to dim - 1.
/// @return 1 if U[k,k] is zero and needed as a divisor, otherwise 0.
int compute_pivot(std::span<const double> A,
                  std::span<double> L, std::span<double> U,
                  size_t dim, size_t pivot_idx);

/// After compute_pivot() succeeds, computes U[k,j] and L[j,k].
/// @param[in] A Original matrix A.
/// @param[in,out] L Lower triangular matrix. Writes L[j,k].
/// @param[in,out] U Upper triangular matrix. Writes U[k,j].
/// @param dim Dimension of each square matrix.
/// @param pivot_idx Current step k.
/// @param entry_idx Index j beyond the pivot, column in U and row in L.
/// @return No value. Writes both entries directly to L and U.
void compute_row_and_column_entries(std::span<const double> A,
                                    std::span<double> L, std::span<double> U,
                                    size_t dim, size_t pivot_idx,
                                    size_t entry_idx);

/// Computes every worker_count-th pair after the pivot, starting at
/// pivot_idx + 1 + worker_idx. Worker indices start at zero.
/// @pre The pivot is ready and worker_idx < worker_count.
void compute_partition(std::span<const double> A,
                       std::span<double> L, std::span<double> U,
                       size_t dim, size_t pivot_idx,
                       size_t worker_idx, size_t worker_count);

/// Factorises A using a fixed group of C++20 threads.
/// @pre Matrix layout and initialisation follow sequential().
/// @param[in] A Original matrix A.
/// @param[out] L Unit lower triangular factor.
/// @param[out] U Upper triangular factor.
/// @param dim Dimension of each square matrix.
/// @param thread_count Total thread count, including the calling thread.
/// @return 0 on success, 1 for a zero divisor, 2 for invalid arguments,
///         3 for thread creation failure, or 4 if workers did not report
///         ready within five seconds after creation. All workers are joined.
int threaded(std::span<const double> A,
             std::span<double> L, std::span<double> U,
             size_t dim, size_t thread_count);

/// Factorises A using a fixed group of processes, including the parent.
/// @pre Call from a single-threaded process. Matrix layout and initialisation
/// follow sequential(). L and U must use MAP_SHARED for multiple processes.
/// @param[in] A Original matrix, inherited read-only by the children.
/// @param[out] L Unit lower triangular factor.
/// @param[out] U Upper triangular factor.
/// @param dim Dimension of each square matrix.
/// @param process_count Total process count, including the parent.
/// @return 0 on success, 1 for a zero divisor, 2 for invalid arguments,
///         or 3 for a process or pipe failure.
int processes(std::span<const double> A,
              std::span<double> L, std::span<double> U,
              size_t dim, size_t process_count);
