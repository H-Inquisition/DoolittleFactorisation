#pragma once

#include <stddef.h>

/// Derives a seed from the current system clock.
unsigned matrix_seed();

/// Parses a positive decimal integer.
/// @param arg Command-line argument.
/// @return The parsed integer, or zero for invalid input.
size_t parse_positive(const char* arg);

/// Checks whether a square matrix fits within the vector size limit.
/// @param dim Matrix dimension.
/// @return True for positive dimensions whose square fits.
bool valid_dimension(size_t dim);
