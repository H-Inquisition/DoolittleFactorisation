#pragma once

#include <stddef.h>

inline constexpr unsigned seed = 51;

/// Parses a positive decimal integer.
/// @param text Command-line argument.
/// @return The parsed value, or zero for invalid input.
size_t parse_positive(const char* text);

/// Checks whether a square matrix fits within the vector size limit.
/// @param n Matrix dimension.
/// @return True for positive dimensions whose square fits.
bool valid_dimension(size_t n);
