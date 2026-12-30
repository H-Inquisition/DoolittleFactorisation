#pragma once

#include <stddef.h>
#include <optional>

/// Parses a positive decimal integer.
/// @param arg Command-line argument.
/// @return The parsed integer, or zero for invalid input.
size_t parse_positive(const char* arg);

/// Parses options starting at argv[first_option_idx] after the required arguments.
/// Defaults to no explicit seed and no residual check.
/// Returns false for missing arguments, invalid values or duplicate options.
bool parse_options(int argc, char** argv, int first_option_idx,
                   std::optional<unsigned>& seed, bool& check_residual);

/// Checks whether a square matrix fits within the vector size limit.
/// @param dim Matrix dimension.
/// @return True for positive dimensions whose square fits.
bool valid_dimension(size_t dim);
