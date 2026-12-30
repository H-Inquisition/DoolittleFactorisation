#include "cli.hpp"

#include <charconv>
#include <concepts>
#include <cstring>
#include <string_view>
#include <vector>

namespace {

template <std::unsigned_integral T>
std::optional<T> parse_unsigned(const char* arg) {
  T value;
  const char* end = arg + std::strlen(arg);
  const auto result = std::from_chars(arg, end, value);
  if (result.ec != std::errc{} || result.ptr != end) {
    return std::nullopt;
  }
  return value;
}

} // namespace

size_t parse_positive(const char* arg) {
  return parse_unsigned<size_t>(arg).value_or(0);
}

bool parse_options(int argc, char** argv, int first_option_idx,
                   std::optional<unsigned>& seed, bool& check_residual) {
  if (argc < first_option_idx) {
    return false;
  }
  seed.reset();
  check_residual = false;
  for (int i = first_option_idx; i < argc; ++i) {
    const std::string_view option = argv[i];
    if (option == "--seed" && !seed && i + 1 < argc) {
      seed = parse_unsigned<unsigned>(argv[++i]);
      if (!seed) {
        return false;
      }
    } else if (option == "--frobenius") {
      check_residual = true;
    } else {
      return false;
    }
  }
  return true;
}

bool valid_dimension(size_t dim) {
  return dim > 0 && dim <= std::vector<double>().max_size() / dim;
}
