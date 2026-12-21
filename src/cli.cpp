#include "cli.hpp"

#include <charconv>
#include <cstring>
#include <vector>

size_t parse_positive(const char* text) {
  size_t value = 0;
  const char* end = text + std::strlen(text);
  auto result = std::from_chars(text, end, value);
  if (result.ec != std::errc{} || result.ptr != end) {
    return 0;
  }
  return value;
}

bool valid_dimension(size_t n) {
  return n > 0 && n <= std::vector<double>().max_size() / n;
}
