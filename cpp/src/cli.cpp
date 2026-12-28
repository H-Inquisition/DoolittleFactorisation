#include "cli.hpp"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

unsigned matrix_seed() {
  const std::uint64_t ticks =
      std::chrono::system_clock::now().time_since_epoch().count();
  return static_cast<unsigned>(ticks ^ (ticks >> 32));
}

size_t parse_positive(const char* arg) {
  size_t value = 0;
  const char* arg_end = arg + std::strlen(arg);
  auto result = std::from_chars(arg, arg_end, value);
  if (result.ec != std::errc{} || result.ptr != arg_end) {
    return 0;
  }
  return value;
}

bool valid_dimension(size_t dim) {
  return dim > 0 && dim <= std::vector<double>().max_size() / dim;
}
