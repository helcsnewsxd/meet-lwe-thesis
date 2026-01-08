#include <cstdint>
#include <generator>
#include <stdexcept>
#include <vector>

#include "lwe/hash.hpp"

using u32 = std::uint32_t;
using vu32 = std::vector<u32>;

namespace hash
{
auto listed_half_section(vi32 vec, i32 q) -> std::generator<u64>
{
  u64 h = 0;
  vu32 boundary_positions = {};

  for (u32 i = 0, sz = static_cast<u32>(vec.size()); i < sz; i++) {
    const i32 x = vec[i];
    if (0 <= x && x < (q / 2) - 1) {
      ;
    } else if (q / 2 <= x && x < q - 1) {
      h |= 1ULL << i;
    } else if (x == (q / 2) - 1 || x == q - 1) {
      boundary_positions.push_back(i);
    } else {
      throw std::runtime_error(
          "listed_half_section: vector contains out-of-bound value");
    }
  }

  // Gray code order (for optimization)
  co_yield h;
  for (u64 i = 1, sz = 1ULL << static_cast<u32>(boundary_positions.size());
       i < sz;
       i++)
  {
    const u32 bit_flip_idx = static_cast<u32>(__builtin_ctzll(i));
    h ^= 1ULL << boundary_positions[bit_flip_idx];
    co_yield h;
  }
}
}  // namespace hash
