#include <cstdint>

#include "lwe/binary.hpp"

#include "lwe/binomial.hpp"

namespace binary
{

auto next_weighted(u64 v) -> u64
{
  const u64 t = v | (v - 1);
  const u64 ctz = static_cast<u64>(__builtin_ctzll(v));
  const u64 w = (t + 1) | (((~t & -~t) - 1) >> (ctz + 1));
  return w;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
auto get_weighted_ith(u64 idx,
                      u32 length,
                      u32 weight,
                      const binomial::binomial& binom) -> u64
{
  u64 v = 0;
  for (u32 i = 0; i < length; i++) {
    if (weight == 0) {
      v <<= (length - i);
      break;
    }

    // Can we put a 1?
    const u64 c = binom.get(length - i - 1, weight);
    std::uint8_t bit = 0;
    if (idx < c) {
      bit = 0;
    } else {
      bit = 1;
      idx -= c;
      weight--;
    }

    v = (v << 1ULL) | bit;
  }

  return v;
}
}  // namespace binary
