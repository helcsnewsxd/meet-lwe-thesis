#include <cstdint>
#include <stdexcept>

#include "lwe/binomial.hpp"

#include <fmt/format.h>

using u32 = std::uint32_t;
using u64 = std::uint64_t;

namespace binomial
{

binomial::binomial(u32 n)
{
  m_table.push_back({1});

  // Pascal's triangle with C(n, k) = C(n, n - k) optimization
  for (u32 i = 1; i <= n; i++) {
    m_table.push_back({1});
    for (u32 j = 1; j <= i / 2; j++) {
      m_table[i].push_back(get(i - 1, j - 1) + get(i - 1, j));
    }
  }
}

auto binomial::get(u32 n, u32 k) const -> u64
{
  if (m_table.size() <= n) {
    throw std::out_of_range(
        fmt::format("Binomial table not precomputed for this n: {}", n));
  }

  if (k > n) {
    return 0;
  }

  if (k > n / 2) {
    k = n - k;
  }

  return m_table[n][k];
}

}  // namespace binomial
