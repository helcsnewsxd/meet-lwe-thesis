#pragma once

#include <cstdint>

#include "lwe/binomial.hpp"

using u32 = std::uint32_t;
using u64 = std::uint64_t;

namespace binary
{
auto next_weighted(u64 v) -> u64;
auto get_weighted_ith(u64 idx,
                      u32 length,
                      u32 weight,
                      const binomial::binomial& binom) -> u64;
}  // namespace binary
