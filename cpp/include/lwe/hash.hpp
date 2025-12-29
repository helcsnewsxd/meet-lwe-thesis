#pragma once

#include <cstdint>
#include <generator>
#include <vector>

using u64 = std::uint64_t;

using i32 = std::int32_t;
using vi32 = std::vector<i32>;

namespace hash
{
auto listed_half_section(vi32 vec, i32 q) -> std::generator<u64>;
}  // namespace hash
