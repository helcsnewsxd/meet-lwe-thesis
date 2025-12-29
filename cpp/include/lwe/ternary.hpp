#pragma once

#include <cstdint>
#include <generator>
#include <optional>

#include "lwe/binomial.hpp"

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using pu64 = std::pair<u64, u64>;
using vu32 = std::vector<u32>;

using i8 = std::int8_t;
using vi8 = std::vector<i8>;

namespace ternary
{

auto is_ternary(const vi8& vec) -> bool;

auto compress(const vi8& vec) -> pu64;
auto decompress(pu64 rep, u32 length) -> vi8;

auto get_from_range(u32 length,
                    u32 weight,
                    binomial::binomial binom,
                    std::optional<u32> qnt_negative = std::nullopt,
                    u64 start = 0,
                    std::optional<u64> max_to_get = std::nullopt)
    -> std::generator<vi8>;

}  // namespace ternary
