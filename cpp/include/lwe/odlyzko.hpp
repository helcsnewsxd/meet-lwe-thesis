#pragma once

#include <cstdint>

#include "lwe/binomial.hpp"
#include "lwe/lwe.hpp"
#include "lwe/lwe_export.hpp"

using i8 = std::int8_t;
using u32 = std::uint32_t;
using vi8 = std::vector<i8>;

namespace lwe::odlyzko
{
auto get_secret(u32 n,
                u32 w,
                i32 q,
                const matrix::matrix<i32>& a,
                const std::array<matrix::matrix<i32>, 2>& a_parts,
                const matrix::vector<i32>& b,
                const binomial::binomial& binom,
                bool is_balanced = false,
                std::optional<double> filter_probability = std::nullopt)
    -> std::optional<vi8>;

LWE_EXPORT auto attack(const lwe_data& data,
                       bool is_balanced = false,
                       std::optional<double> filter_probability = std::nullopt,
                       std::optional<u32> seed = std::nullopt)
    -> std::optional<vi8>;
}  // namespace lwe::odlyzko
