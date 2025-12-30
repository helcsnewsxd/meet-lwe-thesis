#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "lwe/matrix.hpp"

using u32 = std::uint32_t;
using i32 = std::int32_t;

namespace lwe
{
struct lwe_data
{
  u32 length {};
  u32 weight {};
  i32 mod {};
  matrix::matrix<i32> a;
  matrix::vector<i32> b;
  std::optional<std::vector<std::vector<u32>>> permutations = std::nullopt;
};

auto read(std::string_view public_path,
          std::optional<std::string_view> permutation_path = std::nullopt)
    -> lwe_data;

}  // namespace lwe
