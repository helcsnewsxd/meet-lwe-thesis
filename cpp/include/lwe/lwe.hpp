/** @file lwe.hpp
 * @brief Header file for LWE data structures and reading functionalities.
 *
 * This file defines the lwe_data structure to hold LWE-related data components
 * and declares a function to read LWE data from specified files.
 *
 * @author helcsnewsxd
 * @date 2026-01
 */

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "lwe/matrix.hpp"

using u32 = std::uint32_t;
using i8 = std::int8_t;
using i32 = std::int32_t;

/** @namespace lwe
 * @brief LWE-related functionalities.
 */
namespace lwe
{

/** @brief Structure to hold LWE data components. */
struct lwe_data
{
  u32 length {};
  u32 weight {};
  i32 mod {};
  matrix::matrix<i32> a;
  matrix::vector<i32> b;
  std::optional<std::vector<std::vector<u32>>> permutations = std::nullopt;
  matrix::vector<i8> error;
  matrix::vector<i8> secret;
};

/** @brief Reads LWE data from files.
 *
 * @param public_path Path to the public data file.
 * @param permutation_path Optional path to the permutation data file.
 * @param private_path Optional path to the private data file.
 *
 * @return An lwe_data structure containing the read data.
 */
auto read(std::string_view public_path,
          std::optional<std::string_view> permutation_path = std::nullopt,
          std::optional<std::string_view> private_path = std::nullopt)
    -> lwe_data;

}  // namespace lwe
