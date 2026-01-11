/** @file binary.hpp
 *  @brief Functions for manipulating binary vectors represented as integers.
 *
 *  This file contains functions to generate and manipulate binary vectors
 *  represented as integers, including functions to get the next binary vector
 *  of a given weight and to retrieve the ith binary vector of a specified
 *  weight.
 *
 *  @author helcsnewsxd
 *  @date 2026-01
 */

#pragma once

#include <cstdint>

#include "lwe/binomial.hpp"

using u32 = std::uint32_t;
using u64 = std::uint64_t;

/** @namespace binary
 *  @brief Functions for manipulating binary vectors represented as integers.
 *
 *  @note Maximum bit length supported is 64 bits.
 */
namespace binary
{

/** @brief Get the next binary vector of given weight.
 *  @param v The current binary vector represented as an integer.
 *  @return The next binary vector of the same weight represented as an integer.
 *
 *  Given a binary vector v represented as an integer, return the next binary
 *  vector of the same weight.
 *
 *  @note
 *  - This function assumes that v is a valid binary vector of the given
 * weight. An invalid input may lead to undefined behavior.
 *  - The maximum bit length supported is 64 bits.
 *  - It uses Gosper's hack to compute the next combination efficiently.
 */
auto next_weighted(u64 v) -> u64;

/** @brief Get the ith binary vector of given weight.
 *  @param idx The index of the desired binary vector in lexicographic order.
 *  @param length The length of the binary vector.
 *  @param weight The weight (number of 1s) of the binary vector.
 *  @param binom Precomputed binomial coefficients.
 *  @return The ith binary vector of the specified weight represented as an
 * integer.
 *
 *  This function computes the ith binary vector of a specified length and
 *  weight in lexicographic order using precomputed binomial coefficients for
 *  efficiency.
 *
 *  @note
 *  - The maximum bit length supported is 64 bits.
 */
auto get_weighted_ith(u64 idx,
                      u32 length,
                      u32 weight,
                      const binomial::binomial& binom) -> u64;
}  // namespace binary
