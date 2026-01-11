/** @file hash.hpp
 * @brief Header file for hash functions.
 *
 * This file contains the declaration of hash functions used in the LWE
 * (Learning With Errors) context.
 *
 * @author helcsnewsxd
 * @date 2026-01
 */

#pragma once

#include <cstdint>
#include <generator>
#include <vector>

using u64 = std::uint64_t;

using i32 = std::int32_t;
using vi32 = std::vector<i32>;

/** @namespace hash
 * @brief Namespace for hash functions.
 */
namespace hash
{
/** @brief Generates hash values from a vector of integers.
 * @param vec The input vector of integers.
 * @param q The modulus for the hash values.
 * @return A generator yielding hash values as 64-bit unsigned integers.
 *
 * This function computes hash values based on the input vector and yields them
 * one by one. The hash values are computed modulo q.
 *
 * @note
 * - Proposed listed half-section hashing scheme from "How to Meet Ternary LWE
 * Keys" paper
 * - Returns a list (in lazy fashion) of binary vectors represented as u64
 * integers
 */
auto listed_half_section(vi32 vec, i32 q) -> std::generator<u64>;
}  // namespace hash
