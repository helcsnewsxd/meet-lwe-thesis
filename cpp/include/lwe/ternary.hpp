/** @file ternary.hpp
 * @brief Ternary vector operations.
 *
 * This file contains functions for working with ternary vectors, including
 * validation, compression, decompression, random generation, and range-based
 * generation.
 *
 * @author helcsnewsxd
 * @date 2026-01
 */

#pragma once

#include <cstdint>
#include <generator>
#include <optional>
#include <random>

#include "lwe/binomial.hpp"

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using pu64 = std::pair<u64, u64>;
using vu32 = std::vector<u32>;

using i8 = std::int8_t;
using i32 = std::int32_t;
using vi8 = std::vector<i8>;
using vi32 = std::vector<i32>;

/** @namespace ternary
 * @brief Ternary vector operations.
 * @note Maximum length supported is 64.
 */
namespace ternary
{

/** @brief Checks if a ternary vector representation is valid.
 * @param vec The ternary vector to check.
 * @return True if the vector is a valid ternary representation, false
 * otherwise.
 *
 * A valid ternary vector contains only the values -1, 0, and 1.
 */
auto is_ternary(const vi8& vec) -> bool;

/** @brief Checks if a ternary vector representation is valid.
 * @param vec The ternary vector to check.
 * @param mod The modulus for the vector elements.
 * @return True if the vector is a valid ternary representation, false
 * otherwise.
 *
 * A valid ternary vector contains only the values -1, 0, and 1 given the
 * modulus.
 */
auto is_ternary(const vi32& vec, i32 mod = 0) -> bool;

/** @brief Compresses a ternary vector into a pair of 64-bit integers.
 * @param vec The ternary vector to compress.
 * @return A pair of 64-bit integers representing the compressed ternary vector.
 *
 * The first integer in the pair represents the positions of -1s, and the second
 * integer represents the positions of 1s in the ternary vector.
 *
 * @note
 * - Maximum length of the input vector is 64.
 * - Positive positions are stored in a compacted manner.
 */
auto compress(const vi8& vec) -> pu64;

/** @brief Decompresses a pair of 64-bit integers into a ternary vector.
 * @param rep A pair of 64-bit integers representing the compressed ternary
 * vector.
 * @param length The length of the resulting ternary vector.
 * @return The decompressed ternary vector.
 *
 * @note
 * - Maximum length of the output vector is 64.
 */
auto decompress(pu64 rep, u32 length) -> vi8;

/** @brief Generates a random ternary vector of specified length and weight.
 * @param length The length of the ternary vector.
 * @param weight The total weight (number of non-zero entries) of the ternary
 * vector.
 * @param rng A random number generator.
 * @param qnt_negative Optional number of negative entries (-1s) in the ternary
 * vector. If not provided, the quantity will be random.
 * @return A randomly generated ternary vector of the specified configuration.
 *
 * This function generates a random ternary vector of a given length and weight.
 *
 * @note Maximum length of the vector is 64.
 */
auto get_random(u32 length,
                u32 weight,
                std::mt19937& rng,
                std::optional<u32> qnt_negative = std::nullopt) -> vi8;

/** @brief Generates all ternary vectors of specified length.
 * @param length The length of the ternary vectors.
 * @return A generator yielding all ternary vectors of the specified length.
 *
 * This function generates all possible ternary vectors of a given length.
 *
 * @note Maximum length of the vectors is 64.
 */
auto get_all(u32 length) -> std::generator<vi8>;

/** @brief Generates all ternary vectors of specified length and weight.
 * @param length The length of the ternary vectors.
 * @param weight The total weight (number of non-zero entries) of the ternary
 * vectors.
 * @return A generator yielding all ternary vectors of the specified
 * configuration.
 *
 * This function generates all possible ternary vectors of a given length and
 * weight.
 *
 * @note Maximum length of the vectors is 64.
 */
auto get_all(u32 length, u32 weight) -> std::generator<vi8>;

/** @brief Generates ternary vectors of specified length and weight.
 * @param length The length of the ternary vectors.
 * @param weight The total weight (number of non-zero entries) of the ternary
 * vectors.
 * @param binom Precomputed binomial coefficients.
 * @param qnt_negative Optional number of negative entries (-1s) in the ternary
 * vectors. If not provided, all combinations of negative and positive entries
 *                    that sum to the total weight will be generated.
 * @param start The starting index for generation (for pagination).
 * @param max_to_get Optional maximum number of vectors to generate.
 * @return A generator yielding ternary vectors of the specified configuration.
 *
 * This function generates ternary vectors of a given length and weight,
 * optionally specifying the number of negative entries. It uses precomputed
 * binomial coefficients for efficient computation and supports pagination
 * through the start and max_to_get parameters.
 *
 * @note Maximum length of the vectors is 64.
 */
auto get_from_range(u32 length,
                    u32 weight,
                    binomial::binomial binom,
                    std::optional<u32> qnt_negative = std::nullopt,
                    u64 start = 0,
                    std::optional<u64> max_to_get = std::nullopt)
    -> std::generator<vi8>;

}  // namespace ternary
