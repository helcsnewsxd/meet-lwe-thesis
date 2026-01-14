/** @file meet_lwe.hpp
 * @brief Header file for Meet-LWE attack implementation.
 *
 * This file declares functions and types related to Meet-LWE method
 * for recovering the secret vector from LWE samples.
 *
 * @author helcsnewsxd
 * @date 2026-01
 */

#pragma once

#include <cstdint>

#include "lwe/binomial.hpp"
#include "lwe/lwe.hpp"
#include "lwe/lwe_export.hpp"

using i8 = std::int8_t;
using u32 = std::uint32_t;
using vi8 = std::vector<i8>;

/** @namespace lwe::meet_lwe
 * @brief Namespace containing functions related to Meet-LWE attack.
 */
namespace lwe::meet_lwe
{
/** @brief Recovers the secret vector from LWE samples using the Meet-LWE
 * method.
 *
 * @param n The dimension of the secret vector.
 * @param w The weight of the secret vector.
 * @param q The modulus used in the LWE samples.
 * @param a The public matrix used in the LWE samples.
 * @param a_parts The two parts of the public matrix after splitting.
 * @param b The vector of LWE samples.
 * @param binom The binomial distribution used for error sampling.
 * @param collision_probability The target collision probability for the attack.
 * @param filter_probability Optional filtering probability for dictionary query
 * efficiency.
 * @param is_balanced Indicates if the secret is balanced.
 * @param background_cleaning Indicates whether to enable background cleaning
 * for the dictionaries.
 * @param seed Optional seed for random number generation to ensure
 * reproducibility.
 * @return An optional vector containing the recovered secret if successful;
 * std::nullopt otherwise.
 */
auto get_secret(u32 n,
                u32 w,
                i32 q,
                const matrix::matrix<i32>& a,
                const std::array<matrix::matrix<i32>, 2>& a_parts,
                const matrix::vector<i32>& b,
                const binomial::binomial& binom,
                double collision_probability,
                std::optional<double> filter_probability = std::nullopt,
                bool is_balanced = false,
                bool background_cleaning = true,
                std::optional<u32> seed = std::nullopt) -> std::optional<vi8>;

/** @brief Performs Meet-LWE attack on the provided LWE data.
 * It permutes the columns of the public matrix and attempts to recover
 * secret using get_secret function.
 *
 * @param data The LWE data containing parameters and samples.
 * @param collision_probability The target collision probability for the attack.
 * @param filter_probability Optional filtering probability for dictionary query
 * efficiency.
 * @param is_balanced Indicates if the secret is balanced.
 * @param background_cleaning Indicates whether to enable background cleaning
 * for the dictionaries.
 * @param seed Optional seed for random number generation to ensure
 * reproducibility.
 * @return An optional vector containing the recovered secret if the attack is
 * successful; std::nullopt otherwise.
 */
LWE_EXPORT auto attack(const lwe_data& data,
                       double collision_probability,
                       std::optional<double> filter_probability = std::nullopt,
                       bool is_balanced = false,
                       bool background_cleaning = true,
                       std::optional<u32> seed = std::nullopt)
    -> std::optional<vi8>;
}  // namespace lwe::meet_lwe
