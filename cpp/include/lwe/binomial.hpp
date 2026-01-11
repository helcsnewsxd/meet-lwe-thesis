/** @file binomial.hpp
 * @brief Header file for binomial coefficient computations.
 *
 * This file declares the binomial class which precomputes and provides access
 * to binomial coefficients C(n, k) using Pascal's triangle.
 *
 * @author helcsnewsxd
 * @date 2026-01
 */

#pragma once

#include <cstdint>
#include <vector>

using u32 = std::uint32_t;
using u64 = std::uint64_t;

/** @namespace binomial
 * @brief Provides functionality to compute binomial coefficients up to 64-bit
 * integer result.
 */
namespace binomial
{

/**
 * @brief Precomputes and provides access to binomial coefficients C(n, k).
 *
 * The class precomputes binomial coefficients up to a given n using Pascal's
 * triangle and provides a method to retrieve C(n, k) in constant time.
 */
class binomial
{
public:
  /** @brief Constructs a binomial coefficient table up to n.
   * @param n The maximum n for which to precompute binomial coefficients.
   *
   * Constructs a binomial coefficient table up to the specified n using
   * Pascal's triangle.
   */
  explicit binomial(u32 n);

  /** @brief Retrieves the binomial coefficient C(n, k).
   * @param n The n value.
   * @param k The k value.
   * @return The binomial coefficient C(n, k).
   *
   * Retrieves the precomputed binomial coefficient C(n, k). If k > n, returns
   * 0. Utilizes the symmetry property C(n, k) = C(n, n - k) for efficiency.
   */
  auto get(u32 n, u32 k) const -> u64;

private:
  std::vector<std::vector<u64>> m_table;
};

}  // namespace binomial
