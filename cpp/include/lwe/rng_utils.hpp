#pragma once

#include <cstdint>

#include <lwe/matrix.hpp>

using u32 = std::uint32_t;

/** @brief Utilities for random number generation (RNG) */
namespace rng_utils
{

/**
 * @brief Derives a seed deterministically from a base seed and index.
 *
 * Uses the MurmurHash3 finalizer to mix the base seed with an index.
 * This ensures that derived seeds have good distribution and no statistical
 * correlation, making them suitable for parallel or sequential RNG
 * initialization.
 *
 * @param base_seed Base seed (master seed)
 * @param index Index to differentiate the derived seed
 * @return Derived 32-bit seed
 */
inline auto derive_seed(u32 base_seed, u32 index) -> u32
{
  // NOLINTBEGIN
  u32 derived = base_seed ^ (index * 0x9e3779b9);
  derived = (derived ^ (derived >> 16)) * 0x85ebca6b;
  derived = (derived ^ (derived >> 13)) * 0xc2b2ae35;
  return derived ^ (derived >> 16);
  // NOLINTEND
}

}  // namespace rng_utils
