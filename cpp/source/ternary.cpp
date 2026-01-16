#include <algorithm>
#include <generator>
#include <optional>
#include <random>

#include "lwe/ternary.hpp"

#include "lwe/binary.hpp"
#include "lwe/binomial.hpp"

namespace ternary
{

auto is_ternary(const vi8& vec) -> bool
{
  return std::ranges::all_of(
      vec, [](i8 v) -> bool { return v == -1 || v == 0 || v == 1; });
}

auto is_ternary(const vi32& vec, i32 mod) -> bool
{
  return std::ranges::all_of(
      vec,
      [&mod](i32 v) -> bool
      { return v == -1 || v == 0 || v == 1 || v == mod - 1; });
}

auto compress(const vi8& vec) -> pu64
{
  u64 neg = 0;
  u64 pos = 0;

  u32 qnt_neg = 0;
  for (u32 i = 0, sz = static_cast<u32>(vec.size()); i < sz; i++) {
    if (vec[i] == -1) {
      neg |= (1ULL << i);
      qnt_neg += 1;
    } else if (vec[i] == 1) {
      pos |= (1ULL << (i - qnt_neg));
    }
  }

  return {neg, pos};
}

auto decompress(pu64 rep, u32 length) -> vi8
{
  vi8 vec(length, 0);

  const u64 neg = rep.first;
  const u64 pos = rep.second;

  u32 qnt_neg = 0;
  for (u32 i = 0; i < length; i++) {
    if ((neg & (1ULL << i)) != 0) {
      vec[i] = -1;
      qnt_neg += 1;
    } else if ((pos & (1ULL << (i - qnt_neg))) != 0) {
      vec[i] = 1;
    }
  }

  return vec;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
auto get_random(u32 length,
                u32 weight,
                std::mt19937& rng,
                std::optional<u32> qnt_negative) -> vi8
{
  if (!qnt_negative.has_value()) {
    qnt_negative = static_cast<u32>(rng()) % (weight + 1);
  }

  vi8 vec;
  vec.insert(vec.end(), qnt_negative.value(), -1);
  vec.insert(vec.end(), weight - qnt_negative.value(), 1);
  vec.insert(vec.end(), length - weight, 0);

  std::shuffle(vec.begin(), vec.end(), rng);

  return vec;
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
auto get_all(u32 length) -> std::generator<vi8>
{
  for (u64 negative_positions = 0; negative_positions < (1ULL << length);
       ++negative_positions)
  {
    const u32 qnt_neg =
        static_cast<u32>(__builtin_popcountll(negative_positions));
    for (u64 positive_positions = 0;
         positive_positions < (1ULL << (length - qnt_neg));
         ++positive_positions)
    {
      // Prepare representation for decompression
      pu64 rep = {negative_positions, positive_positions};
      co_yield decompress(rep, length);
    }
  }
}
#pragma GCC diagnostic pop

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
auto get_all(u32 length, u32 weight) -> std::generator<vi8>
{
  // Edge case: zero weight
  if (weight == 0) {
    co_yield vi8(length, 0);
    co_return;
  }

  // Select non-zero positions
  const u64 non_zero_limit = ((1ULL << weight) - 1) << (length - weight);
  u64 non_zero_positions = (1ULL << weight) - 1;
  while (true) {
    // Select entry partition
    const u64 limit = 1ULL << weight;
    for (u64 negative_positions = 0; negative_positions < limit;
         ++negative_positions)
    {
      // Prepare representation for decompression
      u64 qnt_non_zero = 0;
      u64 qnt_negative = 0;
      pu64 rep = {0, 0};
      for (u32 i = 0; i < length; i++) {
        if ((non_zero_positions & (1ULL << i)) != 0) {
          if ((negative_positions & (1ULL << qnt_non_zero)) != 0) {
            rep.first |= (1ULL << i);
            qnt_negative += 1;
          } else {
            rep.second |= (1ULL << (i - qnt_negative));
          }
          qnt_non_zero += 1;
        }
      }

      co_yield decompress(rep, length);
    }

    if (non_zero_positions == non_zero_limit) {
      break;
    }

    non_zero_positions = binary::next_weighted(non_zero_positions);
  }
}
#pragma GCC diagnostic pop

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
auto get_from_range(u32 length,
                    u32 weight,
                    binomial::binomial binom,
                    std::optional<u32> qnt_negative,
                    u64 start,
                    std::optional<u64> max_to_get) -> std::generator<vi8>
{
  const u64 total = binom.get(length, weight)
      * (qnt_negative.has_value() ? binom.get(weight, qnt_negative.value())
                                  : (1ULL << weight));

  if (start >= total) {
    co_return;
  }

  // 1. Search ith ternary vector
  // 1.1 Get quantity of negative values (isn't necessary binSearch 'cause LWE W
  // parameter is small)
  vu32 neg_range = {};
  if (qnt_negative.has_value()) {
    neg_range.push_back(qnt_negative.value());
  } else {
    for (u32 i = 0; i <= weight; i++) {
      neg_range.push_back(i);
    }
  }

  u64 i = start;
  u32 jneg = 0;
  for (u32 j = 0, sz = static_cast<u32>(neg_range.size()); j < sz; j++) {
    const u32 k = neg_range[j];
    const u64 c = binom.get(length, k) * binom.get(length - k, weight - k);
    if (i < c) {
      jneg = j;
      break;
    }
    i -= c;
  }

  // 1.2 Get number of binary permutation for negative and positive position
  // representations
  const u64 qnt_positive_vectors =
      binom.get(length - neg_range[jneg], weight - neg_range[jneg]);
  const u64 neg_perm_idx = i / qnt_positive_vectors;
  const u64 pos_perm_idx = i % qnt_positive_vectors;

  // 1.3 Get binary permutations with specific indexes
  u64 neg_perm =
      binary::get_weighted_ith(neg_perm_idx, length, neg_range[jneg], binom);
  u64 pos_perm = binary::get_weighted_ith(
      pos_perm_idx, length - neg_range[jneg], weight - neg_range[jneg], binom);

  // 2. Iterate and yield ternary vectors
  u64 max_to_get_local =
      max_to_get.has_value() ? max_to_get.value() : total - start;

  for (u32 j = jneg, sz = static_cast<u32>(neg_range.size()); j < sz; j++) {
    const u32 k = neg_range[j];
    if (j > jneg) {
      neg_perm = (1ULL << k) - 1;
      pos_perm = (1ULL << (weight - k)) - 1;
    }

    const u64 limit = 1ULL << length;
    const u64 limit_pos = 1ULL << (length - k);
    while (max_to_get_local > 0 && (neg_perm & limit) == 0) {
      co_yield decompress({neg_perm, pos_perm}, length);
      max_to_get_local -= 1;

      pos_perm = binary::next_weighted(pos_perm);
      if ((pos_perm & limit_pos) != 0) {
        pos_perm = (1ULL << (weight - k)) - 1;
        neg_perm = binary::next_weighted(neg_perm);
      }
    }
  }
}
#pragma GCC diagnostic pop

}  // namespace ternary
