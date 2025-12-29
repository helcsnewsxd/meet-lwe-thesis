#include <random>

#include "lwe/binary.hpp"

#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>

// NOLINTBEGIN

// === Next Weighted Tests ===
namespace
{
auto check_next_weighted(u64 b, u64 nb) -> void
{
  CAPTURE(b, nb);

  REQUIRE(__builtin_popcountll(b) == __builtin_popcountll(nb));
  REQUIRE(nb > b);

  b += 1;
  while (__builtin_popcountll(b) != __builtin_popcountll(nb)) {
    b += 1;
  }
  REQUIRE(b == nb);
}
}  // namespace

TEST_CASE("Binary Next Weighted", "[binary][next_weighted][fixed]")
{
  std::vector<u64> b_list = {
      0b0011, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100, 0b1110};

  for (u64 b : b_list) {
    u64 nb = binary::next_weighted(b);
    check_next_weighted(b, nb);
  }
}

TEST_CASE("Binary Next Weighted Random", "[binary][next_weighted][random]")
{
  const u32 qnt_test = 100;
  const u64 max_value = (1ULL << 12) - 1;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_value(1, max_value);

  for (u32 _ = 0; _ < qnt_test; _++) {
    u64 b = dist_value(rng);
    u64 nb = binary::next_weighted(b);
    check_next_weighted(b, nb);
  }
}

// === Get Weighted Ith ===
namespace
{
auto check_get_weighted_ith(u64 i, u32 n, u32 w, u64 b)
{
  CAPTURE(i, n, w, b);

  REQUIRE(__builtin_popcountll(b) == w);
  REQUIRE(b < (1ULL << n));
  for (u64 nb = 0, nb_limit = (1ULL << n); nb < nb_limit; nb++) {
    if (__builtin_popcountll(nb) == w) {
      if (i == 0) {
        REQUIRE(b == nb);
        return;
      } else {
        REQUIRE(b != nb);
        i--;
      }
    }
  }
}
}  // namespace

TEST_CASE("Binary Get Weighted Ith", "[binary][get_weighted_ith][fixed]")
{
  struct test_vector
  {
    u64 i;
    u32 n;
    u32 w;
  };

  std::vector<test_vector> tests = {
      {0, 4, 2}, {1, 4, 2}, {2, 4, 2}, {3, 4, 2}, {0, 5, 3}, {5, 5, 3}};

  for (const auto& test : tests) {
    binomial::binomial binom(test.n);
    u64 b = binary::get_weighted_ith(test.i, test.n, test.w, binom);
    check_get_weighted_ith(test.i, test.n, test.w, b);
  }
}

TEST_CASE("Binary Get Weighted Ith Random",
          "[binary][get_weighted_ith][random]")
{
  const u32 qnt_test = 100;
  const u32 max_n = 20;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_n(1, max_n);

  for (u32 _ = 0; _ < qnt_test; _++) {
    u32 n = dist_n(rng);

    std::uniform_int_distribution<u32> dist_w(0, n);
    u32 w = dist_w(rng);

    binomial::binomial binom(n);
    u64 total = binom.get(n, w);
    std::uniform_int_distribution<u64> dist_i(0, total - 1);
    u64 i = dist_i(rng);

    u64 b = binary::get_weighted_ith(i, n, w, binom);
    check_get_weighted_ith(i, n, w, b);
  }
}

// NOLINTEND
