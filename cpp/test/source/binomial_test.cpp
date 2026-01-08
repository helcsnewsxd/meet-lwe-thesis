#include <cstdint>
#include <random>
#include <stdexcept>

#include "lwe/binomial.hpp"

#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// === Helpers ===

namespace
{
auto compute_binomial(u32 m, u32 k) -> u64
{
  if (k > m) {
    return 0;
  }
  if (k > m / 2) {
    k = m - k;
  }

  u64 result = 1;
  for (u32 i = 1; i <= k; i++) {
    result = result * (m - i + 1) / i;
  }
  return result;
}

auto run_random_subtest(const binomial::binomial& binom, u32 n, u32 m, u32 k)
    -> void
{
  CAPTURE(n, m, k);  // NOLINT(misc-include-cleaner)
  const u64 expected = compute_binomial(m, k);

  u64 result = 0;
  REQUIRE_NOTHROW(result = binom.get(m, k));

  CAPTURE(expected, result);  // NOLINT(misc-include-cleaner)
  REQUIRE(result == expected);
}

auto run_out_of_range_subtest(const binomial::binomial& binom,
                              u32 n,
                              u32 m,
                              u32 k) -> void
{
  CAPTURE(n, m, k);  // NOLINT(misc-include-cleaner)
  REQUIRE_THROWS_AS(binom.get(m, k), std::out_of_range);
}
}  // namespace

// === Tests ===

TEST_CASE("Binomial Fixed", "[binomial][fixed]")
{
  SECTION("n = 20")
  {
    const binomial::binomial binom(20);

    REQUIRE(binom.get(5, 2) == 10);
    REQUIRE(binom.get(10, 3) == 120);
    REQUIRE(binom.get(15, 7) == 6435);
    REQUIRE(binom.get(20, 10) == 184756);
  }

  SECTION("n = 25")
  {
    const binomial::binomial binom(25);

    REQUIRE(binom.get(6, 3) == 20);
    REQUIRE(binom.get(12, 4) == 495);
    REQUIRE(binom.get(18, 9) == 48620);
    REQUIRE(binom.get(25, 12) == 5200300);
  }

  SECTION("n = 30")
  {
    const binomial::binomial binom(30);

    REQUIRE(binom.get(10, 5) == 252);
    REQUIRE(binom.get(15, 7) == 6435);
    REQUIRE(binom.get(20, 10) == 184756);
    REQUIRE(binom.get(30, 15) == 155117520);
  }

  SECTION("n = 35")
  {
    const binomial::binomial binom(35);

    REQUIRE(binom.get(7, 3) == 35);
    REQUIRE(binom.get(14, 5) == 2002);
    REQUIRE(binom.get(21, 10) == 352716);
    REQUIRE(binom.get(35, 17) == 4537567650);
  }
}

TEST_CASE("Binomial Random", "[binomial][random]")
{
  constexpr u32 cnt_tests = 100;
  constexpr u32 cnt_subtests = 20;
  constexpr u32 max_n = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_n(1, max_n);

  for (u32 i = 0; i < cnt_tests; i++) {
    const u32 n = dist_n(rng);
    const binomial::binomial binom(n);

    // Inside
    std::uniform_int_distribution<u32> dist_m(0, n);
    std::uniform_int_distribution<u32> dist_k(0, 2 * n);

    for (u32 j = 0; j < cnt_subtests; j++) {
      const u32 m = dist_m(rng);
      const u32 k = dist_k(rng);

      run_random_subtest(binom, n, m, k);
    }

    // Outside
    std::uniform_int_distribution<u32> dist_m_out(n + 1, 2 * n);
    for (u32 j = 0; j < cnt_subtests; j++) {
      const u32 m = dist_m_out(rng);
      const u32 k = dist_k(rng);

      run_out_of_range_subtest(binom, n, m, k);
    }
  }
}
