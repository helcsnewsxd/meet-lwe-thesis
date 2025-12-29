#include <random>
#include <ranges>

#include "lwe/hash.hpp"

#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>

// NOLINTBEGIN

namespace
{
auto check_listed_half_section_hashes(vi32 x,
                                      i32 q,
                                      const std::vector<u64>& hashes) -> void
{
  std::vector<std::string> hashes_capture;
  for (const auto& h : hashes) {
    hashes_capture.push_back(fmt::format("{:b}", h));
  }
  CAPTURE(x, q, hashes_capture);

  std::vector<std::array<u64, 2>> qnt(x.size(), {0, 0});
  u64 total = 0;
  for (const auto& h : hashes) {
    total += 1;
    for (std::uint32_t i = 0, sz = static_cast<std::uint32_t>(x.size()); i < sz;
         i++)
    {
      qnt[i][(h >> i) & 1] += 1;
    }
  }

  u64 b = 0;
  for (std::uint32_t i = 0, sz = static_cast<std::uint32_t>(x.size()); i < sz;
       i++)
  {
    if (0 <= x[i] && x[i] < q / 2 - 1) {
      REQUIRE(qnt[i][0] == total);
      REQUIRE(qnt[i][1] == 0);
    } else if (q / 2 <= x[i] && x[i] < q - 1) {
      REQUIRE(qnt[i][0] == 0);
      REQUIRE(qnt[i][1] == total);
    } else {
      b += 1;
      REQUIRE(qnt[i][0] == total / 2);
      REQUIRE(qnt[i][1] == total / 2);
    }
  }

  REQUIRE(total == (1ULL << b));
}
}  // namespace

TEST_CASE("Listed Half Section", "[hash][listed_half_section][fixed]")
{
  struct test_case
  {
    vi32 x;
    i32 q;
  };

  std::vector<test_case> test_cases = {
      {{0, 1, 2, 3}, 6},
      {{2, 3, 4, 5}, 8},
      {{1, 2, 3, 4}, 10},
      {{0, 3, 4, 9}, 12},
      {{15, 15, 15, 15}, 16},
  };

  for (const auto& tc : test_cases) {
    std::vector<u64> hashes =
        hash::listed_half_section(tc.x, tc.q) | std::ranges::to<std::vector>();
    check_listed_half_section_hashes(tc.x, tc.q, hashes);
  }
}

TEST_CASE("Listed Half Section Random", "[hash][listed_half_section][random]")
{
  const std::uint32_t qnt_test = 100;
  const std::uint32_t max_length = 10;
  const i32 min_q = 4;
  const i32 max_q = 20;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<std::uint32_t> dist_len(1, max_length);
  std::uniform_int_distribution<i32> dist_q(min_q, max_q);

  for (std::uint32_t _ = 0; _ < qnt_test; _++) {
    std::uint32_t len = dist_len(rng);
    i32 q = dist_q(rng);

    std::uniform_int_distribution<i32> dist_x(0, q - 1);
    std::vector<i32> x(len);
    for (std::uint32_t i = 0; i < len; i++) {
      x[i] = dist_x(rng);
    }

    std::vector<u64> hashes =
        hash::listed_half_section(x, q) | std::ranges::to<std::vector>();
    check_listed_half_section_hashes(x, q, hashes);
  }
}

// NOLINTEND
