#include <random>
#include <ranges>
#include <set>

#include "lwe/ternary.hpp"

#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>

#include "lwe/binomial.hpp"

// NOLINTBEGIN

// === Is Ternary ===
TEST_CASE("Is Ternary vi8", "[ternary][is_ternary][fixed]")
{
  SECTION("Valid")
  {
    std::vector<vi8> test_list = {
        {0, -1, -1}, {1, -1, 0, -1, 1}, {-1, 0, 1, 0, -1}};
    for (const auto& test_vec : test_list) {
      REQUIRE(ternary::is_ternary(test_vec) == true);
    }
  }

  SECTION("Invalid")
  {
    std::vector<vi8> test_list = {
        {0, 1, 3}, {1, 2, 0, -1, 1}, {30, 0, -1, 0, 30}};
    for (const auto& test_vec : test_list) {
      REQUIRE(ternary::is_ternary(test_vec) == false);
    }
  }
}

TEST_CASE("Is Ternary vi8 Random", "[ternary][is_ternary][random]")
{
  const u32 test_cases = 100;
  const u32 max_length = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);
  std::uniform_int_distribution<i8> dist_value(-1, 1);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 length = dist_length(rng);
    vi8 vec(length, 0);

    // Fill with ternary values
    for (u32 i = 0; i < length; i++) {
      vec[i] = dist_value(rng);
    }

    REQUIRE(ternary::is_ternary(vec) == true);

    // Introduce an invalid value
    std::uniform_int_distribution<u32> dist_index(0, length - 1);
    u32 index = dist_index(rng);
    vec[index] = 5;  // Invalid value

    REQUIRE(ternary::is_ternary(vec) == false);
  }
}

TEST_CASE("Is Ternary vi32", "[ternary][is_ternary][fixed]")
{
  SECTION("Valid")
  {
    std::vector<vi32> test_list = {
        {0, -1, -1}, {1, -1, 0, -1, 1}, {-1, 0, 1, 0, -1}};
    for (const auto& test_vec : test_list) {
      REQUIRE(ternary::is_ternary(test_vec) == true);
    }
  }

  SECTION("Invalid")
  {
    std::vector<vi32> test_list = {
        {0, 1, 3}, {1, 2, 0, -1, 1}, {30, 0, -1, 0, 30}};
    for (const auto& test_vec : test_list) {
      REQUIRE(ternary::is_ternary(test_vec) == false);
    }
  }
}

TEST_CASE("Is Ternary vi32 Random", "[ternary][is_ternary][random]")
{
  const u32 test_cases = 100;
  const u32 max_length = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);
  std::uniform_int_distribution<i32> dist_value(-1, 1);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 length = dist_length(rng);
    vi32 vec(length, 0);

    // Fill with ternary values
    for (u32 i = 0; i < length; i++) {
      vec[i] = dist_value(rng);
    }

    REQUIRE(ternary::is_ternary(vec) == true);

    // Introduce an invalid value
    std::uniform_int_distribution<u32> dist_index(0, length - 1);
    u32 index = dist_index(rng);
    vec[index] = 5;  // Invalid value

    REQUIRE(ternary::is_ternary(vec) == false);
  }
}

// === Get Random ===
TEST_CASE("Get Random without qnt_negative", "[ternary][get_random][random]")
{
  const u32 test_cases = 100;
  const u32 max_length = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 length = dist_length(rng);
    std::uniform_int_distribution<u32> dist_weight(0, length);
    u32 weight = dist_weight(rng);

    vi8 vec = ternary::get_random(length, weight, rng);

    // Check length
    REQUIRE(static_cast<u32>(vec.size()) == length);

    // Check if it's ternary
    REQUIRE(ternary::is_ternary(vec) == true);

    // Check weight
    u32 local_weight = 0;
    for (i8 v : vec) {
      if (v == -1 || v == 1) {
        local_weight += 1;
      }
    }
    REQUIRE(local_weight == weight);
  }
}

TEST_CASE("Get Random with qnt_negative", "[ternary][get_random][random]")
{
  const u32 test_cases = 100;
  const u32 max_length = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 length = dist_length(rng);
    std::uniform_int_distribution<u32> dist_weight(0, length);
    u32 weight = dist_weight(rng);
    std::uniform_int_distribution<u32> dist_qnt_neg(0, weight);
    std::optional<u32> qnt_negative = dist_qnt_neg(rng);

    vi8 vec = ternary::get_random(length, weight, rng, qnt_negative);

    // Check length
    REQUIRE(static_cast<u32>(vec.size()) == length);

    // Check if it's ternary
    REQUIRE(ternary::is_ternary(vec) == true);

    // Check weight and qnt_negative
    u32 local_qnt_neg = 0;
    u32 local_qnt_pos = 0;
    for (i8 v : vec) {
      if (v == -1) {
        local_qnt_neg += 1;
      } else if (v == 1) {
        local_qnt_pos += 1;
      }
    }
    REQUIRE(local_qnt_neg + local_qnt_pos == weight);
    REQUIRE(local_qnt_neg == qnt_negative.value());
    REQUIRE(local_qnt_pos == weight - qnt_negative.value());
  }
}

// === Compress / Decompress ===
// --- Compress ---
namespace
{
auto check_compress(vi8 x, pu64 rep) -> void
{
  std::vector<int> x_capture;
  for (i8 v : x) {
    x_capture.push_back(static_cast<int>(v));
  }
  std::string rep_first = fmt::format("{:b}", rep.first);
  std::string rep_second = fmt::format("{:b}", rep.second);
  CAPTURE(x_capture, rep_first, rep_second);

  u32 length = static_cast<u32>(x.size());
  REQUIRE(rep.first >> length == 0);

  u32 qnt_neg = static_cast<u32>(__builtin_popcountll(rep.first));
  REQUIRE(rep.second >> (length - qnt_neg) == 0);

  u32 local_qnt_neg = 0;
  for (u32 i = 0; i < length; i++) {
    if (x[i] == -1) {
      REQUIRE((rep.first & (1ULL << i)) != 0);
      local_qnt_neg += 1;
    } else {
      REQUIRE((rep.first & (1ULL << i)) == 0);
      if (x[i] == 1) {
        REQUIRE((rep.second & (1ULL << (i - local_qnt_neg))) != 0);
      } else {
        REQUIRE((rep.second & (1ULL << (i - local_qnt_neg))) == 0);
      }
    }
  }
}
}  // namespace

TEST_CASE("Ternary compress", "[ternary][compress][fixed]")
{
  std::vector<vi8> test_list = {{0, -1, 1, 0, -1},
                                {-1, -1, -1, -1, -1},
                                {1, 1, 1, 1, 1},
                                {0, 0, 0, 0, 0}};
  for (const auto& test_vec : test_list) {
    pu64 rep = ternary::compress(test_vec);
    check_compress(test_vec, rep);
  }
}

TEST_CASE("Ternary compress random", "[ternary][compress][random]")
{
  const u32 test_cases = 100;
  const u32 max_length = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);
  std::uniform_int_distribution<i8> dist_value(-1, 1);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 length = dist_length(rng);
    vi8 vec(length, 0);

    for (u32 i = 0; i < length; i++) {
      vec[i] = dist_value(rng);
    }

    pu64 rep = ternary::compress(vec);
    check_compress(vec, rep);
  }
}

// --- Decompress ---
namespace
{
auto check_decompress(pu64 rep, u32 length, vi8 x) -> void
{
  REQUIRE(static_cast<u32>(x.size()) == length);
  u32 qnt_neg = 0;
  for (u32 i = 0; i < length; i++) {
    if ((rep.first & (1ULL << i)) != 0) {
      REQUIRE(x[i] == -1);
      qnt_neg += 1;
    } else {
      if ((rep.second & (1ULL << (i - qnt_neg))) != 0) {
        REQUIRE(x[i] == 1);
      } else {
        REQUIRE(x[i] == 0);
      }
    }
  }
}
}  // namespace

TEST_CASE("Ternary decompress", "[ternary][decompress][fixed]")
{
  std::vector<std::pair<pu64, u32>> test_list = {{{0b10101, 0b11}, 5},
                                                 {{0b11100, 0b11}, 5},
                                                 {{0b00000, 0b10100}, 5},
                                                 {{0b11111, 0b0}, 5}};
  for (const auto& [rep, length] : test_list) {
    vi8 x = ternary::decompress(rep, length);
    check_decompress(rep, length, x);
  }
}

TEST_CASE("Ternary decompress random", "[ternary][decompress][random]")
{
  const u32 test_cases = 100;
  const u32 max_length = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 length = dist_length(rng);

    std::uniform_int_distribution<u64> dist_rep_neg(0, (1ULL << length) - 1);
    u64 rep_neg = dist_rep_neg(rng);

    std::uniform_int_distribution<u64> dist_rep_pos(
        0,
        (1ULL << (length - static_cast<u64>(__builtin_popcountll(rep_neg))))
            - 1);
    u64 rep_pos = dist_rep_pos(rng);

    pu64 rep = {rep_neg, rep_pos};
    vi8 x = ternary::decompress(rep, length);
    check_decompress(rep, length, x);
  }
}

// --- Compress & Decompress Consistency ---
TEST_CASE("Ternary compress & decompress consistency",
          "[ternary][compress][decompress][random]")
{
  const u32 test_cases = 100;
  const u32 max_length = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);
  std::uniform_int_distribution<i8> dist_value(-1, 1);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 length = dist_length(rng);
    vi8 vec(length, 0);

    for (u32 i = 0; i < length; i++) {
      vec[i] = dist_value(rng);
    }

    pu64 rep = ternary::compress(vec);
    vi8 decompressed_vec = ternary::decompress(rep, length);

    REQUIRE(vec == decompressed_vec);
  }
}

// === Get All ===
TEST_CASE("Get All by Length", "[ternary][get_all][fixed]")
{
  std::vector<u32> test_lengths = {1, 2, 3, 4, 5};

  for (u32 length : test_lengths) {
    std::vector<vi8> generated_vectors =
        ternary::get_all(length) | std::ranges::to<std::vector>();

    // Expected size: 3^length
    u64 expected_total = 1;
    for (u32 i = 0; i < length; i++) {
      expected_total *= 3;
    }

    REQUIRE(generated_vectors.size() == expected_total);

    // All vectors are distinct
    std::set<vi8> unique_vectors(generated_vectors.begin(),
                                 generated_vectors.end());
    REQUIRE(unique_vectors.size() == generated_vectors.size());

    // All vectors are ternary
    for (const auto& vec : generated_vectors) {
      REQUIRE(static_cast<u32>(vec.size()) == length);
      REQUIRE(ternary::is_ternary(vec) == true);
    }
  }
}

TEST_CASE("Get All by Length Random", "[ternary][get_all][random]")
{
  const u32 qnt_test = 20;
  const u32 max_length = 8;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);

  for (u32 _ = 0; _ < qnt_test; _++) {
    u32 length = dist_length(rng);

    std::vector<vi8> generated_vectors =
        ternary::get_all(length) | std::ranges::to<std::vector>();

    // Expected size: 3^length
    u64 expected_total = 1;
    for (u32 i = 0; i < length; i++) {
      expected_total *= 3;
    }

    REQUIRE(generated_vectors.size() == expected_total);

    // All vectors are distinct
    std::set<vi8> unique_vectors(generated_vectors.begin(),
                                 generated_vectors.end());
    REQUIRE(unique_vectors.size() == generated_vectors.size());

    // All vectors are ternary
    for (const auto& vec : generated_vectors) {
      REQUIRE(static_cast<u32>(vec.size()) == length);
      REQUIRE(ternary::is_ternary(vec) == true);
    }
  }
}

TEST_CASE("Get All Weighted", "[ternary][get_all][fixed]")
{
  struct test_vector
  {
    u32 n;
    u32 w;
  };

  std::vector<test_vector> tests_list = {
      {4, 2},
      {5, 3},
      {6, 4},
  };

  for (const auto& test : tests_list) {
    std::vector<vi8> generated_vectors =
        ternary::get_all(test.n, test.w) | std::ranges::to<std::vector>();

    // Expected size
    binomial::binomial binom(test.n);
    u64 expected_total = binom.get(test.n, test.w) * (1ULL << test.w);

    REQUIRE(generated_vectors.size() == expected_total);

    // All vectors are distinct
    std::set<vi8> unique_vectors(generated_vectors.begin(),
                                 generated_vectors.end());
    REQUIRE(unique_vectors.size() == generated_vectors.size());

    // All vectors are ternary and have correct weight
    for (const auto& vec : generated_vectors) {
      REQUIRE(static_cast<u32>(vec.size()) == test.n);

      u32 local_weight = 0;
      for (i8 v : vec) {
        REQUIRE((v == -1 || v == 0 || v == 1));
        if (v == -1 || v == 1) {
          local_weight += 1;
        }
      }

      REQUIRE(local_weight == test.w);
    }
  }
}

TEST_CASE("Get All Weighted Random", "[ternary][get_all][random]")
{
  const u32 qnt_test = 50;
  const u32 max_length = 8;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);

  for (u32 _ = 0; _ < qnt_test; _++) {
    u32 n = dist_length(rng);

    std::uniform_int_distribution<u32> dist_w(0, n);
    u32 w = dist_w(rng);

    std::vector<vi8> generated_vectors =
        ternary::get_all(n, w) | std::ranges::to<std::vector>();

    // Expected size
    binomial::binomial binom(n);
    u64 expected_total = binom.get(n, w) * (1ULL << w);

    REQUIRE(generated_vectors.size() == expected_total);

    // All vectors are distinct
    std::set<vi8> unique_vectors(generated_vectors.begin(),
                                 generated_vectors.end());
    REQUIRE(unique_vectors.size() == generated_vectors.size());

    // All vectors are ternary and have correct weight
    for (const auto& vec : generated_vectors) {
      REQUIRE(static_cast<u32>(vec.size()) == n);

      u32 local_weight = 0;
      for (i8 v : vec) {
        REQUIRE((v == -1 || v == 0 || v == 1));
        if (v == -1 || v == 1) {
          local_weight += 1;
        }
      }

      REQUIRE(local_weight == w);
    }
  }
}

// === Get From Range ===
namespace
{
auto check_get_all_ternary_vectors(u32 n,
                                   u32 w,
                                   std::optional<u32> qnt_negative,
                                   const std::vector<vi8>& vectors) -> void
{
  std::set<vi8> generated_vectors;
  for (const auto& vec : vectors) {
    generated_vectors.insert(vec);
  }

  binomial::binomial binom(n);
  u64 expected_total = binom.get(n, w)
      * (qnt_negative.has_value() ? binom.get(w, qnt_negative.value())
                                  : (1ULL << w));
  REQUIRE(generated_vectors.size() == expected_total);

  for (const auto& vec : vectors) {
    REQUIRE(static_cast<u32>(vec.size()) == n);

    u32 local_weight = 0;
    u32 local_qnt_neg = 0;
    u32 local_qnt_pos = 0;
    for (i8 v : vec) {
      REQUIRE((v == -1 || v == 0 || v == 1));

      if (v == -1) {
        local_qnt_neg += 1;
        local_weight += 1;
      } else if (v == 1) {
        local_qnt_pos += 1;
        local_weight += 1;
      }
    }

    REQUIRE(local_weight == w);
    if (qnt_negative.has_value()) {
      REQUIRE(local_qnt_neg == qnt_negative.value());
      REQUIRE(local_qnt_pos == w - qnt_negative.value());
    }
  }
}
}  // namespace

TEST_CASE("Get From Range", "[ternary][get_from_range][fixed]")
{
  struct test_vector
  {
    u32 n;
    u32 w;
    std::optional<u32> qnt_negative;
    u32 div;
  };

  std::vector<test_vector> tests_list = {
      {4, 2, std::nullopt, 2},
      {4, 2, 1, 2},
      {5, 3, std::nullopt, 3},
      {5, 3, 2, 3},
      {6, 4, std::nullopt, 4},
      {6, 4, 2, 4},
  };

  SECTION("Full")
  {
    for (const auto& test : tests_list) {
      binomial::binomial binom(test.n);

      std::vector<vi8> generated_vectors =
          ternary::get_from_range(
              test.n, test.w, binom, test.qnt_negative, 0, std::nullopt)
          | std::ranges::to<std::vector>();

      check_get_all_ternary_vectors(
          test.n, test.w, test.qnt_negative, generated_vectors);
    }
  }

  SECTION("In Ranges")
  {
    for (const auto& test : tests_list) {
      binomial::binomial binom(test.n);

      u64 total_vectors = binom.get(test.n, test.w)
          * (test.qnt_negative.has_value()
                 ? binom.get(test.w, test.qnt_negative.value())
                 : (1ULL << test.w));
      u64 range_size = (total_vectors + test.div - 1) / test.div;

      std::vector<vi8> generated_vectors;
      for (u32 i = 0; i < test.div; i++) {
        for (const vi8& vec : ternary::get_from_range(test.n,
                                                      test.w,
                                                      binom,
                                                      test.qnt_negative,
                                                      i * range_size,
                                                      range_size))
        {
          generated_vectors.push_back(vec);
        }
      }

      check_get_all_ternary_vectors(
          test.n, test.w, test.qnt_negative, generated_vectors);
    }
  }
}

TEST_CASE("Get From Range Random", "[ternary][get_from_range][random]")
{
  const u32 qnt_test = 100;
  const u32 max_length = 10;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_length(1, max_length);

  for (u32 _ = 0; _ < qnt_test; _++) {
    u32 n = dist_length(rng);

    std::uniform_int_distribution<u32> dist_w(0, n);
    u32 w = dist_w(rng);

    std::optional<u32> qnt_negative = std::nullopt;
    std::uniform_int_distribution<u32> dist_choose_neg(0, 1);
    if (dist_choose_neg(rng) == 1) {
      std::uniform_int_distribution<u32> dist_neg(0, w);
      qnt_negative = dist_neg(rng);
    }

    binomial::binomial binom(n);

    // Full
    std::vector<vi8> generated_vectors =
        ternary::get_from_range(n, w, binom, qnt_negative, 0, std::nullopt)
        | std::ranges::to<std::vector>();
    check_get_all_ternary_vectors(n, w, qnt_negative, generated_vectors);

    // In ranges
    std::uniform_int_distribution<u32> dist_div(2, 5);
    u32 div = dist_div(rng);

    u64 total_vectors = binom.get(n, w)
        * (qnt_negative.has_value() ? binom.get(w, qnt_negative.value())
                                    : (1ULL << w));
    u64 range_size = (total_vectors + div - 1) / div;

    std::vector<vi8> generated_vectors_range;
    for (u32 i = 0; i < div; i++) {
      for (const vi8& vec : ternary::get_from_range(
               n, w, binom, qnt_negative, i * range_size, range_size))
      {
        generated_vectors_range.push_back(vec);
      }
    }

    check_get_all_ternary_vectors(n, w, qnt_negative, generated_vectors_range);
  }
}

// NOLINTEND
