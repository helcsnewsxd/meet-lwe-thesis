#include <map>
#include <random>
#include <set>

#include "lwe/dict.hpp"

#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>

// NOLINTBEGIN

// === Bloom Filter ===
TEST_CASE("Bloom Filter", "[dict][filter][random]")
{
  constexpr u32 max_elem_qnt = 100'000;
  constexpr u32 max_val = 10'000'000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_elem_qnt(1, max_elem_qnt);
  std::uniform_int_distribution<u32> dist_val(0, max_val);
  std::uniform_real_distribution<double> dist_prob(0, 1);

  const u32 n = dist_elem_qnt(rng);
  const double p = dist_prob(rng);
  dict::bloom_filter filter(
      {.element_qnt = n, .false_positive_probability = p});

  // Add keys
  std::set<u64> key_set;
  for (u32 i = 0; i < n; i++) {
    const u64 key = dist_val(rng);
    filter.add(key);
    key_set.insert(key);
  }

  // Check keys
  for (const u64& key : key_set) {
    REQUIRE(filter.contains(key));
  }

  // Check other values
  for (u32 i = 0; i < n; i++) {
    const u64 key = dist_val(rng);
    if (!filter.contains(key)) {
      REQUIRE(!key_set.contains(key));
    }
  }
}

// === Int List Dict ===
TEST_CASE("Int List Dict Fixed", "[dict][int_list_dict][fixed]")
{
  dict::int_list_dict my_dict;
  u32 n = 5;
  pu64 v1 = {10, 15}, v2 = {20, 25};

  for (u64 i = 0; i < n; i++) {
    REQUIRE(my_dict.query(i).empty());
    my_dict.insert(i, v1);
    REQUIRE(my_dict.query(i) == vpu64 {v1});
    my_dict.insert(i, v2);
    REQUIRE(my_dict.query(i) == vpu64 {v1, v2});

    REQUIRE(my_dict.query(i + 10).empty());
  }
}

TEST_CASE("Int List Dict Random", "[dict][int_list_dict][random]")
{
  constexpr u32 test_qnt = 100;
  constexpr u32 max_qnt = 200;
  constexpr u32 max_val = 1000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_qnt(1, max_qnt);
  std::uniform_int_distribution<u32> dist_val(0, max_val);

  for (u32 _ = 0; _ < test_qnt; _++) {
    const u32 n = dist_qnt(rng);

    dict::int_list_dict my_dict;
    std::map<u64, vpu64> reference_dict;

    for (u64 i = 0; i < n; i++) {
      const u64 key = dist_val(rng);
      const pu64 value = {dist_val(rng), dist_val(rng)};
      my_dict.insert(key, value);
      reference_dict[key].push_back(value);

      REQUIRE(my_dict.query(key) == reference_dict[key]);
    }
  }
}

// === Int List Dict & Bloom Filter ===
TEST_CASE("Int List Dict & Bloom Filter Fixed",
          "[dict][int_list_dict][bloom_filter][fixed]")
{
  dict::bloom_filter_config bf_config {.element_qnt = 10,
                                       .false_positive_probability = 0.05};
  dict::int_list_dict my_dict(bf_config);
  u32 n = 5;
  pu64 v1 = {10, 15}, v2 = {20, 25};

  for (u64 i = 0; i < n; i++) {
    REQUIRE(my_dict.query(i).empty());
    my_dict.insert(i, v1);
    REQUIRE(my_dict.query(i) == vpu64 {v1});
    my_dict.insert(i, v2);
    REQUIRE(my_dict.query(i) == vpu64 {v1, v2});

    REQUIRE(my_dict.query(i + 10).empty());
  }
}

TEST_CASE("Int List Dict & Bloom Filter Random",
          "[dict][int_list_dict][bloom_filter][random]")
{
  constexpr u32 test_qnt = 100;
  constexpr u32 max_qnt = 200;
  constexpr u32 max_val = 1000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_qnt(1, max_qnt);
  std::uniform_int_distribution<u32> dist_val(0, max_val);

  for (u32 _ = 0; _ < test_qnt; _++) {
    const u32 n = dist_qnt(rng);

    dict::bloom_filter_config bf_config {.element_qnt = max_qnt,
                                         .false_positive_probability = 0.05};
    dict::int_list_dict my_dict(bf_config);
    std::map<u64, vpu64> reference_dict;

    for (u64 i = 0; i < n; i++) {
      const u64 key = dist_val(rng);
      const pu64 value = {dist_val(rng), dist_val(rng)};
      my_dict.insert(key, value);
      reference_dict[key].push_back(value);

      REQUIRE(my_dict.query(key) == reference_dict[key]);
    }
  }
}

// === Distributed Dict ===
TEST_CASE("Distributed Dict Fixed", "[dict][distributed_dict][fixed]")
{
  dict::distributed_dict my_dist_dict;

  for (u64 i = 0; i < 5; i++) {
    dict::int_list_dict local_dict;
    for (u64 j = 0; j < 3; j++) {
      local_dict.insert(i, {i * 10 + j, i * 10 + j + 5});
      local_dict.insert(100, {i * 100 + j, i * 100 + j + 5});
    }
    my_dist_dict.insert(local_dict);
  }

  for (u64 i = 0; i < 5; i++) {
    vpu64 values = my_dist_dict.query(i);
    vpu64 values_100 = my_dist_dict.query(100);
    REQUIRE(values.size() == 3);
    for (u64 j = 0; j < 3; j++) {
      REQUIRE(values[j] == pu64 {i * 10 + j, i * 10 + j + 5});
      REQUIRE(values_100[i * 3 + j] == pu64 {i * 100 + j, i * 100 + j + 5});
    }

    for (u64 k = 10; k < 15; k++) {
      REQUIRE(my_dist_dict.query(k).empty());
    }
  }
}

TEST_CASE("Distributed Dict Random", "[dict][distributed_dict][random]")
{
  constexpr u32 test_qnt = 100;
  constexpr u32 max_dict = 5;
  constexpr u32 max_qnt = 200;
  constexpr u32 max_val = 1000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_dict(1, max_dict);
  std::uniform_int_distribution<u32> dist_val(0, max_val);

  for (u32 _ = 0; _ < test_qnt; _++) {
    dict::distributed_dict my_dist_dict;
    std::map<u64, vpu64> reference_dict;

    const u32 dict_qnt = dist_dict(rng);
    for (u32 d = 0; d < dict_qnt; d++) {
      dict::int_list_dict local_dict;

      for (u64 i = 0; i < max_qnt; i++) {
        const u64 key = dist_val(rng);
        const pu64 value = {dist_val(rng), dist_val(rng)};
        local_dict.insert(key, value);
        reference_dict[key].push_back(value);
      }

      my_dist_dict.insert(local_dict);
    }

    for (const auto& [key, values] : reference_dict) {
      REQUIRE(my_dist_dict.query(key) == values);
    }

    for (u32 i = 0; i < 10; i++) {
      u64 key = 0;
      while (true) {
        key = dist_val(rng);
        if (!reference_dict.contains(key)) {
          break;
        }
      }

      REQUIRE(my_dist_dict.query(key).empty());
    }
  }
}

// === Distributed Dict & Bloom Filter ===
TEST_CASE("Distributed Dict & Bloom Filter Fixed",
          "[dict][distributed_dict][bloom_filter][fixed]")
{
  dict::bloom_filter_config bf_config {.element_qnt = 15,
                                       .false_positive_probability = 0.05};
  dict::distributed_dict my_dist_dict(bf_config);
  for (u64 i = 0; i < 5; i++) {
    dict::bloom_filter_config local_bf_config {
        .element_qnt = 15, .false_positive_probability = 0.05};
    dict::int_list_dict local_dict(local_bf_config);
    for (u64 j = 0; j < 3; j++) {
      local_dict.insert(i, {i * 10 + j, i * 10 + j + 5});
      local_dict.insert(100, {i * 100 + j, i * 100 + j + 5});
    }
    my_dist_dict.insert(local_dict);
  }

  for (u64 i = 0; i < 5; i++) {
    vpu64 values = my_dist_dict.query(i);
    vpu64 values_100 = my_dist_dict.query(100);
    REQUIRE(values.size() == 3);
    for (u64 j = 0; j < 3; j++) {
      REQUIRE(values[j] == pu64 {i * 10 + j, i * 10 + j + 5});
      REQUIRE(values_100[i * 3 + j] == pu64 {i * 100 + j, i * 100 + j + 5});
    }

    for (u64 k = 10; k < 15; k++) {
      REQUIRE(my_dist_dict.query(k).empty());
    }
  }
}

TEST_CASE("Distributed Dict & Bloom Filter Random",
          "[dict][distributed_dict][bloom_filter][random]")
{
  constexpr u32 test_qnt = 100;
  constexpr u32 max_dict = 5;
  constexpr u32 max_qnt = 200;
  constexpr u32 max_val = 1000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_dict(1, max_dict);
  std::uniform_int_distribution<u32> dist_val(0, max_val);

  for (u32 _ = 0; _ < test_qnt; _++) {
    dict::bloom_filter_config bf_config {.element_qnt = max_dict * max_qnt,
                                         .false_positive_probability = 0.05};
    dict::distributed_dict my_dist_dict(bf_config);
    std::map<u64, vpu64> reference_dict;

    const u32 dict_qnt = dist_dict(rng);
    for (u32 d = 0; d < dict_qnt; d++) {
      dict::bloom_filter_config local_bf_config {
          .element_qnt = max_dict * max_qnt,
          .false_positive_probability = 0.05};
      dict::int_list_dict local_dict(local_bf_config);

      for (u64 i = 0; i < max_qnt; i++) {
        const u64 key = dist_val(rng);
        const pu64 value = {dist_val(rng), dist_val(rng)};
        local_dict.insert(key, value);
        reference_dict[key].push_back(value);
      }

      my_dist_dict.insert(local_dict);
    }

    for (const auto& [key, values] : reference_dict) {
      REQUIRE(my_dist_dict.query(key) == values);
    }

    for (u32 i = 0; i < 10; i++) {
      u64 key = 0;
      while (true) {
        key = dist_val(rng);
        if (!reference_dict.contains(key)) {
          break;
        }
      }

      REQUIRE(my_dist_dict.query(key).empty());
    }
  }
}

// NOLINTEND
