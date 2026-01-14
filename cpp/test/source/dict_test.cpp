#include <algorithm>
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
  constexpr u64 max_elem_qnt = 100'000;
  constexpr u32 max_val = 10'000'000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u64> dist_elem_qnt(1, max_elem_qnt);
  std::uniform_int_distribution<u32> dist_val(0, max_val);
  std::uniform_real_distribution<double> dist_prob(0, 1);

  const u64 n = dist_elem_qnt(rng);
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
  constexpr u64 max_qnt = 200;
  constexpr u32 max_val = 1000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u64> dist_qnt(1, max_qnt);
  std::uniform_int_distribution<u32> dist_val(0, max_val);

  for (u32 _ = 0; _ < test_qnt; _++) {
    const u64 n = dist_qnt(rng);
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
  constexpr u32 qnt_dicts = 5;
  constexpr u64 expected_size = 15;
  dict::distributed_dict my_dist_dict(qnt_dicts, expected_size);

  for (u32 i = 0; i < qnt_dicts; i++) {
    for (u64 j = 0; j < 3; j++) {
      my_dist_dict.insert(i, i, {i * 10 + j, i * 10 + j + 5});
      my_dist_dict.insert(i, 100, {i * 100 + j, i * 100 + j + 5});
    }
  }

  for (u32 i = 0; i < qnt_dicts; i++) {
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
    const u32 dict_qnt = dist_dict(rng);
    dict::distributed_dict my_dist_dict(dict_qnt, max_qnt);
    std::map<u64, vpu64> reference_dict;

    for (u32 d = 0; d < dict_qnt; d++) {
      for (u64 i = 0; i < max_qnt; i++) {
        const u64 key = dist_val(rng);
        const pu64 value = {dist_val(rng), dist_val(rng)};
        my_dist_dict.insert(d, key, value);
        reference_dict[key].push_back(value);
      }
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

// === Parallel Birthday Dict ===
TEST_CASE("Parallel Birthday Dict Fixed", "[dict][parallel_bday_dict][fixed]")
{
  constexpr u32 qnt_processes = 4;
  constexpr u64 expected_size = 50;
  dict::parallel_bday_dict my_dict(qnt_processes, expected_size, 0.5);
  u32 n = 5;
  pu64 v1 = {10, 15}, v2 = {20, 25};

  for (u64 i = 0; i < n; i++) {
    REQUIRE(my_dict.query(i).empty());
    my_dict.insert(i, v1);
    vpu64 result1 = my_dict.query(i);
    REQUIRE(!result1.empty());
    REQUIRE(std::find(result1.begin(), result1.end(), v1) != result1.end());

    my_dict.insert(i, v2);
    vpu64 result2 = my_dict.query(i);
    REQUIRE(result2.size() >= 1);
    REQUIRE(std::find(result2.begin(), result2.end(), v1) != result2.end());
    REQUIRE(std::find(result2.begin(), result2.end(), v2) != result2.end());

    REQUIRE(my_dict.query(i + 10).empty());
  }
}

TEST_CASE("Parallel Birthday Dict Random", "[dict][parallel_bday_dict][random]")
{
  constexpr u32 test_qnt = 100;
  constexpr u32 max_qnt = 200;
  constexpr u32 max_val = 1000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_qnt(1, max_qnt);
  std::uniform_int_distribution<u32> dist_val(0, max_val);

  for (u32 _ = 0; _ < test_qnt; _++) {
    const u32 n = dist_qnt(rng);
    constexpr u32 qnt_processes = 4;
    dict::parallel_bday_dict my_dict(qnt_processes, max_qnt, 0.5);
    std::map<u64, vpu64> reference_dict;

    for (u64 i = 0; i < n; i++) {
      const u64 key = dist_val(rng);
      const pu64 value = {dist_val(rng), dist_val(rng)};
      my_dict.insert(key, value);
      reference_dict[key].push_back(value);
    }

    for (const auto& [key, values] : reference_dict) {
      vpu64 result = my_dict.query(key);
      REQUIRE(result.size() == values.size());
      for (const auto& val : values) {
        REQUIRE(std::find(result.begin(), result.end(), val) != result.end());
      }
    }
  }
}

// === Parallel Birthday Dict & Bloom Filter ===
TEST_CASE("Parallel Birthday Dict & Bloom Filter Fixed",
          "[dict][parallel_bday_dict][bloom_filter][fixed]")
{
  constexpr u32 qnt_processes = 4;
  constexpr u64 expected_size = 50;
  dict::bloom_filter_config bf_config {.element_qnt = 10,
                                       .false_positive_probability = 0.05};
  dict::parallel_bday_dict my_dict(
      qnt_processes, expected_size, 0.5, bf_config);
  u32 n = 5;
  pu64 v1 = {10, 15}, v2 = {20, 25};

  for (u64 i = 0; i < n; i++) {
    vpu64 result = my_dict.query(i);
    REQUIRE(result.empty());
  }

  for (u64 i = 0; i < n; i++) {
    my_dict.insert(i, v1);
  }
  for (u32 cpu = 0; cpu < qnt_processes; cpu++) {
    my_dict.merge_bloom_filters(cpu);
  }
  for (u64 i = 0; i < n; i++) {
    vpu64 result = my_dict.query(i);
    REQUIRE(result.size() == 1);
    REQUIRE(result[0] == v1);
  }

  for (u64 i = 0; i < n; i++) {
    my_dict.insert(i, v2);
  }
  for (u32 cpu = 0; cpu < qnt_processes; cpu++) {
    my_dict.merge_bloom_filters(cpu);
  }
  for (u64 i = 0; i < n; i++) {
    vpu64 result = my_dict.query(i);
    REQUIRE(result.size() == 2);
    REQUIRE(std::find(result.begin(), result.end(), v1) != result.end());
    REQUIRE(std::find(result.begin(), result.end(), v2) != result.end());
  }
}

TEST_CASE("Parallel Birthday Dict & Bloom Filter Random",
          "[dict][parallel_bday_dict][bloom_filter][random]")
{
  constexpr u32 test_qnt = 100;
  constexpr u64 max_qnt = 200;
  constexpr u32 max_val = 1000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u64> dist_qnt(1, max_qnt);
  std::uniform_int_distribution<u32> dist_val(0, max_val);

  for (u32 _ = 0; _ < test_qnt; _++) {
    const u64 n = dist_qnt(rng);
    constexpr u32 qnt_processes = 4;
    dict::bloom_filter_config bf_config {.element_qnt = max_qnt,
                                         .false_positive_probability = 0.05};
    dict::parallel_bday_dict my_dict(qnt_processes, max_qnt, 0.5, bf_config);
    std::map<u64, vpu64> reference_dict;

    for (u64 i = 0; i < n; i++) {
      const u64 key = dist_val(rng);
      const pu64 value = {dist_val(rng), dist_val(rng)};
      my_dict.insert(key, value);
      reference_dict[key].push_back(value);
    }

    for (u32 cpu = 0; cpu < qnt_processes; cpu++) {
      my_dict.merge_bloom_filters(cpu);
    }

    for (const auto& [key, values] : reference_dict) {
      vpu64 result = my_dict.query(key);
      REQUIRE(result.size() == values.size());
      for (const auto& val : values) {
        REQUIRE(std::find(result.begin(), result.end(), val) != result.end());
      }
    }
  }
}

// === Distributed Dict & Bloom Filter ===
TEST_CASE("Distributed Dict & Bloom Filter Fixed",
          "[dict][distributed_dict][bloom_filter][fixed]")
{
  constexpr u32 qnt_dicts = 5;
  constexpr u64 expected_size = 15;
  dict::bloom_filter_config bf_config {.element_qnt = 15,
                                       .false_positive_probability = 0.05};
  dict::distributed_dict my_dist_dict(qnt_dicts, expected_size, bf_config);

  for (u32 i = 0; i < qnt_dicts; i++) {
    for (u64 j = 0; j < 3; j++) {
      my_dist_dict.insert(i, i, {i * 10 + j, i * 10 + j + 5});
      my_dist_dict.insert(i, 100, {i * 100 + j, i * 100 + j + 5});
    }
    my_dist_dict.merge_bloom_filters(i);
  }

  for (u32 i = 0; i < qnt_dicts; i++) {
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
    const u32 dict_qnt = dist_dict(rng);
    dict::bloom_filter_config bf_config {.element_qnt = max_dict * max_qnt,
                                         .false_positive_probability = 0.05};
    dict::distributed_dict my_dist_dict(dict_qnt, max_qnt, bf_config);
    std::map<u64, vpu64> reference_dict;

    for (u32 d = 0; d < dict_qnt; d++) {
      for (u64 i = 0; i < max_qnt; i++) {
        const u64 key = dist_val(rng);
        const pu64 value = {dist_val(rng), dist_val(rng)};
        my_dist_dict.insert(d, key, value);
        reference_dict[key].push_back(value);
      }
      my_dist_dict.merge_bloom_filters(d);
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

// === Parallel Vector ===
TEST_CASE("Parallel Vector Fixed", "[dict][parallel_vector][fixed]")
{
  constexpr u32 qnt_processes = 4;
  dict::parallel_vector<u64> pvec(qnt_processes);

  SECTION("Empty vector")
  {
    REQUIRE(pvec.get_total_qnt() == 0);
  }

  SECTION("Single process insertion")
  {
    pvec.insert(10, 0);
    pvec.insert(20, 0);
    pvec.insert(30, 0);
    REQUIRE(pvec.get_total_qnt() == 3);

    u64 count = 0;
    for (const auto& val : pvec.get_from_range(0, 3)) {
      if (count == 0)
        REQUIRE(val == 10);
      if (count == 1)
        REQUIRE(val == 20);
      if (count == 2)
        REQUIRE(val == 30);
      count++;
    }
    REQUIRE(count == 3);
  }

  SECTION("Multiple process insertion")
  {
    for (u32 cpu = 0; cpu < qnt_processes; cpu++) {
      for (u32 i = 0; i < 3; i++) {
        pvec.insert(cpu * 10 + i, cpu);
      }
    }
    REQUIRE(pvec.get_total_qnt() == 12);

    u64 count = 0;
    for (const auto& val : pvec.get_from_range(0, 12)) {
      const u32 expected_cpu = static_cast<u32>(count / 3);
      const u32 expected_val = expected_cpu * 10 + static_cast<u32>(count % 3);
      REQUIRE(val == expected_val);
      count++;
    }
    REQUIRE(count == 12);
  }

  SECTION("Range retrieval from middle")
  {
    for (u32 cpu = 0; cpu < qnt_processes; cpu++) {
      for (u32 i = 0; i < 5; i++) {
        pvec.insert(cpu * 100 + i, cpu);
      }
    }

    u64 count = 0;
    for (const auto& val : pvec.get_from_range(5, 10)) {
      if (count == 0)
        REQUIRE(val == 100);
      if (count == 5)
        REQUIRE(val == 200);
      count++;
    }
    REQUIRE(count == 10);
  }

  SECTION("Range retrieval with max_qnt larger than available")
  {
    pvec.insert(1, 0);
    pvec.insert(2, 0);
    pvec.insert(3, 1);

    u64 count = 0;
    for ([[maybe_unused]] const auto& val : pvec.get_from_range(0, 100)) {
      count++;
    }
    REQUIRE(count == 3);
  }

  SECTION("Range retrieval with start_idx beyond data")
  {
    pvec.insert(1, 0);
    pvec.insert(2, 0);

    u64 count = 0;
    for ([[maybe_unused]] const auto& val : pvec.get_from_range(5, 10)) {
      count++;
    }
    REQUIRE(count == 0);
  }
}

TEST_CASE("Parallel Vector Random", "[dict][parallel_vector][random]")
{
  constexpr u32 test_qnt = 50;
  constexpr u32 max_qnt = 200;
  constexpr u32 max_val = 1000;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_qnt(0, max_qnt);
  std::uniform_int_distribution<u32> dist_val(0, max_val);
  std::uniform_int_distribution<u32> dist_cpu(0, 3);

  for (u32 _ = 0; _ < test_qnt; _++) {
    const u32 n = dist_qnt(rng);
    constexpr u32 qnt_processes = 4;
    dict::parallel_vector<u64> pvec(qnt_processes);
    std::vector<u64> reference_vec;

    for (u32 i = 0; i < n; i++) {
      const u64 val = dist_val(rng);
      const u32 cpu_idx = dist_cpu(rng);
      pvec.insert(val, cpu_idx);
    }

    std::vector<std::vector<u64>> cpu_vecs(qnt_processes);
    for (u32 i = 0; i < n; i++) {
      const u64 val = dist_val(rng);
      const u32 cpu_idx = dist_cpu(rng);
      cpu_vecs[cpu_idx].push_back(val);
    }

    dict::parallel_vector<u64> pvec2(qnt_processes);
    for (u32 cpu = 0; cpu < qnt_processes; cpu++) {
      for (const auto& val : cpu_vecs[cpu]) {
        pvec2.insert(val, cpu);
        reference_vec.push_back(val);
      }
    }

    REQUIRE(pvec2.get_total_qnt() == reference_vec.size());

    u64 idx = 0;
    for (const auto& val : pvec2.get_from_range(0, reference_vec.size())) {
      REQUIRE(val == reference_vec[idx]);
      idx++;
    }
    REQUIRE(idx == reference_vec.size());
  }
}

TEST_CASE("Parallel Vector with pairs", "[dict][parallel_vector][pairs]")
{
  constexpr u32 qnt_processes = 4;
  dict::parallel_vector<pu64> pvec(qnt_processes);

  for (u32 cpu = 0; cpu < qnt_processes; cpu++) {
    for (u32 i = 0; i < 3; i++) {
      pvec.insert({cpu * 10ULL + i, cpu * 100ULL + i}, cpu);
    }
  }

  REQUIRE(pvec.get_total_qnt() == 12);

  u64 count = 0;
  for (const auto& [first, second] : pvec.get_from_range(0, 12)) {
    const u32 expected_cpu = static_cast<u32>(count / 3);
    const u32 idx = static_cast<u32>(count % 3);
    REQUIRE(first == expected_cpu * 10ULL + idx);
    REQUIRE(second == expected_cpu * 100ULL + idx);
    count++;
  }
  REQUIRE(count == 12);
}

TEST_CASE("Parallel Vector edge cases", "[dict][parallel_vector][edge]")
{
  SECTION("Zero processes should not crash")
  {
    dict::parallel_vector<u64> pvec(0);
    REQUIRE(pvec.get_total_qnt() == 0);

    u64 count = 0;
    for ([[maybe_unused]] const auto& val : pvec.get_from_range(0, 10)) {
      count++;
    }
    REQUIRE(count == 0);
  }

  SECTION("Single process")
  {
    dict::parallel_vector<u64> pvec(1);
    pvec.insert(42, 0);
    pvec.insert(43, 0);
    REQUIRE(pvec.get_total_qnt() == 2);

    u64 count = 0;
    for (const auto& val : pvec.get_from_range(0, 2)) {
      if (count == 0)
        REQUIRE(val == 42);
      if (count == 1)
        REQUIRE(val == 43);
      count++;
    }
    REQUIRE(count == 2);
  }

  SECTION("Empty range")
  {
    dict::parallel_vector<u64> pvec(2);
    pvec.insert(1, 0);

    u64 count = 0;
    for ([[maybe_unused]] const auto& val : pvec.get_from_range(1, 0)) {
      count++;
    }
    REQUIRE(count == 0);
  }
}

// NOLINTEND
