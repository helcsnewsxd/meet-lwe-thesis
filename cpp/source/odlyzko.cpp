#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <exception>
#include <generator>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "lwe/odlyzko.hpp"

#include <omp.h>
#include <spdlog/spdlog.h>

#include "lwe/binomial.hpp"
#include "lwe/dict.hpp"
#include "lwe/hash.hpp"
#include "lwe/lwe.hpp"
#include "lwe/matrix.hpp"
#include "lwe/ternary.hpp"

namespace
{

class random_permutation
{
public:
  // NOLINTNEXTLINE(cert-msc51-cpp, cert-msc32-c)
  explicit random_permutation(u32 length,
                              std::optional<u32> seed = std::nullopt)
  {
    if (seed.has_value()) {
      m_rng.seed(seed.value());
    } else {
      m_rng.seed(std::random_device {}());
    }

    m_current.resize(length);
    for (u32 i = 0; i < length; ++i) {
      m_current[i] = i;
    }
  }

  auto get() -> std::generator<std::vector<u32>>
  {
    while (true) {
      std::shuffle(m_current.begin(), m_current.end(), m_rng);
      co_yield m_current;
    }
  }

private:
  std::mt19937 m_rng;
  std::vector<u32> m_current;
};

struct custom_dict
{
  std::optional<dict::distributed_dict> dist_dict = std::nullopt;
  std::optional<dict::parallel_bday_dict> bday_dict = std::nullopt;

  auto query(const u64& key) -> std::vector<std::pair<u64, u64>>
  {
    if (dist_dict.has_value()) {
      return dist_dict->query(key);
    }
    if (bday_dict.has_value()) {
      return bday_dict->query(key);
    }
    throw std::runtime_error("No dictionary initialized for querying");
  }

  auto get_size() const -> u64
  {
    if (dist_dict.has_value()) {
      return dist_dict->get_size();
    }
    if (bday_dict.has_value()) {
      return bday_dict->get_size();
    }
    throw std::runtime_error("No dictionary initialized for size retrieval");
  }

  auto get_total_qnt() const -> u64
  {
    if (dist_dict.has_value()) {
      return dist_dict->get_total_qnt();
    }
    if (bday_dict.has_value()) {
      return bday_dict->get_total_qnt();
    }
    throw std::runtime_error(
        "No dictionary initialized for total quantity retrieval");
  }

  auto get_bloom_filter() const -> const std::optional<dict::bloom_filter>&
  {
    if (dist_dict.has_value()) {
      return dist_dict->get_bloom_filter();
    }
    if (bday_dict.has_value()) {
      return bday_dict->get_bloom_filter();
    }
    throw std::runtime_error(
        "No dictionary initialized for bloom filter retrieval");
  }
};

struct construct_l1_result
{
  u64 qnt_ternary_vectors = 0;
  u64 qnt_hashes = 0;
};

auto construct_l1(u32 cpu_idx,
                  u32 n,
                  u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
                  i32 q,
                  const matrix::matrix<i32>& a1,
                  bool is_balanced,
                  u64 range_size,
                  custom_dict& l1_dict,
                  const binomial::binomial& binom) -> construct_l1_result
{
  construct_l1_result res;

  for (const auto& s : ternary::get_from_range(
           n / 2,
           w / 2,
           binom,
           is_balanced ? std::optional<u32>((w / 2) / 2) : std::nullopt,
           cpu_idx * range_size,
           range_size))
  {
    res.qnt_ternary_vectors++;

    const matrix::vector<i8> s_vec(s);
    const std::vector<i32> x = a1.mul_mod<i8>(s_vec, q).get_vector();
    for (auto h : hash::listed_half_section(x, q)) {
      res.qnt_hashes++;

      if (l1_dict.dist_dict.has_value()) {
        l1_dict.dist_dict->insert(cpu_idx, h, ternary::compress(s));
      } else if (l1_dict.bday_dict.has_value()) {
        l1_dict.bday_dict->insert(h, ternary::compress(s), cpu_idx);
      } else {
        throw std::runtime_error("No dictionary initialized for insertion");
      }
    }
  }

  return res;
}

struct check_half_guess_result
{
  std::optional<vi8> s;
  u64 qnt_ternary_vectors = 0;
  u64 qnt_queries = 0;
  u64 qnt_collisions = 0;
};

auto check_half_guess(
    u64 cpu_idx,  // NOLINT(bugprone-easily-swappable-parameters)
    u32 n,  // NOLINT(bugprone-easily-swappable-parameters)
    u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
    i32 q,
    const matrix::vector<i32>& b,
    const matrix::matrix<i32>& a,
    const matrix::matrix<i32>& a2,
    u64 range_size,
    bool is_balanced,
    const binomial::binomial& binom,
    custom_dict& l1,
    const std::atomic<bool>& stop) -> check_half_guess_result
{
  constexpr u64 stop_check_msk = 0x3FF;  // check every 1024 ternary vectors

  check_half_guess_result res;

  for (const auto& s2 : ternary::get_from_range(
           (n + 1) / 2,
           (w + 1) / 2,
           binom,
           is_balanced ? std::optional<u32>((w / 2 + 1) / 2) : std::nullopt,
           cpu_idx * range_size,
           range_size))
  {
    res.qnt_ternary_vectors++;

    if ((res.qnt_ternary_vectors & stop_check_msk) == 0
        && stop.load(std::memory_order_relaxed))
    {
      return res;
    }

    const matrix::vector<i8> s2_vec(s2);
    const std::vector<i32> x2 =
        b.substract_mod(a2.mul_mod<i8>(s2_vec, q), q).get_vector();

    for (auto h : hash::listed_half_section(x2, q)) {
      res.qnt_queries++;

      bool counted_collision = false;
      for (auto rep_s1 : l1.query(h)) {
        if (!counted_collision) {
          res.qnt_collisions++;
          counted_collision = true;
        }

        vi8 s = ternary::decompress(rep_s1, n / 2);
        s.insert(s.end(), s2.begin(), s2.end());

        const std::vector<i32> err = a.mul_mod<i8>(matrix::vector<i8>(s), q)
                                         .substract_mod(b, q)
                                         .get_vector();
        if (ternary::is_ternary(err, q)) {
          res.s = s;
          return res;
        }
      }
    }
  }
  return res;
}
}  // namespace

namespace lwe::odlyzko

{
auto get_secret(u32 n,  // NOLINT(bugprone-easily-swappable-parameters)
                u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
                i32 q,
                const matrix::matrix<i32>& a,
                const std::array<matrix::matrix<i32>, 2>& a_parts,
                const matrix::vector<i32>& b,
                const binomial::binomial& binom,
                bool is_balanced,
                // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                std::optional<double> filter_probability,
                std::optional<double> collision_probability,
                bool background_cleaning) -> std::optional<vi8>
{
  const u32 cpu_count = static_cast<u32>(omp_get_num_procs());
  spdlog::debug("Using {} threads", cpu_count);

  // Build list L1
  const u64 l1_size = binom.get(n / 2, w / 2)
      * (is_balanced ? binom.get(w / 2, (w / 2) / 2) : (1ULL << (w / 2)));
  const u64 l1_range_size = (l1_size + cpu_count - 1) / cpu_count;

  custom_dict l1_dict;
  if (collision_probability.has_value()) {
    if (filter_probability.has_value()) {
      l1_dict.bday_dict = dict::parallel_bday_dict(
          cpu_count,
          l1_size,
          collision_probability.value(),
          {.element_qnt = l1_range_size,
           .false_positive_probability = filter_probability.value()});
    } else {
      l1_dict.bday_dict = dict::parallel_bday_dict(
          cpu_count, l1_size, collision_probability.value());
    }
  } else {
    if (filter_probability.has_value()) {
      l1_dict.dist_dict = dict::distributed_dict(
          cpu_count,
          l1_size,
          {.element_qnt = l1_size,
           .false_positive_probability = filter_probability.value()});
    } else {
      l1_dict.dist_dict = dict::distributed_dict(cpu_count, l1_size);
    }
  }

  u64 l1_ternary_vectors = 0;
  u64 l1_hashes = 0;

  auto l1_start_time = std::chrono::high_resolution_clock::now();
  std::exception_ptr eptr = nullptr;
#pragma omp parallel default(none) shared(n, \
                                              w, \
                                              q, \
                                              a_parts, \
                                              is_balanced, \
                                              l1_range_size, \
                                              binom, \
                                              l1_dict, \
                                              l1_ternary_vectors, \
                                              l1_hashes, \
                                              eptr)
  {
    try {
      const u32 cpu_idx = static_cast<u32>(omp_get_thread_num());
      const construct_l1_result res = construct_l1(cpu_idx,
                                                   n,
                                                   w,
                                                   q,
                                                   a_parts[0],
                                                   is_balanced,
                                                   l1_range_size,
                                                   l1_dict,
                                                   binom);

      if (l1_dict.dist_dict.has_value()) {
        l1_dict.dist_dict->merge_bloom_filters(cpu_idx);
      }
      if (l1_dict.bday_dict.has_value()) {
        l1_dict.bday_dict->merge_bloom_filters(cpu_idx);
      }

#pragma omp critical
      {
        l1_ternary_vectors += res.qnt_ternary_vectors;
        l1_hashes += res.qnt_hashes;
      }
    } catch (...) {
#pragma omp critical
      if (!eptr) {
        eptr = std::current_exception();
      }
    }
  }

  if (eptr) {
    std::rethrow_exception(eptr);
  }

  auto l1_end_time = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> l1_duration = l1_end_time - l1_start_time;
  const std::optional<dict::bloom_filter>& l1_bloom_filter =
      l1_dict.get_bloom_filter();

  spdlog::debug("L1 construction metrics:");
  spdlog::debug("  Range size per worker: {}", l1_range_size);
  spdlog::debug("  Ternary vectors generated: {}", l1_ternary_vectors);
  spdlog::debug(
      "  Ternary vectors per worker: {:.2f}",
      static_cast<double>(l1_ternary_vectors) / static_cast<double>(cpu_count));
  spdlog::debug("  Total hashes: {}", l1_hashes);
  spdlog::debug(
      "  Hashes per worker: {:.2f}",
      static_cast<double>(l1_hashes) / static_cast<double>(cpu_count));
  spdlog::debug("  Size of L1 vector of dictionaries: {}", l1_dict.get_size());
  spdlog::debug("  Quantity of L1 entries: {}", l1_dict.get_total_qnt());
  spdlog::debug("  Quantity of L1 entries per worker: {:.2f}",
                static_cast<double>(l1_dict.get_total_qnt())
                    / static_cast<double>(cpu_count));
  if (l1_bloom_filter.has_value()) {
    spdlog::debug("  Bloom filter bit-size: {}", l1_bloom_filter->get_size());
    spdlog::debug("  Bloom filter qnt hash functions: {}",
                  l1_bloom_filter->get_hash_qnt());
  }
  spdlog::debug("  Time taken (s): {:.2f}", l1_duration.count());

  // Check l2 against l1
  const u64 l2_size = binom.get((n + 1) / 2, (w + 1) / 2)
      * (is_balanced ? binom.get((w + 1) / 2, (w / 2 + 1) / 2)
                     : (1ULL << ((w + 1) / 2)));
  const u64 l2_range_size = (l2_size + cpu_count - 1) / cpu_count;

  std::optional<vi8> result = std::nullopt;
  std::atomic<bool> stop(false);
  u64 l2_ternary_vectors = 0;
  u64 l2_queries = 0;
  u64 l2_collisions = 0;
  auto l2_start_time = std::chrono::high_resolution_clock::now();
  eptr = nullptr;
#pragma omp parallel default(none) shared(n, \
                                              w, \
                                              q, \
                                              b, \
                                              a, \
                                              a_parts, \
                                              l2_range_size, \
                                              is_balanced, \
                                              binom, \
                                              l1_dict, \
                                              stop, \
                                              result, \
                                              l2_ternary_vectors, \
                                              l2_queries, \
                                              l2_collisions, \
                                              eptr)
  {
    try {
      const u32 cpu_idx = static_cast<u32>(omp_get_thread_num());

      const check_half_guess_result res = check_half_guess(cpu_idx,
                                                           n,
                                                           w,
                                                           q,
                                                           b,
                                                           a,
                                                           a_parts[1],
                                                           l2_range_size,
                                                           is_balanced,
                                                           binom,
                                                           l1_dict,
                                                           stop);

#pragma omp critical
      {
        l2_ternary_vectors += res.qnt_ternary_vectors;
        l2_queries += res.qnt_queries;
        l2_collisions += res.qnt_collisions;

        if (res.s.has_value()) {
          stop.store(true, std::memory_order_relaxed);
          result = res.s;
        }
      }
    } catch (...) {
      if (!eptr) {
        eptr = std::current_exception();
      }
    }
  }

  if (eptr) {
    std::rethrow_exception(eptr);
  }

  auto l2_end_time = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> l2_duration = l2_end_time - l2_start_time;
  const std::optional<dict::bloom_filter>& l2_bloom_filter =
      l1_dict.get_bloom_filter();

  spdlog::debug("L2 checking metrics:");
  spdlog::debug("  Range size per worker: {}", l2_range_size);
  spdlog::debug("  Ternary vectors generated: {}", l2_ternary_vectors);
  spdlog::debug(
      "  Ternary vectors per worker: {:.2f}",
      static_cast<double>(l2_ternary_vectors) / static_cast<double>(cpu_count));
  spdlog::debug("  Queries performed: {}", l2_queries);
  spdlog::debug(
      "  Queries per worker: {:.2f}",
      static_cast<double>(l2_queries) / static_cast<double>(cpu_count));
  spdlog::debug("  Collisions found: {}", l2_collisions);
  spdlog::debug(
      "  Collisions per worker: {:.2f}",
      static_cast<double>(l2_collisions) / static_cast<double>(cpu_count));
  if (l2_bloom_filter.has_value()) {
    spdlog::debug("  Bloom filter bit-size: {}", l2_bloom_filter->get_size());
    spdlog::debug("  Bloom filter qnt hash functions: {}",
                  l2_bloom_filter->get_hash_qnt());
  }
  spdlog::debug("  Time taken (s): {:.2f}", l2_duration.count());

  // Cleanup L1 in background
  if (background_cleaning) {
    std::thread([l1 = std::move(l1_dict)]() mutable -> void {}).detach();
  }

  return result;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
auto attack(const lwe_data& data,
            bool is_balanced,
            // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
            std::optional<double> filter_probability,
            std::optional<double> collision_probability,
            bool background_cleaning,
            std::optional<u32> seed) -> std::optional<vi8>
{
  spdlog::debug("Odlyzko attack parameters n={}, w={}, is_balanced={}",
                data.length,
                data.weight,
                is_balanced);

  // Generate base seed if not provided
  const u32 base_seed = seed.value_or(std::random_device {}());
  if (!seed.has_value()) {
    spdlog::info("Odlyzko: Using auto-generated base seed: {}", base_seed);
  }

  // Precompute binomials
  binomial::binomial binom(data.length);

  // Permutations to iterate
  std::optional<vi8> real_s = std::nullopt;
  auto f =
      [&data,
       &binom,
       &is_balanced,
       &filter_probability,
       &collision_probability,
       &background_cleaning](const std::vector<u32>& perm) -> std::optional<vi8>
  {
    // Permute columns and divide A into A1 and A2
    std::vector<std::vector<i32>> nw_a = data.a.get();
    for (auto& row : nw_a) {
      std::vector<i32> new_row(data.length);
      for (u32 j = 0; j < data.length; ++j) {
        new_row[j] = row[perm[j]];
      }
      row = std::move(new_row);
    }

    std::vector<std::vector<i32>> a1(nw_a.size());
    std::vector<std::vector<i32>> a2(nw_a.size());
    for (u32 i = 0; i < nw_a.size(); ++i) {
      a1[i] =
          std::vector<i32>(nw_a[i].begin(), nw_a[i].begin() + data.length / 2);
      a2[i] =
          std::vector<i32>(nw_a[i].begin() + data.length / 2, nw_a[i].end());
    }

    // Get secret and rebuild
    std::optional<vi8> s =
        get_secret(data.length,
                   data.weight,
                   data.mod,
                   matrix::matrix<i32>(nw_a),
                   {matrix::matrix<i32>(a1), matrix::matrix<i32>(a2)},
                   data.b,
                   binom,
                   is_balanced,
                   filter_probability,
                   collision_probability,
                   background_cleaning);
    if (s.has_value()) {
      vi8 act_s(data.length);
      for (u32 j = 0; j < data.length; j++) {
        act_s[perm[j]] = s.value()[j];
      }

      return act_s;
    }

    return std::nullopt;
  };

  u32 idx = 0;
  if (data.permutations.has_value()) {
    for (const auto& perm : data.permutations.value()) {
      spdlog::debug("=== Trying permutation {} ===", idx);
      real_s = f(perm);
      if (real_s.has_value()) {
        break;
      }
      idx++;
    }
  } else {
    random_permutation rp(data.length, base_seed);
    for (const auto& perm : rp.get()) {
      spdlog::debug("Trying permutation {}", idx);
      real_s = f(perm);
      if (real_s.has_value()) {
        break;
      }
      idx++;
    }
  }

  return real_s;
}

}  // namespace lwe::odlyzko
