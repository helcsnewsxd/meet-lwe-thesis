#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <generator>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "lwe/meet_lwe.hpp"

#include <omp.h>
#include <spdlog/spdlog.h>
#include <xxhash.h>

#include "lwe/binomial.hpp"
#include "lwe/dict.hpp"
#include "lwe/hash.hpp"
#include "lwe/lwe.hpp"
#include "lwe/matrix.hpp"
#include "lwe/rng_utils.hpp"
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

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

  auto get() -> std::generator<std::vector<u32>>
  {
    while (true) {
      std::shuffle(m_current.begin(), m_current.end(), m_rng);
      co_yield m_current;
    }
  }

#pragma GCC diagnostic pop

private:
  std::mt19937 m_rng;
  std::vector<u32> m_current;
};

auto vi32_hash(const vi32& v) noexcept -> u64
{
  return XXH3_64bits(v.data(), v.size() * sizeof(i32));
}

struct custom_list_dict
{
  std::optional<dict::parallel_bday_dict> bday_dict = std::nullopt;
  std::optional<dict::parallel_vector<std::pair<u64, pu64>>> list_dict =
      std::nullopt;
};

struct construct_middle_l1_list_result
{
  u64 qnt_ternary_vectors = 0;
};

auto construct_middle_l1_list(
    const u32 cpu_index,  // NOLINT(bugprone-easily-swappable-parameters)
    u32 n,  // NOLINT(bugprone-easily-swappable-parameters)
    u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
    std::optional<u32> qnt_neg,  // NOLINT(bugprone-easily-swappable-parameters)
    const binomial::binomial& binom,
    u64 range_size,
    const std::function<std::vector<i32>(matrix::vector<i8>)>& f,
    dict::parallel_bday_dict& middle_l1_dict) -> construct_middle_l1_list_result
{
  construct_middle_l1_list_result res;

  for (const auto& s1 : ternary::get_from_range(
           n, w, binom, qnt_neg, cpu_index * range_size, range_size))
  {
    res.qnt_ternary_vectors++;

    const matrix::vector<i8> s1_vec(s1);
    const std::vector<i32> x = f(s1_vec);

    const u64 h = vi32_hash(x);
    middle_l1_dict.insert(h, ternary::compress(s1), cpu_index);
  }

  return res;
}

struct querying_middle_l2_list_result
{
  u64 qnt_queries = 0;
  u64 qnt_collisions = 0;
  u64 qnt_hashes = 0;
};

auto querying_middle_l2_list(
    const u32 cpu_index,  // NOLINT(bugprone-easily-swappable-parameters)
    u32 n_for_s1,  // NOLINT(bugprone-easily-swappable-parameters)
    u32 n,  // NOLINT(bugprone-easily-swappable-parameters)
    u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
    std::optional<u32> qnt_neg,  // NOLINT(bugprone-easily-swappable-parameters)
    i32 q,
    const binomial::binomial& binom,
    u64 range_size,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    const std::function<std::vector<i32>(matrix::vector<i8>)>& f_proj_l1,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    const std::function<std::vector<i32>(matrix::vector<i8>)>& f_proj_l2,
    const std::function<std::vector<i32>(matrix::vector<i8>)>& f_hash,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    dict::parallel_bday_dict& middle_l1_dict,
    custom_list_dict& l_dict) -> querying_middle_l2_list_result
{
  querying_middle_l2_list_result res;

  for (const auto& s2 : ternary::get_from_range(
           n, w, binom, qnt_neg, cpu_index * range_size, range_size))
  {
    const matrix::vector<i8> s2_vec(s2);
    const std::vector<i32> x = f_proj_l2(s2_vec);

    const u64 vector_hash = vi32_hash(x);

    res.qnt_queries++;
    for (auto rep_s1 : middle_l1_dict.query(vector_hash)) {
      res.qnt_collisions++;

      // Check if projection of r matches
      const vi8 s1 = ternary::decompress(rep_s1, n_for_s1);
      const matrix::vector<i8> s1_vec(s1);
      const std::vector<i32> y = f_proj_l1(s1_vec);

      if (x != y) {
        continue;
      }

      // Insert into L1
      vi8 s = s1;
      s.insert(s.end(), s2.begin(), s2.end());
      const matrix::vector<i8> s_vec(s);

      const std::vector<i32> z = f_hash(s_vec);
      for (auto h : hash::listed_half_section(z, q)) {
        res.qnt_hashes++;

        if (l_dict.bday_dict.has_value()) {
          l_dict.bday_dict->insert(h, ternary::compress(s), cpu_index);
        } else if (l_dict.list_dict.has_value()) {
          l_dict.list_dict->insert({h, ternary::compress(s)}, cpu_index);
        }
      }
    }
  }

  return res;
}

auto construct_list(
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    const std::array<u32, 2>& n,
    const std::array<u32, 2>& w,
    const std::optional<std::array<u32, 2>>& qnt_neg,
    i32 q,
    const binomial::binomial& binom,
    double collision_probability,
    std::optional<double> filter_probability,
    bool background_cleaning,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    const std::function<std::vector<i32>(matrix::vector<i8>)>& f_proj_l1,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    const std::function<std::vector<i32>(matrix::vector<i8>)>& f_proj_l2,
    const std::function<std::vector<i32>(matrix::vector<i8>)>& f_hash,
    custom_list_dict& l_dict) -> void
{
  std::exception_ptr eptr = nullptr;
  const u32 cpu_count = static_cast<u32>(omp_get_num_procs());

  // L1^(2) building
  spdlog::debug("  Building L1^(2) list");
  const u64 l12_size = binom.get(n[0], w[0])
      * (qnt_neg.has_value() ? binom.get(w[0], qnt_neg.value()[0])
                             : (1ULL << (w[0])));
  const u64 l12_range_size = (l12_size + cpu_count - 1) / cpu_count;

  dict::parallel_bday_dict l12_dict = filter_probability.has_value()
      ? dict::parallel_bday_dict(
            cpu_count,
            l12_size,
            collision_probability,
            {.element_qnt = l12_range_size,
             .false_positive_probability = filter_probability.value()})
      : dict::parallel_bday_dict(cpu_count, l12_size, collision_probability);

  auto l12_start_time = std::chrono::high_resolution_clock::now();
  u64 l12_ternary_vectors = 0;
#pragma omp parallel default(none) shared(n, \
                                              w, \
                                              binom, \
                                              qnt_neg, \
                                              l12_range_size, \
                                              f_proj_l1, \
                                              l12_dict, \
                                              eptr, \
                                              l12_ternary_vectors)
  {
    try {
      const u32 cpu_idx = static_cast<u32>(omp_get_thread_num());
      const auto res = construct_middle_l1_list(
          cpu_idx,
          n[0],
          w[0],
          qnt_neg.has_value() ? std::optional<u32>(qnt_neg.value()[0])
                              : std::nullopt,
          binom,
          l12_range_size,
          f_proj_l1,
          l12_dict);

      l12_dict.merge_bloom_filters(cpu_idx);

#pragma omp critical
      {
        l12_ternary_vectors += res.qnt_ternary_vectors;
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

  auto l12_end_time = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> l12_duration =
      l12_end_time - l12_start_time;

  spdlog::debug("    Range size per worker: {}", l12_range_size);
  spdlog::debug("    Ternary vectors generated: {}", l12_ternary_vectors);
  spdlog::debug("    Ternary vectors per worker: {:.2f}",
                static_cast<double>(l12_ternary_vectors)
                    / static_cast<double>(cpu_count));
  spdlog::debug("    Size of vector of dictionary: {}", l12_dict.get_size());
  spdlog::debug("    Quantit of entries in dictionary: {}",
                l12_dict.get_total_qnt());
  spdlog::debug("    Quantity of entries per worker: {:.2f}",
                static_cast<double>(l12_dict.get_total_qnt())
                    / static_cast<double>(cpu_count));
  if (l12_dict.get_bloom_filter().has_value()) {
    spdlog::debug("    Bloom filter bit-size: {}",
                  l12_dict.get_bloom_filter()->get_size());
    spdlog::debug("    Bloom filter qnt hash functions: {}",
                  l12_dict.get_bloom_filter()->get_hash_qnt());
  }
  spdlog::debug("    Time taken (s): {:.2f}", l12_duration.count());

  // L2^(2) querying & L1 building
  spdlog::debug("  Building L1 list from L1^(2) and L2^(2) lists");
  const u64 l22_size = binom.get(n[1], w[1])
      * (qnt_neg.has_value() ? binom.get(w[1], qnt_neg.value()[1])
                             : (1ULL << (w[1])));
  const u64 l22_range_size = (l22_size + cpu_count - 1) / cpu_count;

  auto l2_start_time = std::chrono::high_resolution_clock::now();
  u64 l2_queries = 0;
  u64 l2_collisions = 0;
  u64 l2_hashes = 0;
#pragma omp parallel default(none) shared(n, \
                                              w, \
                                              q, \
                                              binom, \
                                              qnt_neg, \
                                              l22_range_size, \
                                              f_proj_l1, \
                                              f_proj_l2, \
                                              f_hash, \
                                              l12_dict, \
                                              l_dict, \
                                              eptr, \
                                              l2_queries, \
                                              l2_collisions, \
                                              l2_hashes)
  {
    try {
      const u32 cpu_idx = static_cast<u32>(omp_get_thread_num());
      auto res = querying_middle_l2_list(
          cpu_idx,
          n[0],
          n[1],
          w[1],
          qnt_neg.has_value() ? std::optional<u32>(qnt_neg.value()[1])
                              : std::nullopt,
          q,
          binom,
          l22_range_size,
          f_proj_l1,
          f_proj_l2,
          f_hash,
          l12_dict,
          l_dict);

      if (l_dict.bday_dict.has_value()) {
        l_dict.bday_dict->merge_bloom_filters(cpu_idx);
      }

#pragma omp critical
      {
        l2_queries += res.qnt_queries;
        l2_collisions += res.qnt_collisions;
        l2_hashes += res.qnt_hashes;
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

  auto l2_end_time = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> l2_duration = l2_end_time - l2_start_time;

  spdlog::debug("    Range size per worker: {}", l22_range_size);
  spdlog::debug("    Queries performed: {}", l2_queries);
  spdlog::debug(
      "    Queries per worker: {:.2f}",
      static_cast<double>(l2_queries) / static_cast<double>(cpu_count));
  spdlog::debug("    Collisions found: {}", l2_collisions);
  spdlog::debug(
      "    Collisions per worker: {:.2f}",
      static_cast<double>(l2_collisions) / static_cast<double>(cpu_count));
  spdlog::debug("    Hashes inserted into L1: {}", l2_hashes);
  spdlog::debug(
      "    Hashes per worker: {:.2f}",
      static_cast<double>(l2_hashes) / static_cast<double>(cpu_count));

  // Cleaning
  if (background_cleaning) {
    std::thread([l12 = std::move(l12_dict)]() mutable -> void {}).detach();
  }
}

// === Instance solver ===
struct collision_check_result
{
  u64 qnt_queries = 0;
  u64 qnt_collisions = 0;
  std::optional<vi8> s;
};

auto collision_check(
    u32 cpu_idx,  // NOLINT(bugprone-easily-swappable-parameters)
    u32 n,  // NOLINT(bugprone-easily-swappable-parameters)
    u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
    i32 q,
    const matrix::matrix<i32>& a,
    const matrix::vector<i32>& b,
    bool is_balanced,
    u64 range_size,
    dict::parallel_bday_dict& l1,
    dict::parallel_vector<std::pair<u64, pu64>>& l2,
    const std::atomic<bool>& stop) -> collision_check_result
{
  collision_check_result res;

  constexpr u64 stop_check_msk = 0x3FF;  // check every 1024 ternary vectors

  for (const auto& [h, rep_s2] :
       l2.get_from_range(cpu_idx * range_size, range_size))
  {
    res.qnt_queries++;
    if ((res.qnt_queries & stop_check_msk) == 0
        && stop.load(std::memory_order_relaxed))
    {
      return res;
    }

    const std::vector<i8> s2 = ternary::decompress(rep_s2, n);
    const matrix::vector<i8> s2_vec(s2);

    for (const auto& rep_s1 : l1.query(h)) {
      res.qnt_collisions++;

      const std::vector<i8> s1 = ternary::decompress(rep_s1, n);
      const matrix::vector<i8> s1_vec(s1);

      // Secret (s1 + s2) checking
      const matrix::vector<i8> s_vec = s1_vec.addition(s2_vec);
      const std::vector<i8>& s = s_vec.get_vector();

      // S is ternary?
      if (!ternary::is_ternary(s)) {
        continue;
      }

      // S is well weighted?
      u32 qnt_neg = 0;
      u32 qnt_pos = 0;
      for (const auto& si : s) {
        if (si == -1) {
          qnt_neg++;
        } else if (si == 1) {
          qnt_pos++;
        }
      }
      if (qnt_pos + qnt_neg != w || (is_balanced && qnt_neg != w / 2)) {
        continue;
      }

      // Check if error is from ternary distribution
      const std::vector<i32> err =
          a.mul_mod<i8>(s_vec, q).substract_mod(b, q).get_vector();
      if (ternary::is_ternary(err, q)) {
        res.s = s;
        return res;
      }
    }
  }

  return res;
}

auto instance(u32 n,  // NOLINT(bugprone-easily-swappable-parameters)
              u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
              i32 q,
              const matrix::matrix<i32>& a,
              const std::array<matrix::matrix<i32>, 2>& a_parts,
              const matrix::vector<i32>& b,
              const binomial::binomial& binom,
              double collision_probability,
              std::optional<double> filter_probability,
              bool is_balanced,
              bool background_cleaning,
              // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
              const u64 qnt_representations,
              const u32 r,
              const std::array<matrix::vector<i32>, 2>& e_proj,
              const matrix::vector<i32>& t) -> std::optional<vi8>
{
  const u32 cpu_count = static_cast<u32>(omp_get_num_procs());

  // === L1 building ===
  // Auxiliar lambda functions
  spdlog::debug("--- Building L1 list ---");
  auto f_proj_l12 = [&a_parts, q, r](const matrix::vector<i8>& s1_vec) -> vi32
  { return a_parts[0].mul_mod<i8>(s1_vec, q).projection(r).get_vector(); };

  auto f_proj_l22 =
      [&a_parts, &e_proj, &t, q, r](const matrix::vector<i8>& s2_vec) -> vi32
  {
    return t
        .substract_mod(
            a_parts[1].mul_mod<i8>(s2_vec, q).projection(r).addition(e_proj[0]),
            q)
        .get_vector();
  };

  auto f_hash_l1 = [&a, q](const matrix::vector<i8>& s_vec) -> vi32
  { return a.mul_mod<i8>(s_vec, q).get_vector(); };

  // Dict declaration
  // T(n, w/2, (w/2+1)/2)
  const u64 l1_approx_size =
      (binom.get(n, w / 2)
       * (is_balanced ? binom.get(w / 2, (w / 2 + 1) / 2) : (1ULL << (w / 2))))
      / qnt_representations;
  const u64 l1_approx_range_size = (l1_approx_size + 1 - 1) / 1;

  custom_list_dict l1_dict;
  l1_dict.bday_dict = filter_probability.has_value()
      ? dict::parallel_bday_dict(
            cpu_count,
            l1_approx_size,
            collision_probability,
            {.element_qnt = l1_approx_range_size,
             .false_positive_probability = filter_probability.value()})
      : dict::parallel_bday_dict(
            cpu_count, l1_approx_size, collision_probability);

  // Building
  auto l1_start_time = std::chrono::high_resolution_clock::now();
  construct_list({n / 2, (n + 1) / 2},
                 {w / 4, (w + 1) / 4},
                 is_balanced ? std::optional<std::array<u32, 2>>(
                                   {w / 4 / 2, (w / 2 + 1) / 4})
                             : std::nullopt,
                 q,
                 binom,
                 collision_probability,
                 filter_probability,
                 background_cleaning,
                 f_proj_l12,
                 f_proj_l22,
                 f_hash_l1,
                 l1_dict);

  if (!l1_dict.bday_dict.has_value()) {
    throw std::runtime_error("L1 dictionary was not built correctly");
  }

  auto l1_end_time = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> l1_duration = l1_end_time - l1_start_time;

  spdlog::debug("    Size of L1 vector of dictionaries: {}",
                l1_dict.bday_dict->get_size());
  spdlog::debug("    Quantity of L1 entries: {}",
                l1_dict.bday_dict->get_total_qnt());
  spdlog::debug("    Quantity of L1 entries per worker: {:.2f}",
                static_cast<double>(l1_dict.bday_dict->get_total_qnt())
                    / static_cast<double>(cpu_count));
  if (l1_dict.bday_dict->get_bloom_filter().has_value()) {
    spdlog::debug("    Bloom filter bit-size: {}",
                  l1_dict.bday_dict->get_bloom_filter()->get_size());
    spdlog::debug("    Bloom filter qnt hash functions: {}",
                  l1_dict.bday_dict->get_bloom_filter()->get_hash_qnt());
  }
  spdlog::debug("    Time taken (s): {:.2f}", l1_duration.count());

  // === L2 building ===
  spdlog::debug("--- Building L2 list ---");
  // Auxiliar lambda functions
  auto f_proj_l32 = [&a_parts, q, r](const matrix::vector<i8>& s3_vec) -> vi32
  { return a_parts[0].mul_mod<i8>(s3_vec, q).projection(r).get_vector(); };

  auto f_proj_l42 = [&a_parts, &b, &e_proj, &t, q, r](
                        const matrix::vector<i8>& s4_vec) -> vi32
  {
    return b.projection(r)
        .addition(e_proj[1])
        .substract_mod(t, q)
        .substract_mod(a_parts[1].mul_mod<i8>(s4_vec, q).projection(r), q)
        .get_vector();
  };

  auto f_hash_l2 = [&a, &b, q](const matrix::vector<i8>& s_vec) -> vi32
  { return b.substract_mod(a.mul_mod<i8>(s_vec, q), q).get_vector(); };

  // Dict declaration
  // T(n, (w+1)/2, w/4)
  custom_list_dict l2_dict;
  l2_dict.list_dict = dict::parallel_vector<std::pair<u64, pu64>>(cpu_count);

  // Building
  auto l2_start_time = std::chrono::high_resolution_clock::now();
  construct_list({n / 2, (n + 1) / 2},
                 {(w / 2 + 1) / 2, ((w + 1) / 2 + 1) / 2},
                 is_balanced ? std::optional<std::array<u32, 2>>(
                                   {(w / 4 + 1) / 2, ((w / 2 + 1) / 2 + 1) / 2})
                             : std::nullopt,
                 q,
                 binom,
                 collision_probability,
                 filter_probability,
                 background_cleaning,
                 f_proj_l32,
                 f_proj_l42,
                 f_hash_l2,
                 l2_dict);

  if (!l2_dict.list_dict.has_value()) {
    throw std::runtime_error("L2 dictionary was not built correctly");
  }

  auto l2_end_time = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> l2_duration = l2_end_time - l2_start_time;

  spdlog::debug("    Quantity of L2 entries: {}",
                l2_dict.list_dict->get_total_qnt());
  spdlog::debug("    Quantity of L2 entries per worker: {:.2f}",
                static_cast<double>(l2_dict.list_dict->get_total_qnt())
                    / static_cast<double>(cpu_count));
  spdlog::debug("    Time taken (s): {:.2f}", l2_duration.count());

  // === Check collisions ===
  spdlog::debug("--- Checking collisions between L1 and L2 lists ---");
  std::optional<vi8> s = std::nullopt;
  std::exception_ptr eptr = nullptr;
  std::atomic<bool> stop(false);

  const u64 l2_size = l2_dict.list_dict->get_total_qnt();
  const u64 l2_range_size = (l2_size + cpu_count - 1) / cpu_count;

  auto collision_start_time = std::chrono::high_resolution_clock::now();
  u64 total_queries = 0;
  u64 total_collisions = 0;
#pragma omp parallel default(none) shared(n, \
                                              w, \
                                              q, \
                                              a, \
                                              b, \
                                              is_balanced, \
                                              l2_range_size, \
                                              l1_dict, \
                                              l2_dict, \
                                              s, \
                                              eptr, \
                                              stop, \
                                              total_queries, \
                                              total_collisions)
  {
    try {
      const u32 cpu_idx = static_cast<u32>(omp_get_thread_num());

      const auto res = collision_check(cpu_idx,
                                       n,
                                       w,
                                       q,
                                       a,
                                       b,
                                       is_balanced,
                                       l2_range_size,
                                       l1_dict.bday_dict.value(),
                                       l2_dict.list_dict.value(),
                                       stop);

#pragma omp critical
      {
        total_queries += res.qnt_queries;
        total_collisions += res.qnt_collisions;
      }

#pragma omp critical
      {
        if (res.s.has_value()) {
          stop.store(true, std::memory_order_relaxed);
          s = res.s;
        }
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

  auto collision_end_time = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> collision_duration =
      collision_end_time - collision_start_time;

  spdlog::debug("    Queries performed: {}", total_queries);
  spdlog::debug(
      "    Queries per worker: {:.2f}",
      static_cast<double>(total_queries) / static_cast<double>(cpu_count));
  spdlog::debug("    Collisions found: {}", total_collisions);
  spdlog::debug(
      "    Collisions per worker: {:.2f}",
      static_cast<double>(total_collisions) / static_cast<double>(cpu_count));
  spdlog::debug("    Time taken (s): {:.2f}", collision_duration.count());

  // Background cleaning
  if (background_cleaning) {
    std::thread(
        [l1 = std::move(l1_dict), l2 = std::move(l2_dict)]() mutable -> void {})
        .detach();
  }

  return s;
}

}  // namespace

namespace lwe::meet_lwe
{
auto get_secret(u32 n,  // NOLINT(bugprone-easily-swappable-parameters)
                u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
                i32 q,
                const matrix::matrix<i32>& a,
                const std::array<matrix::matrix<i32>, 2>& a_parts,
                const matrix::vector<i32>& b,
                const binomial::binomial& binom,
                double collision_probability,
                std::optional<double> filter_probability,
                bool is_balanced,
                bool background_cleaning,
                std::optional<u32> seed) -> std::optional<vi8>
{
  std::mt19937 rng = seed.has_value() ? std::mt19937(seed.value())
                                      : std::mt19937(std::random_device {}());
  std::uniform_int_distribution<i32> uniform_dist(0, q - 1);

  // Get r value for projection
  u64 qnt_representations {};
  if (is_balanced) {
    qnt_representations =
        // Negative (-1) in s1
        binom.get(w / 2, (w / 8) + ((w / 2 + 1) / 4))
        // Positive (+1) in s1
        * binom.get((w + 1) / 2,
                    (w / 4) + ((w + 1) / 4) - (w / 8) - ((w / 2 + 1) / 4));
  } else {
    for (u32 neg = 0; neg <= w / 2; neg++) {
      qnt_representations +=
          // Negative (-1) in s1
          binom.get(w / 2, neg)
          // Positive (+1) in s1
          * binom.get((w + 1) / 2, (w / 4) + ((w + 1) / 4) - neg);
    }
  }
  const u32 r = static_cast<u32>(log(static_cast<double>(qnt_representations))
                                 / log(static_cast<double>(q)));

  spdlog::debug("Quantity of representations: {}", qnt_representations);
  spdlog::debug("Projetion dimension r: {}", r);

  // Guess r coordinates (error projection iteration)
  std::optional<vi8> s = std::nullopt;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
  auto error_proj_generation =
      // NOLINTNEXTLINE(cppcoreguidelines-avoid-capturing-lambda-coroutines)
      [r](u32 sz, bool zeros_in_left) -> std::generator<matrix::vector<i32>>
  {
    if (sz == 0) {
      co_yield matrix::vector<i32>(vi32(r, 0));
      co_return;
    }

    for (const vi8& e_middle : ternary::get_all(sz)) {
      vi32 e_proj;
      if (zeros_in_left) {
        e_proj = vi32(r - sz, 0);
        e_proj.insert(e_proj.end(), e_middle.begin(), e_middle.end());
      } else {
        e_proj = vi32(e_middle.begin(), e_middle.end());
        e_proj.insert(e_proj.begin(), r - sz, 0);
      }

      co_yield matrix::vector<i32>(e_proj);
    }
  };
#pragma GCC diagnostic pop

  // Get random target t to have one hit from secret representations
  vi32 t(r);
  for (u32 i = 0; i < r; i++) {
    t[i] = uniform_dist(rng);
  }
  const matrix::vector<i32> t_vec(t);

  // Error projection iteration
  for (const matrix::vector<i32>& e1 : error_proj_generation(r / 2, false)) {
    for (const matrix::vector<i32>& e2 :
         error_proj_generation((r + 1) / 2, true))
    {
      // Instance solver
      s = instance(n,
                   w,
                   q,
                   a,
                   a_parts,
                   b,
                   binom,
                   collision_probability,
                   filter_probability,
                   is_balanced,
                   background_cleaning,
                   qnt_representations,
                   r,
                   {e1, e2},
                   t_vec);

      if (s.has_value()) {
        return s;
      }
    }
  }

  return s;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
auto attack(const lwe_data& data,
            double collision_probability,
            std::optional<double> filter_probability,
            bool is_balanced,
            bool background_cleaning,
            std::optional<u32> seed) -> std::optional<vi8>
{
  spdlog::debug("Meet-LWE attack parameters n={}, w={}, is_balanced={}",
                data.length,
                data.weight,
                is_balanced);
  spdlog::debug("Using {} threads", static_cast<u32>(omp_get_num_procs()));

  // Generate base seed if not provided
  const u32 base_seed = seed.value_or(std::random_device {}());
  if (!seed.has_value()) {
    spdlog::info("Meet-LWE: Using auto-generated base seed: {}", base_seed);
  }

  // Precompute binomials
  const binomial::binomial binom(data.length);

  // Permutations to iterate
  std::optional<vi8> real_s = std::nullopt;
  auto f = [&data,
            &binom,
            &is_balanced,
            &filter_probability,
            &collision_probability,
            &background_cleaning,
            base_seed](u32 perm_idx,
                       const std::vector<u32>& perm) -> std::optional<vi8>
  {
    // Derive unique seed for this permutation
    const u32 perm_seed = rng_utils::derive_seed(base_seed, perm_idx);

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
                   collision_probability,
                   filter_probability,
                   is_balanced,
                   background_cleaning,
                   perm_seed);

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
      real_s = f(idx, perm);
      if (real_s.has_value()) {
        break;
      }
      idx++;
    }
  } else {
    // Use derived seed for random permutations
    random_permutation rp(data.length, base_seed);
    for (const auto& perm : rp.get()) {
      spdlog::debug("=== Trying permutation {} ===", idx);
      real_s = f(idx, perm);
      if (real_s.has_value()) {
        break;
      }
      idx++;
    }
  }

  return real_s;
}

}  // namespace lwe::meet_lwe
