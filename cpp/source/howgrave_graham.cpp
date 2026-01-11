#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <optional>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include "lwe/howgrave_graham.hpp"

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

struct instance_result
{
  std::optional<vi8> s;
  std::chrono::duration<double> query_time {};

  std::array<u32, 2> hashes {};
  std::array<u32, 2> collisions {};
};

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
auto instance(u32 n,  // NOLINT(bugprone-easily-swappable-parameters)
              u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
              i32 q,
              const matrix::matrix<i32>& a,
              const matrix::vector<i32>& b,
              bool is_balanced,
              std::array<dict::parallel_bday_dict, 2>& l_dict,
              std::mt19937& rng) -> instance_result
{
  instance_result res;
  auto query_start_time = std::chrono::high_resolution_clock::now();

  // Get random
  const std::array<vi8, 2> s = {
      ternary::get_random(
          n,
          w / 2,
          rng,
          is_balanced ? std::optional<u32>((w / 2) / 2) : std::nullopt),
      ternary::get_random(
          n,
          (w + 1) / 2,
          rng,
          is_balanced ? std::optional<u32>((w / 2 + 1) / 2) : std::nullopt)};

  const std::array<matrix::vector<i8>, 2> s_vec = {matrix::vector<i8>(s[0]),
                                                   matrix::vector<i8>(s[1])};

  const std::array<std::vector<i32>, 2> x = {
      a.mul_mod<i8>(s_vec[0], q).get_vector(),
      b.substract_mod(a.mul_mod<i8>(s_vec[1], q), q).get_vector()};

  // Insert
  for (std::size_t i = 0; i < 2; i++) {
    for (auto h : hash::listed_half_section(x.at(i), q)) {
      res.hashes.at(i)++;
      l_dict.at(i).insert(h, ternary::compress(s.at(i)));
    }
  }

  // Query
  for (std::size_t i = 0; i < 2; i++) {
    const std::size_t j = 1 - i;
    for (auto h : hash::listed_half_section(x.at(i), q)) {
      bool counted_collision = false;
      for (auto rep_possible_sj : l_dict.at(j).query(h, /*block=*/true)) {
        if (!counted_collision) {
          res.collisions.at(j)++;
          counted_collision = true;
        }

        const vi8 possible_sj = ternary::decompress(rep_possible_sj, n);
        const matrix::vector<i8> possible_s =
            s_vec.at(i).addition(matrix::vector<i8>(possible_sj));

        // Check if possible_s is ternary
        if (ternary::is_ternary(possible_s.get_vector())) {
          // Check if error is ternary
          const std::vector<i32> err =
              a.mul_mod<i8>(possible_s, q).substract_mod(b, q).get_vector();
          if (ternary::is_ternary(err, q)) {
            res.s = possible_s.get_vector();

            auto query_end_time = std::chrono::high_resolution_clock::now();
            res.query_time = query_end_time - query_start_time;

            return res;
          }
        }
      }
    }
  }

  auto query_end_time = std::chrono::high_resolution_clock::now();
  res.query_time = query_end_time - query_start_time;

  return res;
}

}  // namespace

namespace lwe::howgrave_graham
{
auto get_secret(u32 n,  // NOLINT(bugprone-easily-swappable-parameters)
                u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
                i32 q,
                const matrix::matrix<i32>& a,
                const matrix::vector<i32>& b,
                const binomial::binomial& binom,
                double collision_probability,
                bool is_balanced,
                std::optional<double> filter_probability,
                bool background_cleaning,
                std::optional<u32> seed) -> std::optional<vi8>
{
  const u32 cpu_count = static_cast<u32>(omp_get_num_procs());
  spdlog::debug("Using {} threads", cpu_count);

  std::vector<std::mt19937> rng_list;
  rng_list.reserve(cpu_count);
  for (u32 i = 0; i < cpu_count; i++) {
    rng_list.emplace_back(seed.has_value() ? seed.value() + i
                                           : std::random_device {}() + i);
  }

  // Setting lists L1 and L2
  const u64 l1_size = binom.get(n, w / 2)
      * (is_balanced ? binom.get(w / 2, (w / 2) / 2) : (1ULL << (w / 2)));
  const u64 l1_range_size = (l1_size + cpu_count - 1) / cpu_count;

  const u64 l2_size = binom.get(n, (w + 1) / 2)
      * (is_balanced ? binom.get((w + 1) / 2, (w / 2 + 1) / 2)
                     : (1ULL << ((w + 1) / 2)));
  const u64 l2_range_size = (l2_size + cpu_count - 1) / cpu_count;

  std::array<dict::parallel_bday_dict, 2> l_dict = {
      // L1
      filter_probability.has_value()
          ? dict::parallel_bday_dict(
                cpu_count,
                l1_size,
                collision_probability,
                {.element_qnt = l1_range_size,
                 .false_positive_probability = filter_probability.value()},
                /*reserve=*/false)
          : dict::parallel_bday_dict(
                cpu_count, l1_size, collision_probability, /*reserve=*/false),
      // L2
      filter_probability.has_value()
          ? dict::parallel_bday_dict(
                cpu_count,
                l2_size,
                collision_probability,
                {.element_qnt = l2_range_size,
                 .false_positive_probability = filter_probability.value()},
                /*reserve=*/false)
          : dict::parallel_bday_dict(
                cpu_count, l2_size, collision_probability, /*reserve=*/false)};

  // Querying
  std::optional<vi8> result = std::nullopt;
  std::exception_ptr eptr = nullptr;
  std::atomic<bool> stop(false);

  u32 qnt_queries = 0;
  u32 l1_hashes = 0;
  u32 l2_hashes = 0;
  u32 l1_collisions = 0;
  u32 l2_collisions = 0;
  std::chrono::duration<double> duration {};
  auto start_time = std::chrono::high_resolution_clock::now();

#pragma omp parallel default(none) shared(n, \
                                              w, \
                                              q, \
                                              a, \
                                              b, \
                                              is_balanced, \
                                              l_dict, \
                                              rng_list, \
                                              result, \
                                              eptr, \
                                              stop, \
                                              qnt_queries, \
                                              l1_hashes, \
                                              l2_hashes, \
                                              l1_collisions, \
                                              l2_collisions, \
                                              duration)
  {
    const u32 cpu_idx = static_cast<u32>(omp_get_thread_num());
    while (!stop.load(std::memory_order_relaxed)) {
      try {
        const instance_result res =
            instance(n, w, q, a, b, is_balanced, l_dict, rng_list[cpu_idx]);

        if (res.s.has_value()) {
          stop.store(true, std::memory_order_relaxed);
#pragma omp critical
          result = res.s;
        }

#pragma omp critical
        {
          qnt_queries++;
          l1_hashes += res.hashes[0];
          l2_hashes += res.hashes[1];
          l1_collisions += res.collisions[0];
          l2_collisions += res.collisions[1];
          duration += res.query_time;
        }
      } catch (...) {
#pragma omp critical
        if (!eptr) {
          eptr = std::current_exception();
        }
      }
    }
  }

  if (eptr) {
    std::rethrow_exception(eptr);
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> total_duration = end_time - start_time;

  spdlog::debug("Querying metrics:");
  spdlog::debug("  Total queries performed: {}", qnt_queries);
  spdlog::debug(
      "  Queries per worker: {:.2f}",
      static_cast<double>(qnt_queries) / static_cast<double>(cpu_count));

  spdlog::debug("  Total L1 hashes: {}", l1_hashes);
  spdlog::debug(
      "  L1 hashes per worker: {:.2f}",
      static_cast<double>(l1_hashes) / static_cast<double>(cpu_count));
  spdlog::debug("  Total L1 collisions: {}", l1_collisions);
  spdlog::debug(
      "  L1 collisions per worker: {:.2f}",
      static_cast<double>(l1_collisions) / static_cast<double>(cpu_count));
  spdlog::debug("  Size of L1 vector of dictionaries: {}",
                l_dict[0].get_size());
  spdlog::debug("  Quantity of L1 entries: {}", l_dict[0].get_total_qnt());
  spdlog::debug("  Quantity of L1 entries per worker: {:.2f}",
                static_cast<double>(l_dict[0].get_total_qnt())
                    / static_cast<double>(cpu_count));

  spdlog::debug("  Total L2 hashes: {}", l2_hashes);
  spdlog::debug(
      "  L2 hashes per worker: {:.2f}",
      static_cast<double>(l2_hashes) / static_cast<double>(cpu_count));
  spdlog::debug("  Total L2 collisions: {}", l2_collisions);
  spdlog::debug(
      "  L2 collisions per worker: {:.2f}",
      static_cast<double>(l2_collisions) / static_cast<double>(cpu_count));
  spdlog::debug("  Size of L2 vector of dictionaries: {}",
                l_dict[1].get_size());
  spdlog::debug("  Quantity of L2 entries: {}", l_dict[1].get_total_qnt());
  spdlog::debug("  Quantity of L2 entries per worker: {:.2f}",
                static_cast<double>(l_dict[1].get_total_qnt())
                    / static_cast<double>(cpu_count));

  spdlog::debug("  Total time taken (s): {:.2f}", total_duration.count());
  spdlog::debug("  Time taken per worker (s): {:.2f}",
                duration.count() / static_cast<double>(cpu_count));
  spdlog::debug("  Average time per query (s): {:.20f}",
                total_duration.count() / static_cast<double>(qnt_queries));

  // Cleanup lists in background
  if (background_cleaning) {
    std::thread([l = std::move(l_dict)]() mutable -> void {}).detach();
  }

  return result;
}

auto attack(const lwe_data& data,
            double collision_probability,
            bool is_balanced,
            std::optional<double> filter_probability,
            bool background_cleaning,
            std::optional<u32> seed) -> std::optional<vi8>
{
  spdlog::debug("Howgrave-Graham attack parameters n={}, w={}, is_balanced={}",
                data.length,
                data.weight,
                is_balanced);

  // Precompute binomials
  const binomial::binomial binom(data.length);

  // Get secret
  std::optional<vi8> s = get_secret(data.length,
                                    data.weight,
                                    data.mod,
                                    data.a,
                                    data.b,
                                    binom,
                                    collision_probability,
                                    is_balanced,
                                    filter_probability,
                                    background_cleaning,
                                    seed);

  return s;
}
}  // namespace lwe::howgrave_graham
