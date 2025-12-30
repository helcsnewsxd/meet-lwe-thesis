#include <algorithm>
#include <array>
#include <generator>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "lwe/odlyzko.hpp"

#include <omp.h>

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

auto construct_l1(
    u64 cpu_idx,
    u32 n,
    u32 w,  // NOLINT(bugprone-easily-swappable-parameters)
    i32 q,
    const matrix::matrix<i32>& a1,
    bool is_balanced,
    u64 list_size,  // NOLINT(bugprone-easily-swappable-parameters)
    u64 range_size,
    std::optional<double> filter_probability,
    const binomial::binomial& binom) -> dict::int_list_dict
{
  dict::int_list_dict my_dict = (filter_probability.has_value())
      ? dict::int_list_dict(
            {.element_qnt = list_size,
             .false_positive_probability = filter_probability.value()})
      : dict::int_list_dict();
  my_dict.reserve(list_size);

  for (const auto& s : ternary::get_from_range(
           n / 2,
           w / 2,
           binom,
           is_balanced ? std::optional<u32>((w / 2) / 2) : std::nullopt,
           cpu_idx * range_size,
           range_size))
  {
    const matrix::vector<i8> s_vec(s);
    const std::vector<i32> x = a1.mul_mod<i8>(s_vec, q).get_vector();
    for (auto h : hash::listed_half_section(x, q)) {
      my_dict.insert(h, ternary::compress(s));
    }
  }

  return my_dict;
}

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
    const dict::distributed_dict& l1,
    const std::atomic<bool>& stop) -> std::optional<vi8>
{
  for (const auto& s2 : ternary::get_from_range(
           (n + 1) / 2,
           (w + 1) / 2,
           binom,
           is_balanced ? std::optional<u32>((w / 2 + 1) / 2) : std::nullopt,
           cpu_idx * range_size,
           range_size))
  {
    if (stop.load()) {
      return std::nullopt;
    }

    const matrix::vector<i8> s2_vec(s2);
    const std::vector<i32> x2 =
        b.substract_mod(a2.mul_mod<i8>(s2_vec, q), q).get_vector();
    for (auto h : hash::listed_half_section(x2, q)) {
      if (stop.load()) {
        return std::nullopt;
      }

      for (auto rep_s1 : l1.query(h)) {
        vi8 s = ternary::decompress(rep_s1, n / 2);
        s.insert(s.end(), s2.begin(), s2.end());

        const std::vector<i32> err = a.mul_mod<i8>(matrix::vector<i8>(s), q)
                                         .substract_mod(b, q)
                                         .get_vector();
        if (ternary::is_ternary(err, q)) {
          return s;
        }
      }
    }
  }

  return std::nullopt;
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
                std::optional<double> filter_probability) -> std::optional<vi8>
{
  // omp_get_max_threads();
  const u64 cpu_count = static_cast<u64>(omp_get_num_procs());

  // Build list L1
  const u64 l1_size = binom.get(n / 2, w / 2)
      * (is_balanced ? binom.get(w / 2, (w / 2) / 2) : (1ULL << (w / 2)));
  const u64 l1_range_size = (l1_size + cpu_count - 1) / cpu_count;

  dict::distributed_dict l1_dict = (filter_probability.has_value())
      ? dict::distributed_dict(
            {.element_qnt = l1_size,
             .false_positive_probability = filter_probability.value()})
      : dict::distributed_dict();

#pragma omp parallel
  {
    const u32 cpu_idx = static_cast<u32>(omp_get_thread_num());
    const dict::int_list_dict local_dict = construct_l1(cpu_idx,
                                                        n,
                                                        w,
                                                        q,
                                                        a_parts[0],
                                                        is_balanced,
                                                        l1_size,
                                                        l1_range_size,
                                                        filter_probability,
                                                        binom);
#pragma omp critical
    {
      l1_dict.insert(local_dict);
    }
  }

  // Check l2 against l1
  const u64 l2_size = binom.get((n + 1) / 2, (w + 1) / 2)
      * (is_balanced ? binom.get((w + 1) / 2, (w / 2 + 1) / 2)
                     : (1ULL << ((w + 1) / 2)));
  const u64 l2_range_size = (l2_size + cpu_count - 1) / cpu_count;

  std::optional<vi8> result = std::nullopt;
  std::atomic<bool> stop(false);
#pragma omp parallel
  {
    const u32 cpu_idx = static_cast<u32>(omp_get_thread_num());

    std::optional<vi8> s = check_half_guess(cpu_idx,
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
    if (s.has_value()) {
      stop.store(true);
      result = s;
    }
  }

  return result;
}  // namespace lwe::odlyzko

auto attack(const lwe_data& data,
            bool is_balanced,
            std::optional<double> filter_probability,
            std::optional<u32> seed) -> std::optional<vi8>
{
  // Precompute binomials
  binomial::binomial binom(data.length);

  // Permutations to iterate
  std::optional<vi8> real_s = std::nullopt;
  auto f = [&data, &binom, &is_balanced, &filter_probability](
               const std::vector<u32>& perm) -> std::optional<vi8>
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
                   filter_probability);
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
      real_s = f(perm);
      if (real_s.has_value()) {
        break;
      }
      idx++;
    }
  } else {
    for (const auto& perm : random_permutation(data.length, seed).get()) {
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
