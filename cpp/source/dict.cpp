#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>
#include <stdexcept>

#include "lwe/dict.hpp"

#include <fmt/base.h>
#include <fmt/format.h>

#include "internal/MurmurHash3.h"

namespace dict
{

// === Bloom filter ===
bloom_filter::bloom_filter(const bloom_filter_config& config)
    : m_element_qnt(config.element_qnt)
{
  if (config.false_positive_probability <= 0.0
      || config.false_positive_probability >= 1.0)
  {
    throw std::invalid_argument(fmt::format("Invalid probability value: {}",
                                            config.false_positive_probability));
  }

  const double ln2 = std::numbers::ln2;
  m_hash_size = static_cast<u32>(round(-static_cast<double>(m_element_qnt)
                                       * log(config.false_positive_probability)
                                       / (ln2 * ln2)));
  m_hash_arr_size = (m_hash_size + 63) / 64;  // NOLINT
  m_hash_qnt = static_cast<u32>(round((static_cast<double>(m_hash_size) * ln2)
                                      / static_cast<double>(m_element_qnt)));

  m_hash_arr.resize(m_hash_arr_size, 0);
}

auto bloom_filter::merge(const bloom_filter& other) -> void
{
  if (m_element_qnt != other.m_element_qnt || m_hash_size != other.m_hash_size
      || m_hash_qnt != other.m_hash_qnt)
  {
    throw std::invalid_argument("Bloom filters are not compatible for merging");
  }

  for (u32 i = 0; i < m_hash_arr_size; ++i) {
    m_hash_arr[i] |= other.m_hash_arr[i];
  }
}

auto bloom_filter::hash(const u64& key) const -> vu32
{
  u32 h0 = 0;
  u32 h1 = 0;

  MurmurHash3_x86_32(&key, sizeof(u64), 0, &h0);
  MurmurHash3_x86_32(&key, sizeof(u64), 1, &h1);

  vu32 hashes;
  for (u32 i = 0; i < m_hash_qnt; ++i) {
    const u32 combined_hash = (h0 + i * h1) % m_hash_size;
    hashes.push_back(combined_hash);
  }

  return hashes;
}

auto bloom_filter::add(const u64& key) -> void
{
  const vu32 hashes = hash(key);
  for (const u32& h : hashes) {
    const pu32 pos = get_position(h);
    m_hash_arr[pos.first] |= (1ULL << pos.second);
  }
}

auto bloom_filter::contains(const u64& key) const -> bool
{
  const vu32 hashes = hash(key);
  return contains(hashes);
}

auto bloom_filter::contains(const vu32& hashes) const -> bool
{
  return std::ranges::all_of(
      hashes,
      [this](const u32& h) -> bool
      {
        const pu32 pos = get_position(h);
        return (m_hash_arr[pos.first] & (1ULL << pos.second)) != 0;
      });
}

// === Int List Dict ===
auto dict_entry::get_values() const -> vpu64
{
  if (state == 0) {
    return {};
  }
  if (state == 1) {
    return {value};
  }
  return value_list;
}

auto dict_entry::insert(const pu64& new_value) -> std::uint8_t
{
  if (state == 0) {
    value = new_value;
    state = 1;
  } else if (state == 1) {
    value_list.push_back(value);
    value_list.push_back(new_value);
    state = 2;
  } else {
    value_list.push_back(new_value);
  }

  return state;
}

int_list_dict::int_list_dict() = default;

int_list_dict::int_list_dict(const bloom_filter_config& config)
    : m_bloom_filter(bloom_filter(config))
{
}

auto int_list_dict::reserve(const u64& size) -> void
{
  m_dict.reserve(size);
}

auto int_list_dict::insert(const u64& key, const pu64& value) -> void
{
  const std::uint8_t state = m_dict[key].insert(value);
  if (m_bloom_filter && state == 1) {
    m_bloom_filter->add(key);
  }
}

auto int_list_dict::query(const u64& key, const vu32& hashes) const -> vpu64
{
  if (m_bloom_filter
      && ((!hashes.empty() && !m_bloom_filter->contains(hashes))
          || (hashes.empty() && !m_bloom_filter->contains(key))))
  {
    return {};
  }

  auto it = m_dict.find(key);
  if (it == m_dict.end()) {
    return {};
  }
  vpu64 values = it->second.get_values();
  return values;
}

// === Distributed Dict ===

distributed_dict::distributed_dict() = default;

distributed_dict::distributed_dict(const bloom_filter_config& config)
    : m_bloom_filter(bloom_filter(config))
{
}

auto distributed_dict::insert(const int_list_dict& local_dict) -> void
{
  m_dicts.push_back(local_dict);
  if (m_bloom_filter) {
    const std::optional<bloom_filter>& local_bloom_filter =
        local_dict.get_bloom_filter();
    if (!local_bloom_filter) {
      throw std::invalid_argument(
          "Local dict does not have a bloom filter for merging");
    }

    m_bloom_filter->merge(*local_bloom_filter);
  }
}

auto distributed_dict::query(const u64& key) const -> vpu64
{
  vpu64 values;
  if (m_bloom_filter) {
    const vu32 h = m_bloom_filter->hash(key);
    if (m_bloom_filter->contains(h)) {
      for (const int_list_dict& dict : m_dicts) {
        vpu64 local_values = dict.query(key, h);
        values.insert(values.end(), local_values.begin(), local_values.end());
      }
    }
  } else {
    for (const int_list_dict& dict : m_dicts) {
      vpu64 local_values = dict.query(key);
      values.insert(values.end(), local_values.begin(), local_values.end());
    }
  }

  return values;
}

// Parallel birthday paradox dict
parallel_bday_dict::parallel_bday_dict(const u64& qnt_processes,
                                       const double& collision_probability)
    : m_qnt_processes(qnt_processes)
    , m_size(1ULL << static_cast<u64>(std::ceil(std::log2(
                 static_cast<double>(qnt_processes * (qnt_processes - 1))
                 / (2 * -std::log(1 - collision_probability))))))
    , m_mutexes(m_size)
    , m_dicts(m_size, int_list_dict())
{
}

parallel_bday_dict::parallel_bday_dict(const u64& qnt_processes,
                                       const double& collision_probability,
                                       const bloom_filter_config& config)
    : m_qnt_processes(qnt_processes)
    , m_size(1ULL << static_cast<u64>(std::ceil(std::log2(
                 static_cast<double>(qnt_processes * (qnt_processes - 1))
                 / (2 * -std::log(1 - collision_probability))))))
    , m_mutexes(m_size)
    , m_dicts(m_size, int_list_dict(config))
{
}

auto parallel_bday_dict::insert(const u64& key, const pu64& value) -> void
{
  const u64 dict_idx = key & (m_size - 1);

  m_mutexes[dict_idx].lock();
  m_dicts[dict_idx].insert(key, value);
  m_mutexes[dict_idx].unlock();
}

auto parallel_bday_dict::query(const u64& key) const -> vpu64
{
  const u64 dict_idx = key & (m_size - 1);
  return m_dicts[dict_idx].query(key);
}

}  // namespace dict
