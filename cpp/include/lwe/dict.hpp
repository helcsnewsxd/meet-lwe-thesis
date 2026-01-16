/** @file dict.hpp
 * @brief Dictionary mapping integers to lists of integers with Bloom filter
 * support.
 *
 * This file defines data structures and algorithms for a dictionary that maps
 * integers to lists of integers, with optional Bloom filter support for
 * efficient membership testing. It includes classes for the Bloom filter,
 * integer-to-list dictionary, parallel birthday paradox dictionary, and
 * distributed dictionary.
 *
 * @author helcsnewsxd
 * @date 2026-01
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <generator>
#include <mutex>
#include <optional>
#include <vector>

#include <gtl/phmap.hpp>

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using pu32 = std::pair<u32, u32>;
using pu64 = std::pair<u64, u64>;
using vu32 = std::vector<u32>;
using vu64 = std::vector<u64>;
using vpu64 = std::vector<pu64>;

/** @namespace dict
 * @brief Provides data structures and algorithms for a dictionary mapping
 * integers to lists of integers, with optional Bloom filter support for
 * efficient membership testing.
 */
namespace dict
{
// === Bloom Filter ===

/** @struct bloom_filter_config
 * @brief Configuration parameters for the Bloom filter.
 *
 * This structure holds the configuration parameters for initializing a Bloom
 * filter, including the expected number of elements and the desired false
 * positive probability.
 */
struct bloom_filter_config
{
  u64 element_qnt;
  double false_positive_probability;
};

/**
 * @brief Implements a Bloom filter for probabilistic membership testing.
 *
 * The Bloom filter uses multiple hash functions to map elements to a bit array,
 * allowing for efficient membership queries with a configurable false positive
 * rate.
 */
class bloom_filter
{
public:
  /** @brief Constructs a Bloom filter with the specified configuration.
   * @param config The configuration parameters for the Bloom filter.
   *
   * Initializes the Bloom filter based on the provided configuration,
   * calculating the optimal size of the bit array and the number of hash
   * functions to use.
   *
   * @note m_hash_qnt is minimized to achieve the desired false positive
   * rate with less quantity of hash functions.
   */
  explicit bloom_filter(const bloom_filter_config& config);

  /** @brief Hashes a key to obtain multiple hash values.
   * @param key The key to be hashed.
   * @return A vector of hash values corresponding to the key.
   *
   * Computes multiple hash values for the given key, which are used to set
   * bits in the Bloom filter's bit array.
   *
   * @note Kirsch-Mitzenmacher optimization is used with MurmurHash3 as base
   * hash function.
   */
  auto hash(const u64& key) const -> vu32;

  /** @brief Merges another Bloom filter into this one.
   * @param other The other Bloom filter to merge.
   *
   * Combines the bit arrays of this Bloom filter and another Bloom filter
   * using a bitwise OR operation.
   *
   * @note Both Bloom filters must have the same configuration.
   */
  auto merge(const bloom_filter& other) -> void;

  /** @brief Adds a key to the Bloom filter.
   * @param key The key to be added.
   *
   * Hashes the key and sets the corresponding bits in the Bloom filter's bit
   * array.
   */
  auto add(const u64& key) -> void;

  /** @brief Checks if a key is possibly in the Bloom filter.
   * @param key The key to check.
   * @return True if the key is possibly in the filter, false if definitely not.
   *
   * Hashes the key and checks if all corresponding bits in the Bloom filter's
   * bit array are set.
   */
  auto contains(const u64& key) const -> bool;

  /** @brief Checks if multiple hash values are possibly in the Bloom filter.
   * @param hashes The hash values to check.
   * @return True if all hash positions are set, false if any is not.
   *
   * Checks if all bits corresponding to the provided hash values are set in
   * the Bloom filter's bit array.
   */
  auto contains(const vu32& hashes) const -> bool;

  /** @brief Retrieves the number of blocks in the bit array.
   * @return The number of blocks in the Bloom filter's bit array.
   *
   * Returns the total number of 64-bit blocks that make up the Bloom filter's
   * bit array.
   */
  auto qnt_blocks() const -> u32 { return m_hash_arr_size; }

  /** @brief Retrieves the value of a specific block in the bit array.
   * @param block_idx The index of the block to retrieve.
   * @return The value of the specified block.
   *
   * Returns the value of the block at the given index in the Bloom filter's
   * bit array.
   */
  auto get_block(const u32& block_idx) const -> u64
  {
    return m_hash_arr[block_idx];
  }

  /** @brief Sets the value of a specific block in the bit array.
   * @param block_idx The index of the block to set.
   * @param value The value to set for the specified block.
   *
   * Sets the value of the block at the given index in the Bloom filter's
   * bit array.
   */
  auto set_block(const u32& block_idx, const u64& value) -> void
  {
    m_hash_arr[block_idx] = value;
  }

  /** @brief Retrieves the size of the Bloom filter.
   * @return The size of the Bloom filter in bits.
   *
   * Returns the total size of the Bloom filter's bit array in bits.
   */
  auto get_size() const -> u64 { return m_hash_size; }

  /** @brief Retrieves the number of hash functions used.
   * @return The number of hash functions in the Bloom filter.
   *
   * Returns the total number of hash functions used by the Bloom filter.
   */
  auto get_hash_qnt() const -> u32 { return m_hash_qnt; }

private:
  u64 m_element_qnt;
  u32 m_hash_size;
  u32 m_hash_arr_size;
  u32 m_hash_qnt;
  vu64 m_hash_arr;

  /** @brief Computes the position in the bit array for a given index.
   * @param idx The index to compute the position for.
   * @return A pair representing the position in the bit array.
   *
   * Calculates the position in the bit array corresponding to the given
   * index, returning a pair of values representing the array index and bit
   * position within that index.
   */
  static auto get_position(const u32& idx) -> pu32
  {
    return {idx / 64, idx % 64};  // NOLINT
  }
};

// === Int to List Dict ===

/** @struct dict_entry
 * @brief Represents an entry in the integer-to-list dictionary.
 *
 * This structure holds the state of the entry, a single value, and a list of
 * values associated with a key in the dictionary.
 */
struct dict_entry
{
  std::uint8_t state = 0;
  pu64 value;
  vpu64 value_list;

  /** @brief Retrieves the list of values associated with the entry.
   * @return A vector of pairs representing the values.
   *
   * Returns the list of values based on the current state of the entry.
   * If the state indicates no values, an empty vector is returned. If there
   * is a single value, it is returned in a vector. If there are multiple
   * values, the entire list is returned.
   */
  auto get_values() const -> vpu64;

  /** @brief Inserts a new value into the entry.
   * @param new_value The new value to insert.
   * @return The updated state of the entry after insertion.
   *
   * Inserts a new value into the entry, updating the state accordingly.
   * If the entry was empty, the new value is set as the single value.
   * If there was already a single value, it is moved to the list along with
   * the new value. If there are already multiple values, the new value is
   * simply added to the list.
   */
  auto insert(const pu64& new_value) -> std::uint8_t;
};

/**
 * @brief Implements a dictionary mapping integers to lists of integer pairs.
 *
 * The dictionary supports insertion and querying of integer keys, with each
 * key mapping to a list of integer pairs. An optional Bloom filter can be
 * used for efficient membership testing.
 *
 * @note The dictionary uses a gtl::node_hash_map for efficient storage
 * with average O(1) time complexity for insertions and lookups, using standard
 * hashing for u64 keys.
 */
class int_list_dict
{
public:
  /** @brief Constructs an empty integer-to-list dictionary. */
  explicit int_list_dict();

  /** @brief Constructs an integer-to-list dictionary with a Bloom filter.
   * @param config The configuration parameters for the Bloom filter.
   *
   * Initializes the dictionary and creates a Bloom filter based on the
   * provided configuration.
   */
  explicit int_list_dict(const bloom_filter_config& config);

  /** @brief Retrieves the Bloom filter associated with the dictionary.
   * @return An optional reference to the Bloom filter.
   *
   * Returns the Bloom filter if it exists, wrapped in an std::optional.
   */
  auto get_bloom_filter() const -> const std::optional<bloom_filter>&
  {
    return m_bloom_filter;
  }

  /** @brief Reserves space in the dictionary for a specified number of entries.
   * @param size The number of entries to reserve space for.
   *
   * Pre-allocates space in the underlying hash map to optimize performance
   * for the expected number of entries.
   */
  auto reserve(const u64& size) -> void;

  /** @brief Inserts a key-value pair into the dictionary.
   * @param key The key to insert.
   * @param value The value pair to associate with the key.
   *
   * Inserts the specified key and value pair into the dictionary. If a Bloom
   * filter is present and this is the first insertion for the key, the key is
   * added to the Bloom filter.
   */
  auto insert(const u64& key, const pu64& value) -> void;

  /** @brief Queries the dictionary for values associated with a key.
   * @param key The key to query.
   * @param hashes Optional precomputed hash values for the key.
   * @return A vector of pairs representing the values associated with the key.
   *
   * Queries the dictionary for the specified key. If a Bloom filter is
   * present, it first checks for membership using either the provided hash
   * values or by hashing the key. If the key is not present in the Bloom
   * filter, an empty vector is returned. Otherwise, the values associated
   * with the key are returned.
   */
  auto query(const u64& key, const vu32& hashes = {}) const -> vpu64;

  /** @brief Returns the number of entries in the dictionary.
   * @return The size of the dictionary.
   *
   * Returns the total number of key-value entries currently stored in the
   * dictionary.
   */
  auto size() const -> u64 { return static_cast<u64>(m_dict.size()); }

private:
  std::optional<bloom_filter> m_bloom_filter;
  gtl::node_hash_map<u64, dict_entry, std::hash<u64>> m_dict;
};

// === Distributed Dict ===

/**
 * @brief Implements a distributed dictionary composed of multiple local
 * integer-to-list dictionaries.
 *
 * The distributed dictionary allows for the insertion of local dictionaries
 * and querying across all local dictionaries. An optional Bloom filter can
 * be used for efficient membership testing across the distributed structure.
 */
class distributed_dict
{
public:
  /** @brief Constructs a distributed dictionary.
   * @param qnt_processes The number of local dictionaries to create.
   * @param expected_size The expected number of entries in each local
   * dictionary.
   *
   * Initializes the distributed dictionary with the specified number of
   * local dictionaries.
   */
  explicit distributed_dict(const u32& qnt_processes, const u64& expected_size);

  /** @brief Constructs a distributed dictionary with a Bloom filter.
   * @param qnt_processes The number of local dictionaries to create.
   * @param expected_size The expected number of entries in each local
   * dictionary.
   * @param config The configuration parameters for the Bloom filter.
   *
   * Initializes the distributed dictionary with the specified number of
   * local dictionaries and creates a Bloom filter based on the provided
   * configuration.
   */
  explicit distributed_dict(const u32& qnt_processes,
                            const u64& expected_size,
                            const bloom_filter_config& config);

  /** @brief Inserts a key-value pair into a specific local dictionary.
   * @param dict_idx The index of the local dictionary to insert into.
   * @param key The key to insert.
   * @param value The value pair to associate with the key.
   *
   * Inserts the specified key and value pair into the specified local
   * dictionary within the distributed structure.
   * If a Bloom filter is present, it adds the key only to the local Bloom
   * filter.
   */
  auto insert(const u32& dict_idx, const u64& key, const pu64& value) -> void;

  /** @brief Queries the distributed dictionary for values associated with a
   * key.
   * @param key The key to query.
   * @return A vector of pairs representing the values associated with the key.
   *
   * Queries each local dictionary in the distributed dictionary for the
   * specified key and aggregates the results into a single vector of values.
   * If a Bloom filter is present, it first checks for membership before
   * querying each local dictionary.
   */
  auto query(const u64& key) const -> vpu64;

  /** @brief Merges the Bloom filters of all local dictionaries.
   * @param dict_idx The index of the local dictionary whose Bloom filter
   * should be merged.
   *
   * Merges the Bloom filter from the specified local dictionary into the main
   * Bloom filter of the distributed dictionary using a bitwise OR operation.
   *
   * @note This operation uses sequential synchronization to avoid race
   * conditions: each process waits for the previous process (dict_idx - 1)
   * to complete merging block i before it begins merging block i. This
   * ensures thread-safe concurrent access to the global Bloom filter.
   *
   * @note This operation should be called in parallel from each process
   * responsible for a local dictionary for efficiency.
   */
  auto merge_bloom_filters(const u32& dict_idx) -> void;

  /** @brief Returns the size of the distributed dictionary.
   * @return The size of the dictionary.
   *
   * Returns the size of the distributed dictionary, which is determined by
   * the number of local dictionaries.
   */
  auto get_size() const -> u64 { return static_cast<u64>(m_dicts.size()); }

  /** @brief Returns the total quantity of entries across all local
   * dictionaries.
   * @return The total number of entries.
   *
   * Computes and returns the total number of key-value entries stored across
   * all local dictionaries in the distributed structure.
   */
  auto get_total_qnt() const -> u64
  {
    u64 total = 0;
    for (const auto& dict : m_dicts) {
      total += dict.size();
    }
    return total;
  }

  /** @brief Retrieves the Bloom filter associated with the distributed
   * dictionary.
   * @return An optional reference to the Bloom filter.
   *
   * Returns the Bloom filter if it exists, wrapped in an std::optional.
   */
  auto get_bloom_filter() const -> const std::optional<bloom_filter>&
  {
    return m_bloom_filter;
  }

private:
  u32 m_qnt_processes;
  std::optional<bloom_filter> m_bloom_filter;
  std::vector<int_list_dict> m_dicts;
  std::vector<std::atomic<u32>> m_merged_until;
};

// === Parallel birthday paradox dict ===

/**
 * @brief Implements a parallel dictionary using the birthday paradox
 * technique.
 *
 * The parallel birthday paradox dictionary distributes entries across multiple
 * local integer-to-list dictionaries based on hash values, allowing for
 * concurrent insertions and queries. An optional Bloom filter can be used for
 * efficient membership testing.
 */
class parallel_bday_dict
{
public:
  /** @brief Constructs a parallel birthday paradox dictionary.
   * @param qnt_processes The number of processes to distribute entries across.
   * @param expected_size The expected number of entries in the dictionary.
   * @param collision_probability The desired collision probability.
   * @param reserve If true, reserves space in each local dictionary.
   *
   * Initializes the parallel dictionary with the specified number of
   * processes, creating local dictionaries and mutexes for each process.
   */
  explicit parallel_bday_dict(const u32& qnt_processes,
                              const u64& expected_size,
                              const double& collision_probability,
                              bool reserve = true);

  /** @brief Constructs a parallel birthday paradox dictionary with a Bloom
   * filter.
   * @param qnt_processes The number of processes to distribute entries across.
   * @param expected_size The expected number of entries in the dictionary.
   * @param collision_probability The desired collision probability.
   * @param config The configuration parameters for the Bloom filter.
   * @param reserve If true, reserves space in each local dictionary.
   *
   * Initializes the parallel dictionary with the specified number of
   * processes and creates a Bloom filter based on the provided configuration.
   */
  explicit parallel_bday_dict(const u32& qnt_processes,
                              const u64& expected_size,
                              const double& collision_probability,
                              const bloom_filter_config& config,
                              bool reserve = true);

  /** @brief Inserts a key-value pair into the parallel dictionary.
   * @param key The key to insert.
   * @param value The value pair to associate with the key.
   * @param cpu_idx The index of the process performing the insertion.
   *
   * Inserts the specified key and value pair into the appropriate local
   * dictionary based on the hash of the key. Uses mutexes to ensure thread
   * safety during insertions.
   */
  auto insert(const u64& key, const pu64& value, const u32& cpu_idx = 0)
      -> void;

  /** @brief Queries the parallel dictionary for values associated with a key.
   * @param key The key to query.
   * @param block If true, locks the mutex for the local dictionary during the
   * query.
   * @return A vector of pairs representing the values associated with the key.
   *
   * Queries the appropriate local dictionary for the specified key based on
   * the hash of the key, returning the associated values.
   */
  auto query(const u64& key, bool block = false) -> vpu64;

  /** @brief Merges the Bloom filters of all local dictionaries.
   * @param cpu_idx The index of the process whose Bloom filter should be
   * merged.
   *
   * Merges the Bloom filter from the specified local dictionary into the main
   * Bloom filter of the parallel dictionary using a bitwise OR operation.
   *
   * @note This operation uses sequential synchronization
   */
  auto merge_bloom_filters(const u32& cpu_idx) -> void;

  /** @brief Returns the size of the parallel dictionary.
   * @return The size of the dictionary.
   *
   * Returns the size of the parallel dictionary, which is determined by
   * the number of local dictionaries.
   */
  auto get_size() const -> u64 { return m_size; }

  /** @brief Returns the total quantity of entries across all local
   * dictionaries.
   * @return The total number of entries.
   *
   * Computes and returns the total number of key-value entries stored across
   * all local dictionaries in the parallel structure.
   */
  auto get_total_qnt() const -> u64
  {
    u64 total = 0;
    for (const auto& dict : m_dicts) {
      total += dict.size();
    }
    return total;
  }

  /** @brief Retrieves the Bloom filter associated with the parallel
   * dictionary.
   * @return An optional reference to the Bloom filter.
   *
   * Returns the Bloom filter if it exists, wrapped in an std::optional.
   */
  auto get_bloom_filter() const -> const std::optional<bloom_filter>&
  {
    return m_general_filter;
  }

private:
  u32 m_qnt_processes;
  u64 m_size;
  std::vector<std::mutex> m_mutexes;
  std::vector<int_list_dict> m_dicts;

  std::optional<bloom_filter> m_general_filter;
  std::optional<std::vector<bloom_filter>> m_local_filters;
  std::vector<std::atomic<u32>> m_merged_until;
};

// Parallel distributed vector

/** @brief Implements a parallel vector structure for concurrent insertions.
 *
 * The parallel vector allows multiple processes to insert elements into
 * separate internal vectors, which can then be iterated over in sequence.
 */
template<typename T>
class parallel_vector
{
public:
  /** @brief Constructs a parallel vector with the specified number of
   * processes.
   * @param qnt_processes The number of processes to support.
   *
   * Initializes the parallel vector with the specified number of internal
   * vectors, one for each process.
   */
  explicit parallel_vector(const u32& qnt_processes)
      : m_qnt_processes(qnt_processes)
      , m_vectors(qnt_processes)
  {
  }

  /** @brief Inserts a value into the vector for a specific process.
   * @param value The value to insert.
   * @param cpu_idx The index of the process performing the insertion.
   *
   * Inserts the specified value into the internal vector corresponding to
   * the given process index.
   */
  auto insert(const T& value, const u32& cpu_idx = 0) -> void
  {
    m_vectors[cpu_idx].push_back(value);
  }

  /** @brief Returns the total quantity of elements across all internal
   * vectors.
   * @return The total number of elements.
   *
   * Computes and returns the total number of elements stored across all
   * internal vectors in the parallel structure.
   */
  auto get_total_qnt() const -> u64
  {
    u64 total = 0;
    for (const auto& vec : m_vectors) {
      total += static_cast<u64>(vec.size());
    }
    return total;
  }

  /** @brief Retrieves elements from the parallel vector within a specified
   * range.
   * @param start_idx The starting index for retrieval.
   * @param max_qnt The maximum number of elements to retrieve.
   * @return A generator yielding elements in the specified range.
   *
   * Iterates over the internal vectors and yields elements starting from
   * the specified index, up to the maximum quantity requested.
   */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
  auto get_from_range(u64 start_idx, u64 max_qnt) const -> std::generator<T>
  {
    // Get vector index
    u32 vec_idx = 0;
    for (u32 i = 0; i < m_qnt_processes; ++i) {
      const u64 vec_size = static_cast<u64>(m_vectors[i].size());
      if (start_idx < vec_size) {
        vec_idx = i;
        break;
      }
      start_idx -= vec_size;
    }

    // Return elements
    while (max_qnt > 0 && vec_idx < m_qnt_processes) {
      const auto& vec = m_vectors[vec_idx];
      while (start_idx < vec.size() && max_qnt > 0) {
        co_yield vec[start_idx];
        --max_qnt;
        ++start_idx;
      }
      start_idx = 0;
      ++vec_idx;
    }
  }
#pragma GCC diagnostic pop

private:
  u32 m_qnt_processes;
  std::vector<std::vector<T>> m_vectors;
};

}  // namespace dict
