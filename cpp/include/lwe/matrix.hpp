/** @file matrix.hpp
 *  @brief Header file for matrix and vector classes with integral types.
 *
 * This file contains the implementation of matrix and vector classes
 * with integral types, including operations such as addition,
 * subtraction under modulo, and multiplication under modulo.
 *
 * @author helcsnewsxd
 * @date 2026-01
 */

#pragma once

#include <stdexcept>
#include <type_traits>
#include <vector>

/** @namespace matrix
 * @brief A namespace containing classes and functions for matrix and vector
 *        operations with integral types.
 */
namespace matrix
{
/**
 * @brief A class representing a mathematical vector with integral types.
 */
template<typename T>
class vector
{
  static_assert(std::is_integral_v<T>,
                "Vector class only supports integral types.");

public:
  /** @brief Default constructor for an empty vector.
   */
  explicit vector() = default;

  /** @brief Constructs a vector with given size, initialized to the specified
   *        value.
   * @param size Size of the vector.
   * @param initial Initial value for all elements in the vector.
   */
  explicit vector(size_t size, const T& initial = T())
      : m_size(size)
      , m_val(size, initial)
  {
  }

  /** @brief Constructs a vector from a std::vector.
   * @param val std::vector representing the vector values.
   */
  explicit vector(const std::vector<T>& val)
      : m_size(val.size())
      , m_val(val)
  {
  }

  /** @brief Returns the size of the vector.
   * @return Size of the vector.
   */
  auto get_size() const -> size_t { return m_size; }

  /** @brief Returns the underlying std::vector.
   * @return Reference to the underlying std::vector.
   */
  auto get_vector() const -> const std::vector<T>& { return m_val; }

  /** @brief Accesses an element of the vector.
   * @param idx Index of the element.
   * @return Reference to the specified element.
   * @throws std::out_of_range if idx is out of bounds.
   */
  auto operator[](size_t idx) const -> const T&
  {
    if (idx >= m_size) {
      throw std::out_of_range("Vector index out of range.");
    }
    return m_val[idx];
  }

  /** @brief Projects the vector to a new size by truncating elements.
   * @param new_size The new size of the vector.
   * @return Resulting vector after projection.
   * @throws std::invalid_argument if the new size is greater than the current
   * size.
   */
  auto projection(size_t new_size) const -> vector<T>
  {
    if (new_size > m_size) {
      throw std::invalid_argument(
          "New size must be less than or equal to current size.");
    }

    std::vector<T> result(new_size, T());

    for (size_t i = 0; i < new_size; ++i) {
      result[i] = m_val[i];
    }

    return vector<T>(result);
  }

  /** @brief Adds another vector to this vector.
   * @param vec The vector to add.
   * @return Resulting vector after addition.
   * @throws std::invalid_argument if the vector sizes do not match.
   */
  auto addition(vector<T> const& vec) const -> vector<T>
  {
    if (m_size != vec.get_size()) {
      throw std::invalid_argument("Vector sizes do not match for addition.");
    }

    std::vector<T> result(m_size, T());

    for (size_t i = 0; i < m_size; ++i) {
      result[i] = m_val[i] + vec[i];
    }

    return vector<T>(result);
  }

  /** @brief Subtracts another vector from this vector under modulo.
   * @param vec The vector to subtract.
   * @param mod The modulo value.
   * @return Resulting vector after subtraction under modulo.
   * @throws std::invalid_argument if the vector sizes do not match.
   */
  auto substract_mod(vector<T> const& vec, T mod) const -> vector<T>
  {
    if (m_size != vec.get_size()) {
      throw std::invalid_argument("Vector sizes do not match for addition.");
    }

    std::vector<T> result(m_size, T());

    for (size_t i = 0; i < m_size; ++i) {
      result[i] = (m_val[i] - vec[i]) % mod;
      if (result[i] < 0) {
        result[i] += mod;
      }
    }

    return vector<T>(result);
  }

private:
  size_t m_size {};
  std::vector<T> m_val;
};

/**
 * @brief A class representing a mathematical matrix with integral types.
 */
template<typename T>
class matrix
{
  static_assert(std::is_integral_v<T>,
                "Matrix class only supports integral types.");

public:
  /** @brief Default constructor for an empty matrix.
   */
  explicit matrix() = default;

  /** @brief Constructs a matrix with given number of rows and columns,
   *        initialized to the specified value.
   * @param rows Number of rows in the matrix.
   * @param cols Number of columns in the matrix.
   * @param initial Initial value for all elements in the matrix.
   * @throws std::invalid_argument if rows or cols is zero.
   */
  explicit matrix(size_t rows, size_t cols, const T& initial = T())
      : m_rows(rows)
      , m_cols(cols)
      , m_val(rows, std::vector<T>(cols, initial))
  {
    if (rows == 0 || cols == 0) {
      throw std::invalid_argument(
          "Matrix dimensions must be greater than zero.");
    }
  }

  /** @brief Constructs a matrix from a 2D vector.
   * @param val 2D vector representing the matrix values.
   * @throws std::invalid_argument if the input vector is empty or has zero
   * columns.
   */
  explicit matrix(const std::vector<std::vector<T>>& val)
      : m_rows(val.size())
      , m_cols(val.empty() ? 0 : val[0].size())
      , m_val(val)
  {
    if (val.empty() || val[0].empty()) {
      throw std::invalid_argument(
          "Matrix dimensions must be greater than zero.");
    }
  }

  /** @brief Returns the number of rows in the matrix.
   * @return Number of rows.
   */
  auto get_rows() const -> size_t { return m_rows; }

  /** @brief Returns the number of columns in the matrix.
   * @return Number of columns.
   */
  auto get_cols() const -> size_t { return m_cols; }

  /** @brief Returns the underlying 2D vector.
   * @return Reference to the underlying 2D vector.
   */
  auto get() const -> const std::vector<std::vector<T>>& { return m_val; }

  /** @brief Accesses an element of the matrix.
   * @param idx1 Row index of the element.
   * @param idx2 Column index of the element.
   * @return Reference to the specified element.
   * @throws std::out_of_range if idx1 or idx2 is out of bounds.
   */
  auto operator[](size_t idx1, size_t idx2) const -> const T&
  {
    if (idx1 >= m_rows || idx2 >= m_cols) {
      throw std::out_of_range("Matrix index out of range.");
    }
    return m_val[idx1][idx2];
  }

  /** @brief Multiplies the matrix with a vector under modulo.
   * @param vec The vector to multiply.
   * @param mod The modulo value.
   * @return Resulting vector after multiplication under modulo.
   * @throws std::invalid_argument if the dimensions do not match for
   * multiplication.
   */
  template<typename U = T>
  auto mul_mod(const vector<U>& vec, T mod) const -> vector<T>
  {
    size_t rows_a = m_rows;
    size_t cols_a = m_cols;
    size_t size_b = vec.get_size();

    if (cols_a != size_b) {
      throw std::invalid_argument(
          "Matrix and vector dimensions do not match for multiplication.");
    }

    std::vector<T> result(rows_a, T());

    for (size_t i = 0; i < rows_a; ++i) {
      for (size_t k = 0; k < cols_a; ++k) {
        result[i] = (result[i] + (m_val[i][k] * vec[k])) % mod;
        if (result[i] < 0) {
          result[i] += mod;
        }
      }
    }

    return vector<T>(result);
  }

private:
  size_t m_rows {};
  size_t m_cols {};
  std::vector<std::vector<T>> m_val;
};
}  // namespace matrix
