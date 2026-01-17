#include <cstdint>
#include <random>

#include "lwe/matrix.hpp"

#include <catch2/catch_test_macros.hpp>

using i8 = std::int8_t;
using i32 = std::int32_t;
using u32 = std::uint32_t;

// NOLINTBEGIN

// === Vector Tests ===

TEST_CASE("Vector construction with size", "[matrix][vector][constructor]")
{
  SECTION("Valid construction with default value")
  {
    matrix::vector<i32> vec(5);
    REQUIRE(vec.get_size() == 5);
    for (size_t i = 0; i < 5; ++i) {
      REQUIRE(vec[i] == 0);
    }
  }

  SECTION("Valid construction with initial value")
  {
    matrix::vector<i32> vec(5, 42);
    REQUIRE(vec.get_size() == 5);
    for (size_t i = 0; i < 5; ++i) {
      REQUIRE(vec[i] == 42);
    }
  }

  SECTION("Valid construction with zero size")
  {
    matrix::vector<i32> vec(0);
    REQUIRE(vec.get_size() == 0);
  }
}

TEST_CASE("Vector construction from std::vector",
          "[matrix][vector][constructor]")
{
  SECTION("Valid construction")
  {
    std::vector<i32> data = {1, 2, 3, 4, 5};
    matrix::vector<i32> vec(data);
    REQUIRE(vec.get_size() == 5);
    for (size_t i = 0; i < 5; ++i) {
      REQUIRE(vec[i] == data[i]);
    }
  }

  SECTION("Valid construction with empty vector")
  {
    std::vector<i32> data;
    matrix::vector<i32> vec(data);
    REQUIRE(vec.get_size() == 0);
  }
}

TEST_CASE("Vector element access", "[matrix][vector][access]")
{
  std::vector<i32> data = {10, 20, 30, 40, 50};
  matrix::vector<i32> vec(data);

  SECTION("Valid access")
  {
    REQUIRE(vec[0] == 10);
    REQUIRE(vec[2] == 30);
    REQUIRE(vec[4] == 50);
  }

  SECTION("Invalid access - out of range")
  {
    REQUIRE_THROWS_AS(vec[5], std::out_of_range);
    REQUIRE_THROWS_AS(vec[100], std::out_of_range);
  }
}

TEST_CASE("Vector get_vector", "[matrix][vector][getter]")
{
  std::vector<i32> data = {1, 2, 3};
  matrix::vector<i32> vec(data);

  const auto& result = vec.get_vector();
  REQUIRE(result == data);
}

TEST_CASE("Vector addition", "[matrix][vector][addition]")
{
  SECTION("Basic addition")
  {
    std::vector<i32> data1 = {1, 2, 3};
    std::vector<i32> data2 = {4, 5, 6};
    matrix::vector<i32> vec1(data1);
    matrix::vector<i32> vec2(data2);

    auto result = vec1.addition(vec2);
    REQUIRE(result.get_size() == 3);
    REQUIRE(result[0] == 5);
    REQUIRE(result[1] == 7);
    REQUIRE(result[2] == 9);
  }

  SECTION("Addition with negative values")
  {
    std::vector<i32> data1 = {10, -5, 8};
    std::vector<i32> data2 = {-3, 15, -2};
    matrix::vector<i32> vec1(data1);
    matrix::vector<i32> vec2(data2);

    auto result = vec1.addition(vec2);
    REQUIRE(result.get_size() == 3);
    REQUIRE(result[0] == 7);
    REQUIRE(result[1] == 10);
    REQUIRE(result[2] == 6);
  }

  SECTION("Addition with zero vector")
  {
    std::vector<i32> data1 = {5, 10, 15};
    std::vector<i32> data2 = {0, 0, 0};
    matrix::vector<i32> vec1(data1);
    matrix::vector<i32> vec2(data2);

    auto result = vec1.addition(vec2);
    REQUIRE(result.get_size() == 3);
    REQUIRE(result[0] == 5);
    REQUIRE(result[1] == 10);
    REQUIRE(result[2] == 15);
  }

  SECTION("Addition with empty vectors")
  {
    matrix::vector<i32> vec1(0);
    matrix::vector<i32> vec2(0);

    auto result = vec1.addition(vec2);
    REQUIRE(result.get_size() == 0);
  }

  SECTION("Mismatched sizes")
  {
    std::vector<i32> data1 = {1, 2, 3};
    std::vector<i32> data2 = {1, 2};
    matrix::vector<i32> vec1(data1);
    matrix::vector<i32> vec2(data2);

    REQUIRE_THROWS_AS(vec1.addition(vec2), std::invalid_argument);
  }
}

TEST_CASE("Vector addition random", "[matrix][vector][addition][random]")
{
  const u32 test_cases = 100;
  const u32 max_size = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_size(0, max_size);
  std::uniform_int_distribution<i32> dist_value(-100, 100);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 size = dist_size(rng);

    std::vector<i32> data1(size);
    std::vector<i32> data2(size);

    for (u32 i = 0; i < size; i++) {
      data1[i] = dist_value(rng);
      data2[i] = dist_value(rng);
    }

    matrix::vector<i32> vec1(data1);
    matrix::vector<i32> vec2(data2);

    auto result = vec1.addition(vec2);

    REQUIRE(result.get_size() == size);
    for (u32 i = 0; i < size; i++) {
      REQUIRE(result[i] == data1[i] + data2[i]);
    }
  }
}

TEST_CASE("Vector projection", "[matrix][vector][projection]")
{
  SECTION("Basic projection to smaller size")
  {
    std::vector<i32> data = {1, 2, 3, 4, 5};
    matrix::vector<i32> vec(data);

    auto result = vec.projection(3);
    REQUIRE(result.get_size() == 3);
    REQUIRE(result[0] == 1);
    REQUIRE(result[1] == 2);
    REQUIRE(result[2] == 3);
  }

  SECTION("Projection to same size")
  {
    std::vector<i32> data = {10, 20, 30};
    matrix::vector<i32> vec(data);

    auto result = vec.projection(3);
    REQUIRE(result.get_size() == 3);
    REQUIRE(result[0] == 10);
    REQUIRE(result[1] == 20);
    REQUIRE(result[2] == 30);
  }

  SECTION("Projection to size 1")
  {
    std::vector<i32> data = {7, 8, 9, 10};
    matrix::vector<i32> vec(data);

    auto result = vec.projection(1);
    REQUIRE(result.get_size() == 1);
    REQUIRE(result[0] == 7);
  }

  SECTION("Projection to zero size")
  {
    std::vector<i32> data = {1, 2, 3};
    matrix::vector<i32> vec(data);

    auto result = vec.projection(0);
    REQUIRE(result.get_size() == 0);
  }

  SECTION("Invalid projection to larger size")
  {
    std::vector<i32> data = {1, 2, 3};
    matrix::vector<i32> vec(data);

    REQUIRE_THROWS_AS(vec.projection(5), std::invalid_argument);
  }
}

TEST_CASE("Vector projection random", "[matrix][vector][projection][random]")
{
  const u32 test_cases = 100;
  const u32 max_size = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_size(0, max_size);
  std::uniform_int_distribution<i32> dist_value(-100, 100);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 size = dist_size(rng);
    u32 new_size = size > 0 ? std::uniform_int_distribution<u32>(0, size)(rng) : 0;

    std::vector<i32> data(size);
    for (u32 i = 0; i < size; i++) {
      data[i] = dist_value(rng);
    }

    matrix::vector<i32> vec(data);
    auto result = vec.projection(new_size);

    REQUIRE(result.get_size() == new_size);
    for (u32 i = 0; i < new_size; i++) {
      REQUIRE(result[i] == data[i]);
    }
  }
}

TEST_CASE("Vector substract_mod", "[matrix][vector][substract_mod]")
{
  SECTION("Basic subtraction with mod")
  {
    std::vector<i32> data1 = {10, 20, 30};
    std::vector<i32> data2 = {3, 7, 12};
    matrix::vector<i32> vec1(data1);
    matrix::vector<i32> vec2(data2);

    auto result = vec1.substract_mod(vec2, 11);
    REQUIRE(result.get_size() == 3);
    REQUIRE(result[0] == 7);   // (10 - 3) % 11 = 7
    REQUIRE(result[1] == 2);   // (20 - 7) % 11 = 13 % 11 = 2
    REQUIRE(result[2] == 7);   // (30 - 12) % 11 = 18 % 11 = 7
  }

  SECTION("Subtraction resulting in negative values")
  {
    std::vector<i32> data1 = {5, 10, 15};
    std::vector<i32> data2 = {8, 12, 20};
    matrix::vector<i32> vec1(data1);
    matrix::vector<i32> vec2(data2);

    auto result = vec1.substract_mod(vec2, 7);
    REQUIRE(result.get_size() == 3);
    REQUIRE(result[0] == 4);   // (5 - 8) % 7 = -3 -> 4
    REQUIRE(result[1] == 5);   // (10 - 12) % 7 = -2 -> 5
    REQUIRE(result[2] == 2);   // (15 - 20) % 7 = -5 -> 2
  }

  SECTION("Subtraction with empty vectors")
  {
    matrix::vector<i32> vec1(0);
    matrix::vector<i32> vec2(0);

    auto result = vec1.substract_mod(vec2, 7);
    REQUIRE(result.get_size() == 0);
  }

  SECTION("Mismatched sizes")
  {
    std::vector<i32> data1 = {1, 2, 3};
    std::vector<i32> data2 = {1, 2};
    matrix::vector<i32> vec1(data1);
    matrix::vector<i32> vec2(data2);

    REQUIRE_THROWS_AS(vec1.substract_mod(vec2, 7), std::invalid_argument);
  }
}

TEST_CASE("Vector substract_mod random", "[matrix][vector][substract_mod][random]")
{
  const u32 test_cases = 100;
  const u32 max_size = 50;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_size(0, max_size);
  std::uniform_int_distribution<i32> dist_value(-100, 100);
  std::uniform_int_distribution<i32> dist_mod(2, 100);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 size = dist_size(rng);
    i32 mod = dist_mod(rng);

    std::vector<i32> data1(size);
    std::vector<i32> data2(size);

    for (u32 i = 0; i < size; i++) {
      data1[i] = dist_value(rng);
      data2[i] = dist_value(rng);
    }

    matrix::vector<i32> vec1(data1);
    matrix::vector<i32> vec2(data2);

    auto result = vec1.substract_mod(vec2, mod);

    REQUIRE(result.get_size() == size);
    for (u32 i = 0; i < size; i++) {
      i32 expected = (data1[i] - data2[i]) % mod;
      if (expected < 0) {
        expected += mod;
      }
      REQUIRE(result[i] == expected);
    }
  }
}

// === Matrix Tests ===

TEST_CASE("Matrix construction with dimensions", "[matrix][constructor]")
{
  SECTION("Valid construction with default value")
  {
    matrix::matrix<i32> mat(3, 4);
    REQUIRE(mat.get_rows() == 3);
    REQUIRE(mat.get_cols() == 4);
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 4; ++j) {
        REQUIRE(mat.operator[](i, j) == 0);
      }
    }
  }

  SECTION("Valid construction with initial value")
  {
    matrix::matrix<i32> mat(3, 4, 7);
    REQUIRE(mat.get_rows() == 3);
    REQUIRE(mat.get_cols() == 4);
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 4; ++j) {
        REQUIRE(mat.operator[](i, j) == 7);
      }
    }
  }

  SECTION("Invalid construction with zero rows")
  {
    REQUIRE_THROWS_AS(matrix::matrix<i32>(0, 4), std::invalid_argument);
  }

  SECTION("Invalid construction with zero cols")
  {
    REQUIRE_THROWS_AS(matrix::matrix<i32>(3, 0), std::invalid_argument);
  }

  SECTION("Invalid construction with both zero")
  {
    REQUIRE_THROWS_AS(matrix::matrix<i32>(0, 0), std::invalid_argument);
  }
}

TEST_CASE("Matrix construction from 2D vector", "[matrix][constructor]")
{
  SECTION("Valid construction")
  {
    std::vector<std::vector<i32>> data = {{1, 2, 3}, {4, 5, 6}};
    matrix::matrix<i32> mat(data);
    REQUIRE(mat.get_rows() == 2);
    REQUIRE(mat.get_cols() == 3);
    REQUIRE(mat.operator[](0, 0) == 1);
    REQUIRE(mat.operator[](0, 2) == 3);
    REQUIRE(mat.operator[](1, 1) == 5);
  }

  SECTION("Invalid construction with empty vector")
  {
    std::vector<std::vector<i32>> data;
    REQUIRE_THROWS_AS(matrix::matrix<i32>(data), std::invalid_argument);
  }

  SECTION("Invalid construction with empty inner vector")
  {
    std::vector<std::vector<i32>> data = {{}};
    REQUIRE_THROWS_AS(matrix::matrix<i32>(data), std::invalid_argument);
  }
}

TEST_CASE("Matrix element access", "[matrix][access]")
{
  std::vector<std::vector<i32>> data = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
  matrix::matrix<i32> mat(data);

  SECTION("Valid access")
  {
    REQUIRE(mat.operator[](0, 0) == 1);
    REQUIRE(mat.operator[](0, 2) == 3);
    REQUIRE(mat.operator[](1, 1) == 5);
    REQUIRE(mat.operator[](2, 2) == 9);
  }

  SECTION("Invalid access - row out of range")
  {
    REQUIRE_THROWS_AS(mat.operator[](3, 0), std::out_of_range);
    REQUIRE_THROWS_AS(mat.operator[](100, 0), std::out_of_range);
  }

  SECTION("Invalid access - col out of range")
  {
    REQUIRE_THROWS_AS(mat.operator[](0, 3), std::out_of_range);
    REQUIRE_THROWS_AS(mat.operator[](0, 100), std::out_of_range);
  }

  SECTION("Invalid access - both out of range")
  {
    REQUIRE_THROWS_AS(mat.operator[](3, 3), std::out_of_range);
  }
}

TEST_CASE("Matrix get", "[matrix][getter]")
{
  std::vector<std::vector<i32>> data = {{1, 2}, {3, 4}};
  matrix::matrix<i32> mat(data);

  const auto& result = mat.get();
  REQUIRE(result == data);
}

// === Matrix-Vector Multiplication Tests ===

TEST_CASE("Matrix mul_mod with i32 vector", "[matrix][mul_mod][i32]")
{
  SECTION("Basic multiplication")
  {
    std::vector<std::vector<i32>> mat_data = {{1, 2, 3}, {4, 5, 6}};
    std::vector<i32> vec_data = {1, 2, 3};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i32> vec(vec_data);

    auto result = mat.mul_mod(vec, 11);
    REQUIRE(result.get_size() == 2);
    REQUIRE(result[0] == 3);   // (1*1 + 2*2 + 3*3) % 11 = 14 % 11 = 3
    REQUIRE(result[1] == 10);  // (4*1 + 5*2 + 6*3) % 11 = 32 % 11 = 10
  }

  SECTION("Identity matrix multiplication")
  {
    std::vector<std::vector<i32>> mat_data = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    std::vector<i32> vec_data = {5, 7, 9};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i32> vec(vec_data);

    auto result = mat.mul_mod(vec, 13);
    REQUIRE(result.get_size() == 3);
    REQUIRE(result[0] == 5);
    REQUIRE(result[1] == 7);
    REQUIRE(result[2] == 9);
  }

  SECTION("Zero matrix multiplication")
  {
    std::vector<std::vector<i32>> mat_data = {{0, 0}, {0, 0}};
    std::vector<i32> vec_data = {5, 7};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i32> vec(vec_data);

    auto result = mat.mul_mod(vec, 11);
    REQUIRE(result.get_size() == 2);
    REQUIRE(result[0] == 0);
    REQUIRE(result[1] == 0);
  }

  SECTION("Mismatched dimensions")
  {
    std::vector<std::vector<i32>> mat_data = {{1, 2, 3}, {4, 5, 6}};
    std::vector<i32> vec_data = {1, 2};  // Only 2 elements, but matrix has 3 cols

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i32> vec(vec_data);

    REQUIRE_THROWS_AS(mat.mul_mod(vec, 11), std::invalid_argument);
  }
}

TEST_CASE("Matrix mul_mod with i8 vector", "[matrix][mul_mod][i8]")
{
  SECTION("Basic multiplication i32 matrix with i8 vector")
  {
    std::vector<std::vector<i32>> mat_data = {{2, 3, 5}, {7, 11, 13}};
    std::vector<i8> vec_data = {1, -1, 1};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i8> vec(vec_data);

    auto result = mat.mul_mod(vec, 17);
    REQUIRE(result.get_size() == 2);
    REQUIRE(result[0] == 4);   // (2*1 + 3*(-1) + 5*1) % 17 = 4 % 17 = 4
    REQUIRE(result[1] == 9);   // (7*1 + 11*(-1) + 13*1) % 17 = 9 % 17 = 9
  }

  SECTION("Negative results with modulo")
  {
    std::vector<std::vector<i32>> mat_data = {{1, 2}, {3, 4}};
    std::vector<i8> vec_data = {-1, -1};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i8> vec(vec_data);

    auto result = mat.mul_mod(vec, 5);
    REQUIRE(result.get_size() == 2);
    REQUIRE(result[0] == 2);   // (1*(-1) + 2*(-1)) % 5 = -3 % 5 -> 2
    REQUIRE(result[1] == 3);   // (3*(-1) + 4*(-1)) % 5 = -7 % 5 -> 3
  }

  SECTION("Ternary vector {-1, 0, 1}")
  {
    std::vector<std::vector<i32>> mat_data = {{5, 10, 15}, {20, 25, 30}};
    std::vector<i8> vec_data = {-1, 0, 1};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i8> vec(vec_data);

    auto result = mat.mul_mod(vec, 23);
    REQUIRE(result.get_size() == 2);
    REQUIRE(result[0] == 10);  // (5*(-1) + 10*0 + 15*1) % 23 = 10
    REQUIRE(result[1] == 10);  // (20*(-1) + 25*0 + 30*1) % 23 = 10
  }

  SECTION("Mismatched dimensions")
  {
    std::vector<std::vector<i32>> mat_data = {{1, 2, 3}};
    std::vector<i8> vec_data = {1, 1};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i8> vec(vec_data);

    REQUIRE_THROWS_AS(mat.mul_mod(vec, 11), std::invalid_argument);
  }
}

TEST_CASE("Matrix mul_mod random i32", "[matrix][mul_mod][i32][random]")
{
  const u32 test_cases = 100;
  const u32 max_rows = 20;
  const u32 max_cols = 20;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_rows(1, max_rows);
  std::uniform_int_distribution<u32> dist_cols(1, max_cols);
  std::uniform_int_distribution<i32> dist_value(-50, 50);
  std::uniform_int_distribution<i32> dist_mod(2, 100);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 rows = dist_rows(rng);
    u32 cols = dist_cols(rng);
    i32 mod = dist_mod(rng);

    std::vector<std::vector<i32>> mat_data(rows, std::vector<i32>(cols));
    std::vector<i32> vec_data(cols);

    for (u32 i = 0; i < rows; i++) {
      for (u32 j = 0; j < cols; j++) {
        mat_data[i][j] = dist_value(rng);
      }
    }

    for (u32 j = 0; j < cols; j++) {
      vec_data[j] = dist_value(rng);
    }

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i32> vec(vec_data);

    auto result = mat.mul_mod(vec, mod);

    REQUIRE(result.get_size() == rows);
    for (u32 i = 0; i < rows; i++) {
      i32 expected = 0;
      for (u32 j = 0; j < cols; j++) {
        expected = (expected + (mat_data[i][j] * vec_data[j])) % mod;
        if (expected < 0) {
          expected += mod;
        }
      }
      REQUIRE(result[i] == expected);
    }
  }
}

TEST_CASE("Matrix mul_mod random i32 with i8 vector",
          "[matrix][mul_mod][i32][i8][random]")
{
  const u32 test_cases = 100;
  const u32 max_rows = 20;
  const u32 max_cols = 20;

  std::mt19937 rng(std::random_device {}());
  std::uniform_int_distribution<u32> dist_rows(1, max_rows);
  std::uniform_int_distribution<u32> dist_cols(1, max_cols);
  std::uniform_int_distribution<i32> dist_mat_value(-50, 50);
  std::uniform_int_distribution<i8> dist_vec_value(-1, 1);  // Ternary
  std::uniform_int_distribution<i32> dist_mod(2, 100);

  for (u32 _ = 0; _ < test_cases; _++) {
    u32 rows = dist_rows(rng);
    u32 cols = dist_cols(rng);
    i32 mod = dist_mod(rng);

    std::vector<std::vector<i32>> mat_data(rows, std::vector<i32>(cols));
    std::vector<i8> vec_data(cols);

    for (u32 i = 0; i < rows; i++) {
      for (u32 j = 0; j < cols; j++) {
        mat_data[i][j] = dist_mat_value(rng);
      }
    }

    for (u32 j = 0; j < cols; j++) {
      vec_data[j] = dist_vec_value(rng);
    }

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i8> vec(vec_data);

    auto result = mat.mul_mod(vec, mod);

    REQUIRE(result.get_size() == rows);
    for (u32 i = 0; i < rows; i++) {
      i32 expected = 0;
      for (u32 j = 0; j < cols; j++) {
        expected = (expected + (mat_data[i][j] * vec_data[j])) % mod;
        if (expected < 0) {
          expected += mod;
        }
      }
      REQUIRE(result[i] == expected);
    }
  }
}

TEST_CASE("Matrix mul_mod large values", "[matrix][mul_mod][large]")
{
  SECTION("Large matrix values with i32 vector")
  {
    std::vector<std::vector<i32>> mat_data = {
        {1000, 2000, 3000}, {4000, 5000, 6000}};
    std::vector<i32> vec_data = {100, 200, 300};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i32> vec(vec_data);

    auto result = mat.mul_mod(vec, 997);  // Large prime
    REQUIRE(result.get_size() == 2);

    i32 expected1 = (1000 * 100 + 2000 * 200 + 3000 * 300) % 997;
    if (expected1 < 0)
      expected1 += 997;
    i32 expected2 = (4000 * 100 + 5000 * 200 + 6000 * 300) % 997;
    if (expected2 < 0)
      expected2 += 997;

    REQUIRE(result[0] == expected1);
    REQUIRE(result[1] == expected2);
  }

  SECTION("Large matrix values with i8 vector")
  {
    std::vector<std::vector<i32>> mat_data = {
        {5000, 10000, 15000}, {20000, 25000, 30000}};
    std::vector<i8> vec_data = {1, -1, 1};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i8> vec(vec_data);

    auto result = mat.mul_mod(vec, 1009);  // Large prime
    REQUIRE(result.get_size() == 2);

    i32 expected1 = (5000 * 1 + 10000 * (-1) + 15000 * 1) % 1009;
    if (expected1 < 0)
      expected1 += 1009;
    i32 expected2 = (20000 * 1 + 25000 * (-1) + 30000 * 1) % 1009;
    if (expected2 < 0)
      expected2 += 1009;

    REQUIRE(result[0] == expected1);
    REQUIRE(result[1] == expected2);
  }
}

TEST_CASE("Matrix single row/column", "[matrix][mul_mod][edge]")
{
  SECTION("Single row matrix with i32 vector")
  {
    std::vector<std::vector<i32>> mat_data = {{1, 2, 3, 4, 5}};
    std::vector<i32> vec_data = {5, 4, 3, 2, 1};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i32> vec(vec_data);

    auto result = mat.mul_mod(vec, 13);
    REQUIRE(result.get_size() == 1);
    REQUIRE(result[0] == 9);  // (1*5 + 2*4 + 3*3 + 4*2 + 5*1) % 13 = 35 % 13 = 9
  }

  SECTION("Single column matrix with i8 vector")
  {
    std::vector<std::vector<i32>> mat_data = {{5}, {10}, {15}};
    std::vector<i8> vec_data = {-1};

    matrix::matrix<i32> mat(mat_data);
    matrix::vector<i8> vec(vec_data);

    auto result = mat.mul_mod(vec, 7);
    REQUIRE(result.get_size() == 3);
    REQUIRE(result[0] == 2);   // (5 * -1) % 7 = -5 -> 2
    REQUIRE(result[1] == 4);   // (10 * -1) % 7 = -10 -> 4
    REQUIRE(result[2] == 6);   // (15 * -1) % 7 = -15 -> 6
  }
}

// NOLINTEND
