#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "lwe/lwe.hpp"

#include "lwe/matrix.hpp"

namespace
{

auto check_file(std::string_view path) -> void
{
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error("File not found: " + std::string(path));
  }
  if (!std::filesystem::is_regular_file(path)) {
    throw std::runtime_error("Not a regular file: " + std::string(path));
  }
}

auto read_public_file(std::string_view public_path, lwe::lwe_data& data) -> void
{
  std::ifstream public_file((std::string(public_path)));
  if (!public_file.is_open()) {
    throw std::runtime_error("Failed to open file: "
                             + std::string(public_path));
  }

  public_file >> data.length >> data.weight >> data.mod;
  std::vector<std::vector<i32>> a_values(data.length,
                                         std::vector<i32>(data.length));
  for (u32 i = 0; i < data.length; ++i) {
    for (u32 j = 0; j < data.length; ++j) {
      public_file >> a_values[i][j];
    }
  }
  data.a = matrix::matrix<i32>(a_values);
  std::vector<i32> b_values(data.length);
  for (u32 i = 0; i < data.length; ++i) {
    public_file >> b_values[i];
  }
  data.b = matrix::vector<i32>(b_values);
  public_file.close();
}

auto read_permutation_file(std::string_view permutation_path,
                           lwe::lwe_data& data) -> void
{
  std::ifstream permutation_file((std::string(permutation_path)));
  if (!permutation_file.is_open()) {
    throw std::runtime_error("Failed to open file: "
                             + std::string(permutation_path));
  }

  u32 qnt = 0;
  permutation_file >> qnt;

  data.permutations =
      std::vector<std::vector<u32>>(qnt, std::vector<u32>(data.length));
  for (u32 i = 0; i < qnt; ++i) {
    std::vector<u32> perm(data.length);
    std::vector<bool> used(data.length, false);
    for (u32 j = 0; j < data.length; ++j) {
      permutation_file >> perm[j];
      if (perm[j] >= data.length || used[perm[j]]) {
        throw std::runtime_error("Invalid permutation value");
      }
    }
    data.permutations.value()[i] = perm;
  }
}
}  // namespace

namespace lwe
{

auto read(std::string_view public_path,
          std::optional<std::string_view> permutation_path) -> lwe_data
{
  check_file(public_path);
  if (permutation_path.has_value()) {
    check_file(permutation_path.value());
  }

  lwe_data data;

  // Public file
  read_public_file(public_path, data);

  // Permutation file
  if (permutation_path.has_value()) {
    read_permutation_file(permutation_path.value(), data);
  }

  return data;
}
}  // namespace lwe
