#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "lwe/odlyzko.hpp"

#include <catch2/catch_test_macros.hpp>
#include <fmt/core.h>

#include "lwe/lwe.hpp"

// NOLINTBEGIN

namespace fs = std::filesystem;

namespace
{
struct instance_test
{
  std::string name;
  std::string public_path;
  std::string permutation_path;
  std::string private_path;
  bool is_balanced {};
};

auto find_test_data_dir() -> std::optional<fs::path>
{
  fs::path current = fs::current_path();

  for (int i = 0; i < 5; ++i) {
    fs::path candidate = current / "test" / "lwe_instances";
    if (fs::exists(candidate) && fs::is_directory(candidate)) {
      return candidate;
    }
    if (current == current.parent_path()) {
      break;
    }
    current = current.parent_path();
  }

  return std::nullopt;
}

auto get_test_instances(const std::string& base_path, bool is_balanced)
    -> std::vector<instance_test>
{
  std::vector<instance_test> instances;

  auto test_data_root = find_test_data_dir();
  if (!test_data_root.has_value()) {
    return instances;
  }

  const fs::path instances_path = test_data_root.value() / base_path;

  if (!fs::exists(instances_path) || !fs::is_directory(instances_path)) {
    return instances;
  }

  for (const auto& entry : fs::directory_iterator(instances_path)) {
    if (entry.is_directory()) {
      const std::string instance_name = entry.path().filename().string();
      const fs::path public_file = entry.path() / "0-public.txt";
      const fs::path permutation_file = entry.path() / "0-permutation.txt";
      const fs::path private_file = entry.path() / "0-private.txt";

      if (fs::exists(public_file) && fs::exists(private_file)) {
        instance_test test;
        test.name = instance_name;
        test.public_path = public_file.string();
        test.permutation_path = permutation_file.string();
        test.private_path = private_file.string();
        test.is_balanced = is_balanced;
        instances.push_back(test);
      }
    }
  }

  return instances;
}

auto run_odlyzko_test(const instance_test& test,
                      bool use_permutation,
                      std::optional<double> filter_probability,
                      std::optional<double> collision_probability) -> void
{
  CAPTURE(test.name,
          test.is_balanced,
          use_permutation,
          filter_probability,
          collision_probability);

  lwe::lwe_data data;
  if (use_permutation && fs::exists(test.permutation_path)) {
    data =
        lwe::read(test.public_path, test.permutation_path, test.private_path);
  } else {
    data = lwe::read(test.public_path, std::nullopt, test.private_path);
  }

  auto result = lwe::odlyzko::attack(
      data, test.is_balanced, filter_probability, collision_probability);

  REQUIRE(result.has_value());

  const auto& found_secret = result.value();
  const auto& expected_secret = data.secret;

  REQUIRE(found_secret.size() == expected_secret.get_size());

  for (std::size_t i = 0; i < found_secret.size(); ++i) {
    const i8 found = found_secret[i];
    const i8 expected = expected_secret[i];
    CAPTURE(i, static_cast<int>(found), static_cast<int>(expected));
    REQUIRE(found == expected);
  }
}
}  // namespace

TEST_CASE("Odlyzko Balanced Without Permutation Without Filter Distributed",
          "[odlyzko][balanced][no-permutation][no-filter][distributed]")
{
  auto instances = get_test_instances("balanced",
                                      /*is_balanced=*/true);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/false,
                       /*filter_probability=*/std::nullopt,
                       /*collision_probability=*/std::nullopt);
    }
  }
}

TEST_CASE("Odlyzko Balanced Without Permutation Without Filter Birthday",
          "[odlyzko][balanced][no-permutation][no-filter][birthday]")
{
  auto instances = get_test_instances("balanced",
                                      /*is_balanced=*/true);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/false,
                       /*filter_probability=*/std::nullopt,
                       /*collision_probability=*/0.5);
    }
  }
}

TEST_CASE("Odlyzko Balanced Without Permutation With Filter Distributed",
          "[odlyzko][balanced][no-permutation][filter][distributed]")
{
  auto instances = get_test_instances("balanced",
                                      /*is_balanced=*/true);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/false,
                       /*filter_probability=*/0.05,
                       /*collision_probability=*/std::nullopt);
    }
  }
}

TEST_CASE("Odlyzko Balanced Without Permutation With Filter Birthday",
          "[odlyzko][balanced][no-permutation][filter][birthday]")
{
  auto instances = get_test_instances("balanced",
                                      /*is_balanced=*/true);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/false,
                       /*filter_probability=*/0.05,
                       /*collision_probability=*/0.5);
    }
  }
}

TEST_CASE("Odlyzko Balanced With Permutation Without Filter Distributed",
          "[odlyzko][balanced][permutation][no-filter][distributed]")
{
  auto instances = get_test_instances("balanced",
                                      /*is_balanced=*/true);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/true,
                       /*filter_probability=*/std::nullopt,
                       /*collision_probability=*/std::nullopt);
    }
  }
}

TEST_CASE("Odlyzko Balanced With Permutation Without Filter Birthday",
          "[odlyzko][balanced][permutation][no-filter][birthday]")
{
  auto instances = get_test_instances("balanced",
                                      /*is_balanced=*/true);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/true,
                       /*filter_probability=*/std::nullopt,
                       /*collision_probability=*/0.5);
    }
  }
}

TEST_CASE("Odlyzko Balanced With Permutation With Filter Distributed",
          "[odlyzko][balanced][permutation][filter][distributed]")
{
  auto instances = get_test_instances("balanced",
                                      /*is_balanced=*/true);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/true,
                       /*filter_probability=*/0.05,
                       /*collision_probability=*/std::nullopt);
    }
  }
}

TEST_CASE("Odlyzko Balanced With Permutation With Filter Birthday",
          "[odlyzko][balanced][permutation][filter][birthday]")
{
  auto instances = get_test_instances("balanced",
                                      /*is_balanced=*/true);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/true,
                       /*filter_probability=*/0.05,
                       /*collision_probability=*/0.5);
    }
  }
}

TEST_CASE("Odlyzko Unbalanced Without Permutation Without Filter Distributed",
          "[odlyzko][unbalanced][no-permutation][no-filter][distributed]")
{
  auto instances = get_test_instances("unbalanced",
                                      /*is_balanced=*/false);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/false,
                       /*filter_probability=*/std::nullopt,
                       /*collision_probability=*/std::nullopt);
    }
  }
}

TEST_CASE("Odlyzko Unbalanced Without Permutation Without Filter Birthday",
          "[odlyzko][unbalanced][no-permutation][no-filter][birthday]")
{
  auto instances = get_test_instances("unbalanced",
                                      /*is_balanced=*/false);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/false,
                       /*filter_probability=*/std::nullopt,
                       /*collision_probability=*/0.5);
    }
  }
}

TEST_CASE("Odlyzko Unbalanced Without Permutation With Filter Distributed",
          "[odlyzko][unbalanced][no-permutation][filter][distributed]")
{
  auto instances = get_test_instances("unbalanced",
                                      /*is_balanced=*/false);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/false,
                       /*filter_probability=*/0.05,
                       /*collision_probability=*/std::nullopt);
    }
  }
}

TEST_CASE("Odlyzko Unbalanced Without Permutation With Filter Birthday",
          "[odlyzko][unbalanced][no-permutation][filter][birthday]")
{
  auto instances = get_test_instances("unbalanced",
                                      /*is_balanced=*/false);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/false,
                       /*filter_probability=*/0.05,
                       /*collision_probability=*/0.5);
    }
  }
}

TEST_CASE("Odlyzko Unbalanced With Permutation Without Filter Distributed",
          "[odlyzko][unbalanced][permutation][no-filter][distributed]")
{
  auto instances = get_test_instances("unbalanced",
                                      /*is_balanced=*/false);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/true,
                       /*filter_probability=*/std::nullopt,
                       /*collision_probability=*/std::nullopt);
    }
  }
}

TEST_CASE("Odlyzko Unbalanced With Permutation Without Filter Birthday",
          "[odlyzko][unbalanced][permutation][no-filter][birthday]")
{
  auto instances = get_test_instances("unbalanced",
                                      /*is_balanced=*/false);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/true,
                       /*filter_probability=*/std::nullopt,
                       /*collision_probability=*/0.5);
    }
  }
}

TEST_CASE("Odlyzko Unbalanced With Permutation With Filter Distributed",
          "[odlyzko][unbalanced][permutation][filter][distributed]")
{
  auto instances = get_test_instances("unbalanced",
                                      /*is_balanced=*/false);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/true,
                       /*filter_probability=*/0.05,
                       /*collision_probability=*/std::nullopt);
    }
  }
}

TEST_CASE("Odlyzko Unbalanced With Permutation With Filter Birthday",
          "[odlyzko][unbalanced][permutation][filter][birthday]")
{
  auto instances = get_test_instances("unbalanced",
                                      /*is_balanced=*/false);

  REQUIRE(!instances.empty());

  for (const auto& test : instances) {
    SECTION(fmt::format("Instance: {}", test.name))
    {
      run_odlyzko_test(test,
                       /*use_permutation=*/true,
                       /*filter_probability=*/0.05,
                       /*collision_probability=*/0.5);
    }
  }
}

// NOLINTEND
