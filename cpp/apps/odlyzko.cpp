#include <cstdint>
#include <string_view>

#include "lwe/odlyzko.hpp"

#include <fmt/core.h>

#include "CLI/CLI.hpp"
#include "lwe/lwe.hpp"

auto main(int argc, char* argv[]) -> int
{
  // === Parsing ===
  CLI::App app {"Odlyzko's LWE Attack"};

  // --- Configuration ---
  std::string_view public_path;
  app.add_option(
      "path", public_path, "Path to the LWE instance file (public parameters)");

  std::optional<std::string_view> permutation_path;
  app.add_option("--permutation_path",
                 permutation_path,
                 "Path to the permutation file (optional)");

  bool is_balanced = false;
  app.add_flag("--balanced",
               is_balanced,
               "Indicates if the secret is balanced (default: false)");

  std::optional<double> filter_probability = std::nullopt;
  app
      .add_option("--filter_probability",
                  filter_probability,
                  "Probability for False Positive in filter during the L2 "
                  "query " "(optional)");

  std::optional<std::uint32_t> seed = std::nullopt;
  app.add_option("--seed",
                 seed,
                 "Seed for random number generation to ensure reproducibility "
                 "(optional)");

  // --- Parsing and checking ---
  CLI11_PARSE(app, argc, argv);

  if (public_path.empty()) {
    fmt::print("LWE instance path is required and cannot be empty.\n");
    return EXIT_FAILURE;
  }
  if (filter_probability.has_value()) {
    if (filter_probability.value() < 0.0 || filter_probability.value() > 1.0) {
      fmt::print("Filter probability must be between 0 and 1.\n");
      return EXIT_FAILURE;
    }
  }

  // --- Read parameters and Attack ---
  lwe::lwe_data data = lwe::read(public_path, permutation_path);
  std::optional<std::vector<std::int8_t>> secret =
      lwe::odlyzko::attack(data, is_balanced, filter_probability, seed);

  if (secret.has_value()) {
    fmt::print("Secret recovered successfully:\n");
    for (const auto& val : secret.value()) {
      fmt::print("{} ", static_cast<int>(val));
    }
    fmt::print("\n");
  } else {
    fmt::print("Failed to recover the secret.\n");
  }
}
