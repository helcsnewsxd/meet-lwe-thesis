/** @file meet_lwe.cpp
 *
 * @brief Application implementing Meet-LWE attack.
 *
 * This application reads public parameters from a specified file and attempts
 * to recover the secret vector using Meet-LWE attack on LWE
 * instances. The application reads public parameters from a specified file,
 * optionally reads a permutation file, and attempts to recover the secret
 * vector using the provided parameters.
 *
 * @author helcsnewsxd
 * @date 2026-01
 */

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "lwe/meet_lwe.hpp"

#include <fmt/core.h>
#include <spdlog/common.h>
#include <spdlog/spdlog.h>

#include "CLI/CLI.hpp"
#include "lwe/lwe.hpp"

/** @brief Main function for Meet-LWE attack application.
 *
 * This application implements Meet-LWE attack on LWE instances. It
 * reads public parameters from a specified file and attempts to recover the
 * secret vector using the provided parameters.
 *
 * @param argc The number of command-line arguments.
 * @param argv The array of command-line argument strings.
 * @return EXIT_SUCCESS if the attack completes successfully, otherwise
 *         EXIT_FAILURE.
 */
auto main(int argc, char* argv[]) -> int
{
  // === Parsing ===
  CLI::App app {"Meet-LWE Attack"};

  // --- Configuration ---
  std::string_view public_path;
  app.add_option(
      "path", public_path, "Path to the LWE instance file (public parameters)");

  std::optional<std::string_view> permutation_path;
  app.add_option("--permutation_path",
                 permutation_path,
                 "Path to the permutation file (optional)");

  double collision_probability {};
  app.add_option("--collision_probability",
                 collision_probability,
                 "Probability for collision in parallel dictionary")
      ->required();

  std::optional<double> filter_probability = std::nullopt;
  app.add_option("--filter_probability",
                 filter_probability,
                 "Probability for false positives in Bloom filter (optional)");

  bool is_balanced = false;
  app.add_flag("--balanced",
               is_balanced,
               "Indicates if the secret is balanced (default: false)");

  bool no_background_cleaning = false;
  app.add_flag("--no_background_cleaning",
               no_background_cleaning,
               "Indicates whether to disable background cleaning for the "
               "dictionaries (default: enabled)");

  std::optional<std::uint32_t> seed = std::nullopt;
  app.add_option("--seed",
                 seed,
                 "Seed for random number generation to ensure reproducibility "
                 "(optional)");

  bool log_debug = false;
  app.add_flag(
      "--debug", log_debug, "Enable debug logging for detailed output");

  // --- Parsing and checking ---
  CLI11_PARSE(app, argc, argv);

  if (public_path.empty()) {
    // NOLINTNEXTLINE(misc-include-cleaner)
    fmt::print("LWE instance path is required and cannot be empty.\n");
    return EXIT_FAILURE;
  }
  if (collision_probability < 0.0 || collision_probability > 1.0) {
    // NOLINTNEXTLINE(misc-include-cleaner)
    fmt::print("Collision probability must be between 0 and 1.\n");
    return EXIT_FAILURE;
  }
  if (filter_probability.has_value()) {
    const double fp = *filter_probability;
    if (fp < 0.0 || fp > 1.0) {
      // NOLINTNEXTLINE(misc-include-cleaner)
      fmt::print("Filter probability must be between 0 and 1.\n");
      return EXIT_FAILURE;
    }
  }
  if (log_debug) {
    spdlog::set_level(spdlog::level::debug);
    spdlog::set_pattern("[%^%l%$] %v");
  }

  // --- Read parameters and Attack ---
  try {
    const lwe::lwe_data data = lwe::read(public_path, permutation_path);
    std::optional<std::vector<std::int8_t>> secret =
        lwe::meet_lwe::attack(data,
                              collision_probability,
                              filter_probability,
                              is_balanced,
                              !no_background_cleaning,
                              seed);
    if (secret.has_value()) {
      std::string line = "Secret recovered successfully: ";
      for (const auto& val : secret.value()) {
        line += std::to_string(static_cast<int>(val)) + " ";
      }
      // NOLINTNEXTLINE(misc-include-cleaner)
      fmt::print("{}\n", line);
    } else {
      // NOLINTNEXTLINE(misc-include-cleaner)
      fmt::print("Failed to recover the secret.\n");
    }
  } catch (const std::exception& e) {
    // NOLINTNEXTLINE(misc-include-cleaner)
    fmt::print("An error occurred: {}\n", e.what());
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
