# LWE Library

Implementation of combinatorial attacks on the Learning With Errors (LWE)
problem.

This project is part of a computer science thesis at FaMAF, Universidad Nacional
de Córdoba.

## About

This C++ library provides efficient implementations of **combinatorial attacks**
on LWE instances, including Odlyzko's Meet-in-the-Middle, Howgrave-Graham, and
Meet-LWE attacks. These attacks recover the secret vector from a given LWE
instance using dictionary-based approaches and combinatorial techniques.

### Features

- High-performance implementation using C++23
- Support for ternary secrets (values in {-1, 0, 1})
- Balanced and unbalanced secret distributions
- Optional Bloom filter for efficient queries
- OpenMP parallelization for multi-core systems
- Command-line interface for running attacks

## Prerequisites

- **CMake** 3.14 or higher
- **C++23** compatible compiler (GCC 11+, Clang 14+, MSVC 2022+)
- **vcpkg** package manager

### Setting up vcpkg

1. Clone vcpkg if you haven't already:

   ```sh
   git clone https://github.com/microsoft/vcpkg.git
   cd vcpkg
   ./bootstrap-vcpkg.sh  # Linux/macOS
   # or
   ./bootstrap-vcpkg.bat  # Windows
   ```

2. Set the `VCPKG_ROOT` environment variable:

   ```sh
   export VCPKG_ROOT=/path/to/vcpkg  # Add to ~/.bashrc or ~/.zshrc
   ```

## Installing Dependencies

Dependencies are managed via vcpkg and will be automatically installed during
the CMake configuration step. The required dependencies are:

- **fmt** (≥12.1.0): Formatting library
- **gtl** (≥1.2.0): Greg's Template Library (high-performance hash maps and sets)
- **cli11** (≥2.6.1): Command-line parsing
- **OpenMP**: Parallel computing
- **Catch2** (≥3.7.1): Testing framework (only for development mode)

## Building

The `odlyzko` executable is always built in both release and developer modes.

### Standard Build

For a release build optimized for your system:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake
cmake --build build
```

### Developer Build (with tests)

To build with tests enabled:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake \
  -Dlwe_DEVELOPER_MODE=ON -DVCPKG_MANIFEST_FEATURES=test
cmake --build build
```

### Using CMake Presets

The project includes preset configurations:

```sh
# For CI/development (includes tests)
cmake --preset=ci-ubuntu
cmake --build build

# For optimized release (maximum performance)
cmake --preset=release-optimized
cmake --build build/release
```

## Running the Odlyzko Attack

The `odlyzko` executable implements the attack:

```sh
./build/apps/odlyzko <instance_path> [options]
```

### Arguments

- `path` (required): Path to LWE instance file containing public parameters

### Options

- `--permutation_path <path>`: Path to permutation file (optional)
- `--balanced`: Flag indicating if the secret is balanced (default: false)
- `--filter_probability <value>`: False positive probability for Bloom filter
  (0.0-1.0, optional)
- `--seed <value>`: Seed for random number generation to ensure reproducibility
  (optional)
- `--debug`: Enable debug logging for detailed output

### Example

```sh
# Basic attack
./build/apps/odlyzko instances/example.txt

# Attack with balanced secret and Bloom filter
./build/apps/odlyzko instances/example.txt --balanced --filter_probability 0.01

# Attack with seed for reproducibility
./build/apps/odlyzko instances/example.txt --seed 42

# Attack with debug logging
./build/apps/odlyzko instances/example.txt --debug
```

## Running Tests

After building in developer mode, run all tests with:

```sh
# Run all tests
ctest --test-dir build

# Run with verbose output
ctest --test-dir build --verbose

# Run specific test
./build/test/binary_test
./build/test/binomial_test
./build/test/dict_test
./build/test/hash_test
./build/test/matrix_test
./build/test/odlyzko_test
./build/test/ternary_test
```

## Installing

To install the library system-wide:

```sh
cmake --install build
```

See [BUILDING.md](BUILDING.md) for detailed installation instructions.

## Development

For developers working on extending this implementation, see
[HACKING.md](HACKING.md) for additional information about development workflows
and tools.

## Author

Emanuel Nicolás Herrador - FaMAF, Universidad Nacional de Córdoba

## License

This project is licensed under the MIT License - see the [LICENSE](../LICENSE)
file for details.

Copyright (c) 2025 Emanuel Nicolás Herrador
