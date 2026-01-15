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
- **spdlog** (≥1.16.0): Logging library
- **gtl** (≥1.2.0): Greg's Template Library (high-performance hash maps and
  sets)
- **cli11** (≥2.6.1): Command-line parsing
- **xxhash** (>=0.8.3): High-speed hashing library
- **OpenMP**: Parallel computing
- **Catch2** (≥3.7.1): Testing framework (only for development mode)

## Building

The `{odlyzko,howgrave_graham,meet_lwe}` executables are always built in both
release and developer modes.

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

### Odlyzko: Arguments

- `path` (required): Path to LWE instance file containing public parameters

### Odlyzko: Options

- `--permutation_path <path>`: Path to permutation file (optional)
- `--balanced`: Flag indicating if the secret is balanced (default: false)
- `--filter_probability <value>`: False positive probability for Bloom filter
  (0.0-1.0, optional)
- `--collision_probability <value>`: Collision probability for dictionary size
  estimation (0.0-1.0, optional)
- `--no_background_cleaning`: If set, disables background memory cleaning thread
  (optional)
- `--seed <value>`: Seed for random number generation to ensure reproducibility
  (optional)
- `--debug`: Enable debug logging for detailed output

### Odlyzko: Example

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

## Running the Howgrave Graham's Attack

The `howgrave_graham` executable implements the attack:

```sh
./build/apps/howgrave_graham <instance_path> --collision_probability <prob> [options]
```

### Howgrave Graham: Arguments

- `path` (required): Path to LWE instance file containing public parameters
- `collision_probability <value>` (required): Collision probability for parallel
  dictionary (0.0-1.0)

### Howgrave Graham: Options

- `--balanced`: Flag indicating if the secret is balanced (default: false)
- `--filter_probability <value>`: False positive probability for Bloom filter
  (0.0-1.0, optional)
- `--no_background_cleaning`: If set, disables background memory cleaning thread
  (optional)
- `--seed <value>`: Seed for random number generation to ensure reproducibility
  (optional)
- `--debug`: Enable debug logging for detailed output

### Howgrave Graham: Example

```sh
# Basic attack
./build/apps/howgrave_graham instances/example.txt --collision_probability 0.5

# Attack with balanced secret and Bloom filter
./build/apps/howgrave_graham instances/example.txt --balanced \
  --filter_probability 0.01 --collision_probability 0.5

# Attack with seed for reproducibility
./build/apps/howgrave_graham instances/example.txt --seed 42 \
  --collision_probability 0.5

# Attack with debug logging
./build/apps/howgrave_graham instances/example.txt --collision_probability 0.5 --debug
```

## Running the Meet-LWE Attack

The `meet_lwe` executable implements the attack:

```sh
./build/apps/meet_lwe <instance_path> --collision_probability <prob> [options]
```

### Meet-LWE: Arguments

- `path` (required): Path to LWE instance file containing public parameters
- `collision_probability <value>` (required): Collision probability for parallel
  dictionary (0.0-1.0)

### Meet-LWE: Options

- `--permutation_path <path>`: Path to permutation file (optional)
- `--balanced`: Flag indicating if the secret is balanced (default: false)
- `--filter_probability <value>`: False positive probability for Bloom filter
  (0.0-1.0, optional)
- `--no_background_cleaning`: If set, disables background memory cleaning thread
  (optional)
- `--seed <value>`: Seed for random number generation to ensure reproducibility
  (optional)
- `--debug`: Enable debug logging for detailed output

### Meet-LWE: Example

```sh
# Basic attack
./build/apps/meet_lwe instances/example.txt --collision_probability 0.5

# Attack with balanced secret and Bloom filter
./build/apps/meet_lwe instances/example.txt --balanced \
  --filter_probability 0.01 --collision_probability 0.5

# Attack with seed for reproducibility
./build/apps/meet_lwe instances/example.txt --seed 42 \
  --collision_probability 0.5

# Attack with debug logging
./build/apps/meet_lwe instances/example.txt --collision_probability 0.5 --debug
```

### Metrics Collection

#### Combinatorial attack - Metrics Script

The `utils/{odlyzko,howgrave_graham,meet_lwe}_metrics.sh` scripts automate
running the corresponding attack on multiple test instances with metrics
collection (runtime, memory usage):

```sh
# Run Odlyzko on unbalanced instances with custom parameters
./utils/odlyzko_metrics.sh --metric_path metrics/results.txt \
  --filter_probability 0.01

# Run Odlyzko on balanced instances
./utils/odlyzko_metrics.sh --metric_path metrics/balanced_results.txt --balanced

# Run Howgrave Graham on unbalanced instances with custom parameters
./utils/howgrave_graham_metrics.sh --metric_path metrics/results.txt \
  --filter_probability 0.01 --collision_probability 0.5

# Run Howgrave Graham on balanced instances
./utils/howgrave_graham_metrics.sh --metric_path metrics/balanced_results.txt \
  --balanced --collision_probability 0.5

# Run Meet-LWE on unbalanced instances with custom parameters
./utils/meet_lwe_metrics.sh --metric_path metrics/results.txt \
  --filter_probability 0.05 --collision_probability 0.5

# Run Meet-LWE on balanced instances
./utils/meet_lwe_metrics.sh --metric_path metrics/balanced_results.txt \
  --balanced --collision_probability 0.5

# Run with seed for reproducibility
./utils/meet_lwe_metrics.sh --metric_path metrics/results.txt \
  --collision_probability 0.5 --seed 12345
```

The scripts validates secret recovery and collects detailed timing and memory
metrics for analysis.

#### Running on SLURM Clusters (Serafín)

The `utils/slurm_metrics.sh` script prepares the build and submits SLURM batch
jobs for running metrics on HPC clusters:

```sh
# Submit Odlyzko jobs (multiple configurations)
./utils/slurm_metrics.sh odlyzko

# Submit Howgrave Graham's jobs (multiple configurations)
./utils/slurm_metrics.sh howgrave_graham

# Submit Meet-LWE jobs (multiple configurations)
./utils/slurm_metrics.sh meet-lwe

# Submit with seed for reproducibility across all jobs
./utils/slurm_metrics.sh meet-lwe --seed 12345

# Submit with debug logging
./utils/slurm_metrics.sh odlyzko --debug
```

This script automatically:

- Sets up Spack environment (loads `time`, `gcc@15.2.0`, `cmake@4.1.2`)
- Configures CMake with `release-optimized` preset
- Builds the project with maximum parallelism
- Submits multiple SLURM jobs with different parameter configurations
  (balanced/unbalanced, various filter and collision probabilities)

Results are stored in `metrics/results/serafin/<algorithm>/` directory.

## Implementation Limitations

### Maximum Dimension (N ≤ 64)

The current implementation has a **hard limit of N ≤ 64** due to the use of
`uint64_t` for representing ternary vector positions in combinatorial attacks.
This affects:

- **Ternary vector compression**: Uses a pair of `uint64_t` to store negative
  and positive positions as bitmasks
- **Binary vector operations**: Gosper's hack for balanced enumeration uses a
  single `uint64_t`
- **Combinatorial enumeration**: All half-vector generation relies on 64-bit
  integer representations

**Fixing this limitation** would require using `std::vector<uint64_t>` instead
of single `uint64_t` values for bitmasks. However, this change was deemed
unnecessary because:

1. Combinatorial attacks grow exponentially with N
2. N > 64 instances are currently computationally infeasible in a reasonable
   time and memory
3. The exponential growth makes such cases impractical for the foreseeable
   future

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
./build/test/howgrave_graham_test
./build/test/meet_lwe_test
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
