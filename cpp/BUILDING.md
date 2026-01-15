# Building with CMake

## Prerequisites

Before building, ensure you have:

- **CMake** 3.14 or higher
- **C++23 compatible compiler**:
  - GCC 11 or newer
  - Clang 14 or newer
  - MSVC 2022 or newer
- **vcpkg** package manager installed and configured

### Setting up vcpkg

vcpkg is required to manage dependencies. If not already installed:

1. **Clone vcpkg**:

   ```sh
   git clone https://github.com/microsoft/vcpkg.git
   cd vcpkg
   ```

2. **Bootstrap vcpkg**:

   ```sh
   # Linux/macOS
   ./bootstrap-vcpkg.sh

   # Windows
   .\bootstrap-vcpkg.bat
   ```

3. **Set environment variable**:

   ```sh
   # Linux/macOS (add to ~/.bashrc or ~/.zshrc for persistence)
   export VCPKG_ROOT=/path/to/vcpkg

   # Windows (PowerShell)
   $env:VCPKG_ROOT="C:\path\to\vcpkg"
   # Or set permanently via System Properties > Environment Variables
   ```

The `VCPKG_ROOT` environment variable must point to your vcpkg installation
directory for CMake to automatically locate and use vcpkg.

## Dependencies

The project uses the following dependencies (automatically installed via vcpkg):

- **fmt** (≥12.1.0): Fast and safe formatting library
- **spdlog** (≥1.16.0): Fast logging library
- **gtl** (≥1.2.0): Greg's Template Library (provides high-performance hash
  maps/sets)
- **cli11** (≥2.6.1): Command-line interface parser
- **xxhash** (>=0.8.3): High-speed hashing library
- **OpenMP**: Parallel computing library
- **Catch2** (≥3.7.1): Modern C++ testing framework (only for
  development/testing)

For the complete dependency specification, see [vcpkg.json](vcpkg.json).

## Build

### Standard Release Build

For a basic release build with a single-configuration generator (Unix
Makefiles):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake
cmake --build build
```

The executables will be located at
`build/apps/{odlyzko,howgrave_graham,meet_lwe}`.

### Developer Build with Tests

To build the project with tests enabled:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake \
  -Dlwe_DEVELOPER_MODE=ON \
  -DVCPKG_MANIFEST_FEATURES=test
cmake --build build
```

This will build the `{odlyzko,howgrave_graham,meet_lwe}` executables and test
executables in `build/test/`.

### Using CMake Presets

The project includes several CMake presets for common configurations:

```sh
# Ubuntu/Linux build with tests and static analysis
cmake --preset=ci-ubuntu
cmake --build build

# High-performance optimized release (native CPU tuning, LTO)
cmake --preset=release-optimized
cmake --build build/release

# Coverage build (for code coverage analysis)
cmake --preset=ci-coverage
cmake --build build/coverage

# Sanitizer build (for memory/undefined behavior detection)
cmake --preset=ci-sanitize
cmake --build build/sanitize
```

### Multi-Configuration Generators

For multi-configuration generators like Visual Studio or Xcode:

```sh
cmake -S . -B build \
  -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
```

### Building with MSVC

Note that MSVC by default is not standards compliant and you need to pass some
flags to make it behave properly. See the `flags-msvc` preset in the
[CMakePresets.json](CMakePresets.json) file for the flags and with what variable
to provide them to CMake during configuration.

### Building on Apple Silicon

CMake supports building on Apple Silicon properly since 3.20.1. Make sure you
have the [latest version][1] installed.

## Running Tests

After building in developer mode with tests enabled, you can run the test suite:

### Run All Tests

```sh
# Run all tests
ctest --test-dir build

# Run with verbose output
ctest --test-dir build --verbose

# Run tests in parallel (faster)
ctest --test-dir build -j $(nproc)
```

### Run Individual Tests

```sh
# Run specific test executables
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

### Run with Catch2 Options

Test executables use Catch2, which provides additional options:

```sh
# List all test cases
./build/test/binomial_test --list-tests

# Run specific test by name
./build/test/binomial_test "Test case name"

# Run with detailed output
./build/test/binomial_test -s
```

## Running the Odlyzko Attack Executable

After building, the `odlyzko` executable will be available:

```sh
# Basic usage
./build/apps/odlyzko <instance_path>

# With options
./build/apps/odlyzko <instance_path> --balanced --filter_probability 0.01 \
    --seed 42 --debug

# With permutation file
./build/apps/odlyzko <instance_path> --permutation_path <perm_path>
```

With command-line options:

- `path`: Path to LWE instance file (required)
- `--permutation_path <path>`: Path to permutation file (optional)
- `--balanced`: Flag for balanced secrets (default: false)
- `--filter_probability <value>`: Bloom filter false positive rate, 0.0-1.0
  (optional)
- `--collision_probability <value>`: Collision probability for parallel
  dictionary, 0.0-1.0 (optional)
- `--no_background_cleaning`: If set, disables background memory cleaning.
- `--seed <value>`: Random seed for reproducibility (optional)
- `--debug`: Enable debug logging for detailed output

## Running the Howgrave Graham's Attack Executable

After building, the `howgrave_graham` executable will be available:

```sh
# Basic usage
./build/apps/howgrave_graham <instance_path> --collision_probability <prob>

# With options
./build/apps/howgrave_graham <instance_path> --balanced \
    --collision_probability 0.5 --seed 42 --debug
```

With command-line options:

- `path`: Path to LWE instance file (required)
- `--collision_probability <value>`: Collision probability for parallel
  dictionary, 0.0-1.0 (required)
- `--balanced`: Flag for balanced secrets (default: false)
- `--filter_probability <value>`: Bloom filter false positive rate, 0.0-1.0
  (optional)
- `--no_background_cleaning`: If set, disables background memory cleaning.
- `--seed <value>`: Random seed for reproducibility (optional)
- `--debug`: Enable debug logging for detailed output

## Running the Meet-LWE Attack Executable

After building, the `meet_lwe` executable will be available:

```sh
# Basic usage
./build/apps/meet_lwe <instance_path> --collision_probability <prob>

# With options
./build/apps/meet_lwe <instance_path> --balanced \
    --collision_probability 0.5 --filter_probability 0.05 --seed 42 --debug

# With permutation file
./build/apps/meet_lwe <instance_path> --permutation_path <perm_path> \
    --collision_probability 0.5
```

With command-line options:

- `path`: Path to LWE instance file (required)
- `--collision_probability <value>`: Collision probability for parallel
  dictionary, 0.0-1.0 (required)
- `--permutation_path <path>`: Path to permutation file (optional)
- `--balanced`: Flag for balanced secrets (default: false)
- `--filter_probability <value>`: Bloom filter false positive rate, 0.0-1.0
  (optional)
- `--no_background_cleaning`: If set, disables background memory cleaning.
- `--seed <value>`: Random seed for reproducibility (optional)
- `--debug`: Enable debug logging for detailed output

## Install

This project doesn't require any special command-line flags to install to keep
things simple. As a prerequisite, the project has to be built with the above
commands already.

The below commands require at least CMake 3.15 to run, because that is the
version in which [Install a Project][2] was added.

Here is the command for installing the release mode artifacts with a
single-configuration generator, like the Unix Makefiles one:

```sh
cmake --install build
```

Here is the command for installing the release mode artifacts with a
multi-configuration generator, like the Visual Studio ones:

```sh
cmake --install build --config Release
```

### CMake package

This project exports a CMake package to be used with the [`find_package`][3]
command of CMake:

- Package name: `lwe`
- Target name: `lwe::lwe`

Example usage:

```cmake
find_package(lwe REQUIRED)
# Declare the imported target as a build requirement using PRIVATE, where
# project_target is a target created in the consuming project
target_link_libraries(
    project_target PRIVATE
    lwe::lwe
)
```

### Note to packagers

The `CMAKE_INSTALL_INCLUDEDIR` is set to a path other than just `include` if the
project is configured as a top level project to avoid indirectly including other
libraries when installed to a common prefix. Please review the
[install-rules.cmake](cmake/install-rules.cmake) file for the full set of
install rules.

[1]: https://cmake.org/download/
[2]: https://cmake.org/cmake/help/latest/manual/cmake.1.html#install-a-project
[3]: https://cmake.org/cmake/help/latest/command/find_package.html
