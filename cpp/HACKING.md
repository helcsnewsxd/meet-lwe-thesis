# Developer Guide

This guide provides information for developing and extending the LWE library
implementation.

## Developer Mode

Developer mode enables additional build targets useful for development,
including tests, formatting, and code analysis tools. Enable it with
`-Dlwe_DEVELOPER_MODE=ON` and `-DVCPKG_MANIFEST_FEATURES=test` during CMake
configuration.

## CMake Presets

The project uses [CMake presets][1] for common configurations. It's recommended
to have the [latest CMake version][2] installed.

You can create a `CMakeUserPresets.json` file at the project root for custom
development settings:

```json
{
  "version": 2,
  "cmakeMinimumRequired": {
    "major": 3,
    "minor": 14,
    "patch": 0
  },
  "configurePresets": [
    {
      "name": "dev",
      "binaryDir": "${sourceDir}/build/dev",
      "inherits": ["dev-mode", "vcpkg", "ci-<os>"],
      "cacheVariables": {
        "CMAKE_BUILD_TYPE": "Debug"
      }
    }
  ],
  "buildPresets": [
    {
      "name": "dev",
      "configurePreset": "dev",
      "configuration": "Debug"
    }
  ],
  "testPresets": [
    {
      "name": "dev",
      "configurePreset": "dev",
      "configuration": "Debug",
      "output": {
        "outputOnFailure": true
      }
    }
  ]
}
```

Replace `<os>` with `linux`, `darwin` (macOS), or `win64`. See
[`CMakePresets.json`](CMakePresets.json) for available presets.

## Quick Development Workflow

With vcpkg installed and `VCPKG_ROOT` set, configure, build, and test:

```sh
# Using custom preset
cmake --preset=dev
cmake --build --preset=dev
ctest --preset=dev

# Or using provided presets
cmake --preset=ci-ubuntu
cmake --build build -j$(nproc)
ctest --test-dir build -j$(nproc)
```

Compatible editors (VSCode, CLion, Visual Studio) can use these presets for
automatic integration.

## Developer Targets

Invoke these targets with `cmake --build build -t <target>`:

### `coverage`

Processes test coverage output when built with the coverage preset
(`ci-coverage`). Generates HTML report in `build/coverage_html/`.

### `format-check` and `format-fix`

Runs clang-format to check or fix code formatting.

### `spell-check` and `spell-fix`

Runs codespell to check or fix spelling errors in the codebase.

## Project Structure

- `include/lwe/`: Public header files
- `source/`: Implementation files
- `apps/`: Executable applications (combinatorial attacks)
- `test/`: Test files using Catch2
- `cmake/`: CMake configuration files

[1]: https://cmake.org/cmake/help/latest/manual/cmake-presets.7.html
[2]: https://cmake.org/download/
