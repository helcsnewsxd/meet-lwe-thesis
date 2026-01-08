# LWE Library (Python)

Python implementation of combinatorial attacks on the Learning With Errors (LWE)
problem.

This project is part of a computer science thesis at FaMAF, Universidad Nacional
de Córdoba.

## About

This Python library provides reference implementations of **combinatorial
attacks** on LWE instances, including Odlyzko's Meet-in-the-Middle attack. The
library serves as a prototype and validation tool for the C++ implementation,
offering:

- Clear, readable code for understanding the algorithms
- Multiprocessing support for parallel execution
- Instance generation utilities
- Testing and validation framework

### Features

- Python 3.14+ implementation with type hints
- Support for ternary secrets (values in {-1, 0, 1})
- Balanced and unbalanced secret distributions
- Optional Bloom filter for efficient queries
- Multiprocessing parallelization
- Instance generator for creating test cases
- Comprehensive test suite with pytest

## Prerequisites

- **Python** 3.14 or higher
- **pip** package manager

## Installing Dependencies

### Development Environment

Install the package in editable mode with development dependencies:

```sh
pip install -e ".[dev]"
```

This installs:

- **numpy** (~2.3.0): Numerical computing
- **more_itertools** (~10.8.0): Extended iteration utilities
- **tqdm** (~4.67.0): Progress bars
- **pympler** (~1.1): Memory profiling
- **mmh3** (~5.2.0): MurmurHash3 implementation
- **bitarray** (~3.8.0): Efficient bit array operations
- **pytest** (~9.0.0): Testing framework (dev)
- **pytest-repeat** (~0.9.0): Test repetition (dev)
- **pytest-dependency** (~0.6.0): Test dependencies (dev)

### Production Environment

For running only (without tests):

```sh
pip install .
```

## Module Structure

```
src/lwe/
├── __init__.py              # Package initialization
├── lwe.py                   # LWE instance I/O and utilities
├── odlyzko.py               # Odlyzko attack implementation
├── binary_vector.py         # Binary vector operations
├── ternary_vector.py        # Ternary vector operations
├── binomial.py              # Binomial coefficient utilities
├── dict_utility.py          # Dictionary data structures
└── hash_utility.py          # Hash and Bloom filter utilities
```

## Running the Odlyzko Attack

The library can be used programmatically or via command-line:

```python
from lwe import lwe, odlyzko
import numpy as np

# Read instance
public_data, private_data, _ = lwe.read(
    "instances/example-public.txt",
)

# Run attack
rng = np.random.default_rng(seed=42)

result = odlyzko.attack(
    public_values=public_data,
    is_balanced=False,
    permutations=None,
    filter_prob=0.05,
    rng=rng
)

# Check result
if result is not None:
    print(f"Secret found: {result}")
```

### Parameters

- `public_values`: Tuple of public LWE data (A, b). It contains:
  - `n`: Dimension of the secret vector
  - `w`: Weight (number of non-zero entries)
  - `q`: Modulus
  - `A`: Public matrix (n×n)
  - `b`: Public vector (n)
- `is_balanced`: Boolean indicating balanced secret distribution
- `permutations`: List of index permutations for secret splitting
- `filter_probability`: False positive probability for Bloom filter (0.0-1.0)
- `rng`: NumPy random generator for reproducibility

## Utilities

### Instance Generator

Generate test instances with specific parameters:

```sh
python utils/instance_generator.py \
  instances/generated \
  -n 40 42 44 \
  -wr 0.5 0.75 \
  -q 127 \
  --balanced \
  --qnt_combinations 2 4 \
  --qnt_instances 10 \
  --seed 42
```

**Arguments:**

- `dir`: Output directory for generated instances
- `-n`: List of dimensions to test
- `-wr`: List of weight ratios (w/n)
- `-q`: List of moduli
- `--balanced`: Generate balanced secrets
- `--qnt_combinations`: Quantity of permutations (bad, good)
- `--qnt_instances`: Number of instances per parameter combination
- `--seed`: Seed for reproducibility

### Metrics Collection

The `utils/metric_execute.sh` script runs attacks with metrics collection:

```sh
# For local execution
./utils/metric_execute.sh odlyzko unbalanced 0.0 local 0 0

# For SLURM clusters (Serafín)
sbatch utils/metric_execute.sh odlyzko balanced 0.05 serafin 0 1
```

**Arguments:**

1. Algorithm name (`odlyzko`)
2. Case (`balanced` or `unbalanced`)
3. Filter probability (0.0-1.0)
4. Computer name (for output organization)
5. Full log flag (0 or 1)
6. Slurm flag (0 for local, 1 for SLURM)

## Running Tests

Execute the test suite:

```sh
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/04_odlyzko_test.py
```

Test files follow a numbering convention:

- `00_*`: Utility tests (binomial, dict_utility)
- `01_*`: Vector tests (binary, ternary)
- `02_*`: Hash utility tests
- `03_*`: LWE I/O tests
- `04_*`: Attack implementation tests

## Development Tools

### Code Formatting

The project uses **Ruff** for linting and formatting:

```sh
# Format code
ruff format src/ tests/

# Check for issues
ruff check src/ tests/

# Auto-fix issues
ruff check --fix src/ tests/
```

## Differences from C++ Implementation

This Python version differs from the C++ implementation in:

1. **Performance**: Slower execution, suitable for small-medium instances
2. **Parallelism**: Uses multiprocessing instead of OpenMP (multithreading)
3. **Memory**: Higher memory overhead due to Python objects
4. **Portability**: Easier to install and run on different platforms
5. **Purpose**: Reference implementation and prototyping tool

## Author

Emanuel Nicolás Herrador - FaMAF, Universidad Nacional de Córdoba

## License

This project is licensed under the MIT License - see the [LICENSE](../LICENSE)
file for details.

Copyright (c) 2025 Emanuel Nicolás Herrador
