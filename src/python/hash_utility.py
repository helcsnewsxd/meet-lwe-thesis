import itertools
import numpy as np
import numpy.typing as npt
from typing import Iterator


# === Utilities ===
def compress_binary(v: npt.NDArray[np.bool_]) -> int:
    """
    Compress a binary vector into an integer representation.

    Parameters
    ----------
    v: npt.NDArray[np.int8]
        Vector to compress.

    Returns
    -------
    x: int
        Compressed integer representation of the vector.
    """

    return sum(1 << i for i in map(int, np.flatnonzero(v)))


# === Hash functions ===
def listed_half_section(x: npt.NDArray[np.int32], q: np.int32) -> Iterator[int]:
    """
    Hash an integer vector into multiple binary vectors using the
    proposed listed half-section hashing scheme from
    "How to Meet Ternary LWE Keys" paper.

    Parameters
    ----------
    x: npt.NDArray[np.int32]
        Vector to hash.
    q: int
        Modulus value.

    Returns
    -------
    hashes: Iterator[int]
        Iterator over hashed integer representations.

    Hashing Rule
    ------------
    For each position: h(x_i) = [0] if 0 <= x_i < q//2 - 1,
                              = [1] if q//2 <= x_i < q - 1,
                              = [0, 1] if x_i in {q//2 - 1, q - 1}.
    Final hash is the Cartesian product of all h(x_i).
    Results are compressed into integer representations.
    """

    hash_values = [
        [0] if 0 <= xi < q // 2 - 1 else [1] if q // 2 <= xi < q - 1 else [0, 1]
        for xi in x
    ]

    hash_list = itertools.product(*hash_values)
    return map(lambda v: compress_binary(np.array(v, dtype=np.bool_)), hash_list)
