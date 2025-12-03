import itertools
import more_itertools
import numpy as np
import numpy.typing as npt
from typing import Iterator, Tuple, List


# === Little utils ===
def is_ternary(x: npt.NDArray[np.int32], q: int) -> np.bool:
    """
    Check if the input vector is a ternary vector in the set {-1, 0, 1}.

    Parameters
    ----------
    x: npt.NDArray[np.int32]
        Vector to check.
    q: int
        Modulus value.

    Returns
    -------
    b: np.bool
        Boolean indicating if the vector is ternary.
    """

    return np.all(np.isin(x, [-1, 0, 1, q - 1]))


def compress(v: npt.NDArray[np.int8]) -> Tuple[int, int]:
    """
    Compress a ternary vector into a tuple of two integers representing
    negative and positive positions.

    Parameters
    ----------
    v: npt.NDArray[np.int8]
        Vector to compress.

    Returns
    -------
    pos: Tuple[int, int]
        Positions of negative and positive entries.
    """

    negative_positions = sum(1 << i for i in map(int, np.flatnonzero(v == -1)))
    positive_positions = sum(1 << i for i in map(int, np.flatnonzero(v == 1)))
    return negative_positions, positive_positions


def decompress(rep: Tuple[int, int], n: int) -> npt.NDArray[np.int8]:
    """
    Decompress a tuple of two integers representing negative and positive
    positions into a ternary vector.

    Parameters
    ----------
    rep: Tuple[int, int]
        Compressed representation of the vector.
    n: int
        Vector length.

    Returns
    -------
    v: npt.NDArray[np.int8]
        Vector of shape (n,).
    """

    negative_positions, positive_positions = rep

    v = np.zeros(shape=(n,), dtype=np.int8)
    for i in range(n):
        if negative_positions & (1 << i):
            v[i] = -1
        elif positive_positions & (1 << i):
            v[i] = 1
    return v


# === Get random ternary vector ===
def get_random(
    n: int, w: int, rng: np.random.Generator, is_balanced: bool = False
) -> npt.NDArray[np.int8]:
    """
    Generate a random ternary vector of length `n` with `w` non-zero entries.

    Parameters
    ----------
    n: int
        Vector length.
    w: int
        Vector weight (number of non-zero entries).
    rng: np.random.Generator
        Random number generator instance.
    is_balanced: bool, optional
        If True, the generated vector will have w//2 quantity of -1
        and (w+1)//2 quantity of +1.
        Default is False.

    Returns
    -------
    v: npt.NDArray[np.int8]
        Random ternary vector of shape (n,).
    """

    # 1. Choose w different non-zero positions
    weighted_positions = rng.choice(n, size=w, replace=False)

    # 2. Generate random +/-1 for those positions
    if is_balanced:
        negative_values = rng.choice(w, size=w // 2, replace=False)
        values = np.ones(shape=(w,), dtype=np.int8)
        values[negative_values] = -1
    else:
        values = rng.choice([-1, 1], size=w, replace=True)

    # 3. Create the ternary vector
    v = np.zeros(shape=(n,), dtype=np.int8)
    v[weighted_positions] = values

    return v


# === Get ternary vectors list ===
def get_all(
    n: int, w: int, is_balanced: bool = False
) -> Iterator[npt.NDArray[np.int8]]:
    """
    Generate all ternary vectors of length `n` with `w` non-zero entries.

    Parameters
    ----------
    n: int
        Vector length.
    w: int
        Vector weight (number of non-zero entries).
    is_balanced: bool, optional
        If True, the generated vectors will have w//2 quantity of -1.
        Otherwise, all combinations of -1 and +1 are generated.
        Default is False.

    Returns
    -------
    v: Iterator[npt.NDArray[np.int8]]
        Vector iterator of shape (n,).
    """

    def get_negative_values() -> Iterator[npt.NDArray[np.int8] | Tuple[int, ...]]:
        if is_balanced:
            for idx in map(list, itertools.combinations(range(w), w // 2)):
                v = np.ones(shape=(w,), dtype=np.int8)
                v[idx] = -1
                yield v
        else:
            yield from itertools.product([-1, 1], repeat=w)

    # 1. Choose w different non-zero positions
    for weighted_positions in map(list, itertools.combinations(range(n), w)):
        # 2. Generate all +/-1 combinations for those positions
        for negative_values in map(list, get_negative_values()):
            # 3. Create the ternary vector
            v = np.zeros(shape=(n,), dtype=np.int8)
            v[weighted_positions] = negative_values
            yield v


def get_all_distributed(
    d: int, n: int, w: int, is_balanced: bool = False
) -> List[Iterator[npt.NDArray[np.int8]]]:
    """
    Generate all ternary vectors of length `n` with `w` non-zero entries,
    using distributed computation to split the workload into `d` parts.

    Parameters
    ----------
    d: int
        Workload distribution factor.
    n: int
        Vector length.
    w: int
        Vector weight (number of non-zero entries).
    is_balanced: bool, optional
        If True, the generated vectors will have w//2 quantity of -1.
        Otherwise, all combinations of -1 and +1 are generated.
        Default is False.

    Returns
    -------
    v: List[Iterator[npt.NDArray[np.int8]]]
        List of vector iterators of shape (n,).
    """

    return more_itertools.distribute(d, get_all(n, w, is_balanced))
