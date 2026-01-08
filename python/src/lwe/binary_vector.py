import numpy as np
import numpy.typing as npt
from typing import Tuple

from . import binomial

# === Compression and Decompression ===


def compress(v: npt.NDArray[np.bool_]) -> int:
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


def compress_v2(v: Tuple[bool]) -> int:
    """
    Compress a binary vector into an integer representation.

    Parameters
    ----------
    v: Tuple[bool]
        Vector to compress.

    Returns
    -------
    x: int
        Compressed integer representation of the vector.
    """

    r = 0
    for b in v[::-1]:
        r = (r << 1) + b
    return r


# === Weighted Utilities ===


def ctz(b: int) -> int:
    """
    Trailing Zeros Count.

    Parameters
    ----------
    b: int
        Integer to count trailing zeros.

    Returns
    -------
    c: int
        Trailing zeros count.
    """

    if b == 0:
        return b.bit_length()
    return (b & -b).bit_length() - 1


def next_weighted(b: int) -> int:
    """
    Gosper's Hack to get the next integer with the same weight (number of 1s in binary
    representation).

    Parameters
    ----------
    b: int
        Integer to get the next weighted integer.

    Returns
    -------
    w: int
        Next integer with the same weight.
    """

    # Version that requires CTZ
    # t = b | (b - 1)
    # w = (t + 1) | (((~t & -~t) - 1) >> (ctz(b) + 1))

    if b == 0:
        return -1

    t = (b | (b - 1)) + 1
    w = t | ((((t & -t) // (b & -b)) >> 1) - 1)
    return w


def get_weighted_ith(i: int, n: int, w: int) -> int:
    """
    Get the ith integer with weight w in n bits.

    Parameters
    ----------
    i: int
        Index of the weighted integer to get.
    n: int
        Size in bits.
    w: int
        Weight (number of 1s).

    Returns
    -------
    r: int
        Ith integer with weight w in n bits.
    """

    r = 0
    for pos in range(n):
        if w == 0:
            r = r << (n - pos)
            break

        # Can we put a 1?
        c = binomial.get(n - pos - 1, w)
        if i < c:
            b = 0
        else:
            b = 1
            i -= c
            w -= 1

        r = (r << 1) + b
    return r
