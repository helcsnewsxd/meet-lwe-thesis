import os
import logging
import numpy as np
import numpy.typing as npt
from numba import njit
from typing import Tuple


def from_file(
    file: str,
) -> Tuple[int, int, int, npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """
    Read LWE instance public values from file.

    Parameters
    ----------
    file: str
        Input file with LWE public data

    Return
    ------
    (n, q, w, A, b): Tuple[int, int, int, npt.NDArray[np.int32], npt.NDArray[np.int32]]
        LWE public values

    Raises
    ------
    FileNotFoundError:
        If file doesn't exists
    IsADirectoryError:
        If file given isn't file but directory
    """
    logging.info("Reading LWE public parameters...")

    if not os.path.exists(file):
        logging.error("File given doesn't exists")
        raise FileNotFoundError(f"File {file} doesn't exists")
    elif not os.path.isfile(file):
        logging.error("File given isn't a file type. It's a folder")
        raise IsADirectoryError(f"Isn't a file: {file}")

    with open(file, "r") as f:
        n, q, w = [int(x) for x in f.readline().split(" ")]
        f.readline()
        A = np.loadtxt(f, dtype=np.int32, max_rows=n)
        b = np.loadtxt(f, dtype=np.int32, max_rows=n)

    logging.debug(f"Values readed: {n} {q} {w}\n{A}\n{b}\n")
    logging.info("Read process complete.")

    return (n, q, w, A, b)


@njit
def is_ternary(q: int, x: npt.NDArray[np.int32]) -> bool:
    """
    Check if given vector is ternary modulus q (-1, 0, 1 values)

    Parameters
    ----------
    q: int
        Modulus
    x: npt.NDArray[np.int32]
        Vector to check

    Return
    ------
    b: bool
        If x is ternary
    """
    for i in range(x.shape[0]):
        mval = x[i] % q
        if mval != 0 and mval != 1 and mval != q - 1:
            return False
    return True


def check_secret(
    q: int, A: npt.NDArray[np.int32], b: npt.NDArray[np.int32], s: npt.NDArray[np.int32]
) -> bool:
    """
    Check if given possible secret is valid (i.e., LWE error is ternary)

    Parameters
    ----------
    q: int
        LWE modulus
    A: npt.NDArray[np.int32]
        LWE public matrix
    b: npt.NDArray[np.int32]
        LWE public result
    s: npt.NDArray[np.int32]
        Secret guessed

    Return
    ------
    b: bool
        If s is a valid LWE secret for this public parameters
    """
    return is_ternary(q, (A @ s - b) % q)
