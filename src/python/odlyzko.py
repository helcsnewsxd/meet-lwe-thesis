import math
import time
import logging
import argparse
import itertools
import numpy as np
import numpy.typing as npt
import multiprocessing as mp
from typing import Tuple

import lwe
import dict_utility
import hash_utility
import ternary_vector

GLOBAL_WORKER = {}


def init_worker(
    n: int,
    w: int,
    q: np.int32,
    A: npt.NDArray[np.int32],
    Ai: Tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    b: npt.NDArray[np.int32],
    is_balanced: bool,
    range_size: int,
    L1: dict_utility.DistributedDict | None = None,
) -> None:
    """
    Initialize global variables for worker processes.

    Parameters
    ----------
    n: int
        Value of n (dimension of the secret).
    w: int
        Secret vector weight (quantity of non-zero entries).
    q: np.int32
        Modulus.
    A: npt.NDArray[np.int32]
        Public matrix A.
    Ai: Tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]
        Each half of the public matrix A.
    b: npt.NDArray[np.int32]
        Result vector b.
    is_balanced: bool
        Indicates if the secret is balanced.
    range_size: int
        Batch size for each worker's iterator.
    L1: dict_utility.DistributedDict | None, optional
        List L1 for checking guesses (only for the second phase).
        Default is None.

    Returns
    -------
    None
    """

    GLOBAL_WORKER["n"] = n
    GLOBAL_WORKER["w"] = w
    GLOBAL_WORKER["q"] = q
    GLOBAL_WORKER["A"] = A
    GLOBAL_WORKER["Ai"] = Ai
    GLOBAL_WORKER["b"] = b
    GLOBAL_WORKER["is_balanced"] = is_balanced
    GLOBAL_WORKER["range_size"] = range_size
    GLOBAL_WORKER["L1"] = L1


def construct_L1(i: int) -> dict_utility.IntListDict:
    """
    List L1 construction for the Odlyzko attack.

    Parameters
    ----------
    i: int
        CPU index (indicates which iterator to use).

    Returns
    -------
    dict: dict_utility.IntListDict
        Sublist of L1 constructed by this worker.
    """

    n = GLOBAL_WORKER["n"]
    w = GLOBAL_WORKER["w"]
    q = GLOBAL_WORKER["q"]
    Ai0 = GLOBAL_WORKER["Ai"][0]
    is_balanced = GLOBAL_WORKER["is_balanced"]
    range_size = GLOBAL_WORKER["range_size"]

    my_dict = dict_utility.IntListDict()
    for s in ternary_vector.get_from_range(
        n // 2,
        w // 2,
        (w // 2) // 2 if is_balanced else None,
        i * range_size,
        range_size,
    ):
        for h in hash_utility.listed_half_section((Ai0 @ s) % q, q):
            my_dict.append(h, ternary_vector.compress(s))

    return my_dict


def check_half_guess(i: int) -> npt.NDArray[np.int8] | None:
    """
    Half-secret guessing and checking against L1 for the Odlyzko attack.

    Parameters
    ----------
    i: int
        CPU index (indicates which iterator to use).

    Returns
    -------
    secret: npt.NDArray[np.int8] | None
        Secret vector if found, otherwise None.
    """

    n = GLOBAL_WORKER["n"]
    w = GLOBAL_WORKER["w"]
    q = GLOBAL_WORKER["q"]
    b = GLOBAL_WORKER["b"]
    A = GLOBAL_WORKER["A"]
    Ai1 = GLOBAL_WORKER["Ai"][1]
    range_size = GLOBAL_WORKER["range_size"]
    is_balanced = GLOBAL_WORKER["is_balanced"]
    L1 = GLOBAL_WORKER["L1"]

    for s2 in ternary_vector.get_from_range(
        (n + 1) // 2,
        (w + 1) // 2,
        (w // 2 + 1) // 2 if is_balanced else None,
        i * range_size,
        range_size,
    ):
        for h in hash_utility.listed_half_section((b - Ai1 @ s2) % q, q):
            for rep_s1 in L1.query_lazy(h):
                s1 = ternary_vector.decompress(rep_s1, n // 2)
                s = np.concatenate((s1, s2))
                if lwe.is_valid_secret(A, b, s, q):
                    return s
    return None


def get_secret(
    n: int,
    w: int,
    q: np.int32,
    A: npt.NDArray[np.int32],
    Ai: Tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    b: npt.NDArray[np.int32],
    is_balanced: bool = False,
) -> npt.NDArray[np.int8] | None:
    """
    Solve LWE instance using the Odlyzko attack, for a given ordering of columns.

    Parameters
    ----------
    n: int
        Value of n (dimension of the secret).
    w: int
        Weight of the secret vector (quantity of non-zero entries).
    q: np.int32
        Modulus.
    A: npt.NDArray[np.int32]
        Public matrix A.
    Ai: Tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]
        Each half of the public matrix A.
    b: npt.NDArray[np.int32]
        Result vector b.
    is_balanced: bool, optional
        Indicates if the secret is balanced (default is False).

    Returns
    -------
    secret: npt.NDArray[np.int8] | None
        Secret vector if found, otherwise None.
    """

    cpu_count = mp.cpu_count()

    # Construct list L1
    L1 = dict_utility.DistributedDict()
    L1_size = math.comb(n // 2, w // 2) * (
        math.comb(w // 2, (w // 2) // 2) if is_balanced else 2 ** (w // 2)
    )
    L1_range_size = (L1_size + cpu_count - 1) // cpu_count
    with mp.Pool(
        cpu_count,
        initializer=init_worker,
        initargs=(n, w, q, A, Ai, b, is_balanced, L1_range_size),
    ) as pool:
        start = time.time()
        for d in pool.imap_unordered(construct_L1, range(cpu_count), chunksize=1):
            L1.append(d)
        elapsed = time.time() - start
        logging.info(f"L1 constructed in {elapsed:.2f} seconds")

    # Check L2 against L1
    realS = None
    L2_size = math.comb((n + 1) // 2, (w + 1) // 2) * (
        math.comb((w + 1) // 2, (w // 2 + 1) // 2)
        if is_balanced
        else 2 ** ((w + 1) // 2)
    )
    L2_range_size = (L2_size + cpu_count - 1) // cpu_count
    with mp.Pool(
        cpu_count,
        initializer=init_worker,
        initargs=(n, w, q, A, Ai, b, is_balanced, L2_range_size, L1),
    ) as pool:
        start = time.time()
        for s in pool.imap_unordered(check_half_guess, range(cpu_count), chunksize=1):
            if s is not None:
                realS = s
                pool.terminate()
                break
        elapsed = time.time() - start
        logging.info(f"L2 checked in {elapsed:.2f} seconds")

        pool.close()
        pool.join()

    return realS


def attack(
    public_values: Tuple[
        int, int, np.int32, npt.NDArray[np.int32], npt.NDArray[np.int32]
    ],
    is_balanced: bool = False,
    permutations: npt.NDArray[np.intp] | None = None,
) -> npt.NDArray[np.int8] | None:
    """
    Odlyzko attack to solve LWE instance.

    Parameters
    ----------
    public_values: Tuple[int, int, np.int32, npt.NDArray[np.int32], npt.NDArray[np.int32]]
        Public values (n, w, q, A, b).
    is_balanced: bool, optional
        Indicates if the secret is balanced (default is False).
    permutations: npt.NDArray[np.intp] | None, optional
        Permutations to iterate (default is None, which means all combinations).

    Returns
    -------
    secret: npt.NDArray[np.int8] | None
        Secret vector if found, otherwise None.
    """

    n, w, q, A, b = public_values

    # Permutations to iterate
    nlist = np.arange(n, dtype=np.intp)
    iterator = (
        permutations
        if permutations is not None
        else map(
            lambda x: np.concatenate((x, np.setdiff1d(nlist, x, assume_unique=True))),
            itertools.combinations(nlist, n // 2),
        )
    )

    realS = None
    for P in iterator:
        logging.info(f"Trying permutation: {P}")
        nwA = A[:, P]
        Ai = (nwA[:, : n // 2], nwA[:, n // 2 :])

        s = get_secret(n, w, q, nwA, Ai, b, is_balanced)
        if s is not None:
            realS = np.zeros(shape=(n,), dtype=np.int8)
            realS[P[: n // 2]] = s[: n // 2]
            realS[P[n // 2 :]] = s[n // 2 :]
            break

    return realS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Odlyzko Attack on LWE")

    parser.add_argument(
        "path", type=str, help="Path to the LWE instance file (public parameters)"
    )
    parser.add_argument(
        "--balanced", action="store_true", help="Indicates if the secret is balanced"
    )
    parser.add_argument(
        "--permutation_path",
        type=str,
        default=None,
        help="Path to the permutation file (optional)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    public_data, _, permutation_data = lwe.read(
        args.path, permutation_file=args.permutation_path
    )
    secret = attack(
        public_data, is_balanced=args.balanced, permutations=permutation_data
    )
    print(f"Recovered secret: {secret}")
