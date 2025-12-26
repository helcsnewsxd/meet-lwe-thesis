import time
import logging
import argparse
import itertools
import numpy as np
import numpy.typing as npt
import multiprocessing as mp
from pympler import asizeof
from typing import Tuple, Iterable

from . import lwe, dict_utility, hash_utility, ternary_vector, binomial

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
    filter_params: Tuple[int, float] | None = None,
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
    filter_params: Tuple[int, float] | None, optional
        Parameters for high-level filter in L1 list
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
    GLOBAL_WORKER["filter_params"] = filter_params

    # Precompute binomials
    binomial.precompute(n)


def construct_L1(
    i: int,
) -> Tuple[dict_utility.IntListDict, Tuple[int, int, int]]:
    """
    List L1 construction for the Odlyzko attack.

    Parameters
    ----------
    i: int
        CPU index (indicates which iterator to use).

    Returns
    -------
    dict: Tuple[dict_utility.IntListDict, Tuple[int, int, int]]
        Sublist of L1 constructed by this worker.
        Metrics tuple containing (ID of the worker, number of ternary vectors processed,
        amount of hashes stored).
    """

    n = GLOBAL_WORKER["n"]
    w = GLOBAL_WORKER["w"]
    q = GLOBAL_WORKER["q"]
    Ai0 = GLOBAL_WORKER["Ai"][0]
    is_balanced = GLOBAL_WORKER["is_balanced"]
    range_size = GLOBAL_WORKER["range_size"]
    filter_params = GLOBAL_WORKER["filter_params"]

    filter = None
    if filter_params is not None:
        filter = dict_utility.BloomFilter.from_probability(*filter_params)
    my_dict = dict_utility.IntListDict(filter)
    tv = 0
    for s in ternary_vector.get_from_range(
        n // 2,
        w // 2,
        (w // 2) // 2 if is_balanced else None,
        i * range_size,
        range_size,
    ):
        tv += 1
        for h in hash_utility.listed_half_section((Ai0 @ s) % q, q):
            my_dict.append(h, ternary_vector.compress(s))

    hashes = len(my_dict.dict)
    return my_dict, (i, tv, hashes)


def check_half_guess(
    i: int,
) -> Tuple[npt.NDArray[np.int8] | None, Tuple[int, int, int, int]]:
    """
    Half-secret guessing and checking against L1 for the Odlyzko attack.

    Parameters
    ----------
    i: int
        CPU index (indicates which iterator to use).

    Returns
    -------
    (secret, metrics): Tuple[npt.NDArray[np.int8] | None, Tuple[int, int, int, int]]
        Secret vector if found, otherwise None.
        Metrics tuple containing (ID of the worker, number of ternary vectors
        processed, number of queries made, number of collisions found).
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

    tv, queries, collisions = 0, 0, 0

    for s2 in ternary_vector.get_from_range(
        (n + 1) // 2,
        (w + 1) // 2,
        (w // 2 + 1) // 2 if is_balanced else None,
        i * range_size,
        range_size,
    ):
        tv += 1
        for h in hash_utility.listed_half_section((b - Ai1 @ s2) % q, q):
            queries += 1

            count_collision = False
            for rep_s1 in L1.query_lazy(h):
                if not count_collision:
                    collisions += 1
                    count_collision = True

                s1 = ternary_vector.decompress(rep_s1, n // 2)
                s = np.concatenate((s1, s2))
                if lwe.is_valid_secret(A, b, s, q):
                    return s, (i, tv, queries, collisions)

    return None, (i, tv, queries, collisions)


def get_secret(
    n: int,
    w: int,
    q: np.int32,
    A: npt.NDArray[np.int32],
    Ai: Tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    b: npt.NDArray[np.int32],
    is_balanced: bool = False,
    filter_prob: float | None = None,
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
    filter_prob: float | None, optional
        Indicates if query uses filtering and its false-positive probability.
        (Default is None)

    Returns
    -------
    secret: npt.NDArray[np.int8] | None
        Secret vector if found, otherwise None.
    """

    cpu_count = mp.cpu_count()

    # Construct list L1
    L1_size = binomial.get(n // 2, w // 2) * (
        binomial.get(w // 2, (w // 2) // 2) if is_balanced else 2 ** (w // 2)
    )
    L1_range_size = (L1_size + cpu_count - 1) // cpu_count

    L1_filter = None
    if filter_prob is not None:
        L1_filter = dict_utility.BloomFilter.from_probability(L1_size, filter_prob)
    L1 = dict_utility.DistributedDict(L1_filter)
    with mp.Pool(
        cpu_count,
        initializer=init_worker,
        initargs=(
            n,
            w,
            q,
            A,
            Ai,
            b,
            is_balanced,
            L1_range_size,
            None,
            (L1_size, filter_prob) if filter_prob is not None else None,
        ),
    ) as pool:
        l1_tv, l1_hashes = 0, 0
        start = time.time()
        for d, (_, tv, hashes) in pool.imap_unordered(
            construct_L1, range(cpu_count), chunksize=1
        ):
            l1_tv += tv
            l1_hashes += hashes
            L1.append(d)
        l1_time = time.time() - start
        l1_tv_per_worker = l1_tv / cpu_count
        l1_hashes /= cpu_count

        logging.info(f"DATA -> L1 ternary vectors processed (total): {l1_tv}")
        logging.info(f"DATA -> L1 range size per worker: {L1_range_size}")
        logging.info(
            f"DATA -> L1 ternary vectors processed per worker: {l1_tv_per_worker:.2f}"
        )
        logging.info(f"DATA -> L1 hashes stored per worker: {l1_hashes:.2f}")

        if L1_filter is not None:
            logging.info(f"DATA -> L1 filter parameters: {L1_filter.m}, {L1_filter.k}")

        if logging.getLogger().isEnabledFor(logging.DEBUG):
            if L1_filter is not None:
                logging.debug(
                    f"DATA -> L1 filter size: {asizeof.asizeof(L1_filter)} bytes"
                )
            logging.debug(
                f"DATA -> L1 hashes stored (total): {
                    len(set(x for d in L1.dict_list for x in d.dict))
                }"
            )
            logging.debug(f"DATA -> L1 size: {asizeof.asizeof(L1)} bytes")

        logging.info(f"DATA -> L1 constructed in {l1_time:.20f} seconds")

    # Check L2 against L1
    realS = None
    L2_size = binomial.get((n + 1) // 2, (w + 1) // 2) * (
        binomial.get((w + 1) // 2, (w // 2 + 1) // 2)
        if is_balanced
        else 2 ** ((w + 1) // 2)
    )
    L2_range_size = (L2_size + cpu_count - 1) // cpu_count
    with mp.Pool(
        cpu_count,
        initializer=init_worker,
        initargs=(n, w, q, A, Ai, b, is_balanced, L2_range_size, L1, None),
    ) as pool:
        l2_tv, l2_queries, l2_collisions = 0, 0, 0
        start = time.time()
        for s, (_, tv, queries, collisions) in pool.imap_unordered(
            check_half_guess, range(cpu_count), chunksize=1
        ):
            l2_tv += tv
            l2_queries += queries
            l2_collisions += collisions
            if s is not None:
                realS = s
                pool.terminate()
                break
        l2_time = time.time() - start
        l2_tv_per_worker = l2_tv / cpu_count
        l2_queries_per_worker = l2_queries / cpu_count
        l2_collisions_per_worker = l2_collisions / cpu_count

        logging.info(f"DATA -> L2 ternary vectors processed (total): {l2_tv}")
        logging.info(f"DATA -> L2 range size per worker: {L2_range_size}")
        logging.info(
            f"DATA -> L2 ternary vectors processed per worker: {l2_tv_per_worker:.2f}"
        )
        logging.info(f"DATA -> L2 queries made (total): {l2_queries}")
        logging.info(f"DATA -> L2 queries made per worker: {l2_queries_per_worker:.2f}")
        logging.info(f"DATA -> L2 collisions found (total): {l2_collisions}")
        logging.info(
            f"DATA -> L2 collisions found per worker: {l2_collisions_per_worker:.2f}"
        )
        logging.info(f"DATA -> L2 checked in {l2_time:.20f} seconds")
        pool.close()
        pool.join()

    return realS


def get_random_permutations(
    n: int, rng: np.random.Generator
) -> Iterable[npt.NDArray[np.intp]]:
    nlist = np.arange(n, dtype=np.intp)
    while True:
        fst_half = rng.choice(nlist, size=n // 2, replace=False)
        second_half = np.setdiff1d(nlist, fst_half, assume_unique=True)
        yield np.concatenate((fst_half, second_half))


def attack(
    public_values: Tuple[
        int, int, np.int32, npt.NDArray[np.int32], npt.NDArray[np.int32]
    ],
    is_balanced: bool = False,
    permutations: npt.NDArray[np.intp] | None = None,
    filter_prob: float | None = None,
    rng: np.random.Generator | None = None,
) -> npt.NDArray[np.int8] | None:
    """
    Odlyzko attack to solve LWE instance.

    Parameters
    ----------
    public_values: Tuple[int, int, np.int32, npt.NDArray[np.int32],
                         npt.NDArray[np.int32]]
        Public values (n, w, q, A, b).
    is_balanced: bool, optional
        Indicates if the secret is balanced (default is False).
    permutations: npt.NDArray[np.intp] | None, optional
        Permutations to iterate (default is None, which means all combinations).
    filter_prob: float | None, optional
        Indicates if L2 querying uses filtering in L1 list and its probability for
        false-positive (default None).
    rng: np.random.Generator | None, optional
        Random generator for permutation generation (default is None).

    Returns
    -------
    secret: npt.NDArray[np.int8] | None
        Secret vector if found, otherwise None.
    """

    n, w, q, A, b = public_values

    # Precompute binomials
    binomial.precompute(n)

    # Permutations to iterate
    nlist = np.arange(n, dtype=np.intp)
    iterator = (
        permutations
        if permutations is not None
        else map(
            lambda x: np.concatenate((x, np.setdiff1d(nlist, x, assume_unique=True))),
            itertools.combinations(nlist, n // 2),
        )
        if rng is None
        else get_random_permutations(n, rng)
    )

    # Iteration
    realS = None
    for idx, P in enumerate(iterator):
        logging.info(f"DATA -> Current permutation number: {idx}")

        nwA = A[:, P]
        Ai = (nwA[:, : n // 2], nwA[:, n // 2 :])

        s = get_secret(n, w, q, nwA, Ai, b, is_balanced, filter_prob)
        if s is not None:
            realS = np.zeros(shape=(n,), dtype=np.int8)
            realS[P[: n // 2]] = s[: n // 2]
            realS[P[n // 2 :]] = s[n // 2 :]
            break

    logging.info(
        f"Secret recovery completed: {realS if realS is not None else 'Failed'}"
    )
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
    parser.add_argument(
        "--filter",
        type=float,
        default=None,
        help="Indicates if query uses a probabilistic filter and its FP probability",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for permutation generation (optional)",
    )
    parser.add_argument("--log", type=str, default=None, help="Log level")

    args = parser.parse_args()

    if args.log not in [None, "partial", "full"]:
        raise ValueError("Invalid log level. Choose from None, 'partial', or 'full'.")

    rng = np.random.default_rng(args.seed) if args.seed is not None else None

    log_level = (
        logging.WARNING
        if args.log is None
        else logging.INFO
        if args.log == "partial"
        else logging.DEBUG
    )
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    public_data, _, permutation_data = lwe.read(
        args.path, permutation_file=args.permutation_path
    )
    secret = attack(
        public_data,
        is_balanced=args.balanced,
        permutations=permutation_data,
        filter_prob=args.filter,
        rng=rng,
    )
    if secret is not None:
        print("Recovered secret:", secret)
    else:
        print("Failed to recover the secret.")
