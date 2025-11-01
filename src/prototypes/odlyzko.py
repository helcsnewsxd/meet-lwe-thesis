import os
import argparse
import logging
import itertools
import time
import multiprocessing as mp
import numpy as np
import numpy.typing as npt
from math import comb
from tqdm import tqdm
from typing import List, Tuple, Callable, Dict

import lwe
from util import get_ternary_vectors
import custom_hash as chash

GLOBAL_WORKER = {}


def init_worker(
    n: int,
    q: int,
    w: int,
    A: npt.NDArray[np.int32],
    Ai: Tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    b: npt.NDArray[np.int32],
    P: npt.NDArray[np.int32],
    tv: Tuple[npt.NDArray[np.int8], npt.NDArray[np.int8]],
    fhash: Callable[[int, npt.NDArray[np.int32]], npt.NDArray[np.bool_]],
    L1: Dict | None = None,
) -> None:
    """
    Initialize GLOBAL_WORKER variable for each process.

    Parameters
    ----------
    n: int
        LWE matrix size
    q: int
        LWE modulus
    w: int
        LWE secret weight
    A: npt.NDArray[np.int32]
        Public LWE A matrix
    Ai: Tuple[npt.NDArray[np.int32],npt.NDArray[np.int32]]
        Blocks for halfs of A
    b: npt.NDArray[np.int32]
        LWE result b
    P: npt.NDArray[np.int32]
        Permutation vector
    tv: Tuple[npt.NDArray[np.int8],npt.NDArray[np.int8]]
        Two lists containing all used ternary vectors
    fhash: Callable[[int, npt.NDArray[np.int32]], npt.NDArray[np.bool_]]
        Hash function to be used
    L1: Dict | None = None
        L1 dictionary. Default is None (for first step, its construction).

    Returns
    -------
    None
    """
    GLOBAL_WORKER["n"] = n
    GLOBAL_WORKER["q"] = q
    GLOBAL_WORKER["w"] = w
    GLOBAL_WORKER["A"] = A
    GLOBAL_WORKER["Ai"] = Ai
    GLOBAL_WORKER["b"] = b
    GLOBAL_WORKER["P"] = P
    GLOBAL_WORKER["tv"] = tv
    GLOBAL_WORKER["L1"] = L1
    GLOBAL_WORKER["fhash"] = fhash


def get_hash(x: npt.NDArray[np.int32], case: int) -> List[bytes]:
    """
    Calculate hash related to given vector x (possible half S guess).

    Parameters
    ----------
    x: npt.NDArray[np.int32]
        Vector to be used for hash calculation
    case: int
        Possible values (0, 1).
        Case to consider for hash.

    Returns
    -------
    h: List[bytes]
        List of related hashes
    """
    # Get data
    fhash = GLOBAL_WORKER["fhash"]
    q = GLOBAL_WORKER["q"]
    Ai = GLOBAL_WORKER["Ai"]
    b = GLOBAL_WORKER["b"]

    # Process
    v = (Ai[0] @ x) % q if (case == 0) else (b - Ai[1] @ x) % q
    hlist = [chash.compress_binary(h) for h in fhash(q, v)]

    return hlist


def construct_L1(i: int) -> Tuple[List[bytes], int]:
    """
    Method to construct concurrently L1 list.

    Parameters
    ----------
    i: int
        Index for ternary vector that should be analyzed

    Returns
    -------
    (hlist, i): Tuple[List[bytes], int]
        Tuple with list of hashes and index of analyzed vector (i)
    """
    # Get data
    tv = GLOBAL_WORKER["tv"][0]

    # Process
    hlist = get_hash(tv[i], case=0)

    return (hlist, i)


def check_half_guess(i: int) -> Tuple[npt.NDArray[np.int8] | None, int, int]:
    """
    Second part of algorithm.
    Check if for given second secret half, exists a previous first half
    that matches its hash and also makes it to have a ternary error.

    Parameters
    ----------
    i: int
        Index for ternary vector list to be processed.

    Returns
    -------
    (s, queries, collisions): Tuple[npt.NDArray[np.int8] | None, int, int]
        Secret vector that solves LWE instance (reversing also permutation P).
        I.e., original secret vector for not-permuted LWE.
        None if we don't found such vector.

        And quantity of queries made with collisions obtained.
    """
    # Get data
    n, q = GLOBAL_WORKER["n"], GLOBAL_WORKER["q"]
    A = GLOBAL_WORKER["A"]
    b = GLOBAL_WORKER["b"]
    P = GLOBAL_WORKER["P"]
    tv = GLOBAL_WORKER["tv"]
    L1 = GLOBAL_WORKER["L1"]

    s2 = tv[1][i]
    qnt_queries, collisions = 0, 0

    # Process
    hlist = get_hash(s2, case=1)
    s = np.zeros(shape=(n,), dtype=np.int8)
    rs = None
    for h in hlist:
        qnt_queries += 1

        v = L1.get(h, [])
        if isinstance(v, int):
            v = [v]

        for j in v:
            collisions += 1

            s1 = tv[0][j]
            s[: (n + 1) // 2], s[(n + 1) // 2 :] = s1, s2
            if lwe.check_secret(q, A, b, s):
                rs = np.zeros(shape=(n,), dtype=np.int8)
                rs[P[: (n + 1) // 2]] = s[: (n + 1) // 2]
                rs[P[(n + 1) // 2 :]] = s[(n + 1) // 2 :]
                return (rs, qnt_queries, collisions)

    return (rs, qnt_queries, collisions)


def get_secret(
    n: int,
    q: int,
    w: int,
    A: npt.NDArray[np.int32],
    Ai: Tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    b: npt.NDArray[np.int32],
    P: npt.NDArray[np.int32],
    tv: Tuple[npt.NDArray[np.int8], npt.NDArray[np.int8]],
) -> Tuple[npt.NDArray[np.int8] | None, int, int, int, float, float]:
    """
    Extract secret vector from LWE instance (only public values).

    Parameters
    ----------
    n: int
        LWE matrix size
    q: int
        LWE modulus
    w: int
        LWE secret weight
    A: npt.NDArray[np.int32]
        Public LWE A matrix
    Ai: Tuple[npt.NDArray[np.int32],npt.NDArray[np.int32]]
        Blocks for halfs of A
    b: npt.NDArray[np.int32]
        LWE result b
    P: npt.NDArray[np.int32]
        Permutation vector
    tv: Tuple[npt.NDArray[np.int8],npt.NDArray[np.int8]]
        Two lists containing all used ternary vectors

    Returns
    -------
    (s, l1_size, l2_queries, l2_collisions, l1_time, l2_time): Tuple[npt.NDArray[np.int8] | None, int, int, int, float, float]
        Secret vector that solves LWE instance (reversing also permutation P).
        I.e., original secret vector for not-permuted LWE.
        None if we don't found such vector.

        And metric values about L1 size and L2 quantity of queries with L2 collisions.
        And also times for each step.
    """
    global LOG

    cpus = mp.cpu_count()
    chunksize = max(100, len(tv[0]) // (cpus * 10))

    l1_size, l2_queries, l2_collisions = 0, 0, 0

    # Construct list L1
    with mp.Pool(
        cpus,
        initializer=init_worker,
        initargs=(n, q, w, A, Ai, b, P, tv, chash.listed_hash),
    ) as pool:
        total = len(tv[0])
        pbar = (
            tqdm(
                total=total,
                desc="Constructing L1 list",
                unit="S1 guessing",
            )
            if LOG in ["DEBUG", "PBAR"]
            else None
        )

        L1 = dict()
        start = time.perf_counter()
        for res in pool.imap_unordered(construct_L1, range(total), chunksize=chunksize):
            if pbar:
                pbar.update(1)

            hlist, i = res
            for h in hlist:
                v = L1.get(h)
                if v is None:
                    L1[h] = i
                elif isinstance(v, int):
                    L1[h] = [v, i]
                else:
                    L1[h].append(i)
            l1_size += len(hlist)
        end = time.perf_counter()
        l1_time = end - start

        if pbar:
            pbar.close()

    # Check list L2 in L1
    chunksize = max(100, len(tv[1]) // (cpus * 10))
    rs = None
    with mp.Pool(
        cpus,
        initializer=init_worker,
        initargs=(n, q, w, A, Ai, b, P, tv, chash.listed_hash, L1),
    ) as pool:
        total = len(tv[1])
        pbar = (
            tqdm(
                total=total,
                desc="Checking L2 into L1",
                unit="S2 guessing",
            )
            if LOG in ["DEBUG", "PBAR"]
            else None
        )

        start = time.perf_counter()
        for res in pool.imap_unordered(
            check_half_guess,
            range(total),
            chunksize=chunksize,
        ):
            if pbar:
                pbar.update(1)

            s, queries, collisions = res
            l2_queries += queries
            l2_collisions += collisions

            if s is not None:
                rs = s
                break

        end = time.perf_counter()
        l2_time = end - start

        pool.close()
        pool.join()
        if pbar:
            pbar.close()

    return (rs, l1_size, l2_queries, l2_collisions, l1_time, l2_time)


def read_permutations(n: int, file: str | None) -> npt.NDArray[np.int32] | None:
    """
    Read permutations file to try

    Parameters
    ----------
    n: int
        Public LWE matrix size
    file: str | None
        Filename with permutations to try

    Returns
    -------
    perm: npt.NDArray[np.int32] | None
        Permutation list (first half)

    Raises
    ------
    FileNotFoundError:
        If file doesn't exists
    IsADirectoryError:
        If file given isn't file but directory
    """
    if file is None:
        return None

    logging.info("Reading LWE permutation file...")

    if not os.path.exists(file):
        logging.error("File given doesn't exists")
        raise FileNotFoundError(f"File {file} doesn't exists")
    elif not os.path.isfile(file):
        logging.error("File given isn't a file type. It's a folder")
        raise IsADirectoryError(f"Isn't a file: {file}")

    with open(file, "r") as f:
        qnt = int(f.readline())
        f.readline()

        perm = np.zeros(shape=(qnt, (n + 1) // 2), dtype=np.int32)
        for i in range(qnt):
            act_perm = np.loadtxt(f, dtype=np.int32, max_rows=n)
            perm[i, :] = act_perm[: (n + 1) // 2]

            f.readline()

    logging.debug(f"{qnt} permutations readed: {perm}\n")
    logging.info("Read process complete.")
    return perm


def main(file: str, half: bool, permutation_file: str | None) -> None:
    global LOG

    # Read public LWE values, calculate ternary vectors and share data
    (n, q, w, A, b) = lwe.from_file(file)

    P = np.zeros(shape=(n,), dtype=np.int32)
    permutations = read_permutations(n, permutation_file)

    start = time.perf_counter()
    if half:
        ternary_vectors = (
            get_ternary_vectors((n + 1) // 2, (w + 1) // 2, LOG, dst=(w // 2 + 1) // 2),
            get_ternary_vectors(n // 2, w // 2, LOG, dst=(w // 2) // 2),
        )
    else:
        ternary_vectors = (
            get_ternary_vectors((n + 1) // 2, (w + 1) // 2, LOG),
            get_ternary_vectors(n // 2, w // 2, LOG),
        )
    end = time.perf_counter()
    logging.info(f"DATA -> Ternary vector generation time: {end - start:.2f}")

    # Try with different A column permutations
    # (Correct one will be found in polynomial time)
    logging.info(f"Starting with Odlyzko's attack (using {mp.cpu_count()} CPUs)...")
    logging.info("Trying different A column permutations...")

    total = comb(n, (n + 1) // 2)
    suclist = np.arange(n, dtype=np.int32)

    # Iterate for each permutation
    iterator = (
        permutations
        if (permutations is not None)
        else itertools.combinations(suclist, (n + 1) // 2)
    )
    i = 0
    qnt_perm = 0
    for cmb in iterator:
        qnt_perm += 1
        logging.info(f"{qnt_perm}-permutation")

        P[: (n + 1) // 2] = np.array(cmb, dtype=np.int32)
        P[(n + 1) // 2 :] = np.setdiff1d(suclist, P[: (n + 1) // 2], assume_unique=True)
        cA = A[:, P]
        Ai = (cA[:, : (n + 1) // 2], cA[:, (n + 1) // 2 :])

        start = time.perf_counter()
        s, l1_size, l2_queries, l2_collisions, l1_time, l2_time = get_secret(
            n, q, w, cA, Ai, b, P, ternary_vectors
        )
        end = time.perf_counter()
        logging.info(f"DATA -> ({qnt_perm}) L1 size: {l1_size}")
        logging.info(f"DATA -> ({qnt_perm}) L2 queries: {l2_queries}")
        logging.info(f"DATA -> ({qnt_perm}) L2 collisions: {l2_collisions}")
        logging.info(f"DATA -> ({qnt_perm}) L1 time: {l1_time:.2f}")
        logging.info(f"DATA -> ({qnt_perm}) L2 time: {l2_time:.2f}")
        logging.info(f"DATA -> ({qnt_perm}) Permutation time: {end - start:.2f}")

        if s is not None:
            logging.info(
                f"Found a solution with {qnt_perm} tries, using {qnt_perm / total * 100:.2f}% of permutations"
            )
            print(f"RESULT -> The solution is {s}")
            return

        i += 1

    print("RESULT -> Can't found secret vector S. Lost.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Odlyzko's Meet-in-the-Middle")

    parser.add_argument("filepath", help="File with LWE instance public values")
    parser.add_argument(
        "--half",
        action="store_true",
        help="If secret non-zero values are half -1 and half +1",
    )
    parser.add_argument(
        "--permutations", type=str, help="File with permutations to try"
    )
    parser.add_argument(
        "--log", type=str, choices=["DEBUG", "PBAR", "INFO"], help="Set LOG option"
    )

    args = parser.parse_args()

    LOG = args.log
    if LOG:
        logging.basicConfig(
            level=getattr(logging, "INFO" if (LOG == "PBAR") else LOG),
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )

    # Start
    start = time.perf_counter()
    main(args.filepath, args.half, args.permutations)
    end = time.perf_counter()
    logging.info(f"DATA -> Total execution time: {end - start:.2f}")
