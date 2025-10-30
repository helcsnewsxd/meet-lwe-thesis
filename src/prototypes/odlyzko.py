import os
import argparse
import logging
import itertools
import time
import multiprocessing as mp
import numpy as np
import numpy.typing as npt
from collections import defaultdict
from multiprocessing.shared_memory import SharedMemory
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
    shm_A_name: str,
    shm_Ai_name: List[str],
    shm_b_name: str,
    shm_P_name: str,
    shm_tv_name: List[str],
    len_tv: List[Tuple[int, int]],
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
    shm_A_name: str
        Name of Shared Memory block for public LWE A matrix
    shm_Ai_name: List[str]
        List with two names of Shared Memory blocks for halfs of A
    shm_b_name: str
        Name of Shared Memory for LWE result b
    shm_P_name: str
        Name of Shared Memory for P permutation vector
    shm_tv_name: List[str]
        List of Shared Memories for two lists containing all used ternary vectors
    len_tv: List[Tuple[int,int]]
        Shape of ternary vector lists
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
    GLOBAL_WORKER["len_tv"] = len_tv

    GLOBAL_WORKER["L1"] = L1
    GLOBAL_WORKER["fhash"] = fhash

    GLOBAL_WORKER["shm_A"] = shm_A_name
    GLOBAL_WORKER["shm_Ai"] = shm_Ai_name
    GLOBAL_WORKER["shm_b"] = shm_b_name
    GLOBAL_WORKER["shm_P"] = shm_P_name
    GLOBAL_WORKER["shm_tv"] = shm_tv_name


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
    n = GLOBAL_WORKER["n"]
    q = GLOBAL_WORKER["q"]

    shm_Ai = [SharedMemory(name=GLOBAL_WORKER["shm_Ai"][i]) for i in [0, 1]]
    shm_b = SharedMemory(name=GLOBAL_WORKER["shm_b"])
    Ai = [
        np.ndarray(shape=(n, (n + 1) // 2), dtype=np.int32, buffer=shm_Ai[0].buf),
        np.ndarray(shape=(n, n // 2), dtype=np.int32, buffer=shm_Ai[1].buf),
    ]
    b = np.ndarray(shape=(n,), dtype=np.int32, buffer=shm_b.buf)

    # Process
    v = (Ai[0] @ x) % q if (case == 0) else (b - Ai[1] @ x) % q
    hlist = [chash.compress_binary(h) for h in fhash(q, v)]

    # Release data
    shm_Ai[0].close()
    shm_Ai[1].close()
    shm_b.close()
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
    shm_tv = SharedMemory(name=GLOBAL_WORKER["shm_tv"][0])
    tv = np.ndarray(
        shape=GLOBAL_WORKER["len_tv"][0],
        dtype=np.int8,
        buffer=shm_tv.buf,
    )

    # Process
    hlist = get_hash(tv[i], case=0)

    # Release data
    shm_tv.close()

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

    shm_A = SharedMemory(name=GLOBAL_WORKER["shm_A"])
    shm_b = SharedMemory(name=GLOBAL_WORKER["shm_b"])
    shm_P = SharedMemory(name=GLOBAL_WORKER["shm_P"])
    shm_tv = [SharedMemory(name=GLOBAL_WORKER["shm_tv"][i]) for i in [0, 1]]
    A = np.ndarray(shape=(n, n), dtype=np.int32, buffer=shm_A.buf)
    b = np.ndarray(shape=(n,), dtype=np.int32, buffer=shm_b.buf)
    P = np.ndarray(shape=(n,), dtype=np.int32, buffer=shm_P.buf)
    tv = [
        np.ndarray(
            shape=GLOBAL_WORKER["len_tv"][i],
            dtype=np.int8,
            buffer=shm_tv[i].buf,
        )
        for i in [0, 1]
    ]
    L1 = GLOBAL_WORKER["L1"]

    s2 = tv[1][i]
    qnt_queries, collisions = 0, 0

    # Process
    hlist = get_hash(s2, case=1)
    s = np.zeros(shape=(n,), dtype=np.int8)
    rs = None
    for h in hlist:
        qnt_queries += 1

        for j in L1.get(h, []):
            collisions += 1

            s1 = tv[0][j]
            s[: (n + 1) // 2], s[(n + 1) // 2 :] = s1, s2
            if lwe.check_secret(q, A, b, s):
                rs = np.zeros(shape=(n,), dtype=np.int8)
                rs[P[: (n + 1) // 2]] = s[: (n + 1) // 2]
                rs[P[(n + 1) // 2 :]] = s[(n + 1) // 2 :]
                break

    # Release data
    shm_A.close()
    shm_b.close()
    shm_P.close()
    shm_tv[0].close()
    shm_tv[1].close()
    return (rs, qnt_queries, collisions)


def get_secret(
    n: int,
    q: int,
    w: int,
    shm_A_name: str,
    shm_Ai_name: List[str],
    shm_b_name: str,
    shm_P_name: str,
    shm_tv_name: List[str],
    len_tv: List[Tuple[int, int]],
) -> Tuple[npt.NDArray[np.int8] | None, int, int, int]:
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
    shm_A_name: str
        Name of Shared Memory block for public LWE A matrix
    shm_Ai_name: List[str]
        List with two names of Shared Memory blocks for halfs of A
    shm_b_name: str
        Name of Shared Memory for LWE result b
    shm_P_name: str
        Name of Shared Memory for P permutation vector
    shm_tv_name: List[str]
        List of Shared Memories for two lists containing all used ternary vectors
    len_tv: List[Tuple[int,int]]
        Ternary vectors shape

    Returns
    -------
    (s, l1_size, l2_queries, l2_collisions): Tuple[npt.NDArray[np.int8] | None, int, int, int]
        Secret vector that solves LWE instance (reversing also permutation P).
        I.e., original secret vector for not-permuted LWE.
        None if we don't found such vector.

        And metric values about L1 size and L2 quantity of queries with L2 collisions.
    """
    global LOG

    cpus = mp.cpu_count()
    chunksize = max(100, len_tv[0][0] // (cpus * 10))

    l1_size, l2_queries, l2_collisions = 0, 0, 0

    # Construct list L1
    with mp.Pool(
        cpus,
        initializer=init_worker,
        initargs=(
            n,
            q,
            w,
            shm_A_name,
            shm_Ai_name,
            shm_b_name,
            shm_P_name,
            shm_tv_name,
            len_tv,
            chash.listed_hash,
        ),
    ) as pool:
        total = len_tv[0][0]
        pbar = (
            tqdm(
                total=total,
                desc="Constructing L1 list",
                unit="S1 guessing",
            )
            if LOG in ["DEBUG", "PBAR"]
            else None
        )

        L1 = defaultdict(list)
        for res in pool.imap_unordered(construct_L1, range(total), chunksize=chunksize):
            if pbar:
                pbar.update(1)

            hlist, i = res
            for h in hlist:
                L1[h].append(i)
            l1_size += len(hlist)

        if pbar:
            pbar.close()

    # Check list L2 in L1
    chunksize = max(100, len_tv[1][0] // (cpus * 10))
    with mp.Pool(
        cpus,
        initializer=init_worker,
        initargs=(
            n,
            q,
            w,
            shm_A_name,
            shm_Ai_name,
            shm_b_name,
            shm_P_name,
            shm_tv_name,
            len_tv,
            chash.listed_hash,
            L1,
        ),
    ) as pool:
        total = len_tv[1][0]
        pbar = (
            tqdm(
                total=total,
                desc="Checking L2 into L1",
                unit="S2 guessing",
            )
            if LOG in ["DEBUG", "PBAR"]
            else None
        )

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
                pool.close()
                pool.terminate()
                pool.join()
                return (s, l1_size, l2_queries, l2_collisions)

    return (None, l1_size, l2_queries, l2_collisions)


def share_data(
    A: npt.NDArray[np.int32],
    b: npt.NDArray[np.int32],
    P: npt.NDArray[np.int32],
    ternary_vectors: Tuple[npt.NDArray[np.int8], npt.NDArray[np.int8]],
) -> Tuple[
    SharedMemory, List[SharedMemory], SharedMemory, SharedMemory, List[SharedMemory]
]:
    """
    Construct shared data for public LWE values and ternary vector list

    Parameters
    ----------
    A: npt.NDArray[np.int32]
        Public LWE matrix A
    b: npt.NDArray[np.int32]
        LWE result b
    P: npt.NDArray[np.int32]
        Permutation vector to analyze in each step
    ternary_vectors: Tuple[npt.NDArray[np.int8],npt.NDArray[np.int8]]
        List with all ternary vectors needed.
        First with (n//2, w//2) and second with ((n+1)//2,(w+1)//2) meaning (size, weight)

    Returns
    -------
    (shm_A, shm_Ai, shm_b, shm_P, shm_tv): Tuple[SharedMemory, List[SharedMemory], SharedMemory, SharedMemory, List[SharedMemory]]
        Shared Memory blocks
    """
    # Shared Memory between processes
    shm_A = SharedMemory(create=True, size=A.nbytes)
    cA = np.ndarray(A.shape, dtype=A.dtype, buffer=shm_A.buf)
    cA[:] = A[:]

    n = A.shape[0]
    Ai = [A[:, : (n + 1) // 2], A[:, (n + 1) // 2 :]]
    shm_Ai = [SharedMemory(create=True, size=Ai[i].nbytes) for i in [0, 1]]
    cAi = [
        np.ndarray(Ai[i].shape, dtype=Ai[i].dtype, buffer=shm_Ai[i].buf) for i in [0, 1]
    ]
    cAi[0][:], cAi[1][:] = Ai[0][:], Ai[1][:]

    shm_b = SharedMemory(create=True, size=b.nbytes)
    cb = np.ndarray(b.shape, dtype=b.dtype, buffer=shm_b.buf)
    cb[:] = b[:]

    shm_P = SharedMemory(create=True, size=P.nbytes)
    cP = np.ndarray(P.shape, dtype=P.dtype, buffer=shm_P.buf)
    cP[:] = P[:]

    shm_tv = [SharedMemory(create=True, size=ternary_vectors[i].nbytes) for i in [0, 1]]
    ctv = [
        np.ndarray(
            ternary_vectors[i].shape,
            dtype=ternary_vectors[i].dtype,
            buffer=shm_tv[i].buf,
        )
        for i in [0, 1]
    ]
    ctv[0][:], ctv[1][:] = ternary_vectors[0][:], ternary_vectors[1][:]

    return (shm_A, shm_Ai, shm_b, shm_P, shm_tv)


def cleanup(
    shm_A: SharedMemory,
    shm_Ai: List[SharedMemory],
    shm_b: SharedMemory,
    shm_P: SharedMemory,
    shm_tv: List[SharedMemory],
) -> None:
    """
    Close and erase all shared blocks of data.

    Parameters
    ----------
    shm_A: SharedMemory
        Shared Memory of public LWE matrix A
    shm_Ai: List[SharedMemory]
        List with Shared Memory of two matrix that are half of A
    shm_b: SharedMemory
        Shared Memory of LWE result
    shm_P: SharedMemory
        Shared Memory of permutation vector
    shm_tv: List[SharedMemory]
        List with Shared Memory of all ternary vector possibilities

    Returns
    -------
    None
    """
    shm_A.close()
    shm_Ai[0].close()
    shm_Ai[1].close()
    shm_b.close()
    shm_P.close()
    shm_tv[0].close()
    shm_tv[1].close()

    shm_A.unlink()
    shm_Ai[0].unlink()
    shm_Ai[1].unlink()
    shm_b.unlink()
    shm_P.unlink()
    shm_tv[0].unlink()
    shm_tv[1].unlink()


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
    logging.info(f"TIME -> Ternary vector generation time: {end - start:.2f}")

    len_tv = [ternary_vectors[i].shape for i in [0, 1]]
    shm_A, shm_Ai, shm_b, shm_P, shm_tv = share_data(A, b, P, ternary_vectors)

    try:
        # Try with different A column permutations
        # (Correct one will be found in polynomial time)
        logging.info(f"Starting with Odlyzko's attack (using {mp.cpu_count()} CPUs)...")
        logging.info("Trying different A column permutations...")

        total = comb(n, (n + 1) // 2)
        suclist = np.arange(n, dtype=np.int32)

        cA = np.ndarray(shape=(n, n), dtype=np.int32, buffer=shm_A.buf)
        Ai = [
            np.ndarray(shape=(n, (n + 1) // 2), dtype=np.int32, buffer=shm_Ai[0].buf),
            np.ndarray(shape=(n, n // 2), dtype=np.int32, buffer=shm_Ai[1].buf),
        ]
        P = np.ndarray(shape=(n,), dtype=np.int32, buffer=shm_P.buf)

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
            P[(n + 1) // 2 :] = np.setdiff1d(
                suclist, P[: (n + 1) // 2], assume_unique=True
            )
            cA[:, :] = A[:, P]
            Ai[0][:, :] = cA[:, : (n + 1) // 2]
            Ai[1][:, :] = cA[:, (n + 1) // 2 :]

            start = time.perf_counter()
            s, l1_size, l2_queries, l2_collisions = get_secret(
                n,
                q,
                w,
                shm_A.name,
                [shm_Ai[i].name for i in [0, 1]],
                shm_b.name,
                shm_P.name,
                [shm_tv[i].name for i in [0, 1]],
                len_tv,
            )
            end = time.perf_counter()
            logging.info(f"L1 SIZE -> {l1_size}")
            logging.info(f"L2 QUERIES -> {l2_queries}")
            logging.info(f"L2 COLLISIONS -> {l2_collisions}")
            logging.info(f"TIME -> {end - start:.2f}")

            if s is not None:
                logging.info(
                    f"Found a solution with {qnt_perm} tries, using {qnt_perm / total * 100:.2f}% of permutations"
                )
                print(f"RESULT -> The solution is {s}")
                return

            i += 1

        print("RESULT -> Can't found secret vector S. Lost.")

    finally:
        cleanup(shm_A, shm_Ai, shm_b, shm_P, shm_tv)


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
    logging.info(f"TIME -> Total execution time: {end - start:.2f}")
