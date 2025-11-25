import time
import itertools
import logging
import multiprocessing as mp
import numpy as np
import numpy.typing as npt
from math import comb
from tqdm import tqdm
from typing import List, Tuple, Literal

GLOBAL_WORKER = {}


def init_worker(dim: int, w: int, prod: List[Tuple[int, ...]]):
    """
    Initialize GLOBAL_WORKER variable for each process.

    Parameters
    ----------
    dim: int
        Vector size
    w: int
        Vector weight
    prod: List[Tuple[int,...]]
        All possible combinations for an array with (-1, 1)
        values and size w

    Returns
    -------
    None
    """
    GLOBAL_WORKER["dim"] = dim
    GLOBAL_WORKER["w"] = w
    GLOBAL_WORKER["pot"] = len(prod)
    GLOBAL_WORKER["prod"] = prod


def try_different_signs(idx: Tuple[int, ...]) -> Tuple[npt.NDArray[np.int8], float]:
    """
    Given an index list of positions with non-zero values, construct all
    possibilities (for -1, 1 combinations).

    Parameters
    ----------
    idx: Tuple[int,...]
        Index list of non-zero positions

    Returns
    -------
    arr: Tuple[npt.NDArray[np.int8], float]
        All possible combinations and time needed to create them

    Note
    ----
    Another parameters as size or weight are shared using GLOBAL_WORKER variable for
    each worker in the parallelization.
    """
    start = time.perf_counter()
    arr = np.zeros(shape=(GLOBAL_WORKER["pot"], GLOBAL_WORKER["dim"]), dtype=np.int8)
    i = 0
    for sign in GLOBAL_WORKER["prod"]:
        arr[i, idx] = sign
        i += 1
    elapsed = time.perf_counter() - start
    return arr, elapsed


def get_ternary_vectors(
    dim: int,
    w: int,
    LOG: Literal["DEBUG", "PBAR", "INFO"] | None = None,
    dst: int | None = None,
    return_time: bool = False,
) -> Tuple[npt.NDArray[np.int8], float] | npt.NDArray[np.int8]:
    """
    Constructs all ternary vector possibilities of size "dim" with "w" weight (i.e.,
    positions different to zero: -1 or 1).

    Parameters
    ----------
    dim: int
        Vector size
    w: int
        Vector weight
    LOG: Literal["DEBUG", "PBAR", "INFO"] | None
        LOG mode.
        Default None.
    dst: int | None
        If we want to specify quantity of -1 (and, therefore, also of +1).
        Default None
    return_time: bool
        If we want to return total time (without pool overhead) to generate our
        ternary vectors.
        Default False.

    Returns
    -------
    tv: Tuple[npt.NDArray[np.int8], float] | npt.NDArray[np.int8]
        List of all ternary vectors with size dim and weight w.
        It will have same quantity of -1 as of +1 if required.

        And time needed to create them.
    """

    logging.info(
        f"Started ternary vector generation: ({dim}, {w}) with {mp.cpu_count()} CPUs"
    )

    total_time = time.perf_counter()
    if dst is not None:
        qnt = [dst, w - dst]

        sz = comb(dim, qnt[0]) * comb(dim - qnt[0], qnt[1])
        pot = comb(w, qnt[0])

        w_neg_pos = list(itertools.combinations(range(w), qnt[0]))
        prod = np.ones(shape=(len(w_neg_pos), w), dtype=np.int8)
        for i, idx in enumerate(w_neg_pos):
            prod[i, idx] = -1
    else:
        sz = comb(dim, w) * (1 << w)
        pot = 1 << w

        prod = list(itertools.product((-1, 1), repeat=w))

    combs = list(itertools.combinations(range(dim), w))
    tv = np.zeros(shape=(sz, dim), dtype=np.int8)

    total_time = time.perf_counter() - total_time

    pbar = (
        tqdm(total=sz, desc="Ternary vector generation", unit="vector")
        if LOG in ["DEBUG", "PBAR"]
        else None
    )
    pool = mp.Pool(mp.cpu_count(), initializer=init_worker, initargs=(dim, w, prod))
    chunksize = 1_000

    qnt = 0
    for res, t in pool.imap_unordered(try_different_signs, combs, chunksize=chunksize):
        if pbar:
            pbar.update(pot)

        tv[qnt * pot : (qnt + 1) * pot, :] = res
        total_time += t
        qnt += 1

    logging.info("Ternary vector generation finished")
    if return_time:
        return tv, total_time
    return tv
