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
    GLOBAL_WORKER["pot"] = 1 << w
    GLOBAL_WORKER["prod"] = prod


def try_different_signs(idx: Tuple[int, ...]) -> npt.NDArray[np.int32]:
    """
    Given an index list of positions with non-zero values, construct all
    possibilities (for -1, 1 combinations).

    Parameters
    ----------
    idx: Tuple[int,...]
        Index list of non-zero positions

    Returns
    -------
    arr: npt.NDArray[np.int32]
        All possible combinations

    Note
    ----
    Another parameters as size or weight are shared using GLOBAL_WORKER variable for
    each worker in the parallelization.
    """
    arr = np.zeros(shape=(GLOBAL_WORKER["pot"], GLOBAL_WORKER["dim"]), dtype=np.int32)
    i = 0
    for sign in GLOBAL_WORKER["prod"]:
        arr[i, idx] = sign
        i += 1
    return arr


def get_ternary_vectors(
    dim: int, w: int, LOG: Literal["DEBUG", "PBAR", "INFO"] | None
) -> npt.NDArray[np.int32]:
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
        LOG mode

    Returns
    -------
    tv: npt.NDArray[np.int32]
        List of all ternary vectors with size dim and weight w
    """

    logging.info(
        f"Started ternary vector generation: ({dim}, {w}) with {mp.cpu_count()} CPUs"
    )

    sz = comb(dim, w) * (1 << w)
    pot = 1 << w
    tv = np.zeros(shape=(sz, dim), dtype=np.int32)

    combs = list(itertools.combinations(range(dim), w))
    prod = list(itertools.product((-1, 1), repeat=w))

    pbar = (
        tqdm(total=sz, desc="Ternary vector generation", unit="vector")
        if LOG in ["DEBUG", "PBAR"]
        else None
    )
    pool = mp.Pool(mp.cpu_count(), initializer=init_worker, initargs=(dim, w, prod))
    chunksize = 1_000

    qnt = 0
    for res in pool.imap_unordered(try_different_signs, combs, chunksize=chunksize):
        if pbar:
            pbar.update(pot)

        tv[qnt * pot : (qnt + 1) * pot, :] = res
        qnt += 1

    logging.info("Ternary vector generation finished")
    return tv
