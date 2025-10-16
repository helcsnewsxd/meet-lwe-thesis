import os
import time
import itertools
import argparse
import logging as log
import numpy as np
import numpy.typing as npt
import multiprocessing as mp
import multiprocessing.dummy as mpd
from collections import defaultdict
from tqdm import tqdm
from math import comb
from typing import Tuple, List, Iterator


def get_LWE_values(file: str) -> Tuple[int, int, int, npt.NDArray, npt.NDArray]:
    # Read LWE public values from file
    log.info("Reading LWE public parameters...")
    with open(file, "r") as f:
        n, q, w = [int(x) for x in f.readline().split(" ")]
        f.readline()
        A = np.loadtxt(f, dtype=int, max_rows=n)
        b = np.loadtxt(f, dtype=int, max_rows=n)

    log.debug(f"Values: {n} {q} {w}\n{A}\n{b}\n")
    log.info("Read process complete.")
    return (n, q, w, A, b)


def is_ternary(q: int, x: npt.NDArray) -> bool:
    return bool(np.all([xi % q in [0, 1, q - 1] for xi in x]))


def get_ternary_vectors(dim: int, w: int) -> Iterator[npt.NDArray]:
    for idx in itertools.combinations(range(dim), w):
        for sign in itertools.combinations_with_replacement((1, -1), w):
            v = [0] * dim
            for i in range(w):
                v[idx[i]] = sign[i]

            yield np.array(v, dtype=int)


def custom_hash(q: int, x: npt.NDArray):
    def h(y: int) -> List[int]:
        # h(x)_i = 0 if 0 <= x_i < q//2-1
        #        = 1 if q//2 <= x_i < q-1
        #        = {0,1} if x in {q//2-1, q-1}
        if 0 <= y < q // 2 - 1:
            return [0]
        elif q // 2 <= y < q - 1:
            return [1]
        return [0, 1]

    rh = itertools.product(*[h(y) for y in x])
    rh = [np.array(c, dtype=int) for c in rh]
    return rh


def solve_LWE(
    args: Tuple[int, int, int, npt.NDArray, npt.NDArray, npt.NDArray, List[int]],
) -> npt.NDArray | None:
    n, q, w, A1, A2, b, cmb = args
    diff = np.setdiff1d(np.arange(n), cmb)
    A = np.concatenate((A1, A2), axis=1)

    L = [defaultdict(list), defaultdict(list)]
    iterator = [
        get_ternary_vectors(n // 2, w // 2),
        get_ternary_vectors(n - n // 2, w - w // 2),
    ]
    case = 0

    while True:
        try:
            si = next(iterator[case])

            def check_sj(sj: npt.NDArray) -> npt.NDArray | None:
                s = np.concatenate((sj, si) if case else (si, sj))
                if is_ternary(q, (A @ s - b) % q):
                    # Get real S vector and return it
                    rs = [0] * n
                    for i, c in enumerate(cmb):
                        rs[c] = s[i]
                    for i, c in enumerate(diff):
                        rs[c] = s[len(cmb) + i]
                    return np.array(rs)
                return None

            v = (b - A2 @ si) % q if case else (A1 @ si) % q
            hlist = custom_hash(q, v)

            for h in hlist:
                h2 = tuple(h.tolist())
                if h2 in L[~case]:
                    with mpd.Pool(mp.cpu_count()) as pool:
                        for res in pool.imap_unordered(check_sj, L[~case][h2]):
                            if res is not None:
                                return res

                L[case][h2].append(si)
        except StopIteration:
            if case:
                break
        finally:
            case ^= 1

    return None


def main(file: str) -> None:
    if not (os.path.exists(file) and os.path.isfile(file)):
        raise ValueError("Invalid filepath")

    n, q, w, A, b = get_LWE_values(file)

    # Try with different A columns permutations
    # (Correct one will be found in polynomial time)
    log.info(f"Starting with Odlyzko's attack (using {mp.cpu_count()} CPUs) ...")
    with mp.Pool(mp.cpu_count()) as pool:
        iterator = (
            (
                n,
                q,
                w,
                A[:, cmbl := list(cmb)],
                A[:, diff := np.setdiff1d(np.arange(n), cmbl)],
                # TODO: Fix
                np.concatenate((b[cmbl], b[diff])),
                # b,
                cmbl,
            )
            for cmb in itertools.combinations(range(n), n // 2)
        )

        log.info("\tTrying different A columns permutations...")
        total_cmb = comb(n, n // 2)
        qnt = 0
        with tqdm(total=total_cmb, desc="Outer loop processing", unit="perm") as pbar:
            for res in pool.imap_unordered(solve_LWE, iterator):
                qnt += 1
                pbar.update(1)
                if res is not None:
                    log.info(
                        f"\tFound a solution with {qnt} tries, using {qnt / total_cmb * 100:.2f}% of permutations."
                    )
                    pool.terminate()
                    pool.join()
                    print(f"RESULT -> The solution is {res}.")
                    return

    print("RESULT -> Can't found secret vector S. Lost.")


if __name__ == "__main__":
    # Parse arguments (only filename)
    parser = argparse.ArgumentParser(description="Odlyzko's Meet-in-the-Middle")
    parser.add_argument("filepath", help="Input file with LWE instance public values")
    parser.add_argument(
        "--log",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level",
    )
    args = parser.parse_args()

    log.basicConfig(
        level=getattr(log, args.log),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    start = time.perf_counter()
    main(file=args.filepath)
    end = time.perf_counter()
    log.info(f"Total execution time: {end - start:.2f} seconds.")
