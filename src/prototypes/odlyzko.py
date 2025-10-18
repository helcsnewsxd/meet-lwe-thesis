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
from typing import Tuple, List, Iterator, DefaultDict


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
    mod = x % q
    return bool(np.all((mod == 0) | (mod == 1) | (mod == q - 1)))


def get_ternary_vectors(dim: int, w: int) -> Iterator[npt.NDArray]:
    for idx in itertools.combinations(range(dim), w):
        for sign in itertools.product((-1, 1), repeat=w):
            v = np.zeros(dim, dtype=int)
            for i in range(w):
                v[idx[i]] = sign[i]

            yield v


def custom_hash(q: int, x: npt.NDArray) -> Iterator[Tuple[int, ...]]:
    def h(y: int) -> List[int]:
        # h(x)_i = 0 if 0 <= x_i < q//2-1
        #        = 1 if q//2 <= x_i < q-1
        #        = {0,1} if x in {q//2-1, q-1}
        if 0 <= y < q // 2 - 1:
            return [0]
        elif q // 2 <= y < q - 1:
            return [1]
        return [0, 1]

    return itertools.product(*(h(val) for val in x))


def solve_LWE(
    args: Tuple[
        int,
        int,
        int,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        npt.NDArray,
        List[int],
        List[int],
    ],
) -> npt.NDArray | None:
    n, q, w, A1, A2, A, b, cmb, diff = args

    L = [defaultdict(list), defaultdict(list)]
    iterator = [
        get_ternary_vectors(n // 2, w // 2),
        get_ternary_vectors(n - n // 2, w - w // 2),
    ]
    case = 0

    def check_sj(si: npt.NDArray, sj: npt.NDArray) -> npt.NDArray | None:
        s = np.concatenate((sj, si) if case else (si, sj))
        if is_ternary(q, (A @ s - b) % q):
            # Get real S vector and return it
            rs = np.zeros(n, dtype=int)
            rs[cmb] = s[: len(cmb)]
            rs[diff] = s[len(cmb) :]
            return rs
        return None

    def process_si(si: npt.NDArray) -> npt.NDArray | DefaultDict:
        v = (b - A2 @ si) % q if case else (A1 @ si) % q
        hlist = list(custom_hash(q, v))

        local_dict = defaultdict(list)
        for h in hlist:
            if h in L[1 - case]:
                for sj in L[1 - case][h]:
                    res = check_sj(si, sj)
                    if res is not None:
                        return res

        for h in hlist:
            local_dict[h].append(si)

        return local_dict

    global ITERATED
    total = comb(n // 2, w // 2) * 2 ** (w // 2) + comb(n - n // 2, w - w // 2) * 2 ** (
        w - w // 2
    )
    pbar = (
        tqdm(total=total, desc="Inner loop processing", unit="S guessing")
        if ITERATED
        else None
    )
    chunksize = total // mp.cpu_count()
    with mpd.Pool(mp.cpu_count()) as pool:
        while True:
            si_list = list(itertools.islice(iterator[case], chunksize))
            if not si_list:
                if case:
                    break
                case ^= 1
                continue

            for res in pool.imap_unordered(process_si, si_list):
                if pbar:
                    pbar.update(1)
                if isinstance(res, dict):
                    # Merge here and add elements (to avoid locks into child processes)
                    for h, v in res.items():
                        L[case][h].extend(v)
                else:
                    return res

            case ^= 1

    return None


def main(file: str) -> None:
    if not (os.path.exists(file) and os.path.isfile(file)):
        raise ValueError("Invalid filepath")

    n, q, w, A, b = get_LWE_values(file)

    # Try with different A columns permutations
    # (Correct one will be found in polynomial time)
    log.info(f"Starting with Odlyzko's attack (using {mp.cpu_count()} CPUs) ...")
    log.info("\tTrying different A columns permutations...")

    total_cmb = comb(n, n // 2)
    global ITERATED
    if ITERATED:
        qnt = 0
        for cmb in itertools.combinations(range(n), n // 2):
            qnt += 1
            log.info(f"{qnt}-permutation")

            cmbl = list(cmb)
            diff = list(np.setdiff1d(np.arange(n), cmbl))
            A1, A2, Ap = A[:, cmbl], A[:, diff], A[:, cmbl + diff]

            res = solve_LWE((n, q, w, A1, A2, Ap, b, cmbl, diff))
            if res is not None:
                log.info(
                    f"\tFound a solution with {qnt} tries, using {qnt / total_cmb * 100:.2f}% of permutations."
                )
                print(f"RESULT -> The solution is {res}.")
                return
    else:
        with mp.Pool(mp.cpu_count()) as pool:
            iterator = (
                (
                    n,
                    q,
                    w,
                    A[:, cmbl := list(cmb)],
                    A[:, diff := list(np.setdiff1d(np.arange(n), cmbl))],
                    A[:, cmbl + diff],
                    b,
                    cmbl,
                    diff,
                )
                for cmb in itertools.combinations(range(n), n // 2)
            )

            qnt = 0
            with tqdm(
                total=total_cmb, desc="Outer loop processing", unit="perm"
            ) as pbar:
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
        "--iterated",
        action="store_true",
        help="If we want iterated version to see each LWE solution step",
    )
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

    ITERATED = args.iterated

    start = time.perf_counter()
    main(file=args.filepath)
    end = time.perf_counter()
    log.info(f"Total execution time: {end - start:.2f} seconds.")
