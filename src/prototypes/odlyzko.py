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
from numba import njit
from tqdm import tqdm
from math import comb
from typing import Tuple


def get_LWE_values(
    file: str,
) -> Tuple[int, int, int, npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    # Read LWE public values from file
    log.info("Reading LWE public parameters...")
    with open(file, "r") as f:
        n, q, w = [int(x) for x in f.readline().split(" ")]
        f.readline()
        A = np.loadtxt(f, dtype=np.int32, max_rows=n)
        b = np.loadtxt(f, dtype=np.int32, max_rows=n)

    log.debug(f"Values: {n} {q} {w}\n{A}\n{b}\n")
    log.info("Read process complete.")
    return (n, q, w, A, b)


def get_ternary_vectors(dim: int, w: int) -> npt.NDArray[np.int32]:
    sz = comb(dim, w) * (1 << w)

    tv = np.zeros((sz, dim), dtype=np.int32)
    tvi = 0
    for idx in itertools.combinations(range(dim), w):
        for sign in itertools.product((-1, 1), repeat=w):
            for i in range(w):
                tv[tvi][idx[i]] = sign[i]
            tvi += 1

    return tv


@njit
def is_ternary(q: int, x: npt.NDArray[np.int32]) -> bool:
    for i in range(x.shape[0]):
        mval = x[i] % q
        if mval != 0 and mval != 1 and mval != q - 1:
            return False
    return True


@njit
def custom_hash(q: int, x: npt.NDArray[np.int32]) -> npt.NDArray[np.bool_]:
    # h(x)_i = 0 if 0 <= x_i < q//2-1
    #        = 1 if q//2 <= x_i < q-1
    #        = {0,1} if x in {q//2-1, q-1}
    n = x.shape[0]

    # Fixed values
    val = np.zeros(n, dtype=np.bool_)
    free_pos = np.zeros(n, dtype=np.bool_)
    m = 0
    for i in range(n):
        if 0 <= x[i] < q // 2 - 1:
            pass
        elif q // 2 <= x[i] < q - 1:
            val[i] = 1
        else:
            m += 1
            free_pos[i] = 1

    # Free values
    sz = 1 << m
    ret = np.zeros((sz, n), dtype=np.bool_)
    for msk in range(sz):
        qnt = 0
        for i in range(n):
            if free_pos[i]:
                ret[msk][i] = (msk >> qnt) & 1
                qnt += 1
            else:
                ret[msk][i] = val[i]

    return ret


class LWE:
    def __init__(
        self,
        n: int,
        q: int,
        w: int,
        A: npt.NDArray[np.int32],
        b: npt.NDArray[np.int32],
        P: npt.NDArray[np.int32],
        s_guess_list: Tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    ):
        self.n = n
        self.q = q
        self.w = w
        self.b = b
        self.P = (P, np.setdiff1d(np.arange(n), P))

        self.A = A[:, np.concatenate((self.P[0], self.P[1]))]
        self.Ai = [A[:, self.P[0]], A[:, self.P[1]]]

        self.L = [defaultdict(list), defaultdict(list)]

        self.s_guess_list = s_guess_list
        self.case = 0

    def check_secret(
        self,
        s1: npt.NDArray[np.int32],
        s2: npt.NDArray[np.int32],
    ) -> npt.NDArray[np.int32] | None:
        s = np.concatenate((s1, s2))
        if is_ternary(self.q, (self.A @ s - self.b) % self.q):
            # Get real S vector and return it
            rs = np.zeros(self.n, dtype=np.int32)
            rs[self.P[0]] = s[: len(self.P[0])]
            rs[self.P[1]] = s[len(self.P[0]) :]
            return rs
        return None

    def try_secret_guess(
        self, i: int
    ) -> Tuple[npt.NDArray[np.int32], npt.NDArray[np.bool_]] | npt.NDArray[np.int32]:
        s1 = self.s_guess_list[self.case][i]
        v = (
            (self.b - self.Ai[1] @ s1) % self.q
            if self.case
            else (self.Ai[0] @ s1) % self.q
        )
        hlist = custom_hash(self.q, v)

        global ORIGINAL_WAY
        if ORIGINAL_WAY:
            if self.case == 0:
                return (s1, hlist)
            else:
                for h in hlist:
                    hl = h.astype(np.int8).tobytes()
                    if hl in self.L[1 - self.case]:
                        for s2 in self.L[1 - self.case][hl]:
                            res = self.check_secret(
                                s2 if self.case else s1, s1 if self.case else s2
                            )
                            if res is not None:
                                return res
                return (np.array([]), np.array([]))
        else:
            for h in hlist:
                hl = h.astype(np.int8).tobytes()
                if hl in self.L[1 - self.case]:
                    for s2 in self.L[1 - self.case][hl]:
                        res = self.check_secret(
                            s2 if self.case else s1, s1 if self.case else s2
                        )
                        if res is not None:
                            return res

            return (s1, hlist)

    def solve(self, cpus: int) -> npt.NDArray[np.int32] | None:
        k = [self.s_guess_list[0].shape[0], self.s_guess_list[1].shape[0]]

        global ITERATED
        global ORIGINAL_WAY
        pool = mpd.Pool(cpus)

        qnt = 0
        t = 0
        if ORIGINAL_WAY:
            chunksize = 10000
            # Generate L1 list
            self.case = 0
            pbar = (
                tqdm(total=k[self.case], desc="Generating list L1", unit="S1 guessing")
                if ITERATED | (mp.current_process().name == "ForkPoolWorker-1")
                else None
            )
            for res in pool.imap_unordered(
                self.try_secret_guess,
                np.arange(k[self.case]),
                chunksize=chunksize,
            ):
                if pbar:
                    pbar.update(1)

                if isinstance(res, tuple):
                    # Merge here and add elements (to void locks into child processes)
                    s1, hlist = res
                    for h in hlist:
                        hl = h.astype(np.int8).tobytes()
                        self.L[self.case][hl].append(s1)
                else:
                    raise RuntimeError("Error while creating L1 list")

            if pbar:
                pbar.close()

            # Check with list L2
            self.case = 1
            pbar = (
                tqdm(
                    total=k[self.case], desc="Inner loop processing", unit="S2 guessing"
                )
                if ITERATED | (mp.current_process().name == "ForkPoolWorker-1")
                else None
            )
            for res in pool.imap_unordered(
                self.try_secret_guess,
                np.arange(k[self.case]),
                chunksize=chunksize,
            ):
                if pbar:
                    pbar.update(1)

                if isinstance(res, tuple):
                    pass
                else:
                    return res

        else:
            chunksize = max(1000, (k[0] + k[1]) // (4 * cpus))
            pbar = (
                tqdm(total=k[0] + k[1], desc="Inner loop processing", unit="S guessing")
                if ITERATED | (mp.current_process().name == "ForkPoolWorker-1")
                else None
            )
            while True:
                self.case = t % 2
                i = t // 2
                if i * chunksize >= k[self.case]:
                    if self.case:
                        break
                    t += 1
                    continue

                for res in pool.imap_unordered(
                    self.try_secret_guess,
                    np.arange(i * chunksize, min((i + 1) * chunksize, k[self.case])),
                    chunksize=1000,
                ):
                    if pbar:
                        pbar.update(1)

                    if isinstance(res, tuple):
                        # Merge here and add elements (to void locks into child processes)
                        s1, hlist = res
                        for h in hlist:
                            hl = h.astype(np.int8).tobytes()
                            self.L[self.case][hl].append(s1)
                    else:
                        return res

                t += 1
                qnt += chunksize
        return None


# Generate each LWE instance

worker_dict = defaultdict()


def worker_init(
    n: int,
    q: int,
    w: int,
    A: npt.NDArray[np.int32],
    b: npt.NDArray[np.int32],
    s_guess_list: Tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]],
    cpus: int,
):
    worker_dict["n"] = n
    worker_dict["q"] = q
    worker_dict["w"] = w
    worker_dict["A"] = A
    worker_dict["b"] = b
    worker_dict["s_guess_list"] = s_guess_list
    worker_dict["cpus"] = cpus


def solve_LWE(P: npt.NDArray[np.int32]):
    lwe = LWE(
        worker_dict["n"],
        worker_dict["q"],
        worker_dict["w"],
        worker_dict["A"],
        worker_dict["b"],
        P,
        worker_dict["s_guess_list"],
    )
    return lwe.solve(worker_dict["cpus"])


def main(file: str) -> None:
    if not (os.path.exists(file) and os.path.isfile(file)):
        raise ValueError("Invalid filepath")

    n, q, w, A, b = get_LWE_values(file)

    log.info("Generate ternary vectors for S secret guessing")
    s_guess_list = (
        get_ternary_vectors(n // 2, w // 2),
        get_ternary_vectors(n - n // 2, w - w // 2),
    )

    # Try with different A columns permutations
    # (Correct one will be found in polynomial time)
    log.info(f"Starting with Odlyzko's attack (using {mp.cpu_count()} CPUs) ...")
    log.info("\tTrying different A columns permutations...")

    total_cmb = comb(n, n // 2)
    global ITERATED
    if ITERATED:
        qnt = 0
        for cmb in itertools.combinations(np.arange(n), n // 2):
            qnt += 1
            log.info(f"{qnt}-permutation")

            P = np.array(cmb)

            lwe = LWE(n, q, w, A, b, P, s_guess_list)
            res = lwe.solve(mp.cpu_count())
            if res is not None:
                log.info(
                    f"\tFound a solution with {qnt} tries, using {qnt / total_cmb * 100:.2f}% of permutations."
                )
                print(f"RESULT -> The solution is {res}.")
                return
    else:
        CPU1 = mp.cpu_count() // 4
        CPU2 = mp.cpu_count() - CPU1

        log.info(f"\tSeeing {CPU1} permutations at same time")
        with mp.Pool(
            CPU1,
            initializer=worker_init,
            initargs=(n, q, w, A, b, s_guess_list, CPU2),
        ) as pool:
            qnt = 0
            for res in pool.imap_unordered(
                solve_LWE,
                (
                    np.array(cmb, dtype=np.int32)
                    for cmb in itertools.combinations(np.arange(n), n // 2)
                ),
            ):
                qnt += 1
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
        "--original_way",
        action="store_true",
        help="If we want original way to solve LWE instance (first generate L1 and then check with L2)",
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
    ORIGINAL_WAY = args.original_way

    start = time.perf_counter()
    main(file=args.filepath)
    end = time.perf_counter()
    log.info(f"Total execution time: {end - start:.2f} seconds.")
