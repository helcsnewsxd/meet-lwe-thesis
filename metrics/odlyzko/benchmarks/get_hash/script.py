import sys
import os
import time
import argparse
import itertools
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm

# Odlyzko's modules
path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")
sys.path.append(path)
import odlyzko
import custom_hash

GLOBAL_WORKER = {}


def init_worker(seed, cnt_test):
    GLOBAL_WORKER["rng"] = np.random.default_rng(seed + mp.current_process().pid)
    GLOBAL_WORKER["cnt_test"] = cnt_test


def get_runtime(args):
    n, q, c, boundary = args
    rng = GLOBAL_WORKER["rng"]
    cnt_test = GLOBAL_WORKER["cnt_test"]

    runtime = 0.0
    cnt_ops = 0.0
    for _ in range(cnt_test):
        b = rng.integers(low=0, high=q, size=(n,)).astype(np.int32)
        A = rng.integers(low=0, high=q, size=(n, n)).astype(np.int32)
        odlyzko.GLOBAL_WORKER = {
            "fhash": custom_hash.listed_hash,
            "n": n,
            "q": q,
            "b": b,
            "Ai": (A[:, : n // 2], A[:, n // 2 :]),
        }

        while True:
            x = rng.integers(low=0, high=2, size=((n + c) // 2,)).astype(np.int8)
            v = (A[:, : n // 2] @ x) % q if c == 0 else (b - A[:, n // 2 :] @ x) % q
            cnt_boundary = np.sum((v == (q // 2 - 1)) | (v == (q - 1)))
            if not (boundary == 0 and cnt_boundary > 0):
                break
        cnt_ops += (1 << cnt_boundary) * cnt_boundary

        start = time.perf_counter()
        odlyzko.get_hash(x, c)
        elapsed = time.perf_counter() - start
        runtime += elapsed

    runtime /= cnt_test
    cnt_ops /= cnt_test
    return (n, q, c, boundary, cnt_ops, runtime)


def main(seed, filename):
    cnt_test = 1_000

    n_list = list(range(3, 1001))
    q_list = [2048, 4096, 8383489]

    cases = list(itertools.product(n_list, q_list, [0, 1], [0, 1]))
    results = []
    pbar = tqdm(total=len(cases), desc="Benchmarking get_hash", unit="Instance")
    pool = mp.Pool(mp.cpu_count(), init_worker, (seed, cnt_test))

    for n, q, c, boundary, cnt_ops, runtime in pool.imap_unordered(get_runtime, cases):
        results.append([n, q, c, boundary, cnt_ops, runtime])

    pbar.close()
    pool.close()

    results.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    df_getHash = pd.DataFrame(
        results,
        columns=["n", "q", "case", "has_boundary", "cnt_ops", "runtime"],  # type: ignore
    )
    output_file = os.path.join(os.path.dirname(__file__), filename)
    df_getHash.to_csv(output_file, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the random number generator",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default="data.txt",
        help="Output filename",
    )
    args = parser.parse_args()

    main(args.seed, args.filename)
