import sys
import os
import time
import argparse
import itertools
import numpy as np
import multiprocessing as mp
import pandas as pd
from tqdm import tqdm

# Odlyzko's modules
path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")
sys.path.append(path)
import lwe

GLOBAL_WORKER = {}


def init_worker(seed, cnt_test):
    GLOBAL_WORKER["rng"] = np.random.default_rng(seed + mp.current_process().pid)
    GLOBAL_WORKER["cnt_test"] = cnt_test


def get_runtime(args):
    n, q = args
    rng = GLOBAL_WORKER["rng"]
    cnt_test = GLOBAL_WORKER["cnt_test"]
    runtime = 0.0

    for _ in range(cnt_test):
        b = rng.integers(low=0, high=q, size=(n,)).astype(np.int32)
        A = rng.integers(low=0, high=q, size=(n, n)).astype(np.int32)
        s = rng.integers(low=0, high=2, size=(n,)).astype(np.int8)

        start = time.perf_counter()
        lwe.check_secret(q, A, b, s)
        elapsed = time.perf_counter() - start
        runtime += elapsed

    runtime /= cnt_test
    return (n, q, runtime)


def main(seed, filename):
    cnt_test = 100

    n_list = list(range(3, 1001))
    q_list = [2048, 4096, 8383489]

    cases = list(itertools.product(n_list, q_list))
    results = []
    pbar = tqdm(total=len(cases), desc="Benchmarking check_secret", unit="Instance")
    pool = mp.Pool(mp.cpu_count(), init_worker, (seed, cnt_test))

    for n, q, runtime in pool.imap_unordered(get_runtime, cases):
        results.append([n, q, runtime])
        pbar.update(1)

    pbar.close()
    pool.close()

    results.sort(key=lambda x: (x[0], x[1]))

    df_checkSecret = pd.DataFrame(results, columns=["n", "q", "runtime"])  # type: ignore
    output_file = os.path.join(os.path.dirname(__file__), filename)
    df_checkSecret.to_csv(output_file, index=False)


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
