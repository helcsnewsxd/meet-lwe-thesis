import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm

# Odlyzko's modules
path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")
sys.path.append(path)

GLOBAL_WORKER = {}


def init_worker(seed, cnt_test):
    GLOBAL_WORKER["rng"] = np.random.default_rng(seed + mp.current_process().pid)
    GLOBAL_WORKER["cnt_test"] = cnt_test


def add(L, key, value):
    start = time.perf_counter()
    v = L.get(key)
    if v is None:
        L[key] = value
    elif isinstance(v, int):
        L[key] = [v, value]
    else:
        L[key].append(value)
    elapsed = time.perf_counter() - start
    return elapsed


def query(L, key):
    start = time.perf_counter()
    v = L.get(key, [])
    if isinstance(v, int):
        v = [v]
    elapsed = time.perf_counter() - start
    return elapsed, v


def get_runtime(n):
    rng = GLOBAL_WORKER["rng"]
    cnt_test = GLOBAL_WORKER["cnt_test"]

    L = dict()
    add_t, query_t = 0.0, 0.0

    # Get keys for each case to test
    key1 = [
        rng.integers(0, 256, size=n, dtype=np.uint8).tobytes() for _ in range(cnt_test)
    ]
    key2 = [
        rng.integers(0, 256, size=n, dtype=np.uint8).tobytes() for _ in range(cnt_test)
    ]

    # Add operations
    for i in range(cnt_test):
        value = int(rng.integers(0, 1000))
        t = add(L, key1[i], value)
        add_t += t
    add_t /= cnt_test

    # Query operations
    for i in range(cnt_test):
        t, _ = query(L, key2[i])
        query_t += t
    query_t /= cnt_test

    return (n, add_t, query_t)


def main(seed, filename):
    length = range(1, 201)
    cnt_test = 2_000_000

    results = []
    pbar = tqdm(
        total=len(length),
        desc="Benchmarking dict operations",
        unit="Instance",
    )
    pool = mp.Pool(mp.cpu_count(), init_worker, (seed, cnt_test))

    for n, add_t, query_t in pool.imap_unordered(get_runtime, length):
        results.append([n, add_t, query_t])
        pbar.update(1)

    pbar.close()
    pool.close()

    results.sort(key=lambda x: x[0])

    df_dict = pd.DataFrame(results, columns=["n", "add_t", "query_t"])  # type: ignore
    output_file = os.path.join(os.path.dirname(__file__), filename)
    df_dict.to_csv(output_file, index=False)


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
