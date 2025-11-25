import os
import sys
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

# Odlyzko's modules
path = os.path.abspath(os.path.join(os.getcwd(), "../../../../src/"))
sys.path.append(path)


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


def main(rng):
    length = range(1, 201)
    cnt_test = 10_000

    results = []
    pbar = tqdm(
        total=2 * len(length) * cnt_test,
        desc="Benchmarking dict operations",
        unit="Instance",
    )

    for n in length:
        L = dict()
        add_t, query_t = 0.0, 0.0

        # Get keys for each case to test
        key1 = [
            rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
            for _ in range(cnt_test)
        ]
        key2 = [
            rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
            for _ in range(cnt_test)
        ]

        # Add operations
        for i in range(cnt_test):
            value = int(rng.integers(0, 1000))
            t = add(L, key1[i], value)
            add_t += t
            pbar.update(1)
        add_t /= cnt_test

        # Query operations
        for i in range(cnt_test):
            t, _ = query(L, key2[i])
            query_t += t
            pbar.update(1)
        query_t /= cnt_test

        results.append([n, add_t, query_t])

    pbar.close()

    df_checkSecret = pd.DataFrame(results, columns=["n", "add_t", "query_t"])
    df_checkSecret.to_csv("data.txt", index=False)


if __name__ == "__main__":
    # Numpy random
    rng = np.random.default_rng(426156122622990717980293229455)

    main(rng)
