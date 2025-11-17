import sys
import os
import time
import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm

# Odlyzko's modules
path = os.path.abspath(os.path.join(os.getcwd(), "../../../src/"))
sys.path.append(path)
import odlyzko
import custom_hash


def main(rng):
    cnt_test = 10_000

    n_list = list(range(3, 100))
    q_list = [2048, 4096, 8383489]

    cases = list(itertools.product(n_list, q_list, [0, 1]))
    results = []
    pbar = tqdm(
        total=len(cases) * cnt_test, desc="Benchmarking get_hash", unit="Instance"
    )

    for n, q, c in cases:
        runtime = 0
        for _ in range(cnt_test):
            b = rng.integers(low=0, high=q, size=(n,))
            A = rng.integers(low=0, high=q, size=(n, n))
            odlyzko.GLOBAL_WORKER = {
                "fhash": custom_hash.listed_hash,
                "n": n,
                "q": q,
                "b": b,
                "Ai": (A[:, : n // 2], A[:, n // 2 :]),
            }

            x = rng.integers(low=0, high=2, size=((n + c) // 2,))

            start = time.perf_counter()
            odlyzko.get_hash(x, c)
            elapsed = time.perf_counter() - start
            runtime += elapsed
            pbar.update(1)

        runtime /= cnt_test
        results.append([n, q, c, runtime])

    pbar.close()

    df_getHash = pd.DataFrame(results, columns=["n", "q", "case", "runtime"])
    df_getHash.to_csv("get_hash.txt", index=False)


if __name__ == "__main__":
    # Numpy random
    rng = np.random.default_rng(426156122622990717980293229455)

    main(rng)
