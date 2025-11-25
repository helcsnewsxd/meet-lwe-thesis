import sys
import os
import time
import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm

# Odlyzko's modules
path = os.path.abspath(os.path.join(os.getcwd(), "../../../../src/"))
sys.path.append(path)
import lwe


def main(rng):
    cnt_test = 100

    n_list = list(range(3, 1001))
    q_list = [2048, 4096, 8383489]

    cases = list(itertools.product(n_list, q_list))
    results = []
    pbar = tqdm(
        total=len(cases) * cnt_test, desc="Benchmarking check_secret", unit="Instance"
    )

    for n, q in cases:
        runtime = 0.0
        for _ in range(cnt_test):
            b = rng.integers(low=0, high=q, size=(n,))
            A = rng.integers(low=0, high=q, size=(n, n))
            s = rng.integers(low=0, high=2, size=(n,))

            start = time.perf_counter()
            lwe.check_secret(q, A, b, s)
            elapsed = time.perf_counter() - start
            runtime += elapsed
            pbar.update(1)

        runtime /= cnt_test
        results.append([n, q, runtime])

    pbar.close()

    df_getHash = pd.DataFrame(results, columns=["n", "q", "runtime"])
    df_getHash.to_csv("data.txt", index=False)


if __name__ == "__main__":
    # Numpy random
    rng = np.random.default_rng(426156122622990717980293229455)

    main(rng)
