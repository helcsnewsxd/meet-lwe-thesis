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


def main(rng):
    n_list = list(range(3, 25))
    w_list = [0.3, 0.5]

    cases = list(itertools.product(n_list, w_list))
    results = []
    pbar = tqdm(
        total=len(cases),
        desc="Benchmarking Quantity of Permutations",
        unit="Permutation",
    )

    for n, wr in cases:
        w = int(n * wr)

        qnt = [0, 0]
        v = np.zeros((n,))
        v[: w // 2], v[w // 2 : w] = -1, 1
        for p in itertools.combinations(np.arange(n), n // 2):
            p = np.array(p)
            if np.sum(v[p] != 0) == w // 2:
                qnt[0] += 1
            if (
                np.sum(v[p] == -1) == (w // 2) // 2
                and np.sum(v[p] == 1) == (w // 2 + 1) // 2
            ):
                qnt[1] += 1

        results.append((n, wr, w, qnt[0], qnt[1]))
        pbar.update(1)

    pbar.close()

    df_getTernary = pd.DataFrame(
        results, columns=["n", "wr", "w", "general_qnt", "half_qnt"]
    )
    df_getTernary.to_csv("data.txt", index=False)


if __name__ == "__main__":
    # Numpy random
    rng = np.random.default_rng(426156122622990717980293229455)

    main(rng)
