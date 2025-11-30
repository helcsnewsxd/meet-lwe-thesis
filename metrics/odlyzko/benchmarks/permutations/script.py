import sys
import os
import argparse
import itertools
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm

# Odlyzko's modules
path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")
sys.path.append(path)


def get_data(args):
    n, wr = args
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

    return (n, wr, w, qnt[0], qnt[1])


def main(filename):
    n_list = list(range(3, 25))
    w_list = [0.3, 0.5]

    cases = list(itertools.product(n_list, w_list))
    results = []
    pbar = tqdm(
        total=len(cases),
        desc="Benchmarking Quantity of Permutations",
        unit="Permutation",
    )
    pool = mp.Pool(mp.cpu_count())

    for n, wr, w, general_qnt, half_qnt in pool.imap_unordered(get_data, cases):
        results.append([n, wr, w, general_qnt, half_qnt])

    pbar.close()
    pool.close()

    results.sort(key=lambda x: (x[0], x[1]))

    df_permutations = pd.DataFrame(
        results,
        columns=["n", "wr", "w", "general_qnt", "half_qnt"],  # type: ignore
    )
    output_file = os.path.join(os.path.dirname(__file__), filename)
    df_permutations.to_csv(output_file, index=False)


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

    main(args.filename)
