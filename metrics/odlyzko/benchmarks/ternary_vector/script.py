import sys
import os
import time
import argparse
import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm

# Odlyzko's modules
path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")
sys.path.append(path)
import util


def main(filename):
    n_list = list(range(3, 45))
    w_list = [0.3, 0.5]

    cases = list(itertools.product(n_list, w_list, [0, 1]))
    results = []
    pbar = tqdm(
        total=len(cases),
        desc="Benchmarking Ternary Vectors",
        unit="Vector",
    )

    for n, wr, half in cases:
        w = int(n * wr)

        qnt, runtime = [0, 0], [0.0, 0.0]
        if half:
            start = time.perf_counter()
            qnt[0] = len(
                util.get_ternary_vectors(n // 2, w // 2, LOG=None, dst=(w // 2) // 2)
            )
            runtime[0] = time.perf_counter() - start

            start = time.perf_counter()
            qnt[1] = len(
                util.get_ternary_vectors(
                    (n + 1) // 2, (w + 1) // 2, LOG=None, dst=(w // 2 + 1) // 2
                )
            )
            runtime[1] = time.perf_counter() - start
        else:
            start = time.perf_counter()
            qnt[0] = len(util.get_ternary_vectors(n // 2, w // 2, LOG=None))
            runtime[0] = time.perf_counter() - start

            start = time.perf_counter()
            qnt[1] = len(util.get_ternary_vectors((n + 1) // 2, (w + 1) // 2, LOG=None))
            runtime[1] = time.perf_counter() - start

        results.append((n, wr, w, half, qnt[0], qnt[1], runtime[0], runtime[1]))
        pbar.update(1)

    pbar.close()

    df_getTernary = pd.DataFrame(
        results,
        columns=["n", "wr", "w", "half", "tv0", "tv1", "time0", "time1"],  # type: ignore
    )

    output_file = os.path.join(os.path.dirname(__file__), filename)
    df_getTernary.to_csv(output_file, index=False)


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
