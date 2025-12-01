import argparse
import itertools
import numpy as np


def main(n, wr):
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

    print(f"{n}, {wr}, {w}, {qnt[0]}, {qnt[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, help="Size of the permutation")
    parser.add_argument("-wr", type=float, help="Weight ratio (between 0 and 1)")
    args = parser.parse_args()

    main(args.n, args.wr)
