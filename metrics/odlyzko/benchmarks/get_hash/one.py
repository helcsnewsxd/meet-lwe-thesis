import sys
import os
import time
import argparse
import numpy as np

# Odlyzko's modules
path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")
sys.path.append(path)
import odlyzko
import custom_hash


def main(n, q, c, boundary, cnt_test, rng):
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

    print(f"{n}, {q}, {c}, {boundary}, {cnt_ops}, {runtime:.20f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=10, help="Dimension n")
    parser.add_argument("-q", type=int, default=256, help="Modulus q")
    parser.add_argument("-c", type=bool, default=0, help="Parameter c")
    parser.add_argument("-b", type=bool, default=0, help="Boundary condition")
    parser.add_argument("--cnt_test", type=int, default=100, help="Number of tests")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the random number generator",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    main(args.n, args.q, args.c, args.b, args.cnt_test, rng)
