import sys
import os
import time
import argparse
import numpy as np

# Odlyzko's modules
path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")
sys.path.append(path)
import lwe


def main(n, q, cnt_test, rng) -> None:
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
    print(f"{n}, {q}, {runtime:.20f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, required=True, help="Matrix dimension")
    parser.add_argument(
        "-q", type=int, required=True, help="Modulus for the LWE instance"
    )
    parser.add_argument(
        "--cnt_test",
        type=int,
        default=100,
        help="Number of tests to average the runtime over",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the random number generator",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    main(args.n, args.q, args.cnt_test, rng)
