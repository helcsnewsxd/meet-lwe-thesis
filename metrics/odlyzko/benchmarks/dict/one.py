import time
import argparse
import numpy as np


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


def main(n, cnt_test, rng):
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

    print(f"{n}, {add_t:.20f}, {query_t:.20f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=200, help="Maximum key length to test")
    parser.add_argument(
        "--cnt_test", type=int, default=2000000, help="Number of tests per key length"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the random number generator",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    main(args.n, args.cnt_test, rng)
