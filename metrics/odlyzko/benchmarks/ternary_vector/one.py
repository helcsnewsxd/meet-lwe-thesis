import sys
import os
import time
import argparse

# Odlyzko's modules
path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")
sys.path.append(path)
import util


def main(n, wr, half):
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

    print(f"{n}, {wr} {w} {half} {qnt[0]} {qnt[1]} {runtime[0]:.20f} {runtime[1]:.20f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-n", type=int, required=True, help="Length of the ternary vector"
    )
    parser.add_argument(
        "-wr", type=float, required=True, help="Weight ratio (weight / length)"
    )
    parser.add_argument("--half", type=bool, default=False, help="Specify case")
    args = parser.parse_args()

    main(args.n, args.wr, args.half)
