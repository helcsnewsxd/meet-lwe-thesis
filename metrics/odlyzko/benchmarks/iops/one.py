import os
import sys
import time
import argparse
import cpuinfo
import multiprocessing
import numpy as np
from tqdm import tqdm

# Odlyzko's modules
path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")
sys.path.append(path)


def time_function(f, repeat=10, pbar=None):
    f()
    f()
    t = []
    for _ in range(repeat):
        start = time.perf_counter()
        f()
        elapsed = time.perf_counter() - start
        t.append(elapsed)
        if pbar is not None:
            pbar.update(1)
    return np.median(t)


def get_performance(rng, vector_sz, matrix_sz, int_low, int_high, repeat):
    total = (len(vector_sz) * 3 + len(matrix_sz) * 3) * repeat
    pbar = tqdm(total=total, desc="Benchmarking", unit="op")

    results = {}
    for n in vector_sz:
        a = rng.integers(int_low, int_high, n, dtype=np.int64)
        b = rng.integers(int_low, int_high, n, dtype=np.int64)

        # Adding (a + b)
        def fadd():
            np.add(a, b, out=a)

        t = time_function(fadd, repeat, pbar)
        ops = n * 1
        results[f"vec_add_{n}"] = (ops, t)

        # Multiplying (ab)
        def fmul():
            np.multiply(a, b, out=a)

        t = time_function(fmul, repeat, pbar)
        ops = n * 1
        results[f"vec_mul_{n}"] = (ops, t)

        # Dot product (a.b)
        def fdot():
            np.dot(a, b)

        t = time_function(fdot, repeat, pbar)
        ops = 2 * n
        results[f"vec_dot_{n}"] = (ops, t)

    for m, k, n in matrix_sz:
        A = rng.integers(int_low, int_high, (m, k), dtype=np.int64)
        B = rng.integers(int_low, int_high, (k, n), dtype=np.int64)
        C = np.empty((m, k), dtype=np.int64)
        a = rng.integers(int_low, int_high, k, dtype=np.int64)

        # Addition
        def fadd():
            np.add(A, A, out=C)

        t = time_function(fadd, repeat, pbar)
        ops = m * k * 1
        results[f"mat_add_{m}x{k}x{n}"] = (ops, t)

        # Product
        def fmul2():
            return np.dot(A, B)

        t = time_function(fmul2, repeat, pbar)
        ops = 2 * m * n * k
        results[f"mat_mul_{m}x{k}x{n}"] = (ops, t)

        # Product with vector
        def fmv():
            return np.dot(A, a)

        t = time_function(fmv, repeat, pbar)
        ops = 2 * m * k
        results[f"mat_vec_mul_{m}x{k}"] = (ops, t)

    pbar.close()
    return results


def show_results(
    results, title, int_low, int_high, vector_sz, matrix_sz, repeat, filename
):
    file = os.path.join(os.path.dirname(__file__), filename)
    f = open(file, "w")

    sz = 70
    line = "=" * sz + "\n"
    line2 = "-" * sz + "\n"

    # CPU info
    cpu = cpuinfo.get_cpu_info()["brand_raw"]
    cpu_count = multiprocessing.cpu_count()

    # print information
    def kv(key, value):
        f.write(f"{key:<15}: {value:>53}\n")

    # Benchmark information (header)
    f.write(line)
    f.write(f"{title:^{sz}}\n")
    f.write(line)
    kv("CPU", cpu)
    kv("Cores", cpu_count)
    kv("Integer Range", f"[{int_low}, {int_high})")
    kv("Vector Sizes", ", ".join(map(str, vector_sz)))
    kv("Matrix Sizes", ", ".join(f"{m}x{k}x{n}" for m, k, n in matrix_sz))
    kv("Repetitions", repeat)
    f.write(line2)

    # Benchmark results
    op_col, iops_col, time_col = 30, 20, 20
    f.write(f"{'Operation':<{op_col}}{'GIOPS':>{iops_col}}{'Time (s)':>{time_col}}\n")

    def kv2(op, iops, t):
        f.write(f"{op:<{op_col}}{iops:>{iops_col}.2f}{t:>{time_col}.6f}\n")

    total_ops, total_iops, total_time = 0.0, 0.0, 0.0
    for name, (ops, t) in results.items():
        total_ops += ops
        total_time += t
        total_iops += ops / t
        kv2(name, (ops / t) / 1e9, t)

    f.write(line2)

    # Final result (our GIOPS approximation)
    f.write(
        f"{'Total':<{op_col}}{(total_ops / total_time) / 1e9:>{iops_col}.2f}{total_time:>{time_col}.6f}\n"
    )
    f.write(
        f"{'Normalized GIOPS':<{op_col}}{(total_iops / len(results)) / 1e9:>{iops_col}.2f}\n"
    )
    f.write(line)


def main(rng, filename):
    vector_sz = [1_000_000, 2_000_000, 5_000_000]
    matrix_sz = [(256, 256, 256), (512, 512, 512), (1024, 512, 512)]
    int_low, int_high = 0, 10_000
    repeat = 20

    results = get_performance(rng, vector_sz, matrix_sz, int_low, int_high, repeat)
    show_results(
        results,
        "Numpy Integer Operations Benchmark",
        int_low,
        int_high,
        vector_sz,
        matrix_sz,
        repeat,
        filename,
    )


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

    # Numpy random with optional seed
    rng = np.random.default_rng(args.seed)

    main(rng, args.filename)
